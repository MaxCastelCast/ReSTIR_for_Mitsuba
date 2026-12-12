
import mitsuba as mi
import drjit as dr
from dataclasses import dataclass, field
from typing import Tuple, Union
from utilsPT import *

POSITION_THRESHOLD = 0.05
NORMAL_THRESHOLD = 0.9

SPATIAL_NEIGHBOR_COUNT = 3
SPATIAL_NEIGHBOR_RADIUS = 10
TEMPORAL_M_CAP = 100

IS_TEMPORAL_ACTIVE = True

IS_SPACIAL_ACTIVE = True


class Restir_PT_Integrator(mi.ad.integrators.common.ADIntegrator):

    # Grid containing the reservoirs of the previous frame
    previousGrid: Reservoir = None
    currentGrid: Reservoir = None
    previous_world_to_sample: mi.Matrix4f = None

    previous_x1: mi.SurfaceInteraction3f = None
    current_x1: mi.SurfaceInteraction3f = None


    # Number of ReSTIR PT proposals per primary sample
    initial_path_count: int = 1

    def __init__(self, props):
        super().__init__(props)

        self.initial_candidates = props.get("initial_candidates", 1)
        self.rr_depth = 5  # from ADIntegrator
        

    def prepare_frame(self, sensor: mi.Sensor) -> None:
        if self.previous_world_to_sample is not None:
            return

        self.previous_world_to_sample = compute_world_to_sample(sensor)
        dr.eval(self.previous_world_to_sample)


    def prepare_next_frame(self, sensor: mi.Sensor) -> None:
        self.previous_world_to_sample = compute_world_to_sample(sensor)
        dr.eval(self.previous_world_to_sample)

    def sample_rays(
            self,
            scene: mi.Scene,
            sensor: mi.Sensor,
            sampler: mi.Sampler,
        ) -> Tuple[mi.RayDifferential3f, mi.Spectrum, mi.Vector2f, mi.Float]:
            """
            Sample a 2D grid of primary rays for a given sensor
    
            Returns a tuple containing
    
            - the set of sampled rays
            - a ray weight (usually 1 if the sensor's response function is sampled
              perfectly)
            - the continuous 2D image-space positions associated with each ray
            """
    
            film = sensor.film()
            film_size = film.crop_size()
            rfilter = film.rfilter()
            border_size = rfilter.border_size()
    
            if film.sample_border():
                film_size += 2 * border_size
    
            spp = sampler.sample_count()
    
            # Compute discrete sample position
            idx = dr.arange(mi.UInt32, dr.prod(film_size) * spp)
    
            # Try to avoid a division by an unknown constant if we can help it
            log_spp = dr.log2i(spp)
            if 1 << log_spp == spp:
                idx >>= dr.opaque(mi.UInt32, log_spp)
            else:
                idx //= dr.opaque(mi.UInt32, spp)
    
            # Compute the position on the image plane
            pos = mi.Vector2i()
            pos.y = idx // film_size[0]
            pos.x = dr.fma(mi.UInt32(mi.Int32(-film_size[0])), pos.y, idx)
    
            if film.sample_border():
                pos -= border_size
    
            pos += mi.Vector2i(film.crop_offset())
    
            # Cast to floating point and add random offset
            pos_f = mi.Vector2f(pos) + sampler.next_2d()
    
            # Re-scale the position to [0, 1]^2
            scale = dr.rcp(mi.ScalarVector2f(film.crop_size()))
            offset = -mi.ScalarVector2f(film.crop_offset()) * scale
            pos_adjusted = dr.fma(pos_f, scale, offset)
    
            aperture_sample = mi.Vector2f(0.0)
            if sensor.needs_aperture_sample():
                aperture_sample = sampler.next_2d()
    
            time = sensor.shutter_open()
            if sensor.shutter_open_time() > 0:
                time += sampler.next_1d() * sensor.shutter_open_time()
    
            wavelength_sample = 0
            if mi.is_spectral:
                wavelength_sample = sampler.next_1d()
    
            with dr.resume_grad():
                ray, weight = sensor.sample_ray_differential(
                    time=time,
                    sample1=wavelength_sample,
                    sample2=pos_adjusted,
                    sample3=aperture_sample
                )
    
            # With box filter, ignore random offset to prevent numerical instabilities
            splatting_pos = mi.Vector2f(pos) if rfilter.is_box_filter() else pos_f

            pixel_index = pos.x + pos.y * film_size[0]
    
            return ray, weight, splatting_pos, pixel_index

    # Main rendering loop
    def render(self: mi.SamplingIntegrator,
                   scene: mi.Scene,
                   sensor: Union[int, mi.Sensor] = 0,
                   seed: mi.UInt32 = 0,
                   spp: int = 0,
                   develop: bool = True,
                   evaluate: bool = True) -> mi.TensorXf:
            if not develop:
                raise Exception("develop=True must be specified when "
                                "invoking AD integrators")
    
            if isinstance(sensor, int):
                sensor = scene.sensors()[sensor]
    
            film = sensor.film()
    
            # Disable derivatives in all of the following
            with dr.suspend_grad():
                # Prepare the film and sample generator for rendering
                sampler, spp = self.prepare(
                    sensor=sensor,
                    seed=seed,
                    spp=spp,
                    aovs=self.aov_names()
                )

                # Initialize the previousGrid with the right size
                film_size = film.crop_size()
                film_width  = int(film_size[0])
                film_height = int(film_size[1])
                pixel_count = film_width * film_height

                # Allocate temporal storage only once
                if self.previousGrid is None:
                    self.previousGrid = Reservoir.empty(pixel_count)
                    self.currentGrid  = Reservoir.empty(pixel_count)
                    

                # Generate a set of rays starting at the sensor + their discrete pixel indices
                ray, weight, splatting_pos, pixel_index = self.sample_rays(scene, sensor, sampler)


                # PHASE 1
                initial_reservoir, self.current_x1, valid_ray, short_path_radiance = self.sample_initial_reservoir(scene, sampler, mi.UInt32(seed), pixel_index, ray, mi.Bool(True))

                sampler.schedule_state()
                dr.eval(initial_reservoir, self.current_x1, valid_ray, short_path_radiance, ray)

                temporal_reservoir = self.sample_temporal_reuse(scene, sensor, sampler, ray, self.current_x1, initial_reservoir, valid_ray, film_width, film_height, pixel_index)

                sampler.schedule_state()
                dr.eval(temporal_reservoir)

                spacial_reservoir = self.sample_spatial_reuse(scene=scene, sampler=sampler, si=self.current_x1, initial_reservoir=temporal_reservoir, valid_ray=valid_ray, film_width=film_width, film_height=film_height, pixel_index=pixel_index)

                sampler.schedule_state()
                dr.eval(spacial_reservoir)

                # Evaluate the selected reservoir
                L = self.evaluate_reservoir(scene=scene, sampler=sampler, ray=ray, si=self.current_x1, reservoir=spacial_reservoir, valid_ray=valid_ray, direct_emission=short_path_radiance)

                valid = valid_ray
                aovs = []
                

                # Store resulting reservoir for next frame
                dr.scatter(self.currentGrid, temporal_reservoir, pixel_index, valid_ray)

                sampler.schedule_state()
                dr.eval(self.currentGrid, self.current_x1)

                self.previousGrid, self.currentGrid = (self.currentGrid, self.previousGrid)
                self.previous_x1, self.current_x1 = (self.current_x1, self.previous_x1)

    
                # Prepare an ImageBlock as specified by the film
                block = film.create_block()
    
                # Only use the coalescing feature when rendering enough samples
                block.set_coalesce(block.coalesce() and spp >= 4)
    
                # Accumulate into the image block
                Restir_PT_Integrator._splat_to_block(
                    block, film, splatting_pos,
                    value=L * weight,
                    weight=1.0,
                    alpha=dr.select(valid, mi.Float(1), mi.Float(0)),
                    aovs=aovs,
                    wavelengths=ray.wavelengths
                )
    
                # Explicitly delete any remaining unused variables
                del sampler, ray, weight, splatting_pos, L, valid
    
                # Perform the weight division and return an image tensor
                film.put_block(block)
    
                return film.develop()
        


    # ReSTIR PT initial reservoir sampling, without NEE.
    # PATH_LENGTH: Total number of edges, including the camera -> x1 edge.
    def sample_initial_reservoir(self, scene: mi.Scene, sampler: mi.Sampler, frame_id: mi.UInt32, pixel_index: mi.UInt32, ray: mi.RayDifferential3f, active: mi.Mask = True) -> tuple[Reservoir, mi.SurfaceInteraction3f, mi.Mask, mi.Spectrum]:

        # Initialize reservoir
        width = dr.width(ray)
        current_reservoir = Reservoir.empty(width)
        selected_p_hat = dr.zeros(mi.Float, width)
        bsdf_ctx = mi.BSDFContext()

        # Initialize short-path radiance accumulator
        short_path_radiance = dr.zeros(mi.Spectrum, width)

        # Seed the sampler for the current pixel
        pixel_seed = seed_pixel(pixel_index, frame_id)

        # Compute primary intersection x1
        x1 = scene.ray_intersect(ray, active=active)
        valid_ray = active & x1.is_valid()

        # Generate initial ReSTIR PT candidates
        for path_index in range(self.initial_path_count):

            # Create a deterministic sampler for the current path
            path_seed, _ = mi.sample_tea_32(pixel_seed, mi.UInt32(path_index))
            path_sampler = create_path_sampler(path_seed, width)

            # Trace prefix from x1 to x(k-1), then sample the ray toward xk
            prefix_throughput, incoming_xk_pdf, ray_to_xk, prefix_radiance, xk_previous, xk_previous_delta, selected_k, valid_prefix, surface_interaction_types = trace_prefix_throughput(scene=scene, path_sampler=path_sampler, nee_sampler=sampler, active=valid_ray, x1=x1, ray_x0=ray)

            # Accumulate prefix emission (average across initial paths)
            short_path_radiance += prefix_radiance / self.initial_path_count

            # Intersect the reconnection vertex xk
            preliminary_xk = scene.ray_intersect_preliminary(ray=ray_to_xk, coherent=False, active=valid_prefix)
            xk = preliminary_xk.compute_surface_interaction(ray=ray_to_xk, ray_flags=mi.RayFlags.All, active=valid_prefix)
            valid_xk = valid_prefix & xk.is_valid()

            # Accumulate emission at xk using MIS
            emitter_xk = xk.emitter(scene, valid_xk)
            Le_xk = emitter_xk.eval(xk, valid_xk)

            # Construct the direction sample corresponding to x1 -> xk
            ds_bsdf = mi.DirectionSample3f(scene, xk, xk_previous)

            # Evaluate the probability that NEE would sample this emitter
            emitter_pdf = scene.pdf_emitter_direction(xk_previous, ds_bsdf, active=valid_xk)

            # Compute the BSDF sampling MIS weight
            mis_bsdf = mis_weight(incoming_xk_pdf, emitter_pdf, selected_index=0, power=2)
            mis_bsdf = dr.select(xk_previous_delta, 1.0, mis_bsdf)
            
            # Accumulate the weighted emitter contribution
            emission_contribution = prefix_throughput * Le_xk * mis_bsdf
            short_path_radiance += dr.select(valid_xk, emission_contribution / self.initial_path_count, mi.Spectrum(0.0))

            # Trace postfix starting at xk
            incoming_radiance, outgoing_direction = trace_postfix_radiance(scene=scene, xk=xk, ray_xk=ray_to_xk, path_sampler=path_sampler, nee_sampler= sampler, k= selected_k, rr_depth=self.rr_depth,  active=valid_xk)

            # Evaluate BSDF at xk for the sampled outgoing direction    
            bsdf_xk = xk.bsdf(ray_to_xk)
            wo_local = xk.to_local(outgoing_direction)
            bsdf_val, bsdf_pdf = bsdf_xk.eval_pdf(bsdf_ctx, xk, wo_local, valid_xk)
            bsdf_val = xk.to_world_mueller(bsdf_val, -wo_local, xk.wi)

            # Evaluate the NEE at xk 
            xk_nee, emitter_weight = scene.sample_emitter_direction(xk, sampler.next_2d(valid_xk), True, valid_xk)
            active_nee = valid_xk & (xk_nee.pdf > 0.0) & dr.isfinite(xk_nee.pdf)

            # Construct ReSTIR PT candidate
            candidate = Sample(outgoingDirection=outgoing_direction, incomingRadiance=incoming_radiance, surfaceInformation=preliminary_xk, surfaceInteractionType=surface_interaction_types, seed=path_seed, k=mi.UInt32(selected_k), J=mi.Float(1.0), pdf=incoming_xk_pdf, nee_sample=xk_nee, nee_valid=active_nee, nee_emitter_weight=emitter_weight)

            # Compute full importance-sampled candidate contribution
            xk_contribution = eval_xk_contribution(xk, candidate, bsdf_ctx, valid_xk)
            candidate_contribution = prefix_throughput * xk_contribution
            
            # Compute reservoir importance weight
            reservoir_weight = mi.luminance(mi.unpolarized_spectrum(candidate_contribution), xk.wavelengths, valid_xk)
            reservoir_weight = dr.select(valid_xk, reservoir_weight, 0.0)

            # Add candidate to the reservoir (all valid primary rays count toward M)
            replace = current_reservoir.add_sample(sample=candidate, reservoir_weight=reservoir_weight, rnd1D=sampler.next_1d(valid_ray), active=valid_ray)

            # Recover target function by removing the xk-1 -> xk proposal PDF
            p_hat_candidate = reservoir_weight * incoming_xk_pdf

            # Save target importance of the selected candidate
            selected_p_hat = dr.select(replace, p_hat_candidate, selected_p_hat)

        # Finalize reservoir
        current_reservoir.finalize(p_hat_selected=selected_p_hat, active=valid_ray)

        return current_reservoir, x1, valid_ray, short_path_radiance 

    def sample_temporal_reuse(self, scene: mi.Scene, sensor: mi.Sensor, sampler: mi.Sampler, ray: mi.RayDifferential3f, si: mi.SurfaceInteraction3f, initial_reservoir: Reservoir, valid_ray: mi.Mask, film_width: int, film_height: int, pixel_index: mi.UInt32): # -> Reservoir:
        active = valid_ray

        # No temporal history yet
        if not IS_TEMPORAL_ACTIVE or self.previous_world_to_sample is None or self.previous_x1 is None:
            return initial_reservoir

        # 1) Determine which temporal sample corresponds to our current pixel
        previous_index, valid_reprojection = eval_previous_index(si, self.previous_world_to_sample, film_width, film_height, active)

        # Gather previous-frame reservoir
        previous_reservoir = dr.gather(Reservoir, self.previousGrid, previous_index, active=valid_reprojection)

        # Apply M-cap to avoid historical sample dominance
        apply_M_cap(previous_reservoir=previous_reservoir, m_cap=TEMPORAL_M_CAP)
        
        previous_x1 = dr.gather(mi.SurfaceInteraction3f, self.previous_x1, previous_index, active=valid_reprojection)

        active_history = valid_reprojection & previous_x1.is_valid() & (previous_reservoir.W > 0.0)

        # Try to perform a shift mapping between the previous and current samples for temporal reuse
        # If the shift mapping is successful, we can use the previous sample for temporal reuse
        # If the shift mapping is not successful, we cannot use the previous sample for temporal reuse and we keep the current sample as is
        J, p_hat_temporal, target_bsdf_pdf, temporal_sample_pdf, valid_shift_mapping = shift_mapping(scene=scene, source_x1=previous_x1, target_x1=self.current_x1, temporal_reservoir=previous_reservoir, active=active_history)

        # Current strategy evaluated at the freshly generated initial candidate
        initial_sample_pdf = dr.select(active & (initial_reservoir.W > 0.0), initial_reservoir.select.pdf, 0.0)

        # Temporal strategy evaluated at the initial candidate: qt(Y0)
        proxy_temporal_sample_pdf, _, valid_temporal_proxy = compute_shifted_pdf_proxy(scene=scene, source_x1=previous_x1, target_x1=si, candidate=initial_reservoir.select, active=active_history & (initial_reservoir.W > 0.0))
        proxy_temporal_sample_pdf = dr.select(valid_temporal_proxy, proxy_temporal_sample_pdf, 0.0)

        # Current strategy evaluated at the shifted temporal candidate: q0(Yt)
        proxy_initial_sample_pdf = dr.select(valid_shift_mapping, target_bsdf_pdf, 0.0)

        # Temporal strategy evaluated at its own shifted candidate: qt(Yt)
        temporal_sample_pdf = dr.select(valid_shift_mapping, temporal_sample_pdf, 0.0)

        # Validate the temporal candidate's PDF proxy
        valid_shift_mapping &= (temporal_sample_pdf > 0.0) & dr.isfinite(temporal_sample_pdf)

        # Compute the MIS weights
        M_initial = initial_reservoir.M
        M_temporal = previous_reservoir.M
        mis_initial = mis_weight(initial_sample_pdf, proxy_temporal_sample_pdf, selected_index=0, power=1, sample_counts=(M_initial, M_temporal))
        mis_temporal = mis_weight(temporal_sample_pdf, proxy_initial_sample_pdf, selected_index=0, power=1, sample_counts=(M_temporal, M_initial))

        # Add the new jacobian for the shift mapping in the temporal sample
        previous_reservoir.select.J = J

        # Compute the target radiance function of both the initial function and the target function
        initial_p_hat = eval_p_hat(scene=scene, x1=si, candidate=initial_reservoir.select, bsdf_ctx=mi.BSDFContext(), active=active & (initial_reservoir.W > 0.0))
        valid_initial = initial_p_hat > 0.0
        temporal_p_hat = p_hat_temporal

        # Create the reservoir n-uples for the reservoir combination phase
        initial_reservoir_tuple = (initial_reservoir, mis_initial, initial_p_hat, 1, valid_initial)
        temporal_reservoir_tuple = (previous_reservoir, mis_temporal, temporal_p_hat, J, valid_shift_mapping)

        # Merge this reservoir with the current reservoir
        temporal_reservoir = combine_reservoirs(sampler, active, initial_reservoir_tuple, temporal_reservoir_tuple)

        return temporal_reservoir


# TODO : why two loops, shouldn't we use only one ? 
    @dr.syntax
    def sample_spatial_reuse(self, scene: mi.Scene, sampler: mi.Sampler, si: mi.SurfaceInteraction3f, initial_reservoir: Reservoir, valid_ray: mi.Mask, film_width: int, film_height: int, pixel_index: mi.UInt32) -> Reservoir:

        if dr.hint(not IS_SPACIAL_ACTIVE, mode="scalar"):
            return initial_reservoir

        active = valid_ray
        width = dr.width(pixel_index)
        bsdf_ctx = mi.BSDFContext()

        # 1. Preserve the canonical reservoir
        canonical = initial_reservoir
        M0 = dr.select(active, canonical.M, 0.0)

        # Evaluate the canonical target function
        canonical_p_hat = eval_p_hat(scene=scene, x1=si, candidate=canonical.select, bsdf_ctx=bsdf_ctx, active=active & (canonical.W > 0.0))
        valid_canonical = active & (canonical.W > 0.0) & (canonical_p_hat > 0.0) & dr.isfinite(canonical_p_hat)

        # Evaluate the canonical strategy at its own candidate
        q0_y0, _, valid_canonical_pdf = compute_shifted_pdf_proxy(scene=scene, source_x1=si, target_x1=si, candidate=canonical.select, active=valid_canonical)
        q0_y0 = dr.select(valid_canonical_pdf, q0_y0, 0.0)

        # 2. Allocate neighboring strategy buffers
        neighbor_indices = dr.zeros(mi.UInt32, width * SPATIAL_NEIGHBOR_COUNT)
        neighbor_masks = dr.zeros(mi.Bool, width * SPATIAL_NEIGHBOR_COUNT)
        lane_index = dr.arange(mi.UInt32, width)

        S = dr.zeros(mi.Float, width)
        i = mi.UInt32(0)

        # 3. Gather neighboring strategies and compute S
        while dr.hint(i < SPATIAL_NEIGHBOR_COUNT, mode="symbolic"):

            neighbor_index, valid_neighbor = eval_selected_neighbor(sampler, film_width, film_height, pixel_index, SPATIAL_NEIGHBOR_RADIUS, active)

            neighbor_reservoir = dr.gather(Reservoir, initial_reservoir, neighbor_index, valid_neighbor)
            neighbor_si = dr.gather(mi.SurfaceInteraction3f, self.current_x1, neighbor_index, valid_neighbor)

            # Primary surface compatibility
            position_difference = dr.norm(si.p - neighbor_si.p)
            normal_similarity = dr.dot(si.n, neighbor_si.n)

            strategy_enabled = active & valid_neighbor & neighbor_si.is_valid()
            strategy_enabled &= (position_difference < POSITION_THRESHOLD) & (normal_similarity > NORMAL_THRESHOLD)
            strategy_enabled &= neighbor_reservoir.M > 0.0

            # Accumulate participating sample counts
            Mi = dr.select(strategy_enabled, neighbor_reservoir.M, 0.0)
            S += Mi

            # Store the neighboring strategy
            buffer_index = i * width + lane_index
            dr.scatter(neighbor_indices, neighbor_index, buffer_index, strategy_enabled)
            dr.scatter(neighbor_masks, strategy_enabled, buffer_index)

            i += 1

        # 4. Initialize the accumulation reservoir
        accumulator = Reservoir.empty(width)
        accumulator_data = (accumulator, dr.full(mi.Float, 1.0, width), dr.zeros(mi.Float, width), dr.full(mi.Float, 1.0, width), dr.zeros(mi.Bool, width))

        canonical_mis = dr.zeros(mi.Float, width)
        i = mi.UInt32(0)

        # 5. Compute pairwise MIS and merge neighboring reservoirs
        while dr.hint(i < SPATIAL_NEIGHBOR_COUNT, mode="symbolic"):

            # Retrieve the neighboring strategy
            buffer_index = i * width + lane_index
            neighbor_index = dr.gather(mi.UInt32, neighbor_indices, buffer_index)
            strategy_enabled = dr.gather(mi.Bool, neighbor_masks, buffer_index) & active

            neighbor_reservoir = dr.gather(Reservoir, initial_reservoir, neighbor_index, strategy_enabled)
            neighbor_si = dr.gather(mi.SurfaceInteraction3f, self.current_x1, neighbor_index, strategy_enabled)

            Mi = dr.select(strategy_enabled, neighbor_reservoir.M, 0.0)

            # Shift the neighboring candidate into the canonical domain
            valid_candidate_source = strategy_enabled & (neighbor_reservoir.W > 0.0)
            J, p_hat_spatial, target_bsdf_pdf, qi_yi, valid_shift = shift_mapping(scene=scene, source_x1=neighbor_si, target_x1=si, temporal_reservoir=neighbor_reservoir, active=valid_candidate_source)

            valid_shift &= (J > 0.0) & dr.isfinite(J)
            valid_shift &= (p_hat_spatial > 0.0) & dr.isfinite(p_hat_spatial)

            # Canonical strategy evaluated at the neighboring candidate
            q0_yi = dr.select(valid_shift, target_bsdf_pdf, 0.0)
            valid_neighbor_proxy = valid_shift & (qi_yi > 0.0) & dr.isfinite(qi_yi)

            # Neighboring strategy evaluated at the canonical candidate
            qi_y0, _, valid_canonical_proxy = compute_shifted_pdf_proxy(scene=scene, source_x1=neighbor_si, target_x1=si, candidate=canonical.select, active=strategy_enabled & valid_canonical)
            qi_y0 = dr.select(valid_canonical_proxy, qi_y0, 0.0)

            # Compute pairwise MIS weights
            mis_neighbor, mis_canonical_pair = pairwise_mis_weight(q0_y0, qi_y0, q0_yi, qi_yi, M0, Mi, S, strategy_enabled)

            # Accumulate the canonical MIS weight
            canonical_mis += mis_canonical_pair

            # Merge the neighboring reservoir into the accumulator
            neighbor_data = (neighbor_reservoir, mis_neighbor, p_hat_spatial, J, valid_shift & valid_neighbor_proxy)
            accumulator_data = binary_combine_reservoirs(sampler=sampler, current_reservoir_data=accumulator_data, new_reservoir_data=neighbor_data, active=active)

            i += 1

        # 6. Handle pixels without participating neighbors
        canonical_mis = dr.select(S > 0.0, canonical_mis, 1.0)

        # 7. Merge the canonical reservoir using its complete MIS weight
        canonical_data = (canonical, canonical_mis, canonical_p_hat, mi.Float(1.0), valid_canonical)
        accumulator_data = binary_combine_reservoirs(sampler=sampler, current_reservoir_data=accumulator_data, new_reservoir_data=canonical_data, active=active)

        return accumulator_data[0]

    def evaluate_reservoir(self, scene: mi.Scene, sampler: mi.Sampler, ray: mi.RayDifferential3f, si: mi.SurfaceInteraction3f, reservoir: Reservoir, valid_ray: mi.Mask, direct_emission: mi.Spectrum) -> mi.Spectrum:

        # 1. Initialize result
        result = mi.Spectrum(direct_emission)
        active = valid_ray & (reservoir.W > 0.0)
        bsdf_ctx = mi.BSDFContext()

        # 2. Retrieve selected candidate
        selected_candidate = reservoir.select

        # 3. Replay prefix and reconstruct preserved reconnection vertex xk
        previous_si, xk, _, _, valid_reconnection = replay_path_to_reconnection(scene=scene, path_seed=selected_candidate.seed, k=selected_candidate.k, active=active, x1=si, candidate=selected_candidate, use_stored_xk=True)

        # 4. Check visibility between y(k-1) and xk
        shadow_ray = previous_si.spawn_ray_to(xk.p)
        occluded = scene.ray_test(shadow_ray, active=valid_reconnection)
        valid_reconnection &= ~occluded

        # 5. Evaluate complete target spectrum (including prefix throughput)
        target_spectrum = eval_p_hat_spectrum(scene=scene, candidate=selected_candidate, bsdf_ctx=bsdf_ctx, active=valid_reconnection, x1=si)

        # 6. Apply reservoir contribution weight
        result += dr.select(valid_reconnection, target_spectrum * reservoir.W, mi.Spectrum(0.0))

        return result



    def to_string(self):
        return "ReSTIR_PT_Integrator[]"


# Register the integrator as a Mitsuba plugin
mi.register_integrator(
    "restir_pt",
    lambda props: Restir_PT_Integrator(props)
)