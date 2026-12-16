import mitsuba as mi
import drjit as dr
from dataclasses import dataclass, field
from typing import Tuple, Union
from utilsGI import *

SPATIAL_NEIGHBOR_COUNT = 3
SPATIAL_NEIGHBOR_RADIUS = 10

IS_TEMPORAL_ACTIVE = True
IS_SPACIAL_ACTIVE = True

class Restir_Gi_Integrator(mi.ad.integrators.common.ADIntegrator):

    # Grid containing the reservoirs of the previous frame
    previousGrid: Reservoir = None
    currentGrid: Reservoir = None
    previous_world_to_sample: mi.Matrix4f = None

    # Number of ReSTIR GI proposals per primary sample
    initial_candidates: int = 1

    def __init__(self, props):
        super().__init__(props)

        self.initial_candidates = props.get("initial_candidates", 1)
        
    def prepare_frame(self, sensor: mi.Sensor) -> None:
            if self.previous_world_to_sample is not None:
                return

            self.previous_world_to_sample = compute_world_to_sample(sensor)
            dr.eval(self.previous_world_to_sample)


    def prepare_next_frame(self, sensor: mi.Sensor) -> None:
        self.previous_world_to_sample = compute_world_to_sample(sensor)
        dr.eval(self.previous_world_to_sample)

    def sample_rays(self, scene: mi.Scene, sensor: mi.Sensor, sampler: mi.Sampler) -> Tuple[mi.RayDifferential3f, mi.Spectrum, mi.Vector2f, mi.Float]:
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
    def render(self: mi.SamplingIntegrator, scene: mi.Scene, sensor: Union[int, mi.Sensor] = 0, seed: mi.UInt32 = 0, spp: int = 0, develop: bool = True, evaluate: bool = True) -> mi.TensorXf:
            if not develop:
                raise Exception("develop=True must be specified when "
                                "invoking AD integrators")
    
            if isinstance(sensor, int):
                sensor = scene.sensors()[sensor]
    
            film = sensor.film()
    
            # Disable derivatives in all of the following
            with dr.suspend_grad():
                # Prepare the film and sample generator for rendering
                sampler, spp = self.prepare(sensor=sensor, seed=seed, spp=spp, aovs=self.aov_names())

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
                initial_reservoir, si, valid_ray, direct_emission = self.sample_initial_reservoir(scene, sampler, ray, mi.Bool(True))

                sampler.schedule_state()
                dr.eval(initial_reservoir, si, valid_ray, direct_emission)

                temporal_reservoir = self.sample_temporal_reuse(scene, sensor, sampler, ray, si, initial_reservoir, valid_ray, film_width, film_height, pixel_index)

                sampler.schedule_state()
                dr.eval(temporal_reservoir)

                spacial_reservoir = self.sample_spacial_reuse(scene, sampler, ray, si, temporal_reservoir, valid_ray, film_width, film_height, pixel_index)

                sampler.schedule_state()
                dr.eval(spacial_reservoir)


                L = self.evaluate_reservoir(scene, sampler, ray, si, spacial_reservoir, valid_ray, direct_emission)

                valid = valid_ray
                aovs = []
                
                # Store resulting reservoir for next frame
                dr.scatter(self.currentGrid, temporal_reservoir, pixel_index, valid_ray)

                sampler.schedule_state()
                dr.eval(self.currentGrid)

                self.previousGrid, self.currentGrid = (self.currentGrid, self.previousGrid)

    
                # Prepare an ImageBlock as specified by the film
                block = film.create_block()
    
                # Only use the coalescing feature when rendering enough samples
                block.set_coalesce(block.coalesce() and spp >= 4)
    
                # Accumulate into the image block
                Restir_Gi_Integrator._splat_to_block(block, film, splatting_pos, value=L * weight, weight=1.0, alpha=dr.select(valid, mi.Float(1), mi.Float(0)), aovs=aovs, wavelengths=ray.wavelengths)
    
                # Explicitly delete any remaining unused variables
                del sampler, ray, weight, splatting_pos, L, valid
    
                # Perform the weight division and return an image tensor
                film.put_block(block)
    
                return film.develop()
        

    @dr.syntax
    def sample_initial_reservoir(self, scene: mi.Scene, sampler: mi.Sampler, ray: mi.RayDifferential3f, active: mi.Mask = True) -> tuple[Reservoir, mi.SurfaceInteraction3f, mi.Mask, mi.Spectrum]:
        x1 = scene.ray_intersect(ray, ray_flags=mi.RayFlags.All, coherent=True, active=active)
        valid_ray = active & x1.is_valid()
        active_x1 = valid_ray

        emitter_x1 = x1.emitter(scene, active_x1)
        direct_emission = emitter_x1.eval(x1, active_x1)

        current_reservoir = Reservoir.empty(dr.width(ray))

        bsdf_ctx = mi.BSDFContext()
        bsdf_x1 = x1.bsdf(ray)

        ## NEE x1 Case ##
        # Sample a point/direction on a light
        ds_nee, emitter_weight = scene.sample_emitter_direction(x1, sampler.next_2d(active_x1), True, active_x1)

        active_nee = (active_x1 & (ds_nee.pdf > 0.0))

        # Direction toward sampled light in local BSDF frame
        wo_nee = x1.to_local(ds_nee.d)

        # Evaluate BSDF and its PDF for this same direction
        bsdf_val_nee, bsdf_pdf_nee = bsdf_x1.eval_pdf(bsdf_ctx, x1, wo_nee, active_nee)
        bsdf_val_nee = x1.to_world_mueller(bsdf_val_nee, -wo_nee, x1.wi)

        # If the light sample is delta, BSDF sampling cannot produce
        # the same point/direction in the usual continuous sense.
        mis_nee = dr.select(ds_nee.delta, 1.0, mis_weight(ds_nee.pdf, bsdf_pdf_nee, 1.0, self.initial_candidates))

        nee_contribution_x1 = (bsdf_val_nee * emitter_weight * mis_nee)
        direct_nee = dr.select(active_nee, nee_contribution_x1, 0.0)
        direct_bsdf = dr.zeros(mi.Spectrum, dr.width(ray))

        # Generate initial ReSTIR GI candidates
        i = mi.UInt32(0)
        while dr.hint(i < self.initial_candidates, mode="symbolic"):

            rD1, rD2, rD3 = sampler.next_1d(active_x1), sampler.next_1d(active_x1), sampler.next_1d(active_x1)

            bs_1, bsdf_weight_1 = bsdf_x1.sample(bsdf_ctx, x1, rD1, mi.Point2f(rD2, rD3), active_x1)

            active_x2 = (active_x1 & (bs_1.pdf > 0.0))

            # Convert BSDF sampling weight to world-space Mueller representation
            bsdf_weight_1 = x1.to_world_mueller(bsdf_weight_1, -bs_1.wo, x1.wi)

            wo_world_1 = x1.to_world(bs_1.wo)
            ray_x2 = x1.spawn_ray(wo_world_1)

            x2 = scene.ray_intersect(ray_x2, ray_flags=mi.RayFlags.All, coherent=True, active=active_x2)

            # Evaluate BSDF-sampled direct emission
            emitter_x2 = x2.emitter(scene, active_x2)
            Le_x2 = emitter_x2.eval(x2, active_x2)

            # Compute the complementary emitter PDF
            ds_bsdf = mi.DirectionSample3f(scene, x2, x1)
            emitter_pdf = scene.pdf_emitter_direction(x1, ds_bsdf, active=active_x2)

            # Compute complementary MIS weight
            sampled_delta = mi.has_flag(bs_1.sampled_type, mi.BSDFFlags.Delta)
            mis_bsdf = mis_weight(bs_1.pdf, emitter_pdf, self.initial_candidates, 1.0)
            mis_bsdf = dr.select(sampled_delta, 1.0, mis_bsdf)

            # Accumulate BSDF-sampled direct illumination
            direct_bsdf += dr.select(active_x2, bsdf_weight_1 * Le_x2 * mis_bsdf / self.initial_candidates, 0.0)

            # Only valid secondary surfaces can generate GI candidates
            active_x2 &= x2.is_valid()

            rD4, rD5, rD6 = sampler.next_1d(active_x2), sampler.next_1d(active_x2), sampler.next_1d(active_x2)
            random_x2 = mi.Vector3f(rD4, rD5, rD6)

            ## BSDF x1 Case ##
            Lo_x2 = trace_radiance_from_x2(scene=scene, x2=x2, ray_x2=ray_x2, sampler=sampler, first_random=random_x2, active=active_x2)

        
            # Construct a candidate sample for the reservoir
            candidate = Sample(x1=x1.p, x1_n=x1.n, x1_si = x1, x2=x2.p, x2_n=x2.n, pdf=bs_1.pdf, radiance=Lo_x2)

            # bsdf contribution at x1
            candidate_weight_spectrum = bsdf_weight_1 * Lo_x2
            reservoir_weight = mi.luminance(mi.unpolarized_spectrum(candidate_weight_spectrum), x1.wavelengths, active_x2)

            reservoir_weight = dr.select(active_x2, reservoir_weight, 0.0)
            current_reservoir.add_sample(sample=candidate, reservoir_weight=reservoir_weight, rnd1D=sampler.next_1d(active_x1), active=active_x1)
            i += 1

        p_hat_current = eval_p_hat(scene, x1, current_reservoir.select, bsdf_x1, bsdf_ctx, sampler, active_x1)
        current_reservoir.finalize(p_hat_current, active_x1)

        direct_lighting = direct_emission + direct_nee + direct_bsdf

        return (current_reservoir, x1, valid_ray, direct_lighting)

    @dr.syntax
    def sample_temporal_reuse(self, scene: mi.Scene, sensor: mi.Sensor, sampler: mi.Sampler, ray: mi.RayDifferential3f, si: mi.SurfaceInteraction3f, initial_reservoir: Reservoir, valid_ray: mi.Mask, film_width: int, film_height: int, pixel_index: mi.UInt32) -> Reservoir:

        # No temporal history yet
        if dr.hint(not IS_TEMPORAL_ACTIVE or self.previous_world_to_sample is None, mode="scalar"):
            return initial_reservoir

        active = valid_ray
        width = dr.width(pixel_index)
        bsdf = si.bsdf(ray)
        bsdf_ctx = mi.BSDFContext()

        # 1) Determine which temporal sample corresponds to our current pixel
        previous_index, valid_reprojection = eval_previous_index(si, self.previous_world_to_sample, film_width, film_height, active)

        # Gather previous-frame reservoir
        previous_reservoir = dr.gather(Reservoir, self.previousGrid, previous_index, active=valid_reprojection)

        # /!\ We have to first check if we can use temporal reuse with geometry similarity tests 
        # Use geometric check to verify if the temporal sample is useful for our current geometry
        valid_history = validate_surface_similarity(si.p, si.n, previous_reservoir.select.x1, previous_reservoir.select.x1_n, valid_reprojection)

        accumulator = Reservoir.empty(width)
        M_total = dr.zeros(mi.Float, width)
        selected_p_hat = dr.zeros(mi.Float, width)

        # 5. Combine initial and previous reservoirs
        i = mi.UInt32(0)

        while dr.hint(i < 2, mode="symbolic"):

            incoming = dr.select(i == 0, initial_reservoir, previous_reservoir)
            valid_incoming = dr.select(i == 0, active, valid_history)

            accumulator, M_total, selected_p_hat = accumulate_reservoir(scene=scene, current_si=si, bsdf=bsdf, bsdf_ctx=bsdf_ctx, sampler=sampler, accumulator=accumulator, incoming=incoming, M_total=M_total, selected_p_hat=selected_p_hat, is_spacial_sampling=False, active=valid_incoming)

            i += 1

        # 6. Finalize combined reservoir
        accumulator.M = M_total
        accumulator.finalize(p_hat_selected=selected_p_hat, active=active)

        accumulator.select.x1 = si.p
        accumulator.select.x1_n = si.n
        accumulator.select.x1_si = si

        return accumulator

    @dr.syntax
    def sample_spacial_reuse(self, scene: mi.Scene, sampler: mi.Sampler, ray: mi.RayDifferential3f, si: mi.SurfaceInteraction3f, temporal_reservoir: Reservoir, valid_ray: mi.Mask, film_width: int, film_height: int, pixel_index: mi.UInt32) -> Reservoir:
        
        if dr.hint(not IS_SPACIAL_ACTIVE, mode="scalar"):
            return temporal_reservoir
        
        active = valid_ray
        width = dr.width(pixel_index)
        bsdf = si.bsdf(ray)
        bsdf_ctx = mi.BSDFContext()

        accumulator = Reservoir.empty(width)
        M_total = dr.zeros(mi.Float, width)
        selected_p_hat = dr.zeros(mi.Float, width)

        neighbor_count = SPATIAL_NEIGHBOR_COUNT + 1
        lane_index = dr.arange(mi.UInt32, width)

        neighbor_indices = dr.zeros(mi.UInt32, width * neighbor_count)
        neighbor_masks = dr.zeros(mi.Bool, width * neighbor_count)

        i = mi.UInt32(0)
        
        # Concatenate the reservoir samples to be combined at the end
        while dr.hint(i < neighbor_count, mode="symbolic"):
            is_canonical = i == 0

            # Sample a neighboring pixel
            neighbor_index, valid_neighbors = eval_selected_neighbor(sampler, film_width, film_height, pixel_index, SPATIAL_NEIGHBOR_RADIUS, active & ~is_canonical)

            # Select canonical or neighboring pixel
            incoming_index = dr.select(is_canonical, mi.UInt32(pixel_index), neighbor_index)
            valid_incoming = dr.select(is_canonical, active, valid_neighbors)

            # Gather reservoir
            incoming = dr.gather(Reservoir, temporal_reservoir, incoming_index, active=valid_incoming)

            # Validate geometry
            valid_geometry = validate_surface_similarity(si.p, si.n, incoming.select.x1, incoming.select.x1_n, valid_incoming)

            valid_incoming = dr.select(is_canonical, active, valid_geometry)

            # Preserve participating reservoir index and mask
            storage_index = i * width + lane_index

            dr.scatter(neighbor_indices, incoming_index, storage_index)
            dr.scatter(neighbor_masks, valid_incoming, storage_index)

            # Accumulate reservoir with Jacobian and visibility
            accumulator, M_total, selected_p_hat = accumulate_reservoir(scene=scene, current_si=si, bsdf=bsdf, bsdf_ctx=bsdf_ctx, sampler=sampler, accumulator=accumulator, incoming=incoming, M_total=M_total, selected_p_hat=selected_p_hat, is_spacial_sampling=True, active=valid_incoming)

            i += 1


        accumulator.M = M_total

        # 4. Second symbolic loop: debiasing normalization
        Z = dr.zeros(mi.Float, width)

        active_selected = active & (M_total > 0.0) & (selected_p_hat > 0.0)

        i = mi.UInt32(0)

        while dr.hint(i < neighbor_count, mode="symbolic"):

            storage_index = i * width + lane_index

            # Recover the same participating reservoir
            incoming_index = dr.gather(mi.UInt32, neighbor_indices, storage_index)
            valid_incoming = dr.gather(mi.Bool, neighbor_masks, storage_index)

            active_r = active_selected & valid_incoming

            incoming = dr.gather(Reservoir, temporal_reservoir, incoming_index, active=active_r)

            active_r &= incoming.M > 0.0

            # Evaluate selected candidate in the incoming reservoir domain
            source_si = incoming.select.x1_si

            source_bsdf = source_si.bsdf()

            p_hat_source = eval_p_hat(scene, source_si, accumulator.select, source_bsdf, bsdf_ctx, sampler, active_r)

            shadow_ray = source_si.spawn_ray_to(accumulator.select.x2)
            occluded = scene.ray_test(shadow_ray, active_r)
            valid_support = active_r & (p_hat_source > 0.0) & ~occluded

            # Accumulate debiasing normalization
            Z += dr.select(valid_support, incoming.M, 0.0)

            i += 1

        # 5. Finalize reservoir with debiasing normalization
        accumulator.finalize(p_hat_selected=selected_p_hat, active=active_selected, debias_term=Z)

        return accumulator



    def evaluate_reservoir(self, scene: mi.Scene, sampler: mi.Sampler, ray: mi.RayDifferential3f, si: mi.SurfaceInteraction3f, reservoir: Reservoir, valid_ray: mi.Mask, direct_emission: mi.Spectrum) -> mi.Spectrum:
        active = valid_ray

        result = mi.Spectrum(direct_emission)

        bsdf = si.bsdf(ray)
        bsdf_ctx = mi.BSDFContext()

        ## Get the selected candidate ##
        selected_candidate = reservoir.select

        # Trace a ray from the original intersection point to the selected candidate point and check for visibility
        shadow_ray = si.spawn_ray_to(selected_candidate.x2)

        # Check if we have an occlusion
        occluded = scene.ray_test(shadow_ray, active)
        active &= ~occluded

        target_spectrum = eval_p_hat_spectrum(scene, si, selected_candidate, bsdf, bsdf_ctx, sampler, active)

        result += dr.select(active, target_spectrum * reservoir.W, 0.)

        return result



    def to_string(self):
        return "ReSTIR_GI_Integrator[]"


# Register the integrator as a Mitsuba plugin
mi.register_integrator(
    "restir_gi",
    lambda props: Restir_Gi_Integrator(props)
)