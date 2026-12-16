import mitsuba as mi
import drjit as dr
from dataclasses import dataclass, field


POSITION_THRESHOLD = 0.05
NORMAL_THRESHOLD = 0.9


def mis_weight(pdf_a: mi.Float, pdf_b: mi.Float, n_a: float, n_b: float, power: int = 2) -> mi.Float:
    """Compute the MIS weight using the power heuristic."""

    a = n_a * pdf_a
    b = n_b * pdf_b

    # Dr.Jit convert automaticaly the ** operator to dr.power
    a = a ** power
    b = b ** power
    
    w = a / (a + b)

    return dr.select(dr.isfinite(w), w, 0.0)

@dataclass
class Candidate:
    # Direction sample of this candidate
    direction_sample: mi.DirectionSample3f = field(default_factory=mi.DirectionSample3f)

    # Original pdf of that sample
    pdf: mi.Float = field(default_factory=lambda: mi.Float(0.0))

    # The position of the SI associated to the candidate
    surface_position: mi.Point3f = field(
        default_factory=mi.Point3f
    )

    # The surface normal of the SI associated to the candidate
    surface_normal: mi.Normal3f = field(
        default_factory=mi.Normal3f
    )
 

@dataclass
class Reservoir:
    # selected sample
    select: Candidate = field(default_factory = Candidate)

    # sum of all reservoir weights
    w_sum: mi.Float = field(default_factory=lambda: mi.Float(0.0))

    # total number of samples
    M: mi.Float = field(default_factory=lambda: mi.Float(0.0))

    # contribution weight associated with the reservoir's selected candidate
    W: mi.Float = field(default_factory=lambda: mi.Float(0.0))

    @staticmethod
    def empty(width):
        candidate = Candidate(
            direction_sample=dr.zeros(mi.DirectionSample3f, width),
            pdf=dr.zeros(mi.Float,  width),
            surface_position=dr.zeros(mi.Point3f, width),
            surface_normal=dr.zeros(mi.Normal3f, width)
        )

        return Reservoir(
            select=candidate,
            w_sum=dr.zeros(mi.Float, width),
            M=dr.zeros(mi.Float, width),
            W=dr.zeros(mi.Float, width)
        )

    # Adding a sample to the reservoir
    def add_sample(self, candidate: Candidate, reservoir_weight: mi.Float, rnd1D: mi.Float, active: mi.Mask):

        # Get the mask for currently active Jit lanes with valid weights
        active_candidate = active & (reservoir_weight > 0)

        # Increment the candidate number counter for all valid lanes
        self.M = dr.select(active_candidate, self.M + 1, self.M)

        # Update the total weight of all valid candidates seen so far
        self.w_sum = dr.select(active_candidate, self.w_sum + reservoir_weight, self.w_sum)

        # Replace the candidate only for elements that are active and succeed the random test
        replace = active_candidate & (rnd1D < reservoir_weight/self.w_sum)

        # Replace the selected candidate with the new candidate
        self.select = dr.select(replace, candidate, self.select)

        return replace

    # Final computation of the reservoir, must be called before merging reservoirs or getting the selected and W arguments
    def finalize(self, p_hat_selected: mi.Float, active: mi.Mask):

        active_r = active & (self.M > 0) & (p_hat_selected > 0)
        safe_M = dr.select(active_r, self.M, 1.0)
        safe_p_hat = dr.select(active_r, p_hat_selected, 1.0)

        self.W = dr.select(active_r, self.w_sum / (safe_M * safe_p_hat) ,0.0)


# Evaluate candidate samples that was from an other sample space in the current sample space
def eval_p_hat_spectrum(scene: mi.Scene, current_si: mi.SurfaceInteraction3f, candidate: Candidate, bsdf: mi.BSDF, bsdf_ctx: mi.BSDFContext, sampler: mi.Sampler, active: mi.Mask) -> mi.Spectrum:
    # Get the direction sample of the candidate
    ds_old = candidate.direction_sample

    # Candidate validity
    active_p = active & (candidate.pdf > 0.)

    # /!\ : The current ds.d is in the previous sample space, and not in the current sample space, so we 
    #       must convert the direction from "ds.p - previous_si.p" to "ds.p - current_si.p"
    delta = ds_old.p - current_si.p
    dist = dr.norm(delta)
    d = delta / dist
    ds = mi.DirectionSample3f(ds_old)

    ds.d = d
    ds.dist = dist

    # Determine the bsdf of that direction (those results are given in local coordinates)
    wo = current_si.to_local(ds.d)
    bsdf_val, bsdf_pdf = bsdf.eval_pdf(bsdf_ctx, current_si, wo, active_p)

    # Convert from local BSDF coordinates to world coordinates and apply Mueller matrix transformation
    bsdf_val = current_si.to_world_mueller(bsdf_val, -wo, current_si.wi)

    emitter_val = ds_old.emitter.eval_direction(current_si, ds, active_p)

    # Actual numerator
    p_hat_spectrum = bsdf_val * emitter_val
    safe_pdf = dr.select(active_p, candidate.pdf, 1.0)

    result = dr.select(active_p, p_hat_spectrum / safe_pdf, 0.)

    return dr.select(active_p, result, 1.0)


def eval_p_hat(scene: mi.Scene, current_si: mi.SurfaceInteraction3f, candidate: Candidate, bsdf: mi.BSDF, bsdf_ctx: mi.BSDFContext, sampler: mi.Sampler, active: mi.Mask) -> mi.Float:
    # Evaluate p_hat_spectrum to get the spectrum
    p_hat_spectrum = eval_p_hat_spectrum(scene, current_si, candidate, bsdf, bsdf_ctx, sampler, active)

    # Get a float value with the luminance of the spectrum
    p_hat_lum = mi.luminance(mi.unpolarized_spectrum(p_hat_spectrum), current_si.wavelengths, active)

    return p_hat_lum

def accumulate_reservoir(scene: mi.Scene, current_si: mi.SurfaceInteraction3f, bsdf: mi.BSDF, bsdf_ctx: mi.BSDFContext, sampler: mi.Sampler, accumulator: Reservoir, incoming: Reservoir, M_total: mi.Float, selected_p_hat: mi.Float, active: mi.Mask) -> tuple[Reservoir, mi.Float, mi.Float]:
    # 1. Validate incoming reservoir
    active_r = active & (incoming.M > 0.0)

    # 2. Evaluate selected candidate in current domain
    p_hat = eval_p_hat(scene, current_si, incoming.select, bsdf, bsdf_ctx, sampler, active_r)

    # 3. Compute resampling weight
    reservoir_weight = p_hat * incoming.W * incoming.M

    # 4. Update accumulation reservoir
    replace = accumulator.add_sample(candidate=incoming.select, reservoir_weight=reservoir_weight, rnd1D=sampler.next_1d(active_r), active=active_r)

    # 5. Preserve target value of selected candidate
    selected_p_hat = dr.select(replace, p_hat, selected_p_hat)

    # 6. Preserve represented proposal count
    M_total += dr.select(active_r, incoming.M, 0.0)

    return accumulator, M_total, selected_p_hat



# Get the indexes of the previous frame reservoirs that correspond to the current frame pixels
def eval_previous_index(si: mi.SurfaceInteraction3f, previous_world_to_sample: mi.Matrix4f, film_width: int, film_height: int, active: mi.Mask) -> tuple[mi.UInt32, mi.Mask]:

    world_position = mi.Vector4f(si.p.x, si.p.y, si.p.z, 1.0)
    projected_position = previous_world_to_sample @ world_position
    valid = active & (projected_position.w > 0.0) & dr.isfinite(projected_position.w)
    safe_w = dr.select(valid, projected_position.w, 1.0)

    # film coordinates
    u = projected_position.x / safe_w
    v = projected_position.y / safe_w
    z = projected_position.z / safe_w

    # Reprojection must fall inside the image
    valid &= dr.isfinite(u) & dr.isfinite(v) & dr.isfinite(z)
    valid &= (u >= 0.0) & (u < 1.0) & (v >= 0.0) & (v < 1.0)
    valid &= (z >= 0.0) & (z <= 1.0)

    # film coordinates -> discrete pixel
    previous_x = mi.UInt32(dr.floor(u * film_width))
    previous_y = mi.UInt32(dr.floor(v * film_height))

    previous_index = previous_x + previous_y * film_width

    return previous_index, valid

# samples uniformly from a square neighborhood
def eval_selected_neighbor(sampler: mi.Sampler,  film_width: int, film_height: int, pixel_index: mi.UInt32, radius: int, active: mi.Mask) -> tuple[mi.UInt32, mi.Bool]:
    # 1) Recover integer screen coordinates from the linear pixel index
    current_y = pixel_index // film_width
    current_x = pixel_index - current_y * film_width

    # 2) Randomly select an offset in [-radius, radius]
    rnd = sampler.next_2d(active)

    diameter = 2 * radius + 1

    offset_x = mi.Int32(dr.floor(rnd.x * diameter)) - radius
    offset_y = mi.Int32(dr.floor(rnd.y * diameter)) - radius

    neighbor_x = mi.Int32(current_x) + offset_x
    neighbor_y = mi.Int32(current_y) + offset_y

    # 3) Check whether the selected neighbor exists
    valid_neighbor = (
        active
        & (neighbor_x >= 0)
        & (neighbor_x < film_width)
        & (neighbor_y >= 0)
        & (neighbor_y < film_height)
    )

    # Do not select the current pixel itself
    valid_neighbor &= (offset_x != 0) | (offset_y != 0)

    # 4) Convert back to a row-major linear index
    # Clamp first so that inactive lanes still contain safe indices.
    safe_x = dr.clamp(neighbor_x, 0, film_width - 1)
    safe_y = dr.clamp(neighbor_y, 0, film_height - 1)

    neighbor_index = (mi.UInt32(safe_x) + mi.UInt32(safe_y) * film_width)

    return neighbor_index, valid_neighbor

# Check if we can reuse a candidate from a previous sample space in the current sample space
# Must be applied on the initaial vertice of a path x1
def validate_surface_similarity(current_position: mi.Point3f, current_normal: mi.Normal3f, candidate_position: mi.Point3f, candidate_normal: mi.Normal3f, active: mi.Mask) -> mi.Mask:
    position_error = dr.norm(candidate_position - current_position)
    normal_similarity = dr.dot( dr.normalize(candidate_normal), dr.normalize(current_normal),)

    return (active & (position_error < POSITION_THRESHOLD) & (normal_similarity > NORMAL_THRESHOLD))



def compute_world_to_sample(sensor: mi.Sensor) -> mi.Matrix4f:

    world_to_camera = sensor.world_transform().inverse()
    camera_to_sample = sensor.projection_transform()

    return camera_to_sample.matrix @ world_to_camera.matrix

