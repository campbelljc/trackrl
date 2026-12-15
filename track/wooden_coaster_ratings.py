# trackrl

"""OpenRCT2 rating penalties for single-station wooden coasters in TD9 datasets."""

from openrct2 import SEGMENTS

def _g_force_intensity(positive_g, minimum_g, lateral_g):
    # RideRatings.cpp, ride_ratings_get_gforce_ratings. Inputs are hundredths of a G.
    forces = ((positive_g * 52428) >> 16) + (((minimum_g - 100) * -52428) >> 16) + lateral_g
    return (forces * 34555) >> 16

def _unpenalized_intensity_bounds(track):
    """Bound the standard wooden train's intensity when neither G penalty applies."""
    # The TD9 exporter divides G-forces by 32, truncating towards zero.
    # Intersect the original measurement bins with minimum G < 10 and lateral G <= 280.
    positive_g = 32 * int(track.max_positive_vertical_g)
    minimum_g = 32 * int(track.max_negative_vertical_g)  # zero or negative here
    lateral_g = 32 * int(track.max_lateral_g)
    highest_minimum_g = minimum_g if minimum_g < 0 else 9
    low_g_intensity = _g_force_intensity(positive_g, highest_minimum_g, lateral_g)
    high_g_intensity = _g_force_intensity(positive_g + 31, minimum_g - 31, min(280, lateral_g + 31))

    # Fixed-point coefficients from WoodenRollerCoasterRTD and RideRatings.cpp.
    drops = ((int(track.drops) * 928426) >> 16) + ((2 * int(track.highest_drop_height) * 32000) >> 16)
    base = (260 + ((int(track.max_speed) * 88562) >> 16) + 10 * int(track.average_speed)
            + ((drops * 46811) >> 16))
    turns = 50 * int(track.inversions)
    elements = {SEGMENTS[segment] for segment, _ in track.elements}
    # Flat and banked turn counters contribute at most 22 each before scaling.
    max_turns = turns + 44
    if elements.intersection({"ELEM_WATER_SPLASH", "ELEM_RAPIDS", "ELEM_SPINNING_TUNNEL"}):
        max_turns += 30
    if elements.intersection({"ELEM_WATERFALL", "ELEM_LOG_FLUME_REVERSER"}):
        max_turns += 30
    if "ELEM_WHIRLPOOL" in elements:
        max_turns += 20
    max_sheltered_length = 2000
    if int(track.num_circuits) == 1 and int(track.ride_mode) == 1:
        max_sheltered_length = min(max_sheltered_length, int(track.ride_length) + 1)
    shelter = ((max_sheltered_length * 0x2666) >> 16) * 30583 >> 16
    # Synchronised stations can add five hundredths of intensity.
    return (base + low_g_intensity + ((turns * 43458) >> 16),
            base + high_g_intensity + ((max_turns * 43458) >> 16) + shelter + 5)

def wooden_coaster_penalty(track, intensity_hundredths):
    """Return the first penalty evidenced by the exported measurements, or None."""
    if int(track.highest_drop_height) < 12:
        return "drop height below 9 m"
    if int(track.max_speed) < 10:
        return "top speed below wooden coaster minimum"
    if int(track.ride_length) < 370:
        return "ride length below 370 m"
    if int(track.drops) < 2:
        return "fewer than two drops"
    if intensity_hundredths >= 1000:
        return "OpenRCT2 high intensity penalty"
    minimum_g_bin = int(track.max_negative_vertical_g)
    lateral_g_bin = int(track.max_lateral_g)
    if minimum_g_bin > 0:
        return "minimum vertical G at or above +0.10"
    if lateral_g_bin >= 9:
        return "lateral G above 2.80"
    if minimum_g_bin == 0 or lateral_g_bin == 8:
        low, high = _unpenalized_intensity_bounds(track)
        if not low <= intensity_hundredths <= high:
            return "OpenRCT2 G-force penalty"
    return None
