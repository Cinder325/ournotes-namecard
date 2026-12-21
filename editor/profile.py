"""Shared runtime defaults; explicit frozen profile fields always win."""
DEFAULTS={
    'content_verification':'buttons_first',
    'measured_prefix_verification':True,
    'joint_handle_fallback':True,
    'glyph_handle_tracking':True,
    'coarse_background_scaling':True,
    'stalled_background_scale_retry':True,
    'quantized_background_scaling':True,
    'consistent_geometry_stops':True,
    'position_correction_attempts':5,
}


def execution_profile(profile):
    return {**DEFAULTS,**profile}
