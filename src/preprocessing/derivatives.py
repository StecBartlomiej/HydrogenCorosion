from scipy.signal import savgol_filter


def savgol_smooth_cube(cube, window_length, polyorder, deriv=0, axis=2):
    """Savitzky-Golay smoothing/derivative applied along the band axis.
    deriv=0 is pure smoothing; deriv=1/2 gives 1st/2nd derivative spectra."""
    return savgol_filter(
        cube,
        window_length=window_length,
        polyorder=polyorder,
        deriv=deriv,
        axis=axis,
    )
