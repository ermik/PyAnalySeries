import numpy as np
from scipy import interpolate


def safe_PchipInterpolator(X1Coords, X2Coords):
    """Create a PCHIP interpolator with linear extrapolation outside the data range.

    Parameters:
        X1Coords (list/array): Input x-coordinates.
        X2Coords (list/array): Output y-coordinates.

    Returns:
        callable: Interpolation/extrapolation function accepting scalars or arrays.
    """
    f_pchip = interpolate.PchipInterpolator(X1Coords, X2Coords, extrapolate=False)

    # Precompute boundary slopes for linear extrapolation beyond the data range
    slope_below = (X2Coords[1] - X2Coords[0]) / (X1Coords[1] - X1Coords[0])
    slope_above = (X2Coords[-1] - X2Coords[-2]) / (X1Coords[-1] - X1Coords[-2])

    def extrapolated_func(x):
        """Evaluate the interpolator, falling back to linear extrapolation outside knots."""
        x = np.asarray(x, dtype=float)
        scalar = x.ndim == 0
        x = np.atleast_1d(x)

        result = np.empty_like(x, dtype=float)

        # Classify each point relative to the data range
        below = x < X1Coords[0]
        above = x > X1Coords[-1]
        inside = ~(below | above)

        # Linearly extrapolate outside, PCHIP-interpolate inside
        result[below] = X2Coords[0] + slope_below * (x[below] - X1Coords[0])
        result[above] = X2Coords[-1] + slope_above * (x[above] - X1Coords[-1])
        if inside.any():
            result[inside] = f_pchip(x[inside])

        # Return a scalar when the input was scalar
        return float(result[0]) if scalar else result

    return extrapolated_func


def defineInterpolationFunctions(X1Coords, X2Coords, interpolationMode='Linear'):
    """Build forward and inverse interpolation functions from coordinate pairs.

    Parameters:
        X1Coords (list/array): Reference coordinates.
        X2Coords (list/array): Distorted coordinates.
        interpolationMode (str): 'Linear' or 'PCHIP'.

    Returns:
        tuple: (f_1to2, f_2to1) interpolation functions.
    """
    if interpolationMode == 'Linear':
        f_1to2 = interpolate.interp1d(X1Coords, X2Coords, kind='linear', fill_value='extrapolate')
        f_2to1 = interpolate.interp1d(X2Coords, X1Coords, kind='linear', fill_value='extrapolate')
    elif interpolationMode == 'PCHIP':
        f_1to2 = safe_PchipInterpolator(X1Coords, X2Coords)
        f_2to1 = safe_PchipInterpolator(X2Coords, X1Coords)
    else:
        raise ValueError(f"Unknown interpolation mode: {interpolationMode}")

    return (f_1to2, f_2to1)


def checked_ties(first, second):
    first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    if (first.ndim != 1 or second.shape != first.shape or len(first) < 2 or
            any(not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0) for axis in (first, second))):
        raise ValueError("Tie-point axes must contain matching, finite, strictly increasing coordinates.")
    return first, second


def age_model_profile(age, depth, mode='Linear', count=100):
    """Sample the age model and its local depth-per-age gradient between the outer ties."""
    age, depth = checked_ties(age, depth)
    if count < 2 or int(count) != count:
        raise ValueError("At least two samples are required for a sedimentation rate.")
    _, date = defineInterpolationFunctions(age, depth, mode)
    positions = np.linspace(depth[0], depth[-1], int(count))
    ages = date(positions)
    return dict(x2Values=positions, ages=ages, gradient=np.gradient(positions, ages))


def combine_pointers(age_a, depth_a, age_b, depth_b):
    """Merge two sets of constraints on the same scales, retaining an exact shared tie once."""
    a = np.column_stack(checked_ties(age_a, depth_a))
    b = np.column_stack(checked_ties(age_b, depth_b))
    pairs = np.unique(np.vstack((a, b)), axis=0)
    age, depth = checked_ties(pairs[:, 0], pairs[:, 1])
    return dict(age=age, depth=depth)
