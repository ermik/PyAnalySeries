"""Series operations shared by PyAnalySeries windows and the browser."""
import math
import operator

import numpy as np
import pandas as pd
from scipy import interpolate, stats
from scipy.integrate import fixed_quad

from ..util.interpolation import checked_ties, defineInterpolationFunctions


def moving_average(series, window_size=5):
    if window_size == 1:
        return series
    if window_size < 1 or window_size % 2 == 0 or window_size > len(series):
        raise ValueError("Choose an odd window size between one and the series length.")
    half = window_size // 2
    values = np.convolve(series.values, np.ones(window_size), "valid") / window_size
    return pd.Series(values, index=series.index[half:-half])


def _non_negative_integer(value, label):
    if not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer.")
    return int(value)


def _median_step(index):
    differences = np.diff(index)
    if not len(differences) or not np.all(np.isfinite(differences)) or np.any(differences == 0):
        raise ValueError("Derivative smoothing requires a finite, strictly monotonic x-axis.")
    direction = np.sign(differences[0])
    if np.any(np.sign(differences) != direction):
        raise ValueError("Derivative smoothing requires a finite, strictly monotonic x-axis.")
    ordered = differences[np.argsort(np.abs(differences))]
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle-1] + ordered[middle]) / 2


def _polynomial_estimate(samples, degree, derivative_order, step):
    samples = np.asarray(samples, dtype=float)
    samples = samples[np.isfinite(samples[:, 1])]
    if len(samples) < degree + 1:
        return np.nan
    scale = max(np.max(np.abs(samples[:, 0] * step)), abs(step))
    x = samples[:, 0] * step / scale
    coefficients = np.linalg.lstsq(
        np.vander(x, degree + 1, increasing=True), samples[:, 1], rcond=None
    )[0]
    return math.factorial(derivative_order) * coefficients[derivative_order] / scale**derivative_order


def smooth(index, values, options):
    """Guide section 8.2 moving-average, least-squares and derivative filters."""
    index, values = np.asarray(index, dtype=float), np.asarray(values, dtype=float)
    if index.ndim != 1 or values.ndim != 1 or len(index) != len(values) or not len(index):
        raise ValueError("Index and values must have the same non-zero length.")
    method = options.get('method')
    if method not in ('moving-average', 'least-squares-symmetric', 'least-squares', 'derivative'):
        raise ValueError(f"Unknown smoothing method: {method}")
    boundary = options.get('boundary', 'shift')
    if boundary not in ('trim', 'mean', 'value', 'shift'):
        raise ValueError(f"Unknown smoothing boundary: {boundary}")
    if method in ('moving-average', 'least-squares-symmetric'):
        window_size = options.get('windowSize', 5)
        if not isinstance(window_size, (int, np.integer)) or window_size < 1 or window_size % 2 == 0:
            raise ValueError("Window size must be a positive odd integer.")
        left = right = (int(window_size) - 1) // 2
    else:
        left = _non_negative_integer(options.get('leftPoints', 2), 'Left points')
        right = _non_negative_integer(options.get('rightPoints', 2), 'Right points')
    window_size = left + right + 1
    if window_size > len(index):
        raise ValueError("Smoothing window must not exceed the series length.")
    degree = 0 if method == 'moving-average' else _non_negative_integer(
        options.get('polynomialDegree', 2), 'Polynomial degree'
    )
    derivative_order = _non_negative_integer(
        options.get('derivativeOrder', 1), 'Derivative order'
    ) if method == 'derivative' else 0
    if degree >= window_size:
        raise ValueError("Polynomial degree must be smaller than the smoothing window.")
    if derivative_order > degree:
        raise ValueError("Derivative order must not exceed the polynomial degree.")
    step = _median_step(index) if method == 'derivative' else 1.
    finite = values[np.isfinite(values)]
    mean = finite.mean() if len(finite) else np.nan
    first, last = (left, len(index)-right) if boundary == 'trim' else (0, len(index))
    output = np.empty(last-first)

    for output_index, center in enumerate(range(first, last)):
        start = center-left
        if boundary == 'shift':
            start = max(0, min(start, len(index)-window_size))
        samples = []
        for sample in range(window_size):
            position = start+sample
            if position < 0:
                value = mean if boundary == 'mean' else values[0]
            elif position >= len(values):
                value = mean if boundary == 'mean' else values[-1]
            else:
                value = values[position]
            samples.append((position-center, value))
        output[output_index] = (
            np.mean(np.asarray(samples)[:, 1]) if method == 'moving-average'
            else _polynomial_estimate(samples, degree, derivative_order, step)
        )
    return dict(index=index[first:last], values=output)


def sampling(series, sampling_index, kind="linear", integrated=False, ax=None, quad_points=20):
    series = series.groupby(series.index).mean()
    x_min, x_max = series.index.min(), series.index.max()
    targets = np.asarray(sampling_index)
    targets = targets[(targets >= x_min) & (targets <= x_max)]
    if not len(targets) or (integrated and len(targets) < 2):
        return pd.Series(dtype=float)
    if not integrated:
        combined = pd.Series(index=targets, dtype=float).combine_first(series).sort_index()
        return combined.interpolate(method=kind, limit_direction="both").loc[targets]

    curve = interpolate.interp1d(series.index, series.values, kind=kind, fill_value="extrapolate")
    mids = (targets[1:] + targets[:-1]) / 2
    edges = np.r_[2 * targets[0] - mids[0], mids, 2 * targets[-1] - mids[-1]]
    values, index = [], []
    for x, a, b in zip(targets, edges[:-1], edges[1:]):
        if a >= x_min and b <= x_max and b > a:
            index.append(x)
            values.append(fixed_quad(curve, a, b, n=quad_points)[0] / (b - a))
            if ax is not None:
                for edge in (a, b):
                    ax.axvline(edge, color="blue", linestyle="--", alpha=0.4, lw=0.5)
    return pd.Series(values, index=index)


def resample(x, y, targets, kind, integrated):
    if len(x) != len(y):
        raise ValueError("Index and values must have the same length.")
    # In pandas the coordinate-aware linear point interpolator is named 'index'.
    kind = 'index' if kind == 'linear' and not integrated else kind
    return sampling(pd.Series(y, index=x), targets, kind, integrated)


def age_scale(x, y, targets, mode):
    x, y = checked_ties(x, y)
    forward, _ = defineInterpolationFunctions(x, y, mode)
    return forward(targets)


def random_series(start, end, count, low, high):
    x = np.linspace(start, end, count)
    return pd.Series(np.random.uniform(low, high, count), index=x)


def sinusoidal(start, end, count, a1, f1, p1, a2, f2, p2, noise):
    x = np.linspace(start, end, count)
    y = a1 * np.sin(2*np.pi*f1*x + p1) + a2 * np.sin(2*np.pi*f2*x + p2)
    if noise > 0:
        y += np.random.normal(0, noise, count)
    return pd.Series(y, index=x)


def describe(x, y):
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y):
        raise ValueError("Index and values must have the same length.")
    clean = y[~np.isnan(y)]
    q25, med, q75 = np.quantile(clean, [.25, .5, .75]) if len(clean) else [np.nan] * 3
    valid = np.isfinite(x) & np.isfinite(y)
    pearson = spearman = pearson_p = spearman_p = np.nan
    if valid.sum() >= 2 and np.ptp(x[valid]) and np.ptp(y[valid]):
        pearson, pearson_p = stats.pearsonr(x[valid], y[valid])
        spearman, spearman_p = stats.spearmanr(x[valid], y[valid])
        if valid.sum() == 2:
            pearson_p = spearman_p = 0.
    variance = np.var(clean, ddof=1) if len(clean) > 1 else np.nan
    return dict(count=len(y), replicateCount=int(sum(np.unique(x, return_counts=True)[1] > 1)),
                missingCount=len(y)-len(clean), mean=clean.mean() if len(clean) else np.nan,
                median=med, min=clean.min() if len(clean) else np.nan, max=clean.max() if len(clean) else np.nan,
                std=np.sqrt(variance), variance=variance, q25=q25, q50=med, q75=q75, iqr=q75-q25,
                pearson=pearson, pearsonPValue=pearson_p, spearman=spearman, spearmanPValue=spearman_p)


def arithmetic(x, y, op, param=1, other=None):
    y = np.asarray(y)
    unary = {'abs': np.abs, 'negate': np.negative, 'sqrt': np.sqrt, 'exp': np.exp,
             'log': lambda v: np.where(v > 0, np.log(v), np.nan),
             'offset': lambda v: v + param, 'scale': lambda v: v * param}
    with np.errstate(divide='ignore', invalid='ignore'):
        if op in unary:
            result = unary[op](y)
        else:
            if other is None or len(other) != len(y):
                raise ValueError("A second series on the same grid is required.")
            other = np.asarray(other)
            binary = {'add': operator.add, 'subtract': operator.sub, 'multiply': operator.mul,
                      'divide': lambda a, b: np.where(b != 0, a / b, np.nan)}
            result = binary[op](y, other)
    return dict(index=np.asarray(x), values=result)


def select_parts(x, y, mask_values, condition, threshold):
    x, y, mask_values = np.asarray(x), np.asarray(y), np.asarray(mask_values)
    if len(x) != len(y) or len(x) != len(mask_values):
        raise ValueError("All arrays must have the same length.")
    try:
        threshold = float(threshold)
    except (TypeError, ValueError) as error:
        raise ValueError("Threshold must be finite.") from error
    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite.")
    compare = {'gt': operator.gt, 'gte': operator.ge, 'lt': operator.lt, 'lte': operator.le,
               'eq': operator.eq, 'neq': operator.ne}
    if condition not in compare:
        raise ValueError(f"Unknown Select Parts condition: {condition}")
    mask = compare[condition](mask_values, threshold)
    return dict(index=x[mask], values=y[mask])


def am_envelope(index, values):
    """AnalySeries 2.0.8 AM Filter: magnitude of the analytic signal."""
    index, values = np.asarray(index, dtype=float), np.asarray(values, dtype=float)
    if len(index) != len(values):
        raise ValueError("Index and values must have the same length.")
    if not len(index):
        raise ValueError("AM Filter requires at least one observation.")
    if not np.all(np.isfinite(index)) or not np.all(np.isfinite(values)):
        raise ValueError("AM Filter requires finite coordinates and values.")

    if len(index) > 1:
        differences = np.diff(index)
        direction = np.sign(differences[0])
        if direction == 0 or np.any(np.sign(differences) != direction):
            raise ValueError("AM Filter requires a strictly monotonic X-axis.")
        regular_index = np.linspace(index[0], index[-1], len(index))
        tolerance = 1e-10 * max(1., abs(regular_index[1]-regular_index[0]), abs(index[0]), abs(index[-1]))
        if not np.all(np.abs(index-regular_index) <= tolerance):
            if direction < 0:
                values = np.interp(regular_index, index[::-1], values[::-1])
            else:
                values = np.interp(regular_index, index, values)
            index = regular_index

    nfft = 1 << (len(values)-1).bit_length()
    multiplier = np.zeros(nfft)
    multiplier[0] = 1
    if nfft > 1:
        multiplier[1:(nfft+1)//2] = 2
        if nfft % 2 == 0:
            multiplier[nfft//2] = 1
    analytic = np.fft.ifft(np.fft.fft(values, nfft) * multiplier)
    return dict(index=index.copy(), values=np.hypot(values, analytic.imag[:len(values)]))


def histogram(values, options=None):
    options = options or {}
    y = np.asarray(values, dtype=float)
    y = y[np.isfinite(y)]
    y.sort()
    if not len(y):
        return dict(binEdges=y, binCenters=y, values=y)
    mode = options.get('mode', 'probability-density')
    lo, hi = options.get('rangeMin', y[0]), options.get('rangeMax', y[-1])
    if not math.isfinite(lo) or not math.isfinite(hi) or hi < lo:
        raise ValueError("Histogram range must contain finite increasing values.")

    if mode == 'counts':
        width = options.get('binWidth') or 2 * stats.iqr(y) / np.cbrt(len(y))
        if not math.isfinite(width):
            raise ValueError("Histogram bin width must be finite.")
        if width <= 0:
            width = (hi-lo)/np.ceil(np.sqrt(len(y))) or 1.
        if hi == lo:
            lo, hi = lo-width/2, hi+width/2
        edges = np.linspace(lo, hi, max(1, int(np.ceil((hi-lo)/width))) + 1)
        counts, _ = np.histogram(y, bins=edges)
        return dict(binEdges=edges, binCenters=(edges[1:]+edges[:-1])/2, values=counts)

    if mode == 'specific-values':
        offsets = options.get('specificPercentages', [10])
        if any(not math.isfinite(value) or value <= 0 or value >= 50 for value in offsets):
            raise ValueError("Specific-value percentages must be between 0 and 50.")
        probabilities = [.5]
        for offset in dict.fromkeys(offsets):
            probabilities.extend((.5-offset/100, .5+offset/100))
        return dict(
            binEdges=np.empty(0),
            binCenters=100*np.asarray(probabilities),
            values=np.quantile(y, probabilities),
        )

    if hi == lo:
        grid = np.asarray([lo])
    elif not options.get('resample', False):
        grid = np.unique(y[(y >= lo) & (y <= hi)])
    else:
        step = options.get('step', options.get('binWidth', (hi-lo)/100))
        if not math.isfinite(step) or step <= 0:
            raise ValueError("Histogram step must be positive and finite.")
        count = int(np.floor((hi-lo)/step+1e-12))+1
        if not 2 <= count <= 2000000:
            raise ValueError("Histogram grid must contain 2 to 2 million points.")
        grid = lo+step*np.arange(count)

    if mode == 'cumulative-probability':
        output = np.searchsorted(y, grid, side='right')/len(y)
    elif mode == 'probability-density':
        requested = options.get('filterSize', 150)
        if not isinstance(requested, (int, np.integer)) or requested < 3:
            raise ValueError("Filter size must be an integer of at least 3.")
        if len(grid) == 1 or y[0] == y[-1]:
            output = np.ones(1)
        elif len(y) < 3:
            output = np.where((grid >= y[0]) & (grid <= y[-1]), 1/(y[-1]-y[0]), 0.)
        else:
            window = min(requested+(requested % 2 == 0), len(y))
            if window % 2 == 0:
                window -= 1
            window = max(3, window)
            half = (window-1)//2
            probability = np.linspace(0, 1, len(y))
            derivative = smooth(probability, y, {
                'method': 'derivative', 'leftPoints': half, 'rightPoints': half,
                'polynomialDegree': min(2, window-1), 'derivativeOrder': 1,
                'boundary': 'shift',
            })['values']
            source_x, source_density = [], []
            start = 0
            while start < len(y):
                end = start+1
                while end < len(y) and y[end] == y[start]:
                    end += 1
                density = 1/derivative[start:end]
                density = density[np.isfinite(density) & (density > 0)]
                source_x.append(y[start])
                source_density.append(density.sum()/(end-start))
                start = end
            output = np.interp(grid, source_x, source_density, left=0., right=0.)
            area = np.trapezoid(output, grid)
            if area > 0:
                output /= area
    else:
        raise ValueError(f"Unknown histogram mode: {mode}")
    return dict(binEdges=np.empty(0), binCenters=grid, values=output)


def histograms(series, options=None):
    options = options or {}
    if not len(series):
        return []
    inputs = [np.concatenate([np.asarray(values) for values in series])] if options.get('cumulate') else series
    return [histogram(values, options) for values in inputs]


def _fit_error_vector(error, length, label):
    if error is None:
        return None
    result = np.full(length, error, dtype=float) if np.asarray(error).ndim == 0 else np.asarray(error, dtype=float)
    if result.ndim != 1 or len(result) != length:
        raise ValueError(f"{label} must be a scalar or match the data length.")
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError(f"{label} must contain positive finite values.")
    return result


def _weighted_polynomial(x, y, query, degree, options):
    if not isinstance(degree, (int, np.integer)) or degree < 0:
        raise ValueError("Polynomial degree must be a non-negative integer.")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)) or not np.all(np.isfinite(query)):
        raise ValueError("Polynomial fitting requires finite x, y and query values.")
    objective = options.get('objective', 'mean-square')
    if objective not in ('mean-square', 'mean-absolute-deviation'):
        raise ValueError(f"Unknown fitting objective: {objective}")
    size = min(degree+1, len(x))
    mean, scale = x.mean(), np.sqrt(np.mean((x-x.mean())**2))
    if scale == 0:
        scale = 1.
    normalized = (x-mean)/scale
    y_error = _fit_error_vector(options.get('yError'), len(x), 'Y errors')
    x_error = _fit_error_vector(options.get('xError'), len(x), 'X errors')

    def coefficients(weights):
        design = np.vander(normalized, size, increasing=True)
        matrix = design.T @ (weights[:, None]*design)
        vector = design.T @ (weights*y)
        try:
            return np.linalg.solve(matrix, vector)
        except np.linalg.LinAlgError:
            return np.linalg.lstsq(matrix, vector, rcond=None)[0]

    weights = np.ones(len(x))
    coeff = coefficients(weights)
    iterations = 30 if objective == 'mean-absolute-deviation' or x_error is not None else 1
    for _ in range(iterations):
        predicted = np.polynomial.polynomial.polyval(normalized, coeff)
        derivative = np.zeros_like(normalized) if len(coeff) < 2 else np.polynomial.polynomial.polyval(
            normalized, np.arange(1, len(coeff))*coeff[1:]
        ) / scale
        variance = (y_error if y_error is not None else 0.)**2 + (
            (x_error if x_error is not None else 0.)*derivative
        )**2
        measurement = 1/np.maximum(variance, 1e-24) if y_error is not None or x_error is not None else 1.
        robust = 1/np.maximum(np.abs(y-predicted), 1e-10) if objective == 'mean-absolute-deviation' else 1.
        weights = np.broadcast_to(np.asarray(measurement*robust, dtype=float), (len(x),)).copy()
        weights /= weights.max()
        updated = coefficients(weights)
        change = np.max(np.abs(updated-coeff))
        coeff = updated
        if change < 1e-11:
            break
    return np.polynomial.polynomial.polyval((query-mean)/scale, coeff)


def fit(x, y, query, kind, degree=1, options=None):
    x, y, query = np.asarray(x), np.asarray(y), np.asarray(query)
    options = dict(options or {})
    order = np.argsort(x, kind='stable')
    x, y = x[order], y[order]
    for key in ('xError', 'yError'):
        error = options.get(key)
        if error is not None and np.asarray(error).ndim > 0 and np.asarray(error).size == len(order):
            options[key] = np.asarray(error)[order]
    if len(x) == 1 or np.ptp(x) == 0:
        out = np.full(len(query), np.mean(y))
    elif kind == 'polynomial':
        out = _weighted_polynomial(x, y, query, degree, options)
    elif kind == 'staircase':
        out = y[(np.searchsorted(x, query, side='right')-1).clip(0, len(x)-1)]
    elif kind == 'cubic-spline' and len(x) > 2:
        spline = interpolate.CubicSpline(x, y, bc_type='natural')
        clipped = query.clip(x[0], x[-1])
        out = spline(clipped) + (query-clipped)*spline(clipped, 1)
    else:
        out = np.interp(query, x, y)
    return dict(index=query, values=out)


def uniform_grid(axes):
    axes = [np.unique(np.asarray(axis, dtype=float)) for axis in axes]
    if any(len(axis)<2 or not np.isfinite(axis).all() for axis in axes):
        raise ValueError("A regular grid requires at least two distinct finite coordinates per series.")
    start, end = max(x[0] for x in axes), min(x[-1] for x in axes)
    step = max(np.median(np.diff(x)) for x in axes)
    count = int(np.floor((end-start)/step+1e-10))+1
    if count < 2 or count > 2000000:
        raise ValueError("Choose an overlapping range and sample interval with 2 to 2 million samples.")
    return start + np.arange(count)*step
