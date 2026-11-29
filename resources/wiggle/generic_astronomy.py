"""Generic AnalySeries insolation functions for the Wiggle compute adapter."""
import math

import numpy as np
from inso import inso, minmax

from ..insolationAstroSeries import check_time_range, get_astro_params


YEAR_DAYS = 365.2425
YEAR_SECONDS = YEAR_DAYS * 86400
# inso 1.2.0's minmax module imports the package namespace instead of inso.inso.
minmax.inso = inso
FUNCTIONS = {
    'instantaneous', 'daily', 'mean-season', 'mean-irradiation',
    'mean-latitude', 'mean-cosine', 'day-length', 'season-length',
    'above-threshold',
}


def generic_grid(specs, fixed, max_points=50000):
    """Build the flattened one-to-three-dimensional parameter grid used by Wiggle."""
    if not 1 <= len(specs) <= 3:
        raise ValueError("Choose one to three axes.")
    parameters = [axis['parameter'] for axis in specs]
    if len(set(parameters)) != len(parameters):
        raise ValueError("Each axis must use a different parameter.")

    axes = []
    point_count = 1
    for spec in specs:
        count = spec['count']
        start, end = spec['start'], spec['end']
        if not isinstance(count, int) or not 2 <= count <= 500:
            raise ValueError("Each axis must contain between 2 and 500 points.")
        if not math.isfinite(start) or not math.isfinite(end) or start == end:
            raise ValueError("Each axis needs distinct finite start and end values.")
        values = np.linspace(start, end, count)
        axes.append({'parameter': spec['parameter'], 'values': values})
        point_count *= count
    if point_count > max_points:
        raise ValueError(f"Grid exceeds the {max_points:,} point limit.")

    varying = {}
    stride = 1
    for axis in axes:
        values = axis['values']
        varying[axis['parameter']] = np.tile(
            np.repeat(values, stride), point_count // (len(values) * stride)
        )
        stride *= len(values)

    def option(key, fallback):
        return varying.get(key, fallback)

    time = varying.get('time', np.full(point_count, fixed['time']))
    options = {
        'solarConstant': fixed['solarConstant'],
        'seasonMode': fixed['seasonMode'],
        'hourAngle': option('hourAngle', fixed['hourAngle']),
        'season1': option('season1', fixed['season1']),
        'season2': option('season2', fixed['season2']),
        'latitude1': option('latitude1', fixed['latitude1']),
        'latitude2': option('latitude2', fixed['latitude2']),
        'threshold': option('threshold', fixed['threshold']),
    }
    for key in ('eccentricity', 'obliquity', 'precession'):
        value = varying.get(key, fixed.get(key))
        if value is not None:
            options[key] = value
    return {'axes': axes, 'time': time, 'options': options,
            'shape': [len(axis['values']) for axis in axes]}


def _integrated_inso_above(threshold, latitude, eccentricity, obliquity, precession):
    try:
        return minmax.integrated_inso_above(
            threshold, latitude, eccentricity, obliquity, precession
        )
    except ValueError:
        # inso 1.2.0's extrema solver can lose its root bracket near the poles.
        def value(mean_longitude):
            longitude = inso.trueLongitude(mean_longitude, eccentricity, precession)
            return inso.inso_dayly_radians(
                longitude, latitude, obliquity, eccentricity, precession
            )

        roots = []
        brackets = 720
        left = 0.
        left_delta = value(left) - threshold
        for index in range(1, brackets + 1):
            right = 2 * np.pi * index / brackets
            right_delta = value(right) - threshold
            if left_delta * right_delta < 0:
                low, high, low_delta = left, right, left_delta
                for _ in range(50):
                    middle = (low + high) / 2
                    middle_delta = value(middle) - threshold
                    if low_delta * middle_delta <= 0:
                        high = middle
                    else:
                        low, low_delta = middle, middle_delta
                roots.append((low + high) / 2)
            left, left_delta = right, right_delta

        integral = 0.
        boundaries = [0., *roots, 2 * np.pi]
        for start, end in zip(boundaries, boundaries[1:]):
            if value((start + end) / 2) <= threshold:
                continue
            intervals = 256
            step = (end - start) / intervals
            total = value(start) + value(end)
            for index in range(1, intervals):
                total += (2 if index % 2 == 0 else 4) * value(start + index * step)
            integral += total * step / 3
        return integral / (2 * np.pi)


def _at(value, index, length, fallback):
    if value is None:
        result = fallback
    else:
        array = np.asarray(value)
        if array.ndim == 0:
            result = array.item()
        elif array.size == 1:
            result = array.flat[0]
        elif array.size == length:
            result = array.flat[index]
        else:
            raise ValueError("Generic insolation parameters must be scalars or match the time length.")
    if not math.isfinite(result):
        raise ValueError("Generic insolation parameters must be finite.")
    return float(result)


def generic_astronomy(kind, solution, time, options=None):
    if kind not in FUNCTIONS:
        raise ValueError(f"Unknown insolation function: {kind}")
    options = {} if options is None else options
    time = np.asarray(time, dtype=float)
    if time.ndim != 1 or not np.all(np.isfinite(time)):
        raise ValueError("Time must be a finite one-dimensional array.")
    check_time_range(solution, time)
    astro = get_astro_params(solution)
    count = len(time)
    base_ecc = np.asarray(astro.eccentricity(time), dtype=float)
    base_obl = np.asarray(astro.obliquity(time), dtype=float)
    base_pre = np.asarray(astro.precession_angle(time), dtype=float)
    solar = float(options.get('solarConstant', 1365))
    if not math.isfinite(solar) or solar <= 0:
        raise ValueError("Solar constant must be positive and finite.")
    season_mode = options.get('seasonMode', 'longitude')
    if season_mode not in ('longitude', 'time'):
        raise ValueError(f"Unknown season mode: {season_mode}")

    output = np.empty(count)
    for index in range(count):
        eccentricity = _at(options.get('eccentricity'), index, count, base_ecc[index])
        obliquity = (
            base_obl[index] if options.get('obliquity') is None
            else np.deg2rad(_at(options['obliquity'], index, count, 0))
        )
        precession = (
            base_pre[index] if options.get('precession') is None
            else np.deg2rad(_at(options['precession'], index, count, 0))
        )
        if not 0 <= eccentricity < 1:
            raise ValueError("Eccentricity must be in [0, 1).")
        if abs(obliquity) > np.pi / 2:
            raise ValueError("Obliquity must be between -90° and 90°.")

        start = np.deg2rad(_at(options.get('season1'), index, count, 90))
        end = np.deg2rad(_at(options.get('season2'), index, count, 180))
        while end <= start:
            end += 2 * np.pi
        latitude1 = np.deg2rad(_at(options.get('latitude1'), index, count, 65))
        latitude2 = np.deg2rad(_at(options.get('latitude2'), index, count, 75))
        hour_angle = np.deg2rad(_at(options.get('hourAngle'), index, count, 0))
        threshold = _at(options.get('threshold'), index, count, 350)
        if abs(latitude1) > np.pi / 2 or abs(latitude2) > np.pi / 2:
            raise ValueError("Latitudes must be between -90° and 90°.")
        if threshold < 0:
            raise ValueError("Insolation threshold must be non-negative.")
        true_start = (
            inso.trueLongitude(start, eccentricity, precession)
            if season_mode == 'time' else start
        )
        true_end = (
            inso.trueLongitude(end, eccentricity, precession)
            if season_mode == 'time' else end
        )
        duration = (
            (end - start) / (2 * np.pi)
            if season_mode == 'time'
            else inso.length_of_season(true_start, true_end, eccentricity, precession)
        )

        if kind == 'instantaneous':
            value = solar * inso.inso_radians(
                hour_angle, true_start, latitude1, obliquity, eccentricity, precession
            )
        elif kind == 'daily':
            value = solar * inso.inso_dayly_radians(
                true_start, latitude1, obliquity, eccentricity, precession
            )
        elif kind == 'mean-season':
            value = solar * (
                inso.inso_mean_time_radians(
                    start, end, latitude1, obliquity, eccentricity, precession
                )
                if season_mode == 'time'
                else inso.inso_mean_radians(
                    true_start, true_end, latitude1, obliquity, eccentricity, precession
                )
            )
        elif kind == 'mean-irradiation':
            mean = (
                inso.inso_mean_time_radians(
                    start, end, latitude1, obliquity, eccentricity, precession
                )
                if season_mode == 'time'
                else inso.inso_mean_radians(
                    true_start, true_end, latitude1, obliquity, eccentricity, precession
                )
            )
            value = solar * mean * duration * YEAR_SECONDS / 1e6
        elif kind == 'mean-latitude':
            value = solar * inso.inso_mean_lat_radians(
                true_start, latitude1, latitude2, obliquity, eccentricity, precession
            )
        elif kind == 'mean-cosine':
            value = inso.inso_mean_cosz(true_start, latitude1, obliquity)
        elif kind == 'day-length':
            value = 24 * inso.inso_length_of_day(true_start, latitude1, obliquity)
        elif kind == 'season-length':
            value = duration * YEAR_DAYS
        else:
            value = solar * YEAR_SECONDS / 1e6 * _integrated_inso_above(
                threshold / solar, latitude1, eccentricity, obliquity, precession
            )
        output[index] = value
    return output
