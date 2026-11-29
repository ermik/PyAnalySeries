"""Numerical entry points for the Wiggle WebAssembly adapter."""
import numpy as np
import pandas as pd
from . import series, spectrum, models
from ..util.interpolation import age_model_profile, combine_pointers


def astronomy(kind, solution, time, solar, latitude, lon1, lon2, precession_phase=0.,
              season_mode='longitude', month1=6, day1=21, month2=9, day2=21):
    from ..insolationAstroSeries import insolation_at_times
    return insolation_at_times(
        kind, solution, time, solar, latitude, lon1, lon2, precession_phase,
        season_mode, month1, day1, month2, day2
    )[0]


def generic_astronomy(*args, **kwargs):
    from .generic_astronomy import generic_astronomy as compute_generic_astronomy
    return compute_generic_astronomy(*args, **kwargs)


def generic_grid(*args, **kwargs):
    from .generic_astronomy import generic_grid as build_generic_grid
    return build_generic_grid(*args, **kwargs)


OPERATIONS = {
    'movingAverage': lambda x, y, size: series.moving_average(pd.Series(y, index=x), size),
    'smooth': series.smooth,
    'resample': series.resample, 'ageScale': series.age_scale, 'computeStats': series.describe,
    'applyArith': series.arithmetic, 'selectParts': series.select_parts,
    'amEnvelope': series.am_envelope, 'histogram': series.histogram, 'histograms': series.histograms,
    'ageModelProfile': age_model_profile, 'combinePointers': combine_pointers,
    'uniformGrid': series.uniform_grid, 'fit': series.fit, 'periodogram': spectrum.periodogram,
    'evolutivePeriodogram': spectrum.evolutive_periodogram, 'blackmanTukey': spectrum.blackman_tukey,
    'maxEntropy': spectrum.max_entropy, 'mtm': spectrum.multitaper, 'freqFilter': spectrum.freq_filter,
    'crossCorrelation': spectrum.correlation,
    'autoCorrelation': lambda y, options=None: spectrum.correlation(y, y, options),
    'pca': spectrum.pca, 'ssa': spectrum.ssa, 'generateNoise': models.noise,
    'computeIceVolume': models.ice_volume, 'randomSeries': series.random_series,
    'sinusoidal': series.sinusoidal, 'astronomy': astronomy,
    'genericAstronomy': generic_astronomy,
    'genericGrid': generic_grid,
}


def transferable(value):
    if isinstance(value, pd.Series):
        value = dict(index=value.index.to_numpy(), values=value.to_numpy())
    if isinstance(value, dict):
        return {key: transferable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [transferable(item) for item in value]
    if isinstance(value, np.ndarray):
        return memoryview(np.ascontiguousarray(value, dtype=np.float64))
    if isinstance(value, np.generic):
        return value.item()
    return value


def compute(operation, args):
    return transferable(OPERATIONS[operation](*args))
