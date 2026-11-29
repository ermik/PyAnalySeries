"""Noise generators and published ice-volume models used by Wiggle."""
import math
import secrets
import numpy as np


def uniform_stream(seed):
    mask = 0xffffffff
    while True:
        seed = (seed+0x9e3779b9) & mask
        t = ((seed ^ (seed >> 16))*0x21f0aaad) & mask
        t = ((t ^ (t >> 15))*0x735a2d97) & mask
        yield (t ^ (t >> 15))/2**32


def noise(options):
    n = options['nPoints']
    kind = options.get('type', 'gaussian')
    center = options.get('center', 0)
    variance = options.get('variance', 1)
    rho = options.get('redNoise', 0)
    seed = options.get('seed')
    numeric = (n, options['xStart'], options['xEnd'], center, variance, rho)
    if not all(math.isfinite(value) for value in numeric):
        raise ValueError("Noise parameters must be finite.")
    if int(n) != n or n < 1:
        raise ValueError("nPoints must be a positive integer.")
    if kind not in ('uniform', 'gaussian', 'exponential', 'double-exponential', 'lorentzian'):
        raise ValueError("Unknown noise distribution.")
    if variance < 0:
        raise ValueError("variance must be non-negative.")
    if not -.99 <= rho <= .99:
        raise ValueError("redNoise must be between -0.99 and 0.99.")
    if seed is not None and (not math.isfinite(seed) or int(seed) != seed):
        raise ValueError("seed must be an integer.")
    n = int(n)
    stream = uniform_stream(secrets.randbits(32) if seed is None else int(seed))
    sigma = math.sqrt(variance)
    y = np.empty(n)
    previous = 0
    for i in range(n):
        u = next(stream)
        if kind == 'uniform':
            sample = math.sqrt(3)*(2*u-1)
        elif kind == 'gaussian':
            sample = math.sqrt(-2*math.log(u or 1e-15))*math.cos(2*math.pi*next(stream))
        elif kind == 'exponential':
            sample = -math.log(u or 1e-15)-1
        elif kind == 'double-exponential':
            sample = -np.sign(u-.5)*np.log1p(-2*abs(u-.5))/math.sqrt(2)
        elif kind == 'lorentzian':
            sample = math.tan(math.pi*(u-.5))
        else:
            raise ValueError("Unknown noise distribution.")
        previous = rho*previous + sigma*sample
        y[i] = center+previous
    return dict(index=np.linspace(options['xStart'], options['xEnd'], n), values=y)


def ice_volume(index, forcing, options, southern_forcing=None):
    """Integrate the selected model chronologically and restore input order."""
    x = np.asarray(index, dtype=float)
    north = np.asarray(forcing, dtype=float)
    south = None if southern_forcing is None else np.asarray(southern_forcing, dtype=float)
    prepared = _prepare_ice_input(x, north, options, south)
    model = options['model']
    if model == 'calder':
        chronological = _calder(prepared, options)
    elif model == 'imbrie':
        chronological = _imbrie(prepared, options)
    elif model == 'paillard':
        chronological = _paillard(prepared, options)
    elif model == 'paillard-parrenin':
        chronological = _paillard_parrenin(prepared, options)
    else:
        raise ValueError(f"Unknown ice-volume model: {model}")
    values = np.empty(len(x))
    values[prepared['order']] = chronological
    return dict(index=x, values=values)


def _calder(data, options):
    ratio = _non_negative(options.get('accumulationFusionRatio', .22), 'accumulation/fusion ratio')
    threshold = _finite(options.get('insolationThreshold', 502), 'insolation threshold')
    volume = _finite(options.get('initialVolume', 0), 'initial volume')
    values = np.empty(len(data['north']))
    values[0] = volume
    for i in range(1, len(values)):
        steps, dt = _substeps(data, i)
        for step in range(1, steps + 1):
            insolation = _lerp(data['north'][i - 1], data['north'][i], step / steps)
            anomaly = insolation - threshold
            volume = max(0, volume - (anomaly if anomaly >= 0 else ratio * anomaly) * dt)
        values[i] = volume
    return values


def _imbrie(data, options):
    mean_time = _positive(options.get('meanTimeConstant', 17), 'mean time constant')
    nonlinearity = _finite(options.get('nonlinearity', .6), 'nonlinearity')
    if not 0 <= nonlinearity <= 1:
        raise ValueError("Nonlinearity must be in [0, 1].")
    equilibrium = -(data['north'] - data['north'].mean())
    volume = _finite(options.get('initialVolume', 0), 'initial volume')
    values = np.empty(len(equilibrium))
    values[0] = volume
    for i in range(1, len(values)):
        steps, dt = _substeps(data, i)
        for step in range(1, steps + 1):
            target = _lerp(equilibrium[i - 1], equilibrium[i], step / steps)
            response = 1 + nonlinearity if target > volume else 1 - nonlinearity
            volume += response * (target - volume) * dt / mean_time
        values[i] = volume
    return values if options.get('standardizeOutput', True) is False else _min_max(values)


def _paillard(data, options):
    i0 = _finite(options.get('glaciationThreshold', -.75), 'glaciation threshold')
    i1 = _finite(options.get('deglaciationThreshold', 0), 'deglaciation threshold')
    maximum = _finite(options.get('volumeThreshold', 1), 'volume threshold')
    tau_i = _positive(options.get('tauInterglacial', 10), 'interglacial time constant')
    tau_g = _positive(options.get('tauMildGlacial', 50), 'mild-glacial time constant')
    tau_G = _positive(options.get('tauFullGlacial', 50), 'full-glacial time constant')
    tau_forcing = _positive(options.get('tauForcing', 25), 'forcing time constant')
    truncation = _non_negative(options.get('truncation', 1), 'truncation parameter')
    state = options.get('initialState', 'g')
    if state not in ('i', 'g', 'G'):
        raise ValueError("Initial state must be i, g or G.")
    volume = _finite(options.get('initialVolume', .75), 'initial volume')
    insolation = _standardize(data['north'])
    truncated = (insolation + np.sqrt(4 * truncation**2 + insolation**2)) / 2
    forcing = _standardize(truncated)
    values = np.empty(len(insolation))
    values[0] = volume
    for i in range(1, len(values)):
        steps, dt = _substeps(data, i)
        for step in range(1, steps + 1):
            fraction = step / steps
            current_insolation = _lerp(insolation[i - 1], insolation[i], fraction)
            orbital = _lerp(forcing[i - 1], forcing[i], fraction)
            if state == 'i' and current_insolation < i0:
                state = 'g'
            elif state == 'g' and volume > maximum:
                state = 'G'
            elif state == 'G' and current_insolation > i1:
                state = 'i'
            tau = tau_i if state == 'i' else tau_g if state == 'g' else tau_G
            reference = 0 if state == 'i' else 1
            volume += ((reference - volume) / tau - orbital / tau_forcing) * dt
        values[i] = volume
    return values


def _paillard_parrenin(data, options):
    if data['south'] is None:
        raise ValueError("Paillard & Parrenin (2004) requires southern insolation forcing.")
    tau_v = _positive(options.get('tauVolume', 15), 'ice-volume time constant')
    tau_a = _positive(options.get('tauAntarctic', 12), 'Antarctic time constant')
    tau_c = _positive(options.get('tauCo2', 5), 'CO2 time constant')
    x = _finite(options.get('iceCo2', 1.3), 'ice/CO2 coefficient')
    y = _finite(options.get('iceInsolation', .5), 'ice/insolation coefficient')
    z = _finite(options.get('iceOffset', .8), 'ice offset')
    alpha = _finite(options.get('co2Insolation', .15), 'CO2/insolation coefficient')
    beta = _finite(options.get('co2Ice', .5), 'CO2/ice coefficient')
    gamma = _finite(options.get('co2Switch', .5), 'CO2 switch coefficient')
    delta = _finite(options.get('co2Offset', .4), 'CO2 offset')
    a = _finite(options.get('switchIce', .3), 'switch/ice coefficient')
    b = _finite(options.get('switchAntarctic', .7), 'switch/Antarctic coefficient')
    c = _finite(options.get('switchSouthernInsolation', .01), 'southern-insolation coefficient')
    d = _finite(options.get('switchOffset', .27), 'switch offset')
    volume = max(0, _finite(options.get('initialVolume', 0), 'initial volume'))
    antarctic = _finite(options.get('initialAntarctic', 0), 'initial Antarctic extent')
    co2 = _finite(options.get('initialCo2', 0), 'initial CO2')
    north = _standardize(data['north'])
    south = _standardize(data['south'])
    values = np.empty(len(north))
    values[0] = volume
    for i in range(1, len(values)):
        steps, dt = _substeps(data, i)
        for step in range(1, steps + 1):
            fraction = step / steps
            inso_65 = _lerp(north[i - 1], north[i], fraction)
            inso_60 = _lerp(south[i - 1], south[i], fraction)
            switch = a * volume - b * antarctic - c * inso_60 + d
            reference_volume = -x * co2 - y * inso_65 + z
            reference_co2 = alpha * inso_65 - beta * volume + (gamma if switch < 0 else 0) + delta
            previous_volume, previous_antarctic, previous_co2 = volume, antarctic, co2
            volume = max(0, previous_volume + (reference_volume - previous_volume) * dt / tau_v)
            antarctic = previous_antarctic + (previous_volume - previous_antarctic) * dt / tau_a
            co2 = previous_co2 + (reference_co2 - previous_co2) * dt / tau_c
        values[i] = volume
    return values


def _prepare_ice_input(index, north, options, south):
    if len(index) != len(north) or (south is not None and len(index) != len(south)):
        raise ValueError("Coordinates and forcing arrays must have the same length.")
    if len(index) < 2:
        raise ValueError("Need at least 2 forcing samples.")
    arrays = (index, north) if south is None else (index, north, south)
    if any(not np.isfinite(values).all() for values in arrays):
        raise ValueError("Ice-volume inputs must be finite.")
    unit = options.get('timeUnit', 'kyr')
    scale = {'yr': .001, 'kyr': 1, 'Myr': 1000}.get(unit)
    if scale is None:
        raise ValueError("Time unit must be yr, kyr or Myr.")
    direction = options.get('timeDirection', 'past-positive')
    if direction not in ('past-positive', 'past-negative'):
        raise ValueError("Time direction must be past-positive or past-negative.")
    order = np.argsort(index)
    if direction == 'past-positive':
        order = order[::-1]
    dt = np.zeros(len(index))
    dt[1:] = np.abs(np.diff(index[order])) * scale
    if np.any(dt[1:] == 0):
        raise ValueError("Time coordinates must be distinct.")
    return dict(
        order=order,
        north=north[order],
        south=None if south is None else south[order],
        dt=dt,
        max_step=_positive(options.get('integrationStepKyr', 1), 'integration step'),
    )


def _substeps(data, index):
    steps = max(1, math.ceil(data['dt'][index] / data['max_step']))
    return steps, data['dt'][index] / steps


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def _positive(value, name):
    value = _finite(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive.")
    return value


def _non_negative(value, name):
    value = _finite(value, name)
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return value


def _lerp(left, right, fraction):
    return left + (right - left) * fraction


def _standardize(values):
    deviation = values.std()
    return (values - values.mean()) / deviation if deviation else np.zeros(len(values))


def _min_max(values):
    span = values.max() - values.min()
    return (values - values.min()) / span if span else np.zeros(len(values))
