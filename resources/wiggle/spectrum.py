"""Frequency-domain analysis and multivariate decompositions."""
import numpy as np
from scipy import signal, stats


def fft_length(n):
    return 1 << (int(n) - 1).bit_length()


def prepared(values, options, minimum):
    x = np.asarray(values, dtype=float)
    if len(x) < minimum:
        raise ValueError(f"At least {minimum} samples are required.")
    return signal.detrend(x) if options.get("detrend", True) else x - x.mean()


def periodogram(values, dt=1, options=None):
    opt = options or {}
    x = prepared(values, opt, 2)
    window = opt.get('window', 'hann')
    taper = signal.get_window('boxcar' if window == 'rectangular' else window, len(x), fftbins=False)
    f, power = signal.periodogram(x, fs=1/dt, window=taper, detrend=False,
                                  nfft=opt.get('nfft', fft_length(len(x))))
    return dict(frequency=f, power=power)


def evolutive_periodogram(index, values, options=None):
    """Periodograms in evenly distributed windows, following the legacy slicing geometry."""
    opt = options or {}
    index, values = np.asarray(index, dtype=float), np.asarray(values, dtype=float)
    if len(index) != len(values):
        raise ValueError("Index and values must have the same length.")
    if len(index) < 3:
        raise ValueError("Evolutive spectrum requires at least 3 observations.")
    if not np.all(np.isfinite(index)) or not np.all(np.isfinite(values)):
        raise ValueError("Evolutive spectrum requires finite coordinates and values.")

    signed_step = index[1]-index[0]
    dt = abs(signed_step)
    tolerance = 1e-10*max(1., dt, abs(index[0]), abs(index[-1]))
    if dt == 0 or not np.all(np.abs(index-(index[0]+np.arange(len(index))*signed_step)) <= tolerance):
        raise ValueError("Evolutive spectrum requires an evenly spaced monotonic X-axis.")

    span = dt*(len(index)-1)
    window_size = opt.get('windowSize', span/10)
    if not np.isfinite(window_size) or not dt <= window_size <= span:
        raise ValueError(f"Window size must be between {dt} and {span}.")
    points = int(round(window_size/dt))+1
    max_windows = len(index)-points+1
    n_windows = opt.get('nWindows', min(19, max_windows))
    if not isinstance(n_windows, (int, np.integer)) or not 1 <= n_windows <= max_windows:
        raise ValueError(f"Number of windows must be an integer between 1 and {max_windows}.")

    starts = np.floor(np.linspace(0, len(index)-points, n_windows)+.5).astype(int)
    spectra = [periodogram(values[start:start+points], dt, opt) for start in starts]
    centers = np.asarray([(index[start]+index[start+points-1])/2 for start in starts])
    return dict(time=centers, frequency=spectra[0]['frequency'],
                power=[result['power'] for result in spectra])


def blackman_tukey(values, dt=1, options=None):
    opt = options or {}
    x = prepared(values, opt, 4)
    n = len(x)
    m = opt.get('maxLag', n//3)
    if not 1 <= m < n:
        raise ValueError("Maximum lag must be between 1 and the series length minus one.")
    r = np.arange(m+1)/m
    window = opt.get('window', 'bartlett')
    if window == 'parzen':
        taper = np.where(r <= .5, 1-6*r**2+6*r**3, 2*(1-r)**3)
    elif window == 'tukey':
        taper = (1+np.cos(np.pi*r))/2
    else:
        taper = 1-r
    covariance = signal.correlate(x, x)[n-1:n+m] * taper / n
    size = fft_length(2*m)
    symmetric = np.zeros(size)
    symmetric[:m+1], symmetric[-m:] = covariance, covariance[:0:-1]
    power = np.maximum(np.fft.rfft(symmetric).real * dt, 0)
    dof = (3.71 if window == 'parzen' else 2.67)*n/m
    alpha = (1-opt.get('confidenceLevel', .95))/2
    return dict(frequency=np.fft.rfftfreq(size, dt), power=power,
                lowerCI=dof*power/stats.chi2.ppf(1-alpha, dof),
                upperCI=dof*power/stats.chi2.ppf(alpha, dof))


def max_entropy(values, dt=1, options=None):
    opt = options or {}
    x = prepared(values, opt, 4)
    size = opt.get('nfft', max(256, fft_length(len(x))))
    order = min(opt.get('order', len(x)//3), len(x)-1)
    forward, backward = x[1:], x[:-1]
    variance = x @ x / len(x)
    coeff = np.array([1.])
    for _ in range(order):
        energy = forward @ forward + backward @ backward
        k = -2*(forward @ backward)/energy if energy else 0.
        coeff = np.r_[coeff, 0.] + k*np.r_[0., coeff[::-1]]
        variance *= 1-k*k
        f, b = forward + k*backward, backward + k*forward
        forward, backward = f[1:], b[:-1]
    frequency = np.fft.rfftfreq(size, dt)
    denominator = abs(np.polynomial.polynomial.polyval(np.exp(-2j*np.pi*frequency*dt), coeff))**2
    power = np.divide(dt*variance, denominator, out=np.zeros_like(frequency), where=denominator > 0)
    return dict(frequency=frequency, power=power)


def multitaper(values, dt=1, options=None):
    opt = options or {}
    x = prepared(values, opt, 4)
    nw = opt.get('nw', 4)
    k = opt.get('k', int(2*nw-1))
    size = opt.get('nfft', fft_length(len(x)))
    tapers, ratios = signal.windows.dpss(len(x), nw, Kmax=k, return_ratios=True)
    coeff = np.fft.rfft(tapers*x, n=size)
    spectra = abs(coeff)**2
    ratio = ratios[:, None]
    power = spectra.mean(axis=0)
    variance = power.mean()
    for _ in range(10):
        denominator = ratio*power + (1-ratio)*variance
        weights = np.divide(np.sqrt(ratio)*power, denominator, out=np.zeros_like(spectra), where=denominator!=0)
        weights = weights**2*ratio
        den = weights.sum(axis=0)
        power = np.divide((weights*spectra).sum(axis=0), den, out=np.zeros_like(power), where=den!=0)
    sums = tapers.sum(axis=1)[:, None]
    den = (ratio*sums**2).sum()
    amplitude = (ratio*sums*coeff).sum(axis=0)/den
    residual = (abs(coeff-sums*amplitude)**2).sum(axis=0)
    f = np.divide((k-1)*den*abs(amplitude)**2, residual, out=np.zeros_like(power), where=residual>0)
    return dict(frequency=np.fft.rfftfreq(size, dt), power=power*dt,
                significance=stats.f.cdf(f, 2, 2*k-2) if k>1 else np.zeros_like(f))


def freq_filter(values, dt, options):
    y = np.asarray(values)
    center, width = options['centerFreq'], options['bandwidth']
    if width <= 0 or center < 0 or dt <= 0 or len(y) < 2:
        raise ValueError("Check the series length, sample interval, frequency and bandwidth.")
    size = fft_length(len(y))
    f = np.fft.rfftfreq(size, dt)
    if options.get('shape', 'gaussian') == 'gaussian':
        gain = np.exp(-4*np.log(2)*((f-center)/width)**2)
    else:
        distance = width/2-abs(f-center)
        taper = width*np.clip(options.get('taperWidth', .25), 0, 1)
        gain = ((1-np.cos(np.pi*np.clip(distance/taper, 0, 1)))/2
                if taper else (distance >= 0).astype(float))
    if options.get('notch'):
        gain = 1-gain
    mean = y.mean() if options.get('removeMean', True) else 0
    filtered = np.fft.irfft(np.fft.rfft(y-mean, size)*gain, n=size)[:len(y)] + mean
    return dict(values=filtered, transferFunction=gain, frequency=f)


def correlation(a, b, options=None):
    opt = options or {}
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n != len(b):
        raise ValueError("Both series must share a sample grid.")
    if not n:
        return dict(lags=a, values=a)
    if opt.get('removeMean', True):
        a, b = a-a.mean(), b-b.mean()
    lag = min(opt.get('maxLag', n-1), n-1)
    full = signal.correlate(a, b, method='fft' if opt.get('useFft', True) else 'direct')
    out = full[n-1-lag:n+lag]
    mode = opt.get('mode', 'correlation')
    if mode != 'crossproduct':
        scale = np.linalg.norm(a)*np.linalg.norm(b) if mode == 'correlation' and opt.get('normalize', True) else n
        out = out/(scale or n)
    return dict(lags=np.arange(-lag, lag+1), values=out)


def eigensystem(covariance):
    eigenvalues, vectors = np.linalg.eigh(covariance)
    eigenvalues, vectors = np.maximum(eigenvalues[::-1], 0), vectors.T[::-1]
    fractions = eigenvalues/(eigenvalues.sum() or 1)
    return eigenvalues, vectors, fractions


def pca(series):
    data = np.asarray(series, dtype=float)
    if data.ndim != 2 or min(data.shape) < 2:
        raise ValueError("PCA requires two or more series on a common grid.")
    scale = data.std(axis=1, ddof=1)
    z = (data-data.mean(axis=1, keepdims=True))/np.where(scale==0, 1, scale)[:, None]
    eig, vectors, fractions = eigensystem(z @ z.T/(z.shape[1]-1))
    return dict(eigenvalues=eig, varianceFraction=fractions, scores=list(vectors @ z), loadings=list(vectors))


def ssa(values, options=None):
    opt = options or {}
    y = np.asarray(values, dtype=float)
    if len(y) < 3:
        raise ValueError("At least 3 samples are required.")
    if not np.all(np.isfinite(y)):
        raise ValueError("SSA requires finite values.")
    m = opt.get('windowLength', len(y)//3)
    if not 2 <= m < len(y):
        raise ValueError("The embedding dimension must be between 2 and the series length minus one.")
    covariance_type = opt.get('covariance', 'vautard-ghil')
    centered = y-y.mean()
    trajectory = np.lib.stride_tricks.sliding_window_view(centered, m)
    if covariance_type == 'vautard-ghil':
        autocovariance = np.asarray([
            centered[:len(y)-lag] @ centered[lag:] / (len(y)-lag)
            for lag in range(m)
        ])
        covariance = autocovariance[np.abs(np.subtract.outer(np.arange(m), np.arange(m)))]
    elif covariance_type == 'broomhead-king':
        covariance = trajectory.T @ trajectory/len(trajectory)
    else:
        raise ValueError(f"Unknown SSA covariance estimator: {covariance_type}")
    eig, vectors, fractions = eigensystem(covariance)

    if 'components' in opt:
        requested = opt['components']
        if (not isinstance(requested, (list, tuple)) or not requested
                or any(isinstance(value, bool) or not isinstance(value, (int, np.integer))
                       or not 1 <= value <= m for value in requested)):
            raise ValueError(f"components must contain one-based integers between 1 and {m}.")
        selected = sorted(set(requested))
    else:
        count = opt.get('nComponents', m)
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)) or not 1 <= count <= m:
            raise ValueError(f"nComponents must be an integer between 1 and {m}.")
        selected = list(range(1, count+1))

    counts = np.convolve(np.ones(len(trajectory)), np.ones(m))
    principal_components = [trajectory @ vectors[index-1] for index in selected]
    components = [np.convolve(pc, vectors[index-1])/counts
                  for pc, index in zip(principal_components, selected)]
    return dict(eigenvalues=eig, varianceFraction=fractions,
                reconstruction=sum(components)+y.mean(), components=components,
                principalComponents=principal_components,
                componentIndices=np.asarray(selected, dtype=float))
