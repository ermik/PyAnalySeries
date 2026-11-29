import numpy as np
import pytest

from resources.wiggle.spectrum import blackman_tukey, evolutive_periodogram, ssa


@pytest.mark.parametrize('covariance', ['vautard-ghil', 'broomhead-king'])
def test_ssa_full_reconstruction(covariance):
    values = np.sin(2*np.pi*np.arange(60)/11)+5
    result = ssa(values, {'windowLength': 15, 'covariance': covariance})
    np.testing.assert_allclose(result['reconstruction'], values, atol=1e-10)


def test_ssa_arbitrary_components_and_pc_scores():
    values = np.sin(2*np.pi*np.arange(48)/9)+.4*np.cos(2*np.pi*np.arange(48)/4)
    result = ssa(values, {'windowLength': 12, 'components': [4, 1, 4]})
    np.testing.assert_array_equal(result['componentIndices'], [1, 4])
    assert len(result['components']) == len(result['principalComponents']) == 2
    assert all(len(pc) == 37 for pc in result['principalComponents'])


@pytest.mark.parametrize(('options', 'message'), [
    ({'windowLength': 4, 'components': [0, 2]}, 'components'),
    ({'windowLength': 4, 'nComponents': 0}, 'nComponents'),
    ({'windowLength': 4, 'covariance': 'unknown'}, 'covariance'),
])
def test_ssa_validates_options(options, message):
    with pytest.raises(ValueError, match=message):
        ssa(np.arange(10.), options)


def test_evolutive_periodogram_tracks_changing_frequency():
    index = np.arange(128.)
    frequency = np.where(index < 64, .1, .25)
    result = evolutive_periodogram(index, np.sin(2*np.pi*frequency*index), {
        'window': 'rectangular', 'detrend': False, 'windowSize': 31, 'nWindows': 3,
    })

    np.testing.assert_allclose(result['time'], [15.5, 63.5, 111.5])
    peaks = [result['frequency'][np.argmax(power[1:])+1] for power in result['power']]
    np.testing.assert_allclose([peaks[0], peaks[-1]], [.09375, .25])

    half_step = evolutive_periodogram(np.arange(10.), np.sin(np.arange(10.)), {
        'windowSize': 4, 'nWindows': 3,
    })
    np.testing.assert_allclose(half_step['time'], [2, 5, 7])


def test_evolutive_periodogram_validates_grid_and_windows():
    with pytest.raises(ValueError, match='evenly spaced'):
        evolutive_periodogram([0, 1, 2.1, 3], [1, 2, 3, 4])
    with pytest.raises(ValueError, match='Number of windows'):
        evolutive_periodogram([0, 1, 2, 3], [1, 2, 3, 4], {'windowSize': 2, 'nWindows': 3})


@pytest.mark.parametrize(
    ('window', 'n', 'max_lag', 'confidence', 'lower', 'upper'),
    [
        ('bartlett', 12, 4, .95, .4564210921945784, 3.6662492495720027),
        ('bartlett', 17, 5, .90, .5331206174121097, 2.6919072209414265),
        ('parzen', 12, 4, .95, .5034993033530263, 2.860330273436758),
        ('parzen', 17, 5, .90, .5773525078338007, 2.239210776551356),
        ('tukey', 64, 21, .99, .3668445391363515, 5.828894204762982),
    ],
)
def test_blackman_tukey_confidence_multipliers(window, n, max_lag, confidence, lower, upper):
    x = np.sin(2 * np.pi * .1 * np.arange(n))
    result = blackman_tukey(x, options={
        'window': window,
        'maxLag': max_lag,
        'confidenceLevel': confidence,
    })
    i = np.flatnonzero(result['power'] > 1e-12)[0]

    np.testing.assert_allclose(result['lowerCI'][i] / result['power'][i], lower, atol=1e-12)
    np.testing.assert_allclose(result['upperCI'][i] / result['power'][i], upper, atol=1e-12)
