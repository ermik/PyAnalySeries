import numpy as np
import pytest

from resources.wiggle.generic_astronomy import generic_astronomy, generic_grid


REFERENCE = {
    'instantaneous': 988.9095437448201,
    'daily': 479.39725660382067,
    'mean-season': 361.8454447337022,
    'mean-irradiation': 2927.2229246777697,
    'mean-latitude': 492.43600361840237,
    'mean-cosine': .4121177991164478,
    'day-length': 21.126501790100136,
    'season-length': 93.63084558514187,
    'above-threshold': 4049.716501459189,
}


@pytest.mark.parametrize(('kind', 'expected'), REFERENCE.items())
def test_generic_functions_match_inso_reference(kind, expected):
    actual = generic_astronomy(kind, 'Berger1978', np.asarray([0.]), {
        'solarConstant': 1365, 'hourAngle': 0, 'season1': 90, 'season2': 180,
        'latitude1': 65, 'latitude2': 75, 'threshold': 350,
    })
    np.testing.assert_allclose(actual, [expected], rtol=1e-12)


def test_generic_functions_support_time_seasons_and_orbital_overrides():
    time = np.asarray([0., -10.])
    season = generic_astronomy('season-length', 'Berger1978', time, {
        'seasonMode': 'time', 'season1': 90, 'season2': 180,
    })
    np.testing.assert_allclose(season, [365.2425 / 4] * 2)
    values = generic_astronomy('daily', 'Berger1978', time, {
        'eccentricity': [0.01, 0.02], 'obliquity': 23.5, 'precession': [0, 180],
    })
    assert values[0] != values[1]


def test_threshold_integration_handles_polar_boundaries():
    values = generic_astronomy('above-threshold', 'Berger1978', np.asarray([0., -100.]), {
        'eccentricity': [0., .06], 'obliquity': [22., 24.5],
        'precession': [0., 359.], 'latitude1': [-80., 80.],
        'threshold': [50., 700.],
    })
    assert np.all(np.isfinite(values))
    assert np.all(values >= 0)


def test_generic_functions_validate_inputs():
    with pytest.raises(ValueError, match='match the time length'):
        generic_astronomy('daily', 'Berger1978', np.asarray([0., -10.]), {
            'latitude1': [1, 2, 3],
        })
    with pytest.raises(ValueError, match='Unknown insolation function'):
        generic_astronomy('unknown', 'Berger1978', np.asarray([0.]))
    with pytest.raises(ValueError, match='Latitudes'):
        generic_astronomy('daily', 'Berger1978', np.asarray([0.]), {'latitude1': 91})
    with pytest.raises(ValueError, match='non-negative'):
        generic_astronomy('above-threshold', 'Berger1978', np.asarray([0.]), {'threshold': -1})


def test_generic_grid_flattens_first_axis_fastest():
    fixed = {
        'time': 0., 'solarConstant': 1365., 'hourAngle': 0.,
        'season1': 90., 'season2': 180., 'latitude1': 65.,
        'latitude2': 75., 'threshold': 350., 'seasonMode': 'longitude',
    }
    grid = generic_grid([
        {'parameter': 'time', 'start': -2., 'end': 0., 'count': 3},
        {'parameter': 'latitude1', 'start': 10., 'end': 20., 'count': 2},
    ], fixed)
    np.testing.assert_allclose(grid['time'], [-2., -1., 0., -2., -1., 0.])
    np.testing.assert_allclose(grid['options']['latitude1'], [10., 10., 10., 20., 20., 20.])
    assert grid['shape'] == [3, 2]
