from pathlib import Path

import numpy as np
import pytest
from scipy.stats import pearsonr

from resources.insolationAstroSeries import insolation_at_times
from resources.wiggle.models import ice_volume, noise


@pytest.mark.parametrize('options', [
    dict(nPoints=2.5, xStart=0, xEnd=1),
    dict(nPoints=2, xStart=0, xEnd=1, variance=-1),
    dict(nPoints=2, xStart=0, xEnd=1, redNoise=1),
    dict(nPoints=2, xStart=0, xEnd=1, type='unknown'),
])
def test_noise_rejects_invalid_parameters(options):
    with pytest.raises(ValueError):
        noise(options)


def test_calder_published_threshold_equation_runs_from_past_to_present():
    result = ice_volume(
        [0, 1, 2], [512, 492, 492],
        dict(model='calder', accumulationFusionRatio=.22, insolationThreshold=502),
    )
    np.testing.assert_allclose(result['values'], [0, 2.2, 0])


def test_time_units_and_direction_are_explicit():
    kyr = ice_volume([0, 1], [492, 492], dict(model='calder', timeUnit='kyr'))
    years = ice_volume(
        [0, -1000], [492, 492],
        dict(model='calder', timeUnit='yr', timeDirection='past-negative'),
    )
    np.testing.assert_allclose(years['values'], kyr['values'])


def test_imbrie_equation_two_uses_analyseries_forcing_convention():
    result = ice_volume(
        [0, 1, 2], [12, 10, 8],
        dict(model='imbrie', meanTimeConstant=17, nonlinearity=.6, standardizeOutput=False),
    )
    np.testing.assert_allclose(result['values'], [-.8 / 17, 0, 0])


def test_paillard_three_state_ode_defaults():
    result = ice_volume(
        [0, 1, 2, 3], [1, -1, -1, 1],
        dict(model='paillard', initialState='i'),
    )
    np.testing.assert_allclose(result['values'], [.802318, .8391, .795, .75], atol=1e-12)


def test_pp04_equations_and_table_one_defaults():
    result = ice_volume(
        [0, 1, 2], [1, 1, 1], dict(model='paillard-parrenin'), [1, 1, 1],
    )
    np.testing.assert_allclose(
        result['values'], [.09617777777777778, .05333333333333334, 0], atol=1e-12,
    )


def test_published_models_reproduce_the_guide_reference_workflow():
    age = np.arange(0., 1001.)
    north = insolation_at_times(
        'Daily insolation', 'Laskar2004', -age, 1365, 65, 90, 180,
    )[0]
    south = insolation_at_times(
        'Daily insolation', 'Laskar2004', -age, 1365, -60, 330, 0,
    )[0]
    lr04 = np.loadtxt(Path(__file__).parents[3] / 'test/LR04_benthic_stack.tsv', skiprows=1)
    observed = np.interp(age, lr04[:, 0], lr04[:, 1])

    paillard = ice_volume(age, north, dict(model='paillard'))['values']
    pp04 = ice_volume(
        age[:501], north[:501], dict(model='paillard-parrenin'), south[:501],
    )['values']

    # The articles claim qualitative rather than tuned fits; these gates catch phase/state regressions.
    assert pearsonr(paillard, observed).statistic > .75
    assert pearsonr(pp04, observed[:501]).statistic > .5


def test_pp04_requires_southern_insolation():
    with pytest.raises(ValueError, match='southern insolation'):
        ice_volume([0, 1], [1, 2], dict(model='paillard-parrenin'))


@pytest.mark.parametrize(
    ('index', 'forcing', 'message'),
    [([0, 1], [1], 'same length'), ([0, 0], [1, 2], 'distinct'), ([0, 1], [1, np.nan], 'finite')],
)
def test_ice_volume_rejects_invalid_inputs(index, forcing, message):
    with pytest.raises(ValueError, match=message):
        ice_volume(index, forcing, dict(model='calder'))
