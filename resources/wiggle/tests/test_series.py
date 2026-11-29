import numpy as np
import pytest

from resources.wiggle.series import am_envelope, describe, fit, histogram, histograms, resample, select_parts, smooth, uniform_grid


@pytest.mark.parametrize(('values', 'options', 'edges', 'counts'), [
    (
        [1, 2, 2, 3, 4, np.nan, np.inf, -np.inf],
        {'mode': 'counts', 'binWidth': 1, 'rangeMin': 1, 'rangeMax': 4},
        [1, 2, 3, 4],
        [1, 2, 2],
    ),
    (
        [0, 1, 2, 3, 4],
        {'mode': 'counts', 'binWidth': -1, 'rangeMin': 0, 'rangeMax': 4},
        [0, 4 / 3, 8 / 3, 4],
        [2, 1, 2],
    ),
])
def test_histogram_numpy_edge_cases(values, options, edges, counts):
    result = histogram(values, options)

    np.testing.assert_allclose(result['binEdges'], edges, atol=1e-12)
    np.testing.assert_allclose(result['values'], counts, atol=1e-12)


def test_histogram_constant_data_has_finite_density():
    result = histogram([5, 5, 5])

    np.testing.assert_allclose(result['binEdges'], [])
    np.testing.assert_allclose(result['binCenters'], [5])
    np.testing.assert_allclose(result['values'], [1])


def test_histogram_resampling_specific_values_and_cumulation():
    cumulative = histogram([0, 1, 2, 3, 4], {
        'mode': 'cumulative-probability', 'resample': True,
        'rangeMin': 0, 'rangeMax': 4, 'step': 2,
    })
    np.testing.assert_allclose(cumulative['binCenters'], [0, 2, 4])
    np.testing.assert_allclose(cumulative['values'], [.2, .6, 1])

    specific = histogram(np.arange(101), {
        'mode': 'specific-values', 'specificPercentages': [10, 1],
    })
    np.testing.assert_allclose(specific['binCenters'], [50, 40, 60, 49, 51])
    np.testing.assert_allclose(specific['values'], [50, 40, 60, 49, 51])

    combined = histograms([[0, 1, 2], [10, 11, 12]], {
        'mode': 'specific-values', 'cumulate': True,
    })
    assert len(combined) == 1
    np.testing.assert_allclose(combined[0]['values'][0], 6)


def test_histogram_rejects_invalid_guide_controls():
    with pytest.raises(ValueError, match='Filter size'):
        histogram([0, 1, 2, 3], {'mode': 'probability-density', 'filterSize': 2})
    with pytest.raises(ValueError, match='step'):
        histogram([0, 1, 2, 3], {'mode': 'cumulative-probability', 'resample': True, 'step': 0})
    with pytest.raises(ValueError, match='percentages'):
        histogram([0, 1, 2, 3], {'mode': 'specific-values', 'specificPercentages': [50]})


@pytest.mark.parametrize(('axes', 'expected'), [
    ([[6, 3, 1, 1, 0], [8.5, 4.5, 1.5, .5]], [.5, 3.5]),
    ([[0, 1, 3, 6, 10], [.5, 3, 5.5, 8]], [.5, 3, 5.5, 8]),
    ([[.1, .2, .3, .4], [.1, .2, .3, .4]], [.1, .2, .30000000000000004, .4]),
    ([[0, 1, 2, 3], [.5, 1.5, 2.5, 3.5]], [.5, 1.5, 2.5]),
])
def test_uniform_grid_uses_median_step_over_the_overlap(axes, expected):
    np.testing.assert_allclose(uniform_grid(axes), expected, atol=1e-12)


@pytest.mark.parametrize('axes', [
    [[0, 1], [2, 3]],
    [[0, np.nan, 1]],
    [[1, 1, 1]],
])
def test_uniform_grid_rejects_invalid_overlap(axes):
    with pytest.raises(ValueError):
        uniform_grid(axes)


@pytest.mark.parametrize(('kind', 'expected'), [
    ('nearest', [np.nan, np.nan, 1, 1, 1, 9, 9, 9, 16, 16, 16, 36, 36]),
    ('zero', [np.nan, np.nan, 1, 1, 1, 1, 9, 9, 16, 16, 16, 16, 36]),
    ('linear', [1, 1, 1, 3, 5, 7, 9, 12.5, 16, 21, 26, 31, 36]),
    ('quadratic', [np.nan, np.nan, 1, 2.25, 4, 6.25, 9, 12.25, 16, 20.25, 25, 30.25, 36]),
    ('cubic', [np.nan, np.nan, 1, 2.25, 4, 6.25, 9, 12.25, 16, 20.25, 25, 30.25, 36]),
])
def test_point_sampling_with_missing_observations(kind, expected):
    result = resample(
        np.arange(7.),
        [np.nan, 1, np.nan, 9, 16, np.nan, 36],
        np.arange(0, 6.5, .5),
        kind,
        False,
    )

    np.testing.assert_allclose(result.to_numpy(), expected, atol=1e-12)


def test_integrated_sampling_preserves_missing_observations():
    result = resample(
        np.arange(6.),
        [0, 1, np.nan, 9, 16, 25],
        [.5, 1.5, 2, 2.5, 4.5],
        'linear',
        True,
    )

    np.testing.assert_allclose(result.index, [.5, 1.5, 2, 2.5])
    np.testing.assert_allclose(result.to_numpy(), [.5, np.nan, np.nan, np.nan])


def test_describe_removes_missing_pairs_before_ranking():
    result = describe(
        [1, 2, 3, 4, 5, 6, 7],
        [10, np.nan, 10, 30, 20, np.nan, 20],
    )

    assert result['missingCount'] == 2
    np.testing.assert_allclose(result['pearson'], 0.5345224838248488)
    np.testing.assert_allclose(result['pearsonPValue'], 0.35338746628869794)
    np.testing.assert_allclose(result['spearman'], 0.6324555320336759)
    np.testing.assert_allclose(result['spearmanPValue'], 0.2522154963555042)


def test_describe_excludes_nonfinite_correlation_pairs():
    with np.errstate(invalid='ignore'):
        result = describe(
            [1, 2, np.inf, 4, 5, 6],
            [10, 20, 30, np.inf, 50, 40],
        )

    assert result['missingCount'] == 0
    assert result['mean'] == np.inf
    np.testing.assert_allclose(result['pearson'], 0.9203579866168445)
    np.testing.assert_allclose(result['spearman'], 0.8)


def test_describe_quantiles_with_infinities():
    with np.errstate(invalid='ignore'):
        result = describe(
            [1, 2, 3, 4],
            [-np.inf, 1, np.inf, np.nan],
        )

    assert result['missingCount'] == 1
    assert result['min'] == -np.inf
    assert result['max'] == np.inf
    assert result['q25'] == -np.inf
    assert np.isnan(result['q50'])
    assert np.isnan(result['q75'])
    assert np.isnan(result['iqr'])


@pytest.mark.parametrize('method', ['least-squares-symmetric', 'least-squares'])
def test_smoothing_reproduces_quadratic_through_shifted_boundaries(method):
    index = np.arange(9.)
    values = 3 + 2*index + .5*index**2
    result = smooth(index, values, {
        'method': method, 'windowSize': 5, 'leftPoints': 2, 'rightPoints': 2,
        'polynomialDegree': 2, 'boundary': 'shift',
    })
    np.testing.assert_allclose(result['index'], index)
    np.testing.assert_allclose(result['values'], values, atol=1e-10)


def test_derivative_uses_axis_scale_and_asymmetric_window():
    index = np.arange(9.) * .5
    values = 3 + 2*index + .5*index**2
    result = smooth(index, values, {
        'method': 'derivative', 'leftPoints': 3, 'rightPoints': 1,
        'polynomialDegree': 2, 'derivativeOrder': 1, 'boundary': 'shift',
    })
    np.testing.assert_allclose(result['values'], 2+index, atol=1e-10)


def test_moving_average_boundary_modes_and_validation():
    index = np.arange(5.)
    values = np.arange(1., 6.)
    shifted = smooth(index, values, {
        'method': 'moving-average', 'windowSize': 3, 'boundary': 'shift',
    })
    np.testing.assert_allclose(shifted['values'], [2, 2, 3, 4, 4])
    padded = smooth(index, values, {
        'method': 'moving-average', 'windowSize': 3, 'boundary': 'value',
    })
    np.testing.assert_allclose(padded['values'], [4/3, 2, 3, 4, 14/3])
    trimmed = smooth(index, values, {
        'method': 'moving-average', 'windowSize': 3, 'boundary': 'trim',
    })
    np.testing.assert_allclose(trimmed['index'], [1, 2, 3])
    with pytest.raises(ValueError, match='Polynomial degree'):
        smooth(index, values, {
            'method': 'least-squares-symmetric', 'windowSize': 3,
            'polynomialDegree': 3,
        })


def test_polynomial_fitting_supports_weights_and_robust_objective():
    index = np.arange(5.)
    values = np.asarray([0., 1., 2., 3., 100.])
    squared = fit(index, values, [4.], 'polynomial', 1)
    absolute = fit(index, values, [4.], 'polynomial', 1, {
        'objective': 'mean-absolute-deviation',
    })
    assert abs(absolute['values'][0]-4) < abs(squared['values'][0]-4)

    outlier = fit([0, 1, 2], [0, 1, 20], [2], 'polynomial', 1)
    weighted = fit([0, 1, 2], [0, 1, 20], [2], 'polynomial', 1, {
        'yError': [1, 1, 100],
    })
    assert abs(weighted['values'][0]-2) < abs(outlier['values'][0]-2)
    constant = fit([0, 1, 2], [1, 2, 3], [5], 'polynomial', 0, {
        'xError': [1, 1, 1],
    })
    np.testing.assert_allclose(constant['values'], [2])


def test_polynomial_fitting_validates_error_contracts():
    with pytest.raises(ValueError, match='match'):
        fit([0, 1, 2], [0, 1, 2], [1], 'polynomial', 1, {'yError': [1, 2]})
    with pytest.raises(ValueError, match='positive'):
        fit([0, 1, 2], [0, 1, 2], [1], 'polynomial', 1, {'xError': [1, 0, 1]})


@pytest.mark.parametrize(('condition', 'expected_index', 'expected_values'), [
    ('gt', [3], [40]),
    ('gte', [0, 2, 3, 5], [10, 30, 40, 60]),
    ('lt', [1, 4], [20, 50]),
    ('lte', [0, 1, 2, 4, 5], [10, 20, 30, 50, 60]),
    ('eq', [0, 2, 5], [10, 30, 60]),
    ('neq', [1, 3, 4], [20, 40, 50]),
])
def test_select_parts_conditions(condition, expected_index, expected_values):
    result = select_parts(
        [0, 1, 2, 3, 4, 5], [10, 20, 30, 40, 50, 60],
        [3, -1, 3, 7, 0, 3], condition, 3,
    )
    np.testing.assert_allclose(result['index'], expected_index)
    np.testing.assert_allclose(result['values'], expected_values)


def test_select_parts_validates_contract():
    with pytest.raises(ValueError, match='same length'):
        select_parts([0, 1], [10], [1, 2], 'gt', 0)
    with pytest.raises(ValueError, match='condition'):
        select_parts([0, 1], [10, 20], [1, 2], 'between', 0)
    with pytest.raises(ValueError, match='finite'):
        select_parts([0, 1], [10, 20], [1, 2], 'gt', 'nan')


def test_am_filter_envelope_and_irregular_resampling():
    phase = np.arange(8) * 2*np.pi/8
    periodic = am_envelope(np.arange(8), np.sin(phase))
    np.testing.assert_allclose(periodic['values'], 1, atol=1e-12)

    irregular = am_envelope([0, 1, 2.5, 4, 7], [1, -1, 2, 0, 3])
    np.testing.assert_allclose(irregular['index'], [0, 1.75, 3.5, 5.25, 7])
    np.testing.assert_allclose(irregular['values'], [
        1.0890130106767155, .5118446353109126, .8058226141954586,
        1.8068870656421925, 3.1064430081005563,
    ])


@pytest.mark.parametrize(('index', 'values', 'message'), [
    ([], [], 'observation'),
    ([0, 1], [1], 'same length'),
    ([0, 2, 1], [1, 2, 3], 'monotonic'),
    ([0, 1], [1, np.nan], 'finite'),
])
def test_am_filter_validates_contract(index, values, message):
    with pytest.raises(ValueError, match=message):
        am_envelope(index, values)
