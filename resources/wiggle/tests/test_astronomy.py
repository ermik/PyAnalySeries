import numpy as np
import pytest

from resources.insolationAstroSeries import calendar_mean_longitude, insolation_at_times
from resources.wiggle import astronomy


@pytest.mark.parametrize(('solution', 'times', 'expected'), [
    ('Laskar2004', [-101000., 21000.], [.052064, .02763952629122177]),
    ('Laskar1993_01', [-20000., 10000.], [.01719660466671666, .04905456585560603]),
    ('Laskar2010a', [-249999., 0.], [.040576204, .016702362]),
])
def test_laskar_eccentricity_is_defined_at_both_boundaries(solution, times, expected):
    values, _, _ = insolation_at_times('Eccentricity', solution, np.asarray(times))

    np.testing.assert_allclose(values, expected, atol=1e-10)


@pytest.mark.parametrize(('solution', 'time'), [
    ('Laskar2004', -101001.),
    ('Laskar2004', 21001.),
    ('Laskar1993_01', -20001.),
    ('Laskar1993_01', 10001.),
    ('Laskar2010a', -250000.),
    ('Laskar2010a', 1.),
])
def test_laskar_rejects_times_outside_boundaries(solution, time):
    with pytest.raises(ValueError, match='outside the valid range'):
        insolation_at_times('Eccentricity', solution, np.asarray([time]))


def test_precession_definitions_shift_angle_and_parameter():
    time = np.asarray([0.])
    standard_angle = insolation_at_times('Precession angle', 'Berger1978', time)[0]
    shifted_angle = insolation_at_times(
        'Precession angle', 'Berger1978', time, precession_phase=180,
    )[0]
    custom_angle = insolation_at_times(
        'Precession angle', 'Berger1978', time, precession_phase=30,
    )[0]
    standard_parameter = insolation_at_times('Precession parameter', 'Berger1978', time)[0]
    shifted_parameter = insolation_at_times(
        'Precession parameter', 'Berger1978', time, precession_phase=180,
    )[0]

    np.testing.assert_allclose(shifted_angle, np.mod(standard_angle + 180, 360))
    np.testing.assert_allclose(custom_angle, np.mod(standard_angle + 30, 360))
    np.testing.assert_allclose(shifted_parameter, -standard_parameter, atol=1e-15)
    with pytest.raises(ValueError, match='phase must be finite'):
        insolation_at_times('Precession angle', 'Berger1978', time, precession_phase=np.nan)


def test_calendar_dates_use_mean_longitude_from_march_21():
    time = np.asarray([0.])
    assert calendar_mean_longitude(3, 21) == 0
    assert calendar_mean_longitude(6, 21) == pytest.approx(1.582655491243549)
    daily = insolation_at_times(
        'Daily insolation', 'Berger1978', time,
        season_mode='calendar', month1=6, day1=21,
    )[0]
    mean = insolation_at_times(
        'Integrated insolation between 2 true longitudes', 'Berger1978', time,
        season_mode='calendar', month1=6, day1=21, month2=9, day2=21,
    )[0]
    np.testing.assert_allclose(daily, [479.40842381], atol=1e-8)
    np.testing.assert_allclose(mean, [367.45075367], atol=1e-8)
    np.testing.assert_allclose(
        astronomy(
            'Daily insolation', 'Berger1978', time, 1365, 65, 90, 180,
            0, 'calendar', 6, 21, 9, 21,
        ),
        daily,
    )


@pytest.mark.parametrize(('month', 'day'), [(2, 29), (13, 1), (6.5, 21)])
def test_calendar_dates_are_validated(month, day):
    with pytest.raises(ValueError):
        calendar_mean_longitude(month, day)
