import numpy as np
import pytest

from resources.util.interpolation import (
    combine_pointers,
    defineInterpolationFunctions,
    safe_PchipInterpolator,
)


class TestCombinePointers:
    def test_merges_and_deduplicates_an_exact_shared_tie(self):
        combined = combine_pointers([0, 10, 20], [0, 100, 200],
                                    [10, 15, 30], [100, 150, 300])
        np.testing.assert_array_equal(combined['age'], [0, 10, 15, 20, 30])
        np.testing.assert_array_equal(combined['depth'], [0, 100, 150, 200, 300])

    def test_rejects_conflicting_age(self):
        with pytest.raises(ValueError, match='strictly increasing'):
            combine_pointers([0, 10], [0, 100], [10, 20], [110, 200])

    def test_rejects_non_monotonic_input(self):
        with pytest.raises(ValueError, match='strictly increasing'):
            combine_pointers([0, 10], [0, 100], [20, 15], [200, 150])


# ── helpers ──────────────────────────────────────────────────────────────────

# Simple identity-like mapping: reference = distorted (1:1)
X1_SIMPLE = [0.0, 5.0, 10.0]
X2_SIMPLE = [0.0, 5.0, 10.0]

# Stretched mapping: X2 is 2x of X1
X1_STRETCH = [0.0, 5.0, 10.0]
X2_STRETCH = [0.0, 10.0, 20.0]

# Non-uniform mapping with enough points for PCHIP
X1_NONUNIFORM = [0.0, 10.0, 30.0, 50.0, 100.0]
X2_NONUNIFORM = [0.0, 15.0, 40.0, 55.0, 110.0]


# ── defineInterpolationFunctions (Linear) ──────────────────────────────────

class TestLinearInterpolation:
    def test_rejects_unknown_mode(self):
        with pytest.raises(ValueError, match='mode'):
            defineInterpolationFunctions(X1_SIMPLE, X2_SIMPLE,
                                         interpolationMode='Spline')

    def test_identity_mapping(self):
        f12, f21 = defineInterpolationFunctions(X1_SIMPLE, X2_SIMPLE,
                                                   interpolationMode='Linear')
        np.testing.assert_allclose(f12(5.0), 5.0, atol=1e-12)
        np.testing.assert_allclose(f21(5.0), 5.0, atol=1e-12)

    def test_stretch_forward(self):
        f12, _ = defineInterpolationFunctions(X1_STRETCH, X2_STRETCH,
                                                 interpolationMode='Linear')
        np.testing.assert_allclose(f12(5.0), 10.0, atol=1e-12)
        np.testing.assert_allclose(f12(2.5), 5.0, atol=1e-12)

    def test_stretch_inverse(self):
        _, f21 = defineInterpolationFunctions(X1_STRETCH, X2_STRETCH,
                                                 interpolationMode='Linear')
        np.testing.assert_allclose(f21(10.0), 5.0, atol=1e-12)
        np.testing.assert_allclose(f21(5.0), 2.5, atol=1e-12)

    def test_round_trip(self):
        """f_2to1(f_1to2(x)) should return x."""
        f12, f21 = defineInterpolationFunctions(X1_NONUNIFORM, X2_NONUNIFORM,
                                                   interpolationMode='Linear')
        test_points = np.linspace(0, 100, 20)
        np.testing.assert_allclose(f21(f12(test_points)), test_points, atol=1e-8)

    def test_extrapolation_below(self):
        f12, _ = defineInterpolationFunctions(X1_STRETCH, X2_STRETCH,
                                                 interpolationMode='Linear')
        result = float(f12(-5.0))
        assert np.isfinite(result)

    def test_extrapolation_above(self):
        f12, _ = defineInterpolationFunctions(X1_STRETCH, X2_STRETCH,
                                                 interpolationMode='Linear')
        result = float(f12(15.0))
        assert np.isfinite(result)

    def test_at_knot_points(self):
        f12, f21 = defineInterpolationFunctions(X1_NONUNIFORM, X2_NONUNIFORM,
                                                   interpolationMode='Linear')
        for x1, x2 in zip(X1_NONUNIFORM, X2_NONUNIFORM):
            np.testing.assert_allclose(f12(x1), x2, atol=1e-10)
            np.testing.assert_allclose(f21(x2), x1, atol=1e-10)

    def test_vectorized(self):
        """Functions should accept numpy arrays."""
        f12, f21 = defineInterpolationFunctions(X1_STRETCH, X2_STRETCH,
                                                   interpolationMode='Linear')
        arr = np.array([0.0, 5.0, 10.0])
        result = f12(arr)
        np.testing.assert_allclose(result, [0.0, 10.0, 20.0], atol=1e-12)


# ── defineInterpolationFunctions (PCHIP) ───────────────────────────────────

class TestPchipInterpolation:
    def test_at_knot_points(self):
        f12, f21 = defineInterpolationFunctions(X1_NONUNIFORM, X2_NONUNIFORM,
                                                   interpolationMode='PCHIP')
        for x1, x2 in zip(X1_NONUNIFORM, X2_NONUNIFORM):
            np.testing.assert_allclose(float(f12(x1)), x2, atol=1e-6)
            np.testing.assert_allclose(float(f21(x2)), x1, atol=1e-6)

    def test_round_trip(self):
        """PCHIP round-trip has small but non-zero error due to curvature."""
        f12, f21 = defineInterpolationFunctions(X1_NONUNIFORM, X2_NONUNIFORM,
                                                   interpolationMode='PCHIP')
        test_points = np.array([5.0, 20.0, 40.0, 70.0, 90.0])
        round_tripped = np.array([float(f21(float(f12(x)))) for x in test_points])
        np.testing.assert_allclose(round_tripped, test_points, atol=2.0)

    def test_smooth_between_knots(self):
        """PCHIP should return values between the neighbours' y-values."""
        f12, _ = defineInterpolationFunctions(X1_NONUNIFORM, X2_NONUNIFORM,
                                                 interpolationMode='PCHIP')
        mid = 20.0  # between X1=10 and X1=30
        result = float(f12(mid))
        assert 15.0 <= result <= 40.0

    def test_extrapolation_below_uses_linear(self):
        """Below range, extrapolation should be linear from first two points."""
        f12, _ = defineInterpolationFunctions(X1_NONUNIFORM, X2_NONUNIFORM,
                                                 interpolationMode='PCHIP')
        slope = (X2_NONUNIFORM[1] - X2_NONUNIFORM[0]) / (X1_NONUNIFORM[1] - X1_NONUNIFORM[0])
        expected = X2_NONUNIFORM[0] + slope * (-10.0 - X1_NONUNIFORM[0])
        np.testing.assert_allclose(float(f12(-10.0)), expected, atol=1e-8)

    def test_extrapolation_above_uses_linear(self):
        """Above range, extrapolation should be linear from last two points."""
        f12, _ = defineInterpolationFunctions(X1_NONUNIFORM, X2_NONUNIFORM,
                                                 interpolationMode='PCHIP')
        slope = (X2_NONUNIFORM[-1] - X2_NONUNIFORM[-2]) / (X1_NONUNIFORM[-1] - X1_NONUNIFORM[-2])
        expected = X2_NONUNIFORM[-1] + slope * (120.0 - X1_NONUNIFORM[-1])
        np.testing.assert_allclose(float(f12(120.0)), expected, atol=1e-8)


# ── safe_PchipInterpolator directly ─────────────────────────────────────────

class TestSafePchipInterpolator:
    def test_interpolation_at_knots(self):
        f = safe_PchipInterpolator([0, 10, 20], [0, 25, 40])
        np.testing.assert_allclose(float(f(0)), 0.0, atol=1e-10)
        np.testing.assert_allclose(float(f(10)), 25.0, atol=1e-10)
        np.testing.assert_allclose(float(f(20)), 40.0, atol=1e-10)

    def test_vectorized_call(self):
        f = safe_PchipInterpolator([0, 10, 20], [0, 25, 40])
        result = f(np.array([0, 10, 20]))
        np.testing.assert_allclose(result, [0.0, 25.0, 40.0], atol=1e-10)

    def test_extrapolation_is_finite(self):
        f = safe_PchipInterpolator([0, 10, 20], [0, 25, 40])
        assert np.isfinite(float(f(-5)))
        assert np.isfinite(float(f(30)))

    def test_two_point_minimum(self):
        """Should work with just 2 points (linear everywhere)."""
        f = safe_PchipInterpolator([0, 10], [0, 20])
        np.testing.assert_allclose(float(f(5)), 10.0, atol=1e-8)
        np.testing.assert_allclose(float(f(-5)), -10.0, atol=1e-8)
        np.testing.assert_allclose(float(f(15)), 30.0, atol=1e-8)
