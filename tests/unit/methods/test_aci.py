"""Tests for AdaptiveConformalInference's array surface: shapes, coverage,
determinism, NaN masking, online update.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from pydantic import ValidationError

from conformalforecast.base import (
    CalibrationResult,
    InsufficientCalibrationSamples,
)
from conformalforecast.methods.aci import ACIForecaster, AdaptiveConformalInference


def _make_data(n_series, n_windows, horizon, seed=0):
    rng = np.random.default_rng(seed)
    preds = rng.normal(size=(n_series, n_windows, horizon))
    truths = preds + rng.normal(size=(n_series, n_windows, horizon))
    return preds, truths


class TestConstructor:
    @pytest.mark.parametrize("alpha", [0.0, 1.0, -0.1, 1.5])
    def test_alpha_out_of_range_raises(self, alpha):
        with pytest.raises(ValidationError, match="alpha"):
            AdaptiveConformalInference(alpha=alpha)

    def test_gamma_must_be_positive(self):
        for bad in (0.0, -0.01):
            with pytest.raises(ValidationError, match="gamma"):
                AdaptiveConformalInference(alpha=0.1, gamma=bad)

    def test_large_gamma_warns_but_constructs(self):
        with pytest.warns(UserWarning, match="unusually large") as rec:
            method = AdaptiveConformalInference(alpha=0.1, gamma=0.5)
        assert method.gamma == 0.5
        assert rec[0].filename == __file__  # the user's line, not pydantic's

    def test_gamma_of_exactly_point_one_warns(self):
        # gamma=0.1 already saturates alpha_t on short streams, so the
        # threshold is inclusive.
        with pytest.warns(UserWarning, match="unusually large"):
            AdaptiveConformalInference(alpha=0.1, gamma=0.1)

    def test_recommended_gamma_does_not_warn(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            AdaptiveConformalInference(alpha=0.1, gamma=0.05)

    def test_defaults(self):
        m = AdaptiveConformalInference(alpha=0.1)
        assert m.gamma == 0.05
        assert m.IS_ONLINE is True
        assert m.score is None


class TestShapes:
    @pytest.mark.parametrize("n_series", [1, 5])
    @pytest.mark.parametrize("horizon", [1, 12])
    def test_fit_and_interval_shapes(self, n_series, horizon):
        preds, truths = _make_data(n_series, 60, horizon)
        m = AdaptiveConformalInference(alpha=0.1)
        f = m.fit(preds, truths)
        assert isinstance(f, ACIForecaster)
        assert isinstance(f.calibration_, CalibrationResult)
        assert f.calibration_.n_calibration_samples.shape == (n_series,)
        assert f.alpha_t_.shape == (n_series, horizon)
        new_preds = _make_data(n_series, 7, horizon, seed=1)[0]
        iv = f.interval(new_preds)
        assert iv.shape == (n_series, 7, horizon, 2)
        assert (iv[..., 0] <= iv[..., 1]).all()

    def test_float32_preserved(self):
        preds, truths = _make_data(2, 60, 3)
        m = AdaptiveConformalInference(alpha=0.1)
        f = m.fit(preds.astype(np.float32), truths.astype(np.float32))
        assert f.interval(preds.astype(np.float32)).dtype == np.float32


class TestCoverage:
    def test_empirical_coverage_matches_alpha(self):
        # tol 0.04 matches methods/tests/test_aci_forecaster.py.
        rng = np.random.default_rng(42)
        n_series, n_cal, n_test, horizon = 3, 500, 500, 4
        preds_cal = rng.normal(size=(n_series, n_cal, horizon))
        truths_cal = preds_cal + rng.normal(size=(n_series, n_cal, horizon))
        m = AdaptiveConformalInference(alpha=0.1)
        f = m.fit(preds_cal, truths_cal)
        preds_test = rng.normal(size=(n_series, n_test, horizon))
        truths_test = preds_test + rng.normal(size=(n_series, n_test, horizon))
        iv = f.interval(preds_test)
        covered = (truths_test >= iv[..., 0]) & (truths_test <= iv[..., 1])
        assert abs(covered.mean() - 0.9) < 0.04


class TestDeterminism:
    def test_same_config_same_arrays_same_output(self):
        preds, truths = _make_data(3, 80, 4)
        m1 = AdaptiveConformalInference(alpha=0.1)
        m2 = AdaptiveConformalInference(alpha=0.1)
        f1 = m1.fit(preds, truths)
        f2 = m2.fit(preds, truths)
        np.testing.assert_array_equal(f1.alpha_t_, f2.alpha_t_)
        new = _make_data(3, 5, 4, seed=9)[0]
        np.testing.assert_array_equal(f1.interval(new), f2.interval(new))


class TestOnlineUpdate:
    def test_update_grows_history_and_moves_alpha_t(self):
        preds, truths = _make_data(2, 60, 3)
        m = AdaptiveConformalInference(alpha=0.1)
        f = m.fit(preds, truths)
        before = f.alpha_t_.copy()
        p = np.zeros((2, 1, 3))
        t = np.full((2, 1, 3), 5.0)  # a big miss -> alpha_t should move
        assert f.update(p, t) is None  # in place
        assert f.scores_.shape[1] == 61
        assert f.n_observations_ == 61
        assert not np.array_equal(before, f.alpha_t_)

    def test_update_wrong_shape_raises(self):
        preds, truths = _make_data(2, 60, 3)
        f = AdaptiveConformalInference(alpha=0.1).fit(preds, truths)
        with pytest.raises(ValueError):
            f.update(np.zeros((2, 3, 3)), np.zeros((2, 3, 3)))

    def test_deep_copy_snapshot_is_independent_of_later_updates(self):
        preds, truths = _make_data(2, 60, 3)
        f = AdaptiveConformalInference(alpha=0.1).fit(preds, truths)
        alpha_t, scores, n_obs = f.alpha_t_.copy(), f.scores_.copy(), f.n_observations_
        snap = f.model_copy(deep=True)
        f.update(np.zeros((2, 1, 3)), np.full((2, 1, 3), 5.0))
        np.testing.assert_array_equal(snap.alpha_t_, alpha_t)
        np.testing.assert_array_equal(snap.scores_, scores)
        assert snap.n_observations_ == n_obs
        assert not np.array_equal(f.alpha_t_, alpha_t)
        assert f.n_observations_ == n_obs + 1

    def test_update_skips_missing_truths_and_moves_the_other_cells(self):
        preds, truths = _make_data(2, 60, 2)
        fitted = AdaptiveConformalInference(alpha=0.1, gamma=0.05).fit(
            preds[:, :40], truths[:, :40]
        )
        full = fitted.model_copy(deep=True)
        before = fitted.alpha_t_.copy()
        truth = truths[:, [40]].copy()
        full.update(preds[:, [40]], truth)
        truth[0, 0, 1] = np.nan
        fitted.update(preds[:, [40]], truth)
        missing = np.isnan(truth[:, 0, :])
        np.testing.assert_array_equal(fitted.alpha_t_[missing], before[missing])
        np.testing.assert_array_equal(fitted.alpha_t_[~missing], full.alpha_t_[~missing])
        assert (fitted.alpha_t_[~missing] != before[~missing]).all()

    def test_updates_match_a_full_fit_with_missing_truths(self):
        preds, truths = _make_data(2, 60, 2)
        truths[0, 45, 0] = np.nan
        truths[1, 50:53] = np.nan
        method = AdaptiveConformalInference(alpha=0.1, gamma=0.05)
        online = method.fit(preds[:, :40], truths[:, :40])
        for t in range(40, 60):
            online.update(preds[:, [t]], truths[:, [t]])
        full = method.fit(preds, truths)
        np.testing.assert_allclose(online.alpha_t_, full.alpha_t_, rtol=1e-12)
        np.testing.assert_array_equal(online.scores_, full.scores_)


class TestLifecycle:
    def test_fit_returns_new_object_and_leaves_method_untouched(self):
        preds, truths = _make_data(2, 60, 3)
        m = AdaptiveConformalInference(alpha=0.1, gamma=0.01)
        dumped = m.model_dump()
        f1 = m.fit(preds, truths)
        f2 = m.fit(preds, truths)
        assert f1 is not f2
        assert f1.method_ is not m
        assert f1.method_.gamma == 0.01
        assert m.model_dump() == dumped
        f1.update(np.zeros((2, 1, 3)), np.full((2, 1, 3), 5.0))
        assert f2.n_observations_ == 60  # the other fit is unaffected


class TestNaNMasking:
    def test_ragged_equals_per_series_dense_fit(self):
        rng = np.random.default_rng(7)
        horizon = 3
        lengths = [60, 40]
        n_windows = max(lengths)
        preds = np.full((2, n_windows, horizon), np.nan)
        truths = np.full((2, n_windows, horizon), np.nan)
        for i, n in enumerate(lengths):
            preds[i, -n:] = rng.normal(size=(n, horizon))
            truths[i, -n:] = preds[i, -n:] + rng.normal(size=(n, horizon))
        ragged = AdaptiveConformalInference(alpha=0.1)
        f_ragged = ragged.fit(preds, truths)
        for i, n in enumerate(lengths):
            dense = AdaptiveConformalInference(alpha=0.1)
            f_dense = dense.fit(preds[i : i + 1, -n:], truths[i : i + 1, -n:])
            np.testing.assert_allclose(f_ragged.alpha_t_[i : i + 1], f_dense.alpha_t_)

    def test_insufficient_series_named(self):
        preds, truths = _make_data(2, 20, 2)
        preds[1, :15] = np.nan
        truths[1, :15] = np.nan  # 5 effective < ceil(1/0.1)=10
        m = AdaptiveConformalInference(alpha=0.1)
        with pytest.raises(InsufficientCalibrationSamples) as excinfo:
            m.fit(preds, truths)
        assert excinfo.value.series_indices == [1]

    def test_alpha_float_noise_does_not_raise_the_floor(self):
        # 1 - 0.8 == 0.19999999999999996; five windows meet ceil(1/0.2) = 5.
        preds, truths = _make_data(1, 5, 2)
        AdaptiveConformalInference(alpha=1 - 0.8).fit(preds, truths)


def _stream(alpha, gamma, dtype=np.float64, n_cal=200, n_test=1000, seed=0):
    """Fit on zero forecasts of N(0, 1) noise, then predict/update one step at a time.

    Returns per-step intervals ``(n_test, 2)``, the saturation flag read just
    before each ``interval`` call ``(n_test,)``, and the point forecasts.
    """
    rng = np.random.default_rng(seed)
    p = np.zeros(n_cal + n_test, dtype=dtype)
    y = rng.normal(size=n_cal + n_test).astype(dtype)
    f = AdaptiveConformalInference(alpha=alpha, gamma=gamma).fit(
        p[:n_cal].reshape(1, -1, 1), y[:n_cal].reshape(1, -1, 1)
    )
    ivs, sats = [], []
    for t in range(n_cal, n_cal + n_test):
        step_p, step_y = p[t : t + 1].reshape(1, 1, 1), y[t : t + 1].reshape(1, 1, 1)
        sats.append(int(f.saturation()[0, 0]))
        iv = f.interval(step_p)
        assert iv.dtype == dtype
        ivs.append(iv[0, 0, 0])
        f.update(step_p, step_y)
    return np.array(ivs), np.array(sats), p[n_cal:]


class TestSaturation:
    """alpha_t outside (0, 1): the infinite and empty sets of Gibbs & Candes."""

    def _fitted_with_alpha_t(self, alpha_t):
        preds, truths = _make_data(1, 60, len(alpha_t))
        f = AdaptiveConformalInference(alpha=0.1, gamma=0.05).fit(preds, truths)
        f.alpha_t_ = np.array([alpha_t], dtype=f.alpha_t_.dtype)
        return f

    def test_saturation_flags_follow_alpha_t(self):
        f = self._fitted_with_alpha_t([-0.2, 0.0, 0.1, 1.0, 1.3])
        np.testing.assert_array_equal(f.saturation(), [[1, 1, 0, -1, -1]])
        assert f.saturation().dtype == np.int8

    def test_infinite_and_empty_cells_in_one_interval(self):
        f = self._fitted_with_alpha_t([-0.2, 0.1, 1.3])
        pred = np.array([[[0.5, 0.5, 0.5]]])
        iv = f.interval(pred)[0, 0]  # (horizon, 2)
        np.testing.assert_array_equal(iv[0], [-1e300 + 0.5, 1e300 + 0.5])
        assert iv[1, 0] < 0.5 < iv[1, 1]
        np.testing.assert_array_equal(iv[2], [0.5, 0.5])  # empty set, not inverted

    def test_update_counts_the_empty_set_as_a_miss_and_the_infinite_as_a_hit(self):
        # truth == prediction gives score 0: inside any finite interval. The
        # empty cell must still record a miss, the infinite cell a hit.
        f = self._fitted_with_alpha_t([-0.2, 1.3])
        before = f.alpha_t_.copy()
        pred = np.full((1, 1, 2), 0.5)
        f.update(pred, pred)
        step = f.alpha_t_ - before
        np.testing.assert_allclose(step, [[0.05 * 0.1, 0.05 * (0.1 - 1.0)]])

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_small_alpha_stream_saturates_high_and_covers(self, dtype):
        ivs, sats, _ = _stream(alpha=0.02, gamma=0.05, dtype=dtype)
        assert (sats == 1).any()
        assert (sats >= 0).all()
        sentinel = min(1e300, float(np.finfo(dtype).max) / 1e8)
        high = sats == 1
        np.testing.assert_allclose(ivs[high], [[-sentinel, sentinel]] * int(high.sum()))
        assert (np.abs(ivs[~high]) < 1e3).all()

    @pytest.mark.parametrize("dtype", [np.float64, np.float32])
    def test_large_alpha_stream_never_inverts(self, dtype):
        ivs, sats, points = _stream(alpha=0.95, gamma=0.05, dtype=dtype)
        assert (sats == -1).any()  # the empty set is actually reached
        assert (ivs[:, 0] <= ivs[:, 1]).all()
        empty = sats == -1
        np.testing.assert_array_equal(ivs[empty, 0], points[empty])
        np.testing.assert_array_equal(ivs[empty, 1], points[empty])

    def test_calibration_diagnostics_carry_saturation(self):
        preds, truths = _make_data(2, 60, 3)
        f = AdaptiveConformalInference(alpha=0.1).fit(preds, truths)
        sat = f.calibration_.diagnostics["saturation"]
        assert sat.shape == (2, 3)
        np.testing.assert_array_equal(sat, f.saturation())
