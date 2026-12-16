"""Tests for EnsembleBatchPredictionIntervals' array surface: the leave-one-out
ensemble against a loop-written Xu & Xie (2021) reference, the batch update,
shapes, coverage, determinism and NaN masking.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from conformalforecast._quantiles import conformal_quantile
from conformalforecast.base import CalibrationResult, InsufficientCalibrationSamples
from conformalforecast.methods.enbpi import EnbPIForecaster, EnsembleBatchPredictionIntervals
from conformalforecast.methods.split import SplitConformal
from conformalforecast.nonconformity.signed import SignedResidual


def _make_ensemble(n_series, n_windows, horizon, n_members=8, in_bag=0.37, seed=0):
    """Members near a common forecast; ``in_bag`` of the cells are NaN (in bag)."""
    rng = np.random.default_rng(seed)
    point = rng.normal(size=(n_series, n_windows, horizon))
    members = point[..., None] + 0.3 * rng.normal(size=(n_series, n_windows, horizon, n_members))
    truths = point + rng.normal(size=(n_series, n_windows, horizon))
    if in_bag:
        members = np.where(rng.random(members.shape) < in_bag, np.nan, members)
    return members, truths


def _reference(cal, truths, test, alpha, phi):
    """
    One (series, horizon) cell of Xu & Xie (2021), Algorithm 1, the slow way.

    Parameters
    ----------
    cal : np.ndarray, shape (n_windows, n_members)
        Member forecasts per calibration window; NaN where a member is in bag.
    truths : np.ndarray, shape (n_windows,)
    test : np.ndarray, shape (n_samples, n_members)
        Member forecasts for the test points.
    alpha : float
    phi : callable
        The aggregation function.

    Returns
    -------
    residuals : np.ndarray, shape (n_scored,)
    center : np.ndarray, shape (n_samples,)
    half_width : float
    """
    residuals, loo_sets = [], []
    for i in range(cal.shape[0]):
        oob = ~np.isnan(cal[i])
        if not oob.any():
            continue  # every member trained on window i: no leave-one-out forecast
        residuals.append(abs(truths[i] - phi(cal[i, oob])))
        loo_sets.append(oob)
    center = np.array([phi(np.array([phi(row[oob]) for oob in loo_sets])) for row in test])
    ordered = np.sort(residuals)
    k = int(np.ceil((1 - alpha) * (len(ordered) + 1)))
    return np.array(residuals), center, ordered[min(k, len(ordered)) - 1]


class TestConstructor:
    def test_defaults(self):
        m = EnsembleBatchPredictionIntervals(alpha=0.1)
        assert m.n_bootstraps == 20
        assert m.aggregation == "mean"
        assert m.batch_size == 1
        assert m.IS_ONLINE is True
        assert m.CONSUMES_ENSEMBLE is True
        assert m.CONSUMES_QUANTILES is False

    @pytest.mark.parametrize("kwargs", [{"n_bootstraps": 0}, {"batch_size": 0}])
    def test_counts_must_be_positive(self, kwargs):
        with pytest.raises(ValidationError):
            EnsembleBatchPredictionIntervals(alpha=0.1, **kwargs)

    def test_unknown_aggregation_rejected(self):
        with pytest.raises(ValidationError):
            EnsembleBatchPredictionIntervals(alpha=0.1, aggregation="trimmed")

    def test_signed_score_rejected(self):
        # The interval is center +/- quantile: only a symmetric score fits.
        with pytest.raises(ValidationError):
            EnsembleBatchPredictionIntervals(alpha=0.1, score=SignedResidual())


class TestAgainstReference:
    @pytest.mark.parametrize("aggregation", ["mean", "median"])
    def test_matches_algorithm_1_on_a_masked_ensemble(self, aggregation):
        members, truths = _make_ensemble(2, 80, 3, seed=1)
        members[0, 5, 1, :] = np.nan  # a window every member trained on
        test = _make_ensemble(2, 6, 3, in_bag=0.0, seed=2)[0]
        f = EnsembleBatchPredictionIntervals(alpha=0.1, aggregation=aggregation).fit(
            members, truths
        )
        iv = f.interval(test)
        phi = np.mean if aggregation == "mean" else np.median
        for s in range(2):
            for h in range(3):
                res, center, q = _reference(
                    members[s, :, h], truths[s, :, h], test[s, :, h], 0.1, phi
                )
                scored = f.scores_[s, :, h]
                np.testing.assert_allclose(scored[~np.isnan(scored)], res, rtol=0, atol=1e-12)
                np.testing.assert_allclose(iv[s, :, h, 0], center - q, rtol=0, atol=1e-12)
                np.testing.assert_allclose(iv[s, :, h, 1], center + q, rtol=0, atol=1e-12)
        assert np.isnan(f.scores_[0, 5, 1])
        assert f.n_calibration_samples_[0] == 79

    def test_without_masking_the_center_is_the_member_aggregate(self):
        members, truths = _make_ensemble(1, 60, 2, in_bag=0.0)
        f = EnsembleBatchPredictionIntervals(alpha=0.1).fit(members, truths)
        test = _make_ensemble(1, 5, 2, in_bag=0.0, seed=3)[0]
        center = (f.interval(test)[..., 0] + f.interval(test)[..., 1]) / 2
        np.testing.assert_allclose(center, test.mean(axis=-1), rtol=1e-12)

    def test_a_one_member_ensemble_is_split_conformal(self):
        # A 3-D array is an already-aggregated forecast: EnbPI's width is then
        # the split-conformal quantile of the same absolute residuals.
        rng = np.random.default_rng(4)
        preds = rng.normal(size=(3, 70, 4))
        truths = preds + rng.normal(size=(3, 70, 4))
        f = EnsembleBatchPredictionIntervals(alpha=0.1).fit(preds, truths)
        g = SplitConformal(alpha=0.1).fit(preds, truths)
        np.testing.assert_array_equal(f.score_quantile_, g.score_quantile_)
        new = rng.normal(size=(3, 5, 4))
        np.testing.assert_allclose(f.interval(new), g.interval(new))
        np.testing.assert_allclose(f.interval(new[..., None]), g.interval(new))


class TestBatchUpdate:
    def test_width_moves_only_once_a_batch_is_full(self):
        members, truths = _make_ensemble(1, 50, 1)
        f = EnsembleBatchPredictionIntervals(alpha=0.1, batch_size=3).fit(members, truths)
        q0, window = f.score_quantile_.copy(), f.scores_.copy()
        for k in range(2):
            f.update(np.zeros((1, 1, 1)), np.full((1, 1, 1), 50.0 + k))
            np.testing.assert_array_equal(f.score_quantile_, q0)
            np.testing.assert_array_equal(f.scores_, window)
        assert f.pending_scores_.shape == (1, 2, 1)
        f.update(np.zeros((1, 1, 1)), np.full((1, 1, 1), 52.0))
        # The three oldest residuals leave, the three new ones arrive.
        assert f.pending_scores_.shape == (1, 0, 1)
        np.testing.assert_array_equal(f.scores_[0, :47, 0], window[0, 3:, 0])
        np.testing.assert_array_equal(f.scores_[0, 47:, 0], [50.0, 51.0, 52.0])
        np.testing.assert_array_equal(f.score_quantile_, conformal_quantile(f.scores_, 0.1))
        assert f.n_observations_ == 53

    def test_update_scores_the_center_it_is_given(self):
        members, truths = _make_ensemble(2, 40, 3)
        f = EnsembleBatchPredictionIntervals(alpha=0.1).fit(members, truths)
        test = _make_ensemble(2, 1, 3, in_bag=0.0, seed=5)[0]
        g = f.model_copy(deep=True)
        y = np.full((2, 1, 3), 2.0)
        f.update(test, y)  # the member cube
        g.update(f._center(test), y)  # the point predict() reports
        np.testing.assert_array_equal(f.scores_, g.scores_)

    def test_deep_copy_snapshot_is_independent_of_a_later_update(self):
        members, truths = _make_ensemble(2, 40, 3)
        f = EnsembleBatchPredictionIntervals(alpha=0.1).fit(members, truths)
        snap = f.model_copy(deep=True)
        q, scores = f.score_quantile_.copy(), f.scores_.copy()
        for _ in range(5):
            f.update(np.zeros((2, 1, 3)), np.full((2, 1, 3), 9.0))
        np.testing.assert_array_equal(snap.score_quantile_, q)
        np.testing.assert_array_equal(snap.scores_, scores)
        assert not np.array_equal(f.score_quantile_, q)

    def test_update_shape_mismatch_raises(self):
        members, truths = _make_ensemble(2, 40, 3)
        f = EnsembleBatchPredictionIntervals(alpha=0.1).fit(members, truths)
        with pytest.raises(ValueError, match="shape"):
            f.update(np.zeros((2, 2, 3)), np.zeros((2, 2, 3)))


class TestShapes:
    @pytest.mark.parametrize("n_series", [1, 5])
    @pytest.mark.parametrize("horizon", [1, 12])
    def test_fit_and_interval_shapes(self, n_series, horizon):
        members, truths = _make_ensemble(n_series, 40, horizon)
        f = EnsembleBatchPredictionIntervals(alpha=0.1).fit(members, truths)
        assert isinstance(f, EnbPIForecaster)
        assert f.score_quantile_.shape == (n_series, horizon)
        assert f.out_of_bag_.shape == (n_series, 40, horizon, 8)
        test = _make_ensemble(n_series, 7, horizon, in_bag=0.0, seed=1)[0]
        iv = f.interval(test)
        assert iv.shape == (n_series, 7, horizon, 2)
        assert (iv[..., 0] <= iv[..., 1]).all()
        assert isinstance(f.calibration_, CalibrationResult)
        assert f.calibration_.diagnostics["n_bootstraps"] == 8

    def test_float32_preserved(self):
        members, truths = _make_ensemble(2, 40, 3)
        f = EnsembleBatchPredictionIntervals(alpha=0.1).fit(
            members.astype(np.float32), truths.astype(np.float32)
        )
        assert f.score_quantile_.dtype == np.float32
        test = _make_ensemble(2, 3, 3, in_bag=0.0, seed=1)[0].astype(np.float32)
        assert f.interval(test).dtype == np.float32

    def test_member_count_mismatch_raises(self):
        members, truths = _make_ensemble(2, 40, 3)
        f = EnsembleBatchPredictionIntervals(alpha=0.1).fit(members, truths)
        with pytest.raises(ValueError, match="members"):
            f.interval(np.zeros((2, 1, 3, 5)))

    def test_bad_ndim_and_mismatched_truths_raise(self):
        members, truths = _make_ensemble(2, 40, 3)
        with pytest.raises(ValueError, match="4-D"):
            EnsembleBatchPredictionIntervals(alpha=0.1).fit(members[..., None], truths)
        with pytest.raises(ValueError, match="must equal truths"):
            EnsembleBatchPredictionIntervals(alpha=0.1).fit(members, truths[:, :30])


class TestCoverage:
    def test_empirical_coverage_matches_alpha(self):
        # tol 0.03: the residuals are i.i.d., so the online coverage of the
        # sliding window concentrates around 1 - alpha.
        rng = np.random.default_rng(42)
        n_series, horizon, n_cal, n_test = 3, 2, 300, 400
        point = rng.normal(size=(n_series, n_cal + n_test, horizon))
        members = point[..., None] + 0.3 * rng.normal(size=(*point.shape, 10))
        truths = point + rng.normal(size=point.shape)
        cal = np.where(
            rng.random((n_series, n_cal, horizon, 10)) < 0.37, np.nan, members[:, :n_cal]
        )
        f = EnsembleBatchPredictionIntervals(alpha=0.1).fit(cal, truths[:, :n_cal])
        covered = []
        for t in range(n_cal, n_cal + n_test):
            step = members[:, t : t + 1]
            iv = f.interval(step)
            y = truths[:, t : t + 1]
            covered.append((y >= iv[..., 0]) & (y <= iv[..., 1]))
            f.update(step, y)
        assert abs(np.mean(covered) - 0.9) < 0.03


class TestDeterminism:
    def test_same_config_same_arrays_same_output(self):
        members, truths = _make_ensemble(3, 50, 4)
        test = _make_ensemble(3, 5, 4, in_bag=0.0, seed=9)[0]
        f1 = EnsembleBatchPredictionIntervals(alpha=0.1).fit(members, truths)
        f2 = EnsembleBatchPredictionIntervals(alpha=0.1).fit(members, truths)
        np.testing.assert_array_equal(f1.interval(test), f2.interval(test))

    def test_fit_leaves_the_method_untouched(self):
        members, truths = _make_ensemble(2, 40, 3)
        m = EnsembleBatchPredictionIntervals(alpha=0.1)
        before = m.model_dump()
        f = m.fit(members, truths)
        assert m.model_dump() == before
        assert f.method_ is not m


class TestNaNMasking:
    @pytest.mark.parametrize("aggregation", ["mean", "median"])
    def test_ragged_equals_per_series_dense_fit(self, aggregation):
        members, truths = _make_ensemble(2, 60, 3)
        members[1, :15] = np.nan  # series 1 starts late
        truths[1, :15] = np.nan
        test = _make_ensemble(2, 4, 3, in_bag=0.0, seed=7)[0]
        m = EnsembleBatchPredictionIntervals(alpha=0.1, aggregation=aggregation)
        ragged = m.fit(members, truths).interval(test)
        for s, start in ((0, 0), (1, 15)):
            dense = m.fit(members[s : s + 1, start:], truths[s : s + 1, start:])
            np.testing.assert_allclose(ragged[s : s + 1], dense.interval(test[s : s + 1]))

    def test_insufficient_series_named(self):
        members, truths = _make_ensemble(3, 30, 2)
        truths[2, :25] = np.nan
        with pytest.raises(InsufficientCalibrationSamples) as err:
            EnsembleBatchPredictionIntervals(alpha=0.1).fit(members, truths)
        assert err.value.series_indices == [2]
