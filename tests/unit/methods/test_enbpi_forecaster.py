"""Orchestration-layer plumbing tests for EnsembleBatchPredictionIntervals.

Statistical correctness lives in ``tests/unit/methods/test_enbpi.py``. These
tests check the forecaster surface: the ``SupportsBootstrap`` gate, the
calibrate loop over ``bootstrap_predict``, ``predict`` / ``update``, and a
coverage smoke test on an AR(1) stream.
"""

from __future__ import annotations

import numpy as np
import pytest

from conformalforecast.adapters.callable import CallableAdapter
from conformalforecast.base import CalibrationError, UnsupportedCapability
from conformalforecast.capabilities import SupportsBootstrap
from conformalforecast.methods.enbpi import EnbPIForecaster, EnsembleBatchPredictionIntervals


def _ar1_members(history, n_bootstraps, seed):  # type: ignore[no-untyped-def]
    """One-step AR(1) forecasts from least-squares fits on bootstrap resamples."""
    rng = np.random.default_rng(seed)
    lag, now = history[:, :-1], history[:, 1:]
    out = np.empty((history.shape[0], n_bootstraps, 1))
    for b in range(n_bootstraps):
        idx = rng.integers(0, lag.shape[1], size=lag.shape[1])
        x, y = lag[:, idx], now[:, idx]
        slope = (x * y).sum(axis=1) / (x * x).sum(axis=1)
        out[:, b, 0] = slope * history[:, -1]
    return out


def _adapter(n_series: int = 2, *, bootstrap: bool = True) -> CallableAdapter:
    return CallableAdapter(
        predict_fn=lambda h: 0.5 * h[:, -1:],
        horizon=1,
        n_series=n_series,
        bootstrap_fn=_ar1_members if bootstrap else None,
    )


def _ar1(n_series, length, phi=0.6, seed=0):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    y = np.zeros((n_series, length))
    for t in range(1, length):
        y[:, t] = phi * y[:, t - 1] + rng.normal(size=n_series)
    return y


def _rolling(y, start, stop):  # type: ignore[no-untyped-def]
    histories = [y[:, :t] for t in range(start, stop)]
    truths = y[:, start:stop][:, :, None]
    return histories, truths


class TestCapabilityGate:
    def test_contract_attributes(self) -> None:
        assert (SupportsBootstrap,) == EnsembleBatchPredictionIntervals.REQUIRED_CAPABILITIES

    def test_adapter_without_bootstrap_fn_is_rejected_by_calibrate(self) -> None:
        y = _ar1(2, 80)
        histories, truths = _rolling(y, 40, 70)
        with pytest.raises(UnsupportedCapability, match="SupportsBootstrap"):
            EnsembleBatchPredictionIntervals(alpha=0.1).calibrate(
                _adapter(bootstrap=False), histories, truths
            )

    def test_calibrate_cv_is_unavailable(self) -> None:
        with pytest.raises(UnsupportedCapability, match="calibrate"):
            EnsembleBatchPredictionIntervals(alpha=0.1).calibrate_cv(_adapter(), n_windows=20)

    def test_exogenous_features_are_refused(self) -> None:
        y = _ar1(2, 80)
        histories, truths = _rolling(y, 40, 70)
        with pytest.raises(NotImplementedError, match="ensemble"):
            EnsembleBatchPredictionIntervals(alpha=0.1).calibrate(
                _adapter(), histories, truths, X=np.zeros((2, 30, 1, 1))
            )


class TestCalibrateDispatch:
    def test_loop_path_asks_for_the_configured_ensemble(self) -> None:
        y = _ar1(2, 80)
        histories, truths = _rolling(y, 40, 70)
        adapter = _adapter()
        fitted = EnsembleBatchPredictionIntervals(alpha=0.1, n_bootstraps=7, seed=3).calibrate(
            adapter, histories, truths
        )
        assert isinstance(fitted, EnbPIForecaster)
        assert fitted.forecaster_ is adapter
        assert fitted.calibration_.diagnostics["path"] == "loop"
        assert fitted.calibration_.diagnostics["n_bootstraps"] == 7
        # The retained calibration forecasts are the ensemble aggregates.
        expected = np.stack(
            [_ar1_members(h, 7, 3).mean(axis=1) for h in histories], axis=1
        )  # (n_series, n_windows, horizon)
        np.testing.assert_allclose(fitted.predictions_calibration_, expected)

    def test_predict_after_bare_fit_raises(self) -> None:
        rng = np.random.default_rng(0)
        fitted = EnsembleBatchPredictionIntervals(alpha=0.1).fit(
            rng.normal(size=(2, 30, 1, 5)), rng.normal(size=(2, 30, 1))
        )
        with pytest.raises(CalibrationError, match="calibrate"):
            fitted.predict(np.zeros((2, 20)))


class TestPredictUpdate:
    def test_predict_reports_the_member_mean_as_the_point(self) -> None:
        y = _ar1(2, 90)
        histories, truths = _rolling(y, 40, 80)
        fitted = EnsembleBatchPredictionIntervals(alpha=0.1, n_bootstraps=6).calibrate(
            _adapter(), histories, truths
        )
        result = fitted.predict(y[:, :80])
        assert result.point.shape == (2, 1, 1)
        assert result.interval.shape == (2, 1, 1, 2)
        np.testing.assert_allclose(
            result.point[:, 0, :], _ar1_members(y[:, :80], 6, 0).mean(axis=1)
        )
        q = fitted.score_quantile_[:, None, :]
        np.testing.assert_allclose(result.interval[..., 0], result.point - q)
        np.testing.assert_allclose(result.interval[..., 1], result.point + q)

    def test_predict_with_exogenous_features_is_refused(self) -> None:
        y = _ar1(2, 80)
        histories, truths = _rolling(y, 40, 70)
        fitted = EnsembleBatchPredictionIntervals(alpha=0.1).calibrate(
            _adapter(), histories, truths
        )
        with pytest.raises(NotImplementedError, match="ensemble"):
            fitted.predict(y, X=np.zeros((2, 1, 1, 1)))

    def test_recalibrate_returns_a_new_object(self) -> None:
        y = _ar1(2, 120)
        histories, truths = _rolling(y, 40, 70)
        adapter = _adapter()
        fitted = EnsembleBatchPredictionIntervals(alpha=0.1).calibrate(adapter, histories, truths)
        th, tt = _rolling(y, 70, 110)
        again = fitted.recalibrate(th, tt)
        assert isinstance(again, EnbPIForecaster)
        assert again is not fitted
        assert again.forecaster_ is adapter
        assert again.calibration_.diagnostics["path"] == "recalibrate"
        assert again.scores_.shape == (2, 40, 1)


class TestCoverageSmoke:
    def test_online_coverage_on_an_ar1_stream(self) -> None:
        # tol 0.04 around 0.9: 4 series x 300 online steps, EnbPI's guarantee
        # being asymptotic.
        y = _ar1(4, 700, seed=11)
        histories, truths = _rolling(y, 200, 400)
        fitted = EnsembleBatchPredictionIntervals(alpha=0.1, n_bootstraps=10).calibrate(
            _adapter(n_series=4), histories, truths
        )
        covered = []
        for t in range(400, 700):
            result = fitted.predict(y[:, :t])
            lo, hi = result.interval[..., 0], result.interval[..., 1]
            truth = y[:, t : t + 1][:, :, None]
            covered.append((truth >= lo) & (truth <= hi))
            fitted.update(result.point, truth)
        assert abs(np.mean(covered) - 0.9) < 0.04


class TestEvaluateCalibration:
    def test_evaluate_calibration_runs(self) -> None:
        from conformalforecast.diagnostics import evaluate_calibration

        y = _ar1(2, 80)
        histories, truths = _rolling(y, 40, 70)
        fitted = EnsembleBatchPredictionIntervals(alpha=0.1).calibrate(
            _adapter(), histories, truths
        )
        report = evaluate_calibration(fitted)
        assert report is not None
