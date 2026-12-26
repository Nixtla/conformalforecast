"""Ensemble batch prediction intervals (EnbPI) for time series (Xu & Xie 2021)."""

from __future__ import annotations

import warnings
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from .._quantiles import conformal_quantile
from ..base import (
    CalibrationResult,
    Exog,
    Forecast,
    Interval,
    ScoreFunction,
    as_forecast,
)
from ..capabilities import SupportsBootstrap
from ..nonconformity.absolute import AbsoluteResidual
from .base import ConformalForecaster, ConformalMethod


def _as_ensemble(arr: object, name: str) -> NDArray[np.floating]:
    """
    Coerce an ensemble cube, or a 3-D point forecast as a one-member ensemble.

    Parameters
    ----------
    arr : array-like
        Shape ``(n_series, n_windows | n_samples, horizon, n_bootstraps)``, or
        ``(n_series, n_windows | n_samples, horizon)``.
    name : str
        Argument name, used in the error message.

    Returns
    -------
    NDArray, shape (n_series, n_windows | n_samples, horizon, n_bootstraps)
        ``float32`` stays ``float32``; non-float dtypes become ``float64``.

    Raises
    ------
    ValueError
        If the array is neither 3-D nor 4-D.
    """
    out = np.asarray(arr)
    if not np.issubdtype(out.dtype, np.floating):
        out = out.astype(np.float64)
    if out.ndim == 3:
        return out[..., np.newaxis]
    if out.ndim != 4:
        raise ValueError(
            f"{name} must be 4-D (n_series, n_windows | n_samples, horizon, "
            f"n_bootstraps) or 3-D (n_series, n_windows | n_samples, horizon), "
            f"got shape {out.shape}"
        )
    return out


def _aggregate(values: NDArray[np.floating], how: str, axis: int = -1) -> NDArray[np.floating]:
    """NaN-ignoring mean or median along ``axis``; an all-NaN slice gives NaN."""
    with warnings.catch_warnings():
        # An all-NaN slice is a window no member can speak for: NaN, silently.
        warnings.simplefilter("ignore", RuntimeWarning)
        if how == "median":
            result: NDArray[np.floating] = np.nanmedian(values, axis=axis)
        else:
            result = np.nanmean(values, axis=axis)
    return result


class EnsembleBatchPredictionIntervals(ConformalMethod["EnbPIForecaster"]):
    """
    Ensemble batch prediction intervals (EnbPI) on panel time series.

    The point forecast is an aggregate of ``n_bootstraps`` models, each trained
    on a bootstrap resample of the training data. Each calibration window is
    scored against the **leave-one-out** aggregate -- the members whose
    resample did not contain that window -- so no data is held out from
    training, and the interval is the aggregate forecast plus or minus the
    conformal quantile of the most recent residuals. Online, ``update`` feeds
    new residuals back in batches of ``batch_size``, dropping as many of the
    oldest, without refitting any model (Xu & Xie 2021, Algorithm 1).

    See :class:`~conformalforecast.methods.base.ConformalMethod` for the
    calibrate/predict/update lifecycle. ``fit`` returns an
    :class:`EnbPIForecaster`, whose ``update`` slides the residual window in
    place.

    **The ensemble cube.** ``fit`` and ``interval`` take predictions of shape
    ``(n_series, n_windows | n_samples, horizon, n_bootstraps)``, one slice per
    member, the way CQR takes a quantile cube. At calibration, a NaN member
    marks one whose resample *contained* that window: it is left out of that
    window's leave-one-out aggregate. A 3-D array is accepted as a one-member
    ensemble (an already-aggregated forecast), which is what an embedding
    library's cross-validation arrays are.

    The forecaster surface needs an adapter implementing
    :class:`~conformalforecast.capabilities.SupportsBootstrap` -- for instance
    a :class:`~conformalforecast.adapters.CallableAdapter` given a
    ``bootstrap_fn``. ``calibrate`` asks it for ``n_bootstraps`` members per
    calibration history, and ``predict`` for the members' forecasts of the next
    window. ``calibrate_cv`` is not available: no cross-validation path
    produces a bootstrap ensemble.

    Parameters
    ----------
    alpha : float
        Miscoverage level in (0, 1). Target coverage is ``1 - alpha``.
    n_bootstraps : int, default 20
        Ensemble size requested from the adapter by the forecaster surface.
        The array surface reads it off the cube instead.
    aggregation : {"mean", "median"}, default "mean"
        The aggregation function ``phi`` applied to the members, both for each
        window's leave-one-out forecast and, at prediction time, over those
        leave-one-out forecasts.
    batch_size : int, default 1
        ``s`` in Xu & Xie: how many realized residuals ``update`` collects
        before it slides the window.
    seed : int, default 0
        Forwarded to ``bootstrap_predict`` so the resamples are reproducible.
    score : ScoreFunction or None, default None
        Defaults to :class:`AbsoluteResidual`. Must be an
        :class:`AbsoluteResidual`: the interval is ``center +/- quantile``.

    Notes
    -----
    **The center.** At prediction time the center is the aggregate, over the
    calibration windows, of each window's leave-one-out forecast at the new
    point (Xu & Xie's ``f_{-t}``, as in the journal version of the paper and
    in MAPIE and puncc). When no member is left out of any window -- every
    member is out-of-sample for every calibration window, as with forecasts
    from rolling histories -- this is simply the aggregate of the members.

    **The width.** The interval half-width is the ``ceil((1 - alpha)(n + 1))``-th
    smallest of the ``n`` residuals in the window, the conformal order
    statistic every split method here uses. The window keeps the length the
    calibration set had.

    **Validity.** EnbPI's coverage guarantee is approximate: Xu & Xie bound
    the coverage gap under strongly mixing residuals and a consistent
    ensemble, not in finite samples. Measure it with
    :func:`~conformalforecast.diagnostics.evaluate`.

    References
    ----------
    Xu, C., & Xie, Y. (2021). Conformal prediction interval for dynamic
    time-series. ICML 2021, PMLR 139, 11559-11569.
    """

    REQUIRED_CAPABILITIES: ClassVar[tuple[type, ...]] = (SupportsBootstrap,)
    CONSUMES_ENSEMBLE: ClassVar[bool] = True
    SCORE_TYPE: ClassVar[type[ScoreFunction]] = AbsoluteResidual
    IS_ONLINE: ClassVar[bool] = True

    n_bootstraps: int = Field(
        default=20,
        ge=1,
        description=(
            "Number of bootstrap models the forecaster surface asks the adapter "
            "for, per calibration window and per prediction. Xu & Xie find 20 "
            "to 30 enough; more members give a steadier center and narrower, "
            "more stable intervals at the cost of that many forecasts per call. "
            "The array surface ignores it and reads the ensemble size off the "
            "cube it is given."
        ),
    )
    aggregation: Literal["mean", "median"] = Field(
        default="mean",
        description=(
            "How member forecasts are combined, both into each calibration "
            "window's leave-one-out forecast and into the prediction-time "
            "center. 'mean' lowers the mean squared error of the center; "
            "'median' is less sensitive to one wild member."
        ),
    )
    batch_size: int = Field(
        default=1,
        ge=1,
        description=(
            "How many realized residuals update() collects before feeding them "
            "into the residual window, dropping as many of the oldest. 1 "
            "adapts the width at every step; a larger value matches data that "
            "arrive in batches, and leaves the width unchanged in between."
        ),
    )

    def _default_score(self) -> ScoreFunction:
        return AbsoluteResidual()

    def _ensemble_size(self) -> int:
        return self.n_bootstraps

    def _aggregate_members(self, ensemble: NDArray[np.floating]) -> NDArray[np.floating]:
        return _aggregate(_as_ensemble(ensemble, "ensemble"), self.aggregation)

    def fit(
        self,
        predictions: Forecast,
        truths: Forecast,
        *,
        X: Exog | None = None,
    ) -> EnbPIForecaster:
        """
        Score each calibration window against its leave-one-out ensemble forecast.

        Parameters
        ----------
        predictions : NDArray, shape (n_series, n_windows, horizon, n_bootstraps)
            Member forecasts per calibration window. NaN marks a member whose
            bootstrap resample contained that window, or a window that does
            not exist for a series. A 3-D array of shape
            ``(n_series, n_windows, horizon)`` is a one-member ensemble.
        truths : Forecast, shape (n_series, n_windows, horizon)
        X : Exog or None
            Ignored by this method.

        Returns
        -------
        EnbPIForecaster
            ``calibration_.diagnostics`` carries ``"score_quantile"``,
            ``"n_bootstraps"``, ``"aggregation"`` and ``"batch_size"``.

        Raises
        ------
        ValueError
            If ``predictions`` is neither 3-D nor 4-D, or its leading three
            axes do not match ``truths``.
        InsufficientCalibrationSamples
            If any series has fewer than ``ceil(1 / alpha)`` scored windows. A
            window every member trained on has no leave-one-out forecast and
            is not scored.
        """
        ensemble = _as_ensemble(predictions, "predictions")
        obs = as_forecast(truths, "truths")
        if ensemble.shape[:3] != obs.shape:
            raise ValueError(
                f"predictions.shape[:3] {ensemble.shape[:3]} must equal truths shape {obs.shape}"
            )
        loo = _aggregate(ensemble, self.aggregation)  # (n_series, n_windows, horizon)
        score_fn = self._bind_score()
        score_fn.fit(loo, obs)
        scores = score_fn.score(loo, obs)  # NaN propagates
        score_quantile = conformal_quantile(scores, self.alpha)

        # Members out of bag for each scored window: the leave-one-out sets the
        # prediction-time center aggregates over.
        out_of_bag = ~np.isnan(ensemble) & ~np.isnan(scores)[..., np.newaxis]
        n_calibration_samples = np.sum(~np.isnan(scores), axis=1).min(axis=1)
        n_series, _, horizon = scores.shape
        return EnbPIForecaster(
            method_=self._snapshot(),
            score_fn_=score_fn,
            n_calibration_samples_=n_calibration_samples,
            calibration_=CalibrationResult(
                n_calibration_samples=n_calibration_samples.copy(),
                diagnostics={
                    "score_quantile": score_quantile.copy(),
                    "n_bootstraps": int(ensemble.shape[-1]),
                    "aggregation": self.aggregation,
                    "batch_size": self.batch_size,
                },
            ),
            score_quantile_=score_quantile,
            scores_=scores,
            pending_scores_=np.empty((n_series, 0, horizon), dtype=scores.dtype),
            out_of_bag_=out_of_bag,
            n_observations_=scores.shape[1],
        )


class EnbPIForecaster(ConformalForecaster):
    """
    A fitted :class:`EnsembleBatchPredictionIntervals`. ``update`` mutates it in place.

    Attributes
    ----------
    method_ : EnsembleBatchPredictionIntervals
    score_quantile_ : NDArray, shape (n_series, horizon)
        The current interval half-width per ``(series, horizon)`` cell.
    scores_ : NDArray, shape (n_series, n_windows, horizon)
        The residual window, oldest first. Its length stays the calibration
        set's: each batch ``update`` feeds in drops as many of the oldest.
    pending_scores_ : NDArray, shape (n_series, k, horizon)
        Residuals collected by ``update`` since the last batch, ``k < batch_size``.
    out_of_bag_ : NDArray[bool], shape (n_series, n_windows, horizon, n_bootstraps)
        ``True`` where a member is out of bag for a scored calibration window;
        fixed at fit.
    n_observations_ : int
        Number of windows seen so far (grows by one per :meth:`update`).
    """

    method_: EnsembleBatchPredictionIntervals
    score_quantile_: NDArray[np.floating]
    scores_: NDArray[np.floating]
    pending_scores_: NDArray[np.floating]
    out_of_bag_: NDArray[np.bool_]
    n_observations_: int

    def _center(self, predictions: NDArray[np.floating]) -> NDArray[np.floating]:
        """
        The interval center for new predictions.

        Parameters
        ----------
        predictions : NDArray
            An ensemble cube, shape ``(n_series, n_samples, horizon,
            n_bootstraps)``, or an already-aggregated forecast, shape
            ``(n_series, n_samples, horizon)``, used as is.

        Returns
        -------
        NDArray, shape (n_series, n_samples, horizon)

        Raises
        ------
        ValueError
            If the shape does not match the fitted state.
        """
        arr = np.asarray(predictions)
        n_series, _, horizon, n_members = self.out_of_bag_.shape
        if arr.ndim == 3:
            center = as_forecast(arr, "predictions")
        else:
            ensemble = _as_ensemble(arr, "predictions")
            if ensemble.shape[-1] != n_members:
                raise ValueError(
                    f"predictions carry {ensemble.shape[-1]} members but the method was "
                    f"fitted on {n_members}"
                )
            center = self._loo_center(ensemble)
        if (center.shape[0], center.shape[2]) != (n_series, horizon):
            raise ValueError(
                f"predictions shape (n_series, horizon) = {(center.shape[0], center.shape[2])} "
                f"does not match fitted state shape {(n_series, horizon)}"
            )
        return center

    def _loo_center(self, ensemble: NDArray[np.floating]) -> NDArray[np.floating]:
        """Aggregate, over the scored windows, each window's leave-one-out forecast."""
        dtype = ensemble.dtype
        oob = self.out_of_bag_
        if ensemble.shape[0] != oob.shape[0] or ensemble.shape[2] != oob.shape[2]:
            raise ValueError(
                f"predictions shape (n_series, horizon) = "
                f"{(ensemble.shape[0], ensemble.shape[2])} does not match fitted state "
                f"shape {(oob.shape[0], oob.shape[2])}"
            )
        scored = np.any(oob, axis=-1)  # (n_series, n_windows, horizon)
        # Windows whose leave-one-out set is the whole ensemble agree with each
        # other; when every scored window does, the center is the plain aggregate.
        if np.array_equal(oob.all(axis=-1), scored):
            return _aggregate(ensemble, self.method_.aggregation).astype(dtype, copy=False)
        if self.method_.aggregation == "mean":
            # mean_i mean_{b in OOB(i)} f_b = sum_b f_b * mean_i(1{b in OOB(i)} / |OOB(i)|)
            k = oob.astype(np.float64)
            with np.errstate(invalid="ignore", divide="ignore"):
                share = np.where(scored[..., None], k / k.sum(axis=-1, keepdims=True), 0.0)
            weights = share.sum(axis=1) / scored.sum(axis=1)[..., None]  # (n_series, horizon, B)
            center: NDArray[np.floating] = np.einsum(
                "snhb,shb->snh", ensemble.astype(np.float64), weights
            )
            return center.astype(dtype, copy=False)
        # median: (n_series, n_samples, horizon, n_windows, n_bootstraps)
        mask = np.transpose(oob, (0, 2, 1, 3))[:, np.newaxis, :, :, :]
        values = np.where(mask, ensemble[:, :, :, np.newaxis, :], np.nan)
        loo = _aggregate(values, "median")  # (n_series, n_samples, horizon, n_windows)
        return _aggregate(loo, "median").astype(dtype, copy=False)

    def _ensemble_point(self, ensemble: NDArray[np.floating]) -> Forecast:
        return self._center(ensemble)

    def interval(
        self,
        predictions: Forecast,
        *,
        X: Exog | None = None,
    ) -> Interval:
        """
        Center new predictions and apply the current half-width.

        Parameters
        ----------
        predictions : NDArray, shape (n_series, n_samples, horizon, n_bootstraps)
            Member forecasts for the new points. A 3-D array of shape
            ``(n_series, n_samples, horizon)`` is taken as the center itself
            (e.g. the ``point`` of a previous prediction).
        X : Exog or None
            Ignored by this method.

        Returns
        -------
        Interval, shape (n_series, n_samples, horizon, 2)

        Raises
        ------
        ValueError
            If the shape does not match the fitted state.
        """
        center = self._center(np.asarray(predictions))
        result: Interval = self.score_fn_.invert(center, self.score_quantile_)
        return result

    def _update(
        self,
        prediction: Forecast,
        truth: Forecast,
        *,
        X: Exog | None = None,
    ) -> None:
        """
        Collect one realized residual; slide the window once a batch is full.

        Parameters
        ----------
        prediction : NDArray, shape (n_series, 1, horizon)
            The center that was predicted (``PredictionResult.point``), or the
            members' forecasts, shape ``(n_series, 1, horizon, n_bootstraps)``.
        truth : Forecast, shape (n_series, 1, horizon)
        X : Exog or None
            Ignored by this method.

        Raises
        ------
        ValueError
            If the shapes do not match the fitted state.
        """
        center = self._center(np.asarray(prediction))
        t = as_forecast(truth, "truth")
        n_series, _, horizon = self.scores_.shape
        expected = (n_series, 1, horizon)
        if center.shape != expected or t.shape != expected:
            raise ValueError(
                f"prediction and truth must have shape {expected}, got {center.shape} and {t.shape}"
            )
        new_score = self.score_fn_.score(center, t).astype(self.scores_.dtype, copy=False)
        self.pending_scores_ = np.concatenate([self.pending_scores_, new_score], axis=1)
        self.n_observations_ += 1
        batch = self.method_.batch_size
        if self.pending_scores_.shape[1] < batch:
            return
        window = self.scores_.shape[1]
        combined = np.concatenate([self.scores_, self.pending_scores_], axis=1)
        self.scores_ = combined[:, -window:]
        self.pending_scores_ = self.pending_scores_[:, :0]
        self.score_quantile_ = conformal_quantile(self.scores_, self.method_.alpha)
