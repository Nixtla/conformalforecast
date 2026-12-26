"""Adapter that wraps a plain callable into a ForecasterAdapter."""

from __future__ import annotations

import inspect
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from ..base import Forecast, ForecasterAdapter, Series, UnsupportedCapability
from ..capabilities import SupportsBootstrap


class CallableAdapter(ForecasterAdapter, SupportsBootstrap):
    """
    Wrap a user-supplied function into a :class:`ForecasterAdapter`.

    The callable must accept a history array and return a point forecast.
    The callable has no concept of refit or quantiles. A second, optional
    callable supplies a bootstrap ensemble, which is what
    :class:`~conformalforecast.methods.enbpi.EnsembleBatchPredictionIntervals`
    needs; :meth:`supports` reports :class:`SupportsBootstrap` only when it is
    given.

    Parameters
    ----------
    predict_fn : callable
        ``fn(history) -> forecast`` where *history* has shape
        ``(n_series, T)`` and the return value has shape
        ``(n_series, horizon)``. May optionally accept an ``X`` keyword to
        receive exogenous features; see :meth:`predict`.
    horizon : int
        Number of steps to forecast.
    n_series : int
        Number of series in the panel.
    bootstrap_fn : callable or None, default None
        ``fn(history, n_bootstraps, seed) -> members`` returning shape
        ``(n_series, n_bootstraps, horizon)``: the forecasts of
        ``n_bootstraps`` models trained on bootstrap resamples of the
        training data. See :meth:`bootstrap_predict`.

    Notes
    -----
    ``predict_fn`` and ``bootstrap_fn`` are hidden from
    ``model_json_schema()``: pydantic cannot render a JsonSchema for a
    callable, and no schema-filled call could supply a Python function anyway
    -- it has to be passed programmatically. For the same reason this adapter
    does not round-trip through ``model_validate(model_dump())``.
    """

    predict_fn: SkipJsonSchema[Callable[..., NDArray[np.floating]]] = Field(
        description=(
            "Called as predict_fn(history) -> (n_series, horizon), where history "
            "has shape (n_series, T). May accept an X keyword to receive "
            "exogenous features of shape (n_series, 1, horizon, n_features). "
            "The simplest adapter and the test workhorse."
        ),
    )
    bootstrap_fn: SkipJsonSchema[Callable[..., NDArray[np.floating]] | None] = Field(
        default=None,
        description=(
            "Optional. Called as bootstrap_fn(history, n_bootstraps, seed) -> "
            "(n_series, n_bootstraps, horizon): the forecasts of n_bootstraps "
            "models trained on bootstrap resamples of the training data. A "
            "member whose resample contained the predicted window returns NaN "
            "there. Enables SupportsBootstrap, which EnbPI requires."
        ),
    )

    def supports(self, capability: type) -> bool:
        """
        Return True if this adapter provides ``capability``.

        :class:`SupportsBootstrap` is provided only when ``bootstrap_fn`` is
        set; every other capability is the default ``isinstance`` check.

        Parameters
        ----------
        capability : type

        Returns
        -------
        bool
        """
        if capability is SupportsBootstrap:
            return self.bootstrap_fn is not None
        return super().supports(capability)

    def bootstrap_predict(
        self,
        history: Series,
        n_bootstraps: int,
        seed: int = 0,
    ) -> Forecast:
        """
        Forecast with each member of a bootstrap ensemble by calling ``bootstrap_fn``.

        Parameters
        ----------
        history : Series, shape (n_series, T)
        n_bootstraps : int
        seed : int, default 0
            Forwarded to ``bootstrap_fn``, which should use it to draw its
            resamples reproducibly.

        Returns
        -------
        Forecast, shape (n_series, n_bootstraps, horizon)
            NaN marks a member whose bootstrap resample contained the
            predicted window.

        Raises
        ------
        UnsupportedCapability
            If no ``bootstrap_fn`` was given.
        ValueError
            If ``history`` is invalid or the callable returns an unexpected
            shape.
        """
        if self.bootstrap_fn is None:
            raise UnsupportedCapability(
                "CallableAdapter.bootstrap_predict needs a bootstrap_fn; construct the "
                "adapter with bootstrap_fn=..."
            )
        history = self._validate_history(history)
        raw = np.asarray(self.bootstrap_fn(history, n_bootstraps, seed), dtype=np.float64)
        expected = (self.n_series, n_bootstraps, self.horizon)
        if raw.shape != expected:
            raise ValueError(f"bootstrap_fn must return shape {expected}, got {raw.shape}")
        return raw

    def predict(self, history: Series, *, X: Forecast | None = None) -> Forecast:
        """
        Produce a point forecast by calling the wrapped function.

        If the wrapped callable accepts an ``X`` keyword, the exogenous array
        is forwarded to it; otherwise ``X`` is ignored.

        Parameters
        ----------
        history : Series, shape (n_series, T)
        X : NDArray or None, shape (n_series, 1, horizon, n_features)

        Returns
        -------
        Forecast, shape (n_series, 1, horizon)

        Raises
        ------
        ValueError
            If ``history`` is not 2-D, has the wrong leading axis, contains
            NaN, or if the callable returns an unexpected shape.
        """
        history = self._validate_history(history)

        if X is not None and "X" in inspect.signature(self.predict_fn).parameters:
            raw = self.predict_fn(history, X=X)
        else:
            raw = self.predict_fn(history)
        raw = np.asarray(raw, dtype=np.float64)

        if raw.shape != (self.n_series, self.horizon):
            raise ValueError(
                f"predict_fn must return shape ({self.n_series}, {self.horizon}), got {raw.shape}"
            )

        # (n_series, horizon) -> (n_series, 1, horizon)
        return raw[:, np.newaxis, :]
