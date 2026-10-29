"""The in-memory panel handed from the data layer to the models (SPEC 3.3)."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class PanelArrays(NamedTuple):
    """Aligned daily arrays in percent per day, float64.

    dates: (T,) datetime64[D]; F: (T, n_factors); Y: (T, n_assets) excess returns;
    test_mask: (T,) bool, True on test days (all after the train days).
    """

    dates: np.ndarray
    F: np.ndarray
    Y: np.ndarray
    test_mask: np.ndarray
    factor_names: tuple[str, ...]
    tickers: tuple[str, ...]

    @property
    def T(self) -> int:
        return int(self.F.shape[0])

    @property
    def n_train(self) -> int:
        return int((~self.test_mask).sum())

    def head(self, n: int) -> PanelArrays:
        """The first n days as a panel of their own. Fits do not need it: they take the full
        arrays and a day mask (SPEC 6.4); tests use it to compare the two (T28)."""
        return PanelArrays(
            self.dates[:n], self.F[:n], self.Y[:n], self.test_mask[:n],
            self.factor_names, self.tickers,
        )  # fmt: skip
