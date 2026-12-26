"""Abstract base class for all trading strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd


class BaseStrategy(ABC):
    """Base interface for trading strategies.

    Strategies receive a DataFrame (optionally with indicator columns) and
    produce a ``signal`` column containing only ``1``, ``-1``, or ``0``.
    ``1`` selects long and ``-1`` selects short; ``-1`` is never a sell-only
    instruction to close a long position.

    In ``mode="signal"``, each row specifies a position state: ``1`` long,
    ``-1`` short, ``0`` flat. Repeat the state while it should persist;
    a one-row entry pulse followed by zero exits on the next signal change.
    ``signal_as_position`` has no effect in this mode.

    In ``mode="volume"``, nonzero signals select the position direction.
    Zero closes an existing position when ``signal_as_position=True``;
    with the default ``False``, zero prevents new entries but retains an
    existing position. An opposite nonzero signal closes and reverses it.

    Both modes shift signals by one bar. Signal-driven entries and exits use
    the following bar's open, falling back to close when open is absent.
    Stop-loss and take-profit rules are separate from these signal changes.
    The engine closes remaining positions at the final close with exit costs.
    See the configuration contract for final-cash and failure semantics.
    """

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate trading signals.

        Args:
            df: OHLCV DataFrame (may already contain indicator columns).

        Returns:
            A separate DataFrame with all input rows in their original order,
            identical index and unchanged timestamp/OHLCV columns, plus a
            ``signal`` column. Every signal must be a finite real -1, 0 or 1;
            warm-up rows use zero, never missing values or dropped rows.
            Do not mutate the input. Indicator columns may contain warm-up NaNs.
        """
        ...

    def fit(self, df: pd.DataFrame) -> None:  # noqa: B027
        """Fit/optimize the strategy on training data.

        Default implementation is a no-op. Override in subclasses
        that support parameter optimization or model training.

        Args:
            df: Training OHLCV DataFrame.
        """

    @abstractmethod
    def get_parameters(self) -> dict[str, Any]:
        """Return strategy parameter dictionary.

        Returns:
            Dictionary of parameter names to values.
        """
        ...

    def rolling_trace(self) -> dict[str, Any] | None:
        """Describe how a rolling schedule produced these signals, if it did.

        Returns:
            A diagnostic record for this scored frame after ``generate_signals``,
            or ``None`` without a rolling schedule. Generated strategies must
            return ``None`` or a JSON object with string keys and JSON-compatible
            values. Use only finite numbers. Unsupported values can fail in the
            worker. A trace can pass standalone JSON checks but fail at the
            publisher's nesting depth. The publisher records
            ``rolling_trace_omitted`` for a failed trace encoding or readback.
            When building signal cases with captured market bars,
            omitting a declared trace or saving one without usable model
            evidence makes cases unavailable with ``missing_model_evidence``.
            See ``get_strategy_contract(section="runtime")`` for roll fields and
            window requirements. Never search over this evidence as a parameter.
        """
        return None
