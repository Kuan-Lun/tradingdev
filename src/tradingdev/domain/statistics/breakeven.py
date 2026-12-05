"""Break-even win rate and turnover cost computed only from trade records.

A strategy whose trades either win an average ``W`` or lose an average ``L``
breaks even when ``p * W = (1 - p) * L``, that is at the win rate
``p* = 1 / (1 + W / L) = L / (W + L)``. Comparing ``p*`` with the realized
win rate shows how much room the strategy has before its payoff profile
stops paying.

Conventions:

* A trade wins when its ``net_pnl`` is above zero and loses when it is below
  zero.
* Break-even trades contribute nothing to the expectancy, so the realized
  win rate compared with ``p*`` is measured over decisive trades only
  (``wins / (wins + losses)``). When both wins and losses are present, this
  denominator makes a positive win-rate edge equivalent to positive total
  ``net_pnl`` in exact arithmetic. Without either group the edge is ``None``.
  Floating-point rounding or overflow can break the equivalence.
* Traded notional counts both legs of a round trip: the entry notional
  ``size_quote`` plus the exit notional ``size_quote * exit_price /
  entry_price``.
* A trade with ``status == "open"`` (still held at the last bar) counts
  only its entry leg. Its ``exit_price`` is a mark price, not a fill, so
  counting an exit would add turnover that never happened. It stays in the
  sample rather than being excluded: the entry was executed and paid its
  costs, so dropping it would understate turnover and cost, and the
  engines' ``total_volume`` likewise counts only the executed orders. Its
  ``net_pnl`` is marked to market and already in the equity curve, so it
  still counts as a win or loss, keeping the trades' total ``net_pnl``
  equal to the run's P&L. The engines' ``total_trades`` and ``win_rate``
  count closed trades only, so with an open trade at the end the counts
  and win rate here differ from theirs. Every record must explicitly state
  whether it is ``"closed"`` or ``"open"``.
* Costs are the sum of the trades' ``fee`` fields. Figures are only as
  complete as those records: an engine that folds costs into ``net_pnl``
  without reporting them in ``fee`` understates the cost here.
* Structurally undefined figures (no wins, no losses, no notional, no capital
  basis) are ``None`` rather than invented zeros. Finite inputs do not ensure
  finite aggregates or ratios: intermediate sums can overflow, and subsequent
  arithmetic can produce infinities or NaN. Formulas and reconciliation
  statements describe exact arithmetic and are subject to these limitations.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from datetime import date
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from tradingdev.domain.statistics._validation import is_real

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

DAYS_PER_YEAR = 365.25


@dataclass(frozen=True)
class BreakevenSummary:
    """Payoff profile, break-even win rate, and turnover cost of one run.

    Attributes:
        total_trades: Number of trade records.
        winning_trades: Trades with positive ``net_pnl``.
        losing_trades: Trades with negative ``net_pnl``.
        avg_win: Mean ``net_pnl`` of winning trades.
        avg_loss: Mean absolute ``net_pnl`` of losing trades.
        payoff_ratio: ``avg_win / avg_loss`` (``W / L``).
        breakeven_win_rate: ``1 / (1 + W / L)``, the decisive win rate at
            which the expectancy is zero.
        win_rate: Realized ``winning_trades / (winning_trades +
            losing_trades)``.
        win_rate_edge: ``win_rate - breakeven_win_rate``; positive means the
            strategy wins more often than its payoff profile requires.
        years: Length of the evaluation period in years of 365.25 days.
        traded_notional: Entry plus exit notional summed over all trades;
            open trades contribute their entry notional only.
        annual_traded_notional: ``traded_notional / years``.
        annual_turnover: ``annual_traded_notional / capital``; ``None``
            without a capital basis.
        total_cost: Sum of the trades' ``fee`` fields.
        annual_cost: ``total_cost / years``.
        cost_per_turnover: ``total_cost / traded_notional``, the cost paid
            per unit of notional traded.
        annual_cost_drag: ``annual_cost / capital``, equal to
            ``annual_turnover * cost_per_turnover`` when a capital basis
            is supplied and traded notional is positive. With no trades
            and a capital basis, the drag is zero but cost per turnover
            is undefined.
    """

    total_trades: int
    winning_trades: int
    losing_trades: int
    avg_win: float | None
    avg_loss: float | None
    payoff_ratio: float | None
    breakeven_win_rate: float | None
    win_rate: float | None
    win_rate_edge: float | None
    years: float
    traded_notional: float
    annual_traded_notional: float
    annual_turnover: float | None
    total_cost: float
    annual_cost: float
    cost_per_turnover: float | None
    annual_cost_drag: float | None


def summarize_breakeven(
    trades: Sequence[Mapping[str, object]],
    *,
    start: object,
    end: object,
    capital: float | None = None,
) -> BreakevenSummary:
    """Compute the break-even win rate and turnover cost of a run's trades.

    Trade records carry no timestamps, so the evaluation period is passed
    explicitly, typically the first and last bar of the run.

    Args:
        trades: Trade records, each with numeric ``net_pnl``, ``size_quote``,
            ``entry_price``, ``exit_price``, and ``fee``, and a required
            ``status`` of ``"closed"`` or ``"open"``.
        start: Start of the evaluation period, as a timestamp, datetime or
            date string; naive values are UTC.
        end: End of the evaluation period, like ``start``.
        capital: Capital basis for turnover, such as the initial cash.
            ``None`` (as in fixed-notional volume runs) leaves the
            capital-relative figures undefined.

    Raises:
        ValueError: If ``start`` or ``end`` is missing (``None``, NaN, or
            ``NaT``) or not a timestamp, datetime or date string, ``end``
            is not after ``start``, ``capital`` is not a positive number,
            or a trade lacks a required finite field, has a negative size
            or fee, has a non-positive entry or a negative
            exit price, or has a missing ``status`` or one other than
            ``"closed"`` or ``"open"``.
    """
    years = _years_between(start, end)
    if capital is not None and not (
        is_real(capital) and math.isfinite(capital) and capital > 0
    ):
        raise ValueError(f"capital must be a positive, finite number, got {capital!r}")

    pnls: list[float] = []
    traded_notional = 0.0
    total_cost = 0.0
    for position, trade in enumerate(trades):
        pnls.append(_real_field(trade, "net_pnl", position))
        size = _real_field(trade, "size_quote", position)
        entry_price = _real_field(trade, "entry_price", position)
        exit_price = _real_field(trade, "exit_price", position)
        fee = _real_field(trade, "fee", position)
        if size < 0:
            raise ValueError(f"trade {position} has a negative size_quote")
        if entry_price <= 0 or exit_price < 0:
            raise ValueError(f"trade {position} has an invalid entry or exit price")
        if fee < 0:
            raise ValueError(f"trade {position} has a negative fee")
        exit_leg = 0.0 if _is_open(trade, position) else exit_price / entry_price
        traded_notional += size * (1.0 + exit_leg)
        total_cost += fee

    wins = [p for p in pnls if p > 0]
    losses = [-p for p in pnls if p < 0]
    avg_win = sum(wins) / len(wins) if wins else None
    avg_loss = sum(losses) / len(losses) if losses else None
    payoff_ratio = (
        avg_win / avg_loss if avg_win is not None and avg_loss is not None else None
    )
    breakeven_win_rate = (
        1.0 / (1.0 + payoff_ratio) if payoff_ratio is not None else None
    )
    decisive = len(wins) + len(losses)
    win_rate = len(wins) / decisive if decisive else None

    annual_traded_notional = traded_notional / years
    annual_cost = total_cost / years
    return BreakevenSummary(
        total_trades=len(pnls),
        winning_trades=len(wins),
        losing_trades=len(losses),
        avg_win=avg_win,
        avg_loss=avg_loss,
        payoff_ratio=payoff_ratio,
        breakeven_win_rate=breakeven_win_rate,
        win_rate=win_rate,
        win_rate_edge=(
            win_rate - breakeven_win_rate
            if win_rate is not None and breakeven_win_rate is not None
            else None
        ),
        years=years,
        traded_notional=traded_notional,
        annual_traded_notional=annual_traded_notional,
        annual_turnover=(
            annual_traded_notional / capital if capital is not None else None
        ),
        total_cost=total_cost,
        annual_cost=annual_cost,
        cost_per_turnover=(
            total_cost / traded_notional if traded_notional > 0 else None
        ),
        annual_cost_drag=annual_cost / capital if capital is not None else None,
    )


def _years_between(start: object, end: object) -> float:
    first = _utc_timestamp(start, "start")
    last = _utc_timestamp(end, "end")
    if last <= first:
        raise ValueError("end must be after start")
    elapsed_ns = _epoch_nanoseconds(last) - _epoch_nanoseconds(first)
    return elapsed_ns / pd.Timedelta(days=DAYS_PER_YEAR).value


def _epoch_nanoseconds(timestamp: pd.Timestamp) -> int:
    # A valid pair of endpoints can span more nanoseconds than int64 holds.
    ticks = int(timestamp.asm8.view("i8"))
    return ticks * pd.Timedelta(1, unit=timestamp.unit).value


def _utc_timestamp(value: object, label: str) -> pd.Timestamp:
    # None, NaN and NaT are missing dates. NaT compares False with
    # everything, so it would slip past the ordering check as a NaN period
    # length.
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise ValueError(f"{label} is missing")
    # pd.Timestamp reads a number as nanoseconds since the epoch, so a year
    # such as 2024 would silently become a period of a few nanoseconds.
    if not isinstance(value, (date, np.datetime64, str)):
        raise ValueError(
            f"{label} must be a timestamp, datetime or date string, not {value!r}"
        )
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError(f"{label} is missing")
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _is_open(trade: Mapping[str, object], position: int) -> bool:
    if "status" not in trade:
        raise ValueError(f"trade {position} has no status")
    status = trade["status"]
    if status not in ("closed", "open"):
        raise ValueError(f"trade {position} has an unknown status {status!r}")
    return status == "open"


def _real_field(trade: Mapping[str, object], key: str, position: int) -> float:
    value = trade.get(key)
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"trade {position} has no numeric {key}")
    if not math.isfinite(value):
        raise ValueError(f"trade {position} has a non-finite {key}")
    return float(value)
