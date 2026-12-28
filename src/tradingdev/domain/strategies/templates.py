"""Strategy contract templates for generated strategies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import TypeAdapter

from tradingdev.domain.backtest.schemas import BacktestRunConfig
from tradingdev.domain.indicators.reference import indicator_reference
from tradingdev.domain.research import ResearchSpec
from tradingdev.domain.research_policy import research_policy_payload
from tradingdev.domain.runtime import RuntimeLimits
from tradingdev.domain.strategies.research_contract import research_evidence_contract
from tradingdev.domain.strategies.validator import static_policy_payload

if TYPE_CHECKING:
    from pathlib import Path


type StrategyContractTopic = Literal[
    "core", "research", "evidence", "example", "configuration", "indicators", "runtime"
]

_CONTRACT_SECTIONS = (
    {
        "id": "core",
        "description": "Required Python/signal rules and revision lifecycle.",
    },
    {
        "id": "research",
        "description": "Required research choices, defaults and explicit inheritance.",
    },
    {
        "id": "evidence",
        "description": "Parameter proposals, source claims and saved trading formulas.",
    },
    {
        "id": "indicators",
        "description": "Installed indicator catalog and selected API/source reference.",
    },
    {"id": "example", "description": "Complete Python and YAML example to adapt."},
    {
        "id": "configuration",
        "description": "Full execution YAML schema, costs and metric settings.",
    },
    {
        "id": "runtime",
        "description": "Isolation, resource limits, rolling traces and recovery.",
    },
)


def strategy_contract_payload(
    package_root: Path,
    section: StrategyContractTopic = "core",
    *,
    indicator: str | None = None,
) -> dict[str, Any]:
    """Read one complete section; advertise the others without injecting them."""
    if indicator is not None and section != "indicators":
        raise ValueError("indicator is only valid with section=indicators")
    content: dict[str, Any]
    if section == "core":
        content = {
            "static_policy": static_policy_payload(),
            "base_strategy_source": (
                package_root / "domain" / "strategies" / "base.py"
            ).read_text(encoding="utf-8"),
            "requirements": [
                "Inherit BaseStrategy. generate_signals(df) returns a new DataFrame "
                "without mutating its input, with signal in {-1, 0, 1}. Follow "
                "BaseStrategy's mode-dependent position/zero semantics and "
                "next-bar timing; -1 means short, never sell-only. Preserve every "
                "row, the exact index and timestamp/OHLCV values. Missing signals "
                "are rejected on fixtures and actual execution data. Never use "
                "future rows or backfill indicators; emit zero "
                "until required values are finite.",
                "Expose configurable values as constructor keyword parameters and "
                "get_parameters(). YAML strategy.parameters supplies them. Defaults "
                "must be finite JSON values. Generated constructors cannot accept "
                "backtest_engine or parallel_config; application services stay "
                "outside the isolated strategy process.",
                "Read section=research for the required research input and maintained "
                "simulation policy, section=configuration for the YAML schema and "
                "section=example when a complete starting example is needed. "
                "Use list_data_sources for source-specific market settings.",
                "Generated Python must pass the repository Ruff and strict Mypy "
                "policy. static_policy lists the enforced import/call restrictions. "
                "No network, subprocess, destructive filesystem access, dynamic "
                "imports, eval or exec. Generated imports and methods run in "
                "bounded Linux containers with no host mounts or external network. "
                "Read section=runtime for resource limits, data boundaries and "
                "failure recovery. Static checks alone do not provide isolation.",
                "Prefer tradingdev.domain.indicators for technical indicators. "
                "Read section=indicators for the installed function catalog, then "
                "select indicator by name for its signature, named result fields, "
                "implementation and parameter/input checks. Resolve unavailable "
                "references before coding; do not guess APIs or tuple orders. "
                "Separate first-party tradingdev imports from third-party imports.",
                "Set random_seed at the YAML root, never in backtest. Use "
                "tradingdev.domain.randomness.get_random() or get_numpy_rng() "
                "inside the constructor, fit or generate_signals; get_seed() "
                "supplies a third-party random_state. Do not call these at module "
                "import. Global RNGs are not seeded; null uses independent entropy.",
            ],
            "lifecycle": [
                "save_strategy creates an immutable source/base-config revision. "
                "Omit strategy_id for automatic naming; an explicit ID without "
                "expected_revision_id means new creation and must not replace an "
                "existing strategy. Repairs require the exact expected_revision_id. "
                "Use its revision_id for checks and execution; omitted revision_id "
                "selects current once per operation. Saving repairs creates a new "
                "draft; older validation evidence does not transfer.",
                "validate_strategy runs static, import, Ruff, Mypy and short-fixture "
                "signal/config checks. dry_run_strategy requires validated status "
                "and repeats the contract on a longer fixture. Inspect diagnostics, "
                "signal_analysis and effective_config against the user's request; "
                "passing checks is not proof of every natural-language requirement.",
                "Import, construction and signal checks use a supervised worker "
                "with a 60-second budget and isolated generated execution. Abnormal "
                "exit, timeout or cleanup failure cannot grant passing evidence. "
                "Inspect diagnostics and section=runtime to distinguish strategy "
                "repairs from missing infrastructure or unverified cleanup.",
                "Execution requires runnable or promoted status. Each execution "
                "fixes effective constructor parameters and checks them again; "
                "parameter experiments reuse the runnable revision rather than "
                "rewriting its source or base validation evidence. Save a revision "
                "only when source or base configuration changes.",
                "prepare_comparison captures 1–8 explicitly proposed parameter "
                "sets for an ordinary backtest strategy. Include a label and "
                "selection rationale for each set. All candidates share strategy "
                "revision, research, costs and data; only constructor parameters "
                "vary. Every candidate receives synthetic checks before one whole-"
                "set confirmation. After approval, runs use one captured dataset "
                "with independent engines, strategy instances and random streams. "
                "Training-required and walk-forward comparisons are unsupported; "
                "use the existing training workflow. Fixed comparison does not "
                "authorize adaptive optimization or selection of only successes. "
                "Generate the complete report with comparison_job_id so failed, "
                "cancelled and unexecuted candidates remain visible.",
                "Each validation, dry run and optimization trial/test starts a "
                "fresh run-local random stream. A backtest or walk-forward run "
                "shares one stream across constructor and folds. Contexts do not "
                "seed arbitrary global or third-party RNGs.",
            ],
        }
    elif section == "runtime":
        content = {
            "limits_schema": RuntimeLimits.model_json_schema(),
            "boundary": [
                "All generated imports, constructors, fit, generate_signals, "
                "get_parameters and rolling_trace execute in a Linux container. "
                "MCP, CLI and high-level Python APIs use the same boundary. "
                "Each unit has a read-only image, private PID namespace, no host "
                "mounts, no inherited host secrets and no external network. "
                "The generated worker has no effective capabilities and runs "
                "under an unprivileged UID. The controller, image, Docker daemon "
                "and Linux kernel remain trusted; this is not protection against "
                "kernel vulnerabilities or side channels.",
                "The runtime bounds total wall time (including waits between "
                "calls), memory, CPU rate, process count, temporary storage, "
                "messages and diagnostics. Child sessions remain inside the "
                "unit. Its independent deadline kills the namespace even if "
                "the host controller disappears. An execution fixes source hash, "
                "class, immutable image ID and effective limits; later settings "
                "cannot change that execution.",
                "Only finite JSON and explicitly encoded DataFrames cross the "
                "boundary, never pickle or executable objects. Frames support "
                "unique string columns, Range/Datetime/ordinary indexes, primitive "
                "numeric, nullable numeric/boolean, datetime/timezone, string and "
                "finite JSON object values. MultiIndex, categories and custom "
                "extension dtypes are rejected. Timezones require installed IANA "
                "names or explicit UTC offsets, never filesystem paths. "
                "Training state stays within one "
                "instance; application services and backtest engines remain on "
                "the host and cannot be constructor parameters.",
                "When building a scope from a backtest, including before saving "
                "optimization trial evidence, the system checks non-null "
                "rolling_trace encoding and readback at the deepest walk-forward "
                "summary nesting. Failure "
                "there can omit even a trace that passed standalone JSON checks "
                "and leave signal cases without model evidence. Absent or null "
                "traces do not trigger this omission. "
                "For signal-mode trade cases the system takes the first present "
                "key in rolling_trace among rolls, entries, folds, in that order. "
                "Its value must be an array of objects or null. Null counts as "
                "empty and blocks fallback to later keys. All selected entries "
                "must be valid even with an initial model or another named model. "
                "If a flag, position or window is unknown, omit it "
                "instead of sending null. "
                "If present, trained must be boolean and retrain_bar a non-negative "
                "integer. Supply both train_start and train_end or neither. The "
                "same applies to test_start and test_end. Use ordered numeric "
                "bounds or ordered ISO strings with a complete calendar date "
                "(year 0001 to 9999, YYYY-MM-DD or YYYYMMDD). A date alone is "
                "valid. Separate date and time with T or a space. Time needs "
                "hours and minutes (HH:MM or HHMM), optionally seconds (:SS or "
                "SS respectively). Use a period before at most nine fractional "
                "second digits after the seconds. Optional zone: Z or signed HH, "
                "HHMM or HH:MM (hours 00-23, minutes 00-59) and no offset seconds, "
                "e.g. 2024-01-01T00:00:00.000000001Z. "
                "The timestamp must be representable at "
                "that precision. Keep timezone awareness consistent within "
                "a pair. Compare offset-aware bounds by instant at the recorded "
                "precision. One malformed roll can make cases unavailable with "
                "missing_model_evidence even if the trace was saved. To support "
                "cases, a trace needs initial_model_available=true, a roll with "
                "a nonblank model, model_id, revision or revision_id string, "
                "or a roll with trained=true, a training window and a retrain_bar "
                "inside the scored frame.",
            ],
            "operation": [
                "An operator must provide a local Unix Docker endpoint with "
                "Linux cgroup v2 memory/CPU/process enforcement and a built "
                "strategy-runtime image. macOS runs the controller natively and "
                "the strategy in Docker's Linux VM. Remote SSH/TCP endpoints "
                "are rejected. TRADINGDEV_STRATEGY_IMAGE selects the image; "
                "TRADINGDEV_RUNTIME_LIMITS accepts a JSON object using "
                "limits_schema. These are operator settings, not execution YAML.",
                "Missing Docker/image/capabilities, invalid limits, timeouts, "
                "oversized messages and invalid protocol replies reject the "
                "operation without native fallback. Report the actual diagnostic. "
                "For unavailable infrastructure or an exhausted budget, ask the "
                "operator to restore it or review the policy; do not repeatedly "
                "rewrite a correct strategy to bypass the boundary. Source "
                "errors require a new revision and fresh validation evidence.",
                "Normal completion, failure, cancellation and timeout remove the "
                "owned unit and verify absence. If cleanup cannot be verified, "
                "ownership records and temporary files are retained, and cleanup "
                "must not be reported as successful. Give the operator the "
                "retained path; never delete control records as a substitute "
                "for stopping the unit.",
                "Operator recovery: stop the originating host work and restore "
                "the original Docker daemon first. In the installed TradingDev "
                "Python environment, import Path from pathlib and DockerRuntime "
                "from tradingdev.adapters.execution.container_runtime, then call "
                "DockerRuntime(Path(control_root)).recover_abandoned(). "
                "control_root is the directory containing the runtime ownership "
                "JSON named by the diagnostic. For a supervised launch control "
                "directory, use its runtime/ child, not start.json or finished.json. "
                "Direct sessions normally use workspace/.strategy-runtime; use "
                "the diagnostic path if explicitly overridden. Recovery verifies "
                "daemon/owner/container identity and skips active leases. A return "
                "without exception does not prove active units stopped: if JSON "
                "records remain or recovery fails, retain them and report cleanup "
                "unconfirmed. This recovers generated containers only; it neither "
                "proves trusted host workers stopped nor rewrites job outcomes or "
                "their saved cleanup acknowledgement.",
            ],
        }
    elif section == "indicators":
        content = indicator_reference(indicator)
    elif section == "research":
        content = {
            "research_schema": TypeAdapter(ResearchSpec).json_schema(),
            "policy": research_policy_payload(),
            "notes": [
                "Before authoring or preparing, obtain the user's strategy idea, "
                "instrument, date interval and candle timeframe. A vague trading "
                "idea is sufficient; missing choices require clarification, not "
                "values copied from examples or a bundled configuration.",
                "Ordinary inputs use research_schema. For optimization use the "
                "prepare_optimization schema in tools/list. Splits fix the UTC bounds. "
                "Omitted outer bounds use first training midnight and the last instant "
                "of the final test day, including inherited revisions. Explicit bounds "
                "must match. Outer year/month/day labels expand in UTC. An offset "
                "requires a clock; hours/minutes expand locally first. Timestamps "
                "with seconds are exact. Use /PT1S for a whole second.",
                "research owns market/date/capital/cost/annualization choices. "
                "The YAML supplies strategy class/parameters, explicit data source, "
                "features, execution controls and validation. When saving, duplicate "
                "research fields in YAML must agree; the backend materializes the "
                "complete immutable base configuration before program checks.",
                "Omit unspecified capital and costs to use the maintained simulation "
                "policy. Preserve the user's explicit valid values, including zero. "
                "Do not supply guessed values and describe them as user instructions.",
                "inherit_selected_revision is an explicit choice to reuse one "
                "identified generated revision; it is not a missing-value fallback. "
                "Supply that exact revision_id when preparing, or expected_revision_id "
                "when repairing. Bundled sample dates cannot supply missing choices.",
                "For ordinary research use 2024-12 at both bounds for December 2024. "
                "For optimization see prepare_optimization. Year, month, day, "
                "hour and minute labels cover the whole unit; clarify missing years. "
                "UTC by default. Only labels with a clock accept offsets: December "
                "in UTC+08 runs from 2024-12-01T00:00+08:00 to 2024-12-31T23:59+08:00. "
                "Use calendar dates for ISO weeks. Convert subminute offsets to UTC. "
                "Unit ends use the last "
                "nanosecond where representable, otherwise the last microsecond. "
                "Times through seconds are exact (up to 9 representable fractional "
                "digits); set both bounds to 2024-12-31T23:59:59Z/PT1S for a second. "
                "Check get_strategy(strategy_id, revision_id).yaml_config: an "
                "inherited "
                "date covers its day; a stored T00:00:00Z stays midnight. To replay "
                "ordinary research, use its saved exact cutoff including fractions. "
                "Prepare a new optimization from the split dates, not the old cutoff. "
                "Managed loads reject future ends even if offline "
                "preparation succeeds. Agree on an elapsed cutoff for a partial unit "
                "subject to list_data_sources limits (Binance Vision requires a "
                "completed UTC day). "
                "Research requires start < end. "
                "Select start_date <= timestamp <= end_date, including both endpoints. "
                "Show resolved UTC bounds before approval. Inspect loaded data for "
                "actual bars and gaps. See prepare_optimization and "
                "prepare_walk_forward for splits.",
                "Use annualization='market' only when a supported market policy "
                "applies. Otherwise propose and disclose a justified positive daily "
                "factor, or obtain an explicit choice to proceed with annualization "
                "unavailable. Do not apply a universal stock-market day count.",
                "Source labels describe what the backend resolved from this request, "
                "the project policy or a selected revision. They do not establish "
                "that a human supplied or approved those choices.",
            ],
        }
    elif section == "evidence":
        content = research_evidence_contract()
    elif section == "example":
        content = {
            "example_strategy_code": _EXAMPLE_CODE,
            "example_yaml_config": _EXAMPLE_YAML,
        }
    elif section == "configuration":
        content = {
            "config_schema": BacktestRunConfig.model_json_schema(),
            "notes": [
                "Fresh outer backtest bounds accept calendar labels. The execution "
                "manifest fixes their resolved instants. "
                "For save_strategy, "
                "research supplies market/date/capital/cost/annualization fields; "
                "you can omit them in YAML. Quote year labels and fractional "
                "timestamps. A date-only end includes that day. For bounds, read the "
                "research section. See prepare_walk_forward for explicit windows. "
                "The backend adds "
                "research provenance and strategy identity. Do not manufacture them.",
                "Backtest fees and slippage must be finite and non-negative. "
                "Both accept zero. Specify any explicit MCP rates in research.",
                "Fixed configuration fields reject unknown names; "
                "strategy.parameters and bundled strategy.fit are strategy-specific. "
                "Use validation training/test windows for training-required "
                "strategies. Capabilities describe requirements, not fitted state.",
                "Automatic walk-forward uses train_ratio = initial train / "
                "(initial train + one test window), using the saved decimal ratio "
                "before integer rounding. "
                "It rounds initial training rows down and divides all remaining "
                "rows into consecutive test folds through the final loaded row; "
                "test sizes differ by at most one. Rolling keeps the initial "
                "training length; expanding keeps the first row. Empty train/test "
                "windows fail. See prepare_walk_forward for explicit day coverage.",
                "Set backtest.periods_per_year for observed UTC daily returns: "
                "365 for continuously traded crypto, an appropriate calendar for "
                "other markets. It is independent of bar timeframe. risk_free_rate "
                "and required_return are annual decimal rates. Missing "
                "annualization makes annualized metrics unavailable.",
                "Performance uses QuantStats return/risk and VectorBT closed-trade "
                "statistics. Volume mode has no capital return; use total_pnl and "
                "max_drawdown_amount. Query saved definitions and unavailable "
                "reasons through get_metric_catalog/get_run_metrics; null is not zero.",
                "Each backtest scope liquidates remaining positions at its final "
                "close after ordinary fills, including final-open entries/reversals. "
                "Exit commission and slippage apply; no extra bar is added. Signal "
                "mode ends in cash and fails if a full close cannot be funded. "
                "Volume mode ends in cumulative net P&L, not a capital account. "
                "The buy-and-hold baseline also exits at its last aligned close "
                "with both costs. Saved historical results keep their recorded "
                "policy and values; regenerating a report does not recalculate them.",
            ],
        }
    else:
        raise ValueError(f"Unknown strategy contract section: {section!r}")
    return {
        "section": section,
        "available_sections": [dict(item) for item in _CONTRACT_SECTIONS],
        "content": content,
    }


_EXAMPLE_CODE = '''\
"""Example: Long-only moving-average position strategy."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from tradingdev.domain import indicators
from tradingdev.domain.strategies.base import BaseStrategy

if TYPE_CHECKING:
    import pandas as pd


class SmaCrossoverStrategy(BaseStrategy):
    """Hold long while finite fast SMA is above slow SMA; otherwise stay flat."""

    def __init__(
        self,
        fast_period: int = 10,
        slow_period: int = 30,
    ) -> None:
        self._fast_period = fast_period
        self._slow_period = slow_period

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        result = df.copy()
        fast = indicators.sma(result["close"], self._fast_period)
        slow = indicators.sma(result["close"], self._slow_period)
        ready = np.isfinite(fast) & np.isfinite(slow)

        result["signal"] = 0
        result.loc[ready & (fast > slow), "signal"] = 1
        return result

    def get_parameters(self) -> dict[str, Any]:
        return {
            "fast_period": self._fast_period,
            "slow_period": self._slow_period,
        }
'''

_EXAMPLE_YAML = """\
random_seed: 42

strategy:
  id: "sma_crossover"
  version: "0.1.0"
  class_name: "SmaCrossoverStrategy"
  description: "Long-only: hold while fast SMA exceeds slow SMA, otherwise flat"
  parameters:
    fast_period: 10
    slow_period: 30

backtest:
  symbol: "BTC/USDT"
  timeframe: "1h"
  start_date: "2024-01-01"
  end_date: "2024-12-31"
  init_cash: 10000.0
  periods_per_year: 365.0
  risk_free_rate: 0.0
  required_return: 0.0
  fees: 0.0006
  slippage: 0.0005
  mode: "signal"

data:
  source: "binance_vision"
  market_type: "futures/um"  # Example market; use "spot" for an explicit spot request.
  requirements:
    market:
      # source selects the data crawler: "binance_vision",
      # "binance_api" (ccxt), or "yahoo_finance" (stocks/futures/indices/FX,
      # Yahoo symbols such as "AAPL", "ES=F", "^GSPC")
      source: "binance_vision"
      symbol: "BTC/USDT"
      timeframe: "1h"
    features: []
"""
