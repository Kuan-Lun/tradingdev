"""Operating instructions for either comparison tool in a filtered client."""

from typing import Annotated, Literal

from pydantic import Field, StrictBool

from tradingdev.app.contracts.paired_comparison import MAX_REPS, MIN_REPS
from tradingdev.domain.statistics.sharpe import MIN_BOOTSTRAP_OBSERVATIONS

# Keep the numeric checks in the service: out-of-range requests return a structured
# invalid_comparison_request, distinct from malformed MCP arguments.
PairedMode = Annotated[
    Literal["descriptive", "inferential"],
    Field(
        description=(
            f"Same verified cadence, >={MIN_BOOTSTRAP_OBSERVATIONS} finite pairs. "
            "Shared gaps: descriptive only. Infer: full shared UTC days/hours, "
            "each side finite after its warm-up. "
            f"reps {MIN_REPS}..{MAX_REPS}, seed>=0, block_size "
            "null/int>=1 (finite as float), 0<confidence<1."
        )
    ),
]
PublishPairedFiles = Annotated[
    StrictBool,
    Field(
        description=(
            "On request: Markdown + offline HTML. No signed URL. Keep IDs/hashes. "
            "Lost IDs: list_artifacts. Check SHA-256s via get_artifact or "
            "operator (saved copy). Name failed files/steps."
        )
    ),
]

SAVED_SERIES_DESCRIPTION = """\
Mean(A)-mean(B). Use known IDs/scopes or full server.
Run/product: omit/null=default scope, "" literal. Only run/product pairs
must match init_cash, periods_per_year, risk_free_rate. zero_cost ignores
scope. Check source/dates (raw_price_series via list_artifacts/operator).
Intraday closes give daily returns labeled at UTC midnight.
Pair with a run or another zero_cost."""
