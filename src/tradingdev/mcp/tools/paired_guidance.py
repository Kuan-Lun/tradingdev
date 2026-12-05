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
            f"Equal verified frequency, >={MIN_BOOTSTRAP_OBSERVATIONS} finite pairs. "
            "Descriptive permits gaps. "
            "Inference: complete shared UTC days/hours, each side finite "
            "at shared times after its own warm-up. "
            f"reps {MIN_REPS}..{MAX_REPS}, seed>=0, block_size null or >=1 (finite "
            "as float), 0<confidence<1."
        )
    ),
]
PublishPairedFiles = Annotated[
    StrictBool,
    Field(
        description=(
            "On request: Markdown + offline HTML; no signed URLs. Match each original "
            "or saved copy to its published SHA-256. get_artifact or operator; lost "
            "IDs: list_artifacts. Name failed files/steps."
        )
    ),
]

SAVED_SERIES_DESCRIPTION = """\
Mean(A)-mean(B). Use listed tools, known IDs/scopes or full server.
Run/product: omit/null selects default scope; an empty string names a scope. Match
each source's saved frequency, init_cash, periods_per_year and risk_free_rate.
zero_cost ignores scope. Find raw_price_series via list_artifacts or operator.
Check source/period. Intraday closes yield daily returns labeled at UTC midnight.
Pair with a run or another zero_cost."""
