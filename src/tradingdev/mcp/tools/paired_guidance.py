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
            "Descriptive spans gaps in aligned pairs. Infer on full shared UTC "
            "days/hours, each side finite after its warm-up. "
            f"reps {MIN_REPS}..{MAX_REPS}, seed>=0, block_size null or >=1 (finite "
            "as float), 0<confidence<1."
        )
    ),
]
PublishPairedFiles = Annotated[
    StrictBool,
    Field(
        description=(
            "Markdown + offline HTML by request. No signed URL. Check each published "
            "SHA-256 via get_artifact (original) or host/operator (saved copy). "
            "Lost IDs via list_artifacts. Name failed files/steps."
        )
    ),
]

SAVED_SERIES_DESCRIPTION = """\
Mean(A)-mean(B). Use known IDs/scopes or full server.
Run/product scope defaults on omission/null. "" is literal. Between runs/products
match init_cash, periods_per_year and risk_free_rate.
zero_cost ignores scope. Find raw_price_series via list_artifacts or operator.
Check source/dates. Intraday closes yield daily returns labeled at UTC midnight.
Pair with a run or another zero_cost."""
