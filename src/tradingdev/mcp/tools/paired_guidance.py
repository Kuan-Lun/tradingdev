"""Operating instructions for either comparison tool in a filtered client."""

from typing import Annotated, Literal

from pydantic import Field, StrictBool

from tradingdev.app.contracts.paired_comparison import MAX_REPS, MIN_REPS

# Keep the numeric checks in the service: out-of-range requests return a structured
# invalid_comparison_request, distinct from malformed MCP arguments.
PairedMode = Annotated[
    Literal["descriptive", "inferential"],
    Field(
        description=(
            "Equal verified frequency, >=20 finite pairs. Descriptive allows gaps in "
            "valid pairs. Inference: complete shared UTC days/hours, each side finite "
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
            "On request: Markdown + offline HTML, no signed URLs. Verify each original "
            "or saved copy by published SHA-256. Use get_artifact or operator; lost "
            "IDs: list_artifacts. Report delivery failures per file."
        )
    ),
]

SAVED_SERIES_DESCRIPTION = """\
Mean(A)-mean(B). Use listed tools, else known IDs/scopes or full server.
Runs/product benchmarks: default scope if omitted/null/empty; each pair requires
equal init_cash, periods_per_year and risk_free_rate.
zero_cost ignores scope. Find raw_price_series via list_artifacts or operator;
check source/period. Intraday closes yield daily returns labeled at UTC midnight.
Pair with a run or another zero_cost."""
