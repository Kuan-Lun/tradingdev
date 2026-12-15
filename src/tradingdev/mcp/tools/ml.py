"""ML discovery and bounded research tools over verified saved identities."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from mcp_types import ToolAnnotations

from tradingdev.adapters.storage.evaluation_series import EvaluationSeriesStore
from tradingdev.app.contracts.common import ErrorResponse
from tradingdev.app.contracts.ml import (
    BuildDatasetResponse,
    BuildPanelResponse,
    EvaluationSeriesExportResponse,
    EvaluationSeriesReadResponse,
    LeaderboardPageResponse,
    MlContractError,
    MlContractResponse,
    PredictionEvaluationResponse,
    PredictionResponse,
    RuleEvaluationResponse,
    TrainModelResponse,
)

# Runtime import on purpose: the MCP schema builder calls get_type_hints on each
# tool, so a type-checking-only import would fail to resolve `runs` at registration.
from tradingdev.app.contracts.research import RunScopeSelection  # noqa: TC001
from tradingdev.app.ranking_service import RankingService
from tradingdev.domain.representatives import RepresentativeSelections  # noqa: TC001

if TYPE_CHECKING:
    from mcp.server import MCPServer

    from tradingdev.app.ml_service import MLService


def register(mcp: MCPServer, service: MLService) -> None:
    """Register the ML tools against a shared service instance."""

    read_only = ToolAnnotations(
        read_only_hint=True,
        destructive_hint=False,
        idempotent_hint=True,
        open_world_hint=False,
    )

    # One ranking surface serves both sources. It reads recorded evaluations
    # through this same MLService instance, so a signal ranking can never see a
    # different store than evaluate_signal writes to.
    ranking = RankingService(workspace=service.workspace, ml_service=service)

    @mcp.tool(annotations=read_only)
    def get_ml_contract() -> MlContractResponse | MlContractError:
        """Discover features, models, validation schemes and ranking metrics.

        Read guidance for dataset preparation, model validation, evaluation semantics
        and ranking limitations before selecting a workflow. Does not fetch data.
        """
        result = service.get_contract()
        if result.get("success") is False:
            return MlContractError.model_validate(result)
        return MlContractResponse.model_validate(result)

    # Recording an evaluation persists a row and a new pointwise artifact, so
    # repeated calls are not state-equivalent. The dataset/panel builders below
    # are content-addressed and remain idempotent.
    write_artifact = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=True,
        open_world_hint=False,
    )
    publish_artifact = ToolAnnotations(
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    )

    @mcp.tool(annotations=publish_artifact)
    def evaluate_signal(
        dataset_id: str,
        model_id: str | None = None,
        column: str | None = None,
        threshold: float | None = None,
        direction: Literal["above", "below"] = "above",
        window: int = 60,
        n_quantiles: int = 5,
        record: bool = False,
    ) -> PredictionEvaluationResponse | RuleEvaluationResponse | ErrorResponse:
        """Evaluate every saved row using model_id or a column+threshold rule.

        Only record=True saves or replaces that candidate within its producer source.
        Read get_ml_contract for input and interpretation guidance.
        """
        try:
            if model_id is not None:
                if column is not None or threshold is not None:
                    raise ValueError(
                        "a model evaluation cannot also declare a rule column or "
                        "threshold; pass model_id alone, or column and threshold "
                        "alone for a rule"
                    )
                result = service.evaluate_prediction(
                    model_id=model_id,
                    dataset_id=dataset_id,
                    window=window,
                    n_quantiles=n_quantiles,
                    record=record,
                )
            elif column is not None and threshold is not None:
                result = service.evaluate_rule(
                    dataset_id=dataset_id,
                    column=column,
                    threshold=threshold,
                    direction=direction,
                    window=window,
                    n_quantiles=n_quantiles,
                    record=record,
                )
            else:
                raise ValueError(
                    "pass model_id to evaluate a saved model, or column and "
                    "threshold to evaluate a rule"
                )
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            return ErrorResponse(success=False, error=str(exc), code="invalid_signal")
        if result.get("success") is False:
            return ErrorResponse.model_validate(result)
        if model_id is not None:
            return PredictionEvaluationResponse.model_validate(result)
        return RuleEvaluationResponse.model_validate(result)

    @mcp.tool(annotations=write_artifact)
    def build_dataset(
        symbol: str,
        timeframe: str,
        start_date: str,
        end_date: str,
        feature_set: str,
        horizon: int = 1,
        source: str = "binance_vision",
        market_type: str = "futures/um",
    ) -> BuildDatasetResponse | ErrorResponse:
        """Build a saved single-symbol feature/label dataset from cached bars.

        Choose features via get_ml_contract; source/market via list_data_sources.
        Requires queries acquired >=7 days after the interval ended; never downloads.
        Returns dropped rows and dataset_id for training/evaluation.
        """
        try:
            result = service.build_dataset(
                symbol=symbol,
                timeframe=timeframe,
                start_date=start_date,
                end_date=end_date,
                feature_set=feature_set,
                horizon=horizon,
                source=source,
                market_type=market_type,
            )
        except (ValueError, KeyError) as exc:
            return ErrorResponse(
                success=False, error=str(exc), code="invalid_dataset_request"
            )
        if result.get("success") is False:
            return ErrorResponse.model_validate(result)
        return BuildDatasetResponse.model_validate(result)

    @mcp.tool(annotations=write_artifact)
    def build_panel(
        symbols: list[str],
        timeframe: str,
        start_date: str,
        end_date: str,
        feature_set: str,
        horizon: int = 1,
        source: str = "binance_vision",
        market_type: str = "futures/um",
        calendar_mode: str = "intersection",
        missing_policy: str = "drop",
        max_staleness: int | None = None,
    ) -> BuildPanelResponse | ErrorResponse:
        """Build an immutable multi-symbol dataset on a shared calendar.

        Read get_ml_contract guidance for calendar_mode, missing_policy and
        max_staleness. Inspect returned coverage/drop/fill counts before training.
        Evaluation of a panel-trained model requires a single-symbol dataset.
        """
        try:
            result = service.build_panel(
                symbols=symbols,
                timeframe=timeframe,
                start_date=start_date,
                end_date=end_date,
                feature_set=feature_set,
                horizon=horizon,
                source=source,
                market_type=market_type,
                calendar_mode=calendar_mode,
                missing_policy=missing_policy,
                max_staleness=max_staleness,
            )
        except (ValueError, KeyError) as exc:
            return ErrorResponse(
                success=False, error=str(exc), code="invalid_panel_request"
            )
        if result.get("success") is False:
            return ErrorResponse.model_validate(result)
        return BuildPanelResponse.model_validate(result)

    @mcp.tool(annotations=publish_artifact)
    def train_model(
        dataset_id: str,
        model_kind: str,
        parameters: dict[str, object] | None = None,
        validation: str | None = None,
        n_folds: int = 5,
        embargo: int = 0,
        min_train_bars: int | None = None,
    ) -> TrainModelResponse | ErrorResponse:
        """Fit a registered model and save its verified artifact identity.

        Choose model_kind/validation from get_ml_contract; unknown parameters fail.
        Optional purged folds estimate the training procedure, while the saved model
        still fits every row. Training-row accuracy/predictions remain in-sample.
        Read contract guidance for panel restrictions and validation interpretation.
        """
        try:
            result = service.train_model(
                dataset_id=dataset_id,
                model_kind=model_kind,
                parameters=parameters,
                validation=validation,
                n_folds=n_folds,
                embargo=embargo,
                min_train_bars=min_train_bars,
            )
        except (ValueError, KeyError) as exc:
            return ErrorResponse(
                success=False, error=str(exc), code="invalid_training_request"
            )
        if result.get("success") is False:
            return ErrorResponse.model_validate(result)
        return TrainModelResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def predict(
        model_id: str,
        dataset_id: str,
        offset: int = 0,
        limit: int = 100,
    ) -> PredictionResponse | ErrorResponse:
        """Preview a verified model's predictions in saved dataset row order.

        limit is 1..500; n_rows is the full count and next_offset continues the
        preview. evaluate_signal takes the same IDs and uses all rows internally.
        Training-data predictions remain in-sample. Read get_ml_contract guidance.
        """
        try:
            result = service.predict_page(
                model_id=model_id, dataset_id=dataset_id, offset=offset, limit=limit
            )
        except (ValueError, KeyError, FileNotFoundError) as exc:
            return ErrorResponse(
                success=False, error=str(exc), code="invalid_prediction_request"
            )
        if result.get("success") is False:
            return ErrorResponse.model_validate(result)
        return PredictionResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def rank_candidates(
        metric: str,
        runs: list[RunScopeSelection] | None = None,
        representatives: RepresentativeSelections | None = None,
        dataset_id: str | None = None,
        symbol: str | None = None,
        timeframe: str | None = None,
        horizon: int | None = None,
        feature_set: str | None = None,
        family: str | None = None,
        offset: int = 0,
        limit: int = 20,
        allow_mixed: bool = False,
        allow_parameter_axes: bool = False,
        require_verified_baseline: bool = False,
    ) -> LeaderboardPageResponse | ErrorResponse:
        """Rank one source of saved candidates on a directed metric.

        For saved representatives use 'run.<name>' and pass only their exact
        {representative_id, version} pairs in representatives, even when newer or
        higher-scoring runs exist. Resolve choices with get_strategy_representatives.
        Use runs for a separate, explicit run/scope comparison (null scope = default).
        Use 'signal.<name>' with signal filters. See get_ml_contract.ranking.sources
        and get_metric_catalog for metric IDs. Follow next_offset and keep caveats.
        """
        try:
            result = ranking.rank_candidates(
                metric,
                runs=(
                    None
                    if runs is None
                    else [(item.run_id, item.scope) for item in runs]
                ),
                representatives=representatives,
                dataset_id=dataset_id,
                symbol=symbol,
                timeframe=timeframe,
                horizon=horizon,
                feature_set=feature_set,
                family=family,
                offset=offset,
                limit=limit,
                allow_mixed=allow_mixed,
                allow_parameter_axes=allow_parameter_axes,
                require_verified_baseline=require_verified_baseline,
            )
        except (ValueError, TypeError) as exc:
            return ErrorResponse(
                success=False, error=str(exc), code="invalid_rank_request"
            )
        if result.get("success") is False:
            return ErrorResponse.model_validate(result)
        return LeaderboardPageResponse.model_validate(result)

    @mcp.tool(annotations=read_only)
    def get_evaluation_series_page(
        artifact_id: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> EvaluationSeriesReadResponse | ErrorResponse:
        """Omit artifact_id to list signal/fold series; pass it for rows.

        rank_candidates signal.<metric>: ranked/skipped entry_id even without series;
        current series_artifact_id, readability unchecked. For signal history, use
        the saved evaluate_signal(record=True) reply's series_artifact_id
        or independently verified report citation (get_ml_contract guidance.reports).
        Folds: use train_model's model.validation.fold_series_artifact_id if set.
        Pass a nonempty series ID as artifact_id to read rows. Never rebuild
        missing references. Only for parameter stability or numeric grid analysis,
        pass selected entry_ids to analyze_parameter_plateau.

        Standard series bind candidate/effective settings; reads need no saved model.
        Discovery: live page, no hash checks, no readability guarantee or
        cross-page snapshot. Discovery skips absent manifest.json; inaccessible
        paths may appear absent and be skipped. Once a manifest is found, a read
        error, schema-invalid manifest or directory ID mismatch fails page.
        signal_evaluation missing required columns (e.g. legacy per-IC reasons)
        may still be listed; rows/export: series_unavailable.
        In row mode, sample requested offset/limit ranges only; report ranges
        actually read and mark partial results incomplete.
        Full read of all rows: keep artifact_id fixed; start at 0 and follow
        next_offset until null.
        Paging limits rows returned. Even a small page or export may read/decode
        the entire Parquet or reuse cached rows after a rewrite.
        get_ml_contract: guidance.evaluation_series for verification/cache;
        guidance.evaluation_series_recovery for failures;
        guidance.evaluation_series_rows: coordinates, signal IC fields and fold bounds.
        Custom columns or timestamps: see export_evaluation_series.
        """
        limits = {
            "max_page_size": EvaluationSeriesStore.MAX_PAGE_SIZE,
            "max_export_rows": EvaluationSeriesStore.MAX_EXPORT_ROWS,
            "max_export_bytes": EvaluationSeriesStore.MAX_EXPORT_BYTES,
        }
        try:
            if artifact_id is None:
                result = service.evaluation_series_page(offset=offset, limit=limit)
                return EvaluationSeriesReadResponse.model_validate(
                    {"success": True, "mode": "discovery", **result, **limits}
                )
            rows = service.evaluation_series_rows_page(
                artifact_id, offset=offset, limit=limit
            )
            return EvaluationSeriesReadResponse.model_validate(
                {
                    "success": True,
                    "mode": "rows",
                    "artifact_id": artifact_id,
                    **rows,
                    **limits,
                }
            )
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            return ErrorResponse(
                success=False, error=str(exc), code="series_unavailable"
            )

    @mcp.tool(annotations=read_only)
    def export_evaluation_series(
        artifact_id: str,
    ) -> EvaluationSeriesExportResponse | ErrorResponse:
        """Complete verified export. Byte cap: compact UTF-8 JSON of manifest and rows
        before MCP wrapping.

        On row/byte overflow, page the same artifact_id with get_evaluation_series_page.
        get_ml_contract: evaluation_series_limits before export;
        guidance.evaluation_series for verification/cache;
        guidance.evaluation_series_recovery for failures;
        guidance.evaluation_series_rows: coordinates, signal IC fields and fold bounds.
        Custom signal timestamps: UTC only for strict order checks.
        For MCP use ISO text with an offset and the same layout and
        precision across rows. Pages and exports preserve original text. Normalize
        before cross-zone comparisons. Native Parquet timestamps can pass storage
        checks but paging and export may return series_unavailable.
        Storage checks by declared kind, MCP schema by row shape.
        Extra custom columns or fold_validation missing prediction or symbol may pass
        storage with a matching manifest. Both tools' tools/list outputSchema:
        allowed/required fields, types, constraints. If hidden, ask the operator.
        A page with an incompatible row returns series_unavailable. Paging cannot fix
        that row; other pages may yield only an incomplete sample. Export may fail
        without a structured error, not proof of corruption. Ask the workspace operator
        to check original columns with Python.
        """
        try:
            result = service.evaluation_series_export(artifact_id)
        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
            return ErrorResponse(
                success=False, error=str(exc), code="series_unavailable"
            )
        return EvaluationSeriesExportResponse.model_validate(
            {"success": True, **result}
        )
