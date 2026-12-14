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
        """Omit artifact_id to discover summaries; pass it to read rows.

        total counts artifacts or rows respectively. Follow next_offset in the same
        mode with the same ID. Discovery rebuilds its unfiltered list each page;
        restart at offset 0 after changes. Missing manifests are skipped. Unreadable
        or schema-invalid manifests and directory ID mismatches block discovery;
        a bad digest can still appear. Summaries omit settings and fingerprints.

        To revisit an attempt, read its original evaluate_signal(record=True)
        series_artifact_id directly, even if the ranking looks unchanged. To find
        the current series_artifact_id and producer_source with the same filters,
        use one valid signal.<name> metric in rank_candidates. Check ranked and
        skipped, following next_offset; switching metrics cannot supply missing
        source evidence. Pass a nonempty series_artifact_id as artifact_id.
        Re-recording can replace that reference. Even if no series was saved,
        discovery is empty or series_artifact_id is blank, ranked and skipped
        signal rows still supply entry_id for analyze_parameter_plateau's entry_ids.
        It identifies a candidate, not a version, and cannot be used for pairing.
        For folds use model.validation.fold_series_artifact_id if returned by
        train_model.

        Only if the attempt's ID was lost or never returned, scan unfiltered
        summaries for the matching kind and dataset_id. Read each plausible
        manifest and compare candidate, producer, settings, created_at and any
        available fingerprint with evidence from the attempt. A single surviving
        version is not proof. Leave uncertain matches unresolved; never replace
        a known ID. From an MCP-only client, give the workspace Python operator
        two standard signal_evaluation artifact IDs and the same field for both
        sides (pearson_ic, spearman_ic or realized_return). The operator builds
        two signal selectors for PairedComparisonService.compare. A standard
        fold_validation series cannot substitute for either signal evaluation.

        Offset, file, integrity or row errors can return series_unavailable; read
        error. Permissions or deeply nested JSON can raise a tool error instead.
        With MCP access only, keep the requested ID and error diagnostics for the
        workspace operator. Ask them to check the original files and permissions
        to create directories and read both files.
        See get_ml_contract guidance: evaluation_series for verification and limits,
        evaluation_series_rows for return intervals and row interpretation, and
        evaluation_series_recovery for manifest-only reads and error diagnosis.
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
        """Read a full series within the export limits; JSON cannot restore originals.

        Missing files, integrity failures, export bounds and row JSON conversion
        errors can all return series_unavailable. Subsequent MCP row validation
        can raise a tool error, as can permissions or deeply nested manifest JSON.
        For either tool, act on the diagnostic, not the error category. For a
        confirmed row error, get_evaluation_series_page can isolate affected rows
        or return the manifest on an empty end page. Row pages (including empty
        pages) and exports use the same file checks: unchanged signatures allow
        cache reuse without rereading bytes. Both validate returned rows. See
        get_ml_contract guidance.evaluation_series for verification and cache
        rules, and guidance.evaluation_series_recovery for offsets and stop conditions.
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
