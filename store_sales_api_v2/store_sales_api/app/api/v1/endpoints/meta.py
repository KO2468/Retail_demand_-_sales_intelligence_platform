"""Dataset metadata: what the service is reading and what can be filtered."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.deps import StoreDep
from app.schemas.common import DateRange, DatasetInfoModel, OverviewResponse, StoreModel
from app.services.analytics import summarise_validation

router = APIRouter(prefix="/meta", tags=["Metadata"])


@router.get("/overview", response_model=OverviewResponse, summary="One call summary of the whole project")
async def overview(store: StoreDep) -> OverviewResponse:
    forecast = store.forecast
    validation = store.validation
    train = store.train
    evaluation = store.model_evaluation
    best = evaluation.sort_values("RMSLE").iloc[0]
    summary = summarise_validation(validation)

    return OverviewResponse(
        project_dir=str(store.project_dir),
        forecast_window=DateRange(
            start=forecast["date"].min().date(),
            end=forecast["date"].max().date(),
            days=int(forecast["date"].nunique()),
        ),
        holdout_window=DateRange(
            start=validation["date"].min().date(),
            end=validation["date"].max().date(),
            days=int(validation["date"].nunique()),
        ),
        train_window=DateRange(
            start=train["date"].min().date(),
            end=train["date"].max().date(),
            days=int(train["date"].nunique()),
        ),
        stores=int(forecast["store_nbr"].nunique()),
        families=int(forecast["family"].nunique()),
        forecast_rows=int(len(forecast)),
        validation_rows=int(len(validation)),
        total_forecast_sales=round(float(forecast["sales"].sum()), 2),
        holdout_mae=summary.mae,
        holdout_rmsle=summary.rmsle,
        best_model=str(best["Model"]),
        datasets=[
            DatasetInfoModel(
                name=item.name,
                path=item.path,
                rows=item.rows,
                columns=item.columns,
                exists=item.exists,
                size_bytes=item.size_bytes,
            )
            for item in store.dataset_inventory()
        ],
    )


@router.get("/stores", response_model=list[StoreModel], summary="All 54 stores with city, state, type and cluster")
async def stores(store: StoreDep) -> list[StoreModel]:
    frame = store.stores
    return [
        StoreModel(
            store_nbr=int(row.store_nbr),
            city=str(row.city),
            state=str(row.state),
            store_type=str(row.type),
            cluster=int(row.cluster),
        )
        for row in frame.itertuples(index=False)
    ]


@router.get("/families", response_model=list[str], summary="All 33 product families")
async def families(store: StoreDep) -> list[str]:
    return store.families
