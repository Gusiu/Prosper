"""Data-lake inventory, chart data and symbol deletion."""

import datetime
from typing import Any

from fastapi import APIRouter, HTTPException

from prosper.api.validation import require_interval, require_symbol
from prosper.inventory import DataManager

router = APIRouter()


@router.get("/api/data/dates")
def get_dates():
    # Bars are stamped in UTC, so "today" is the UTC date: the local one runs
    # ahead of it after midnight in Poland and named a day still in progress.
    today = datetime.datetime.now(datetime.UTC)
    yesterday = today - datetime.timedelta(days=1)

    return {
        "today": today.strftime("%Y-%m-%d"),
        "yesterday": yesterday.strftime("%Y-%m-%d"),
        "default_start_month": "2017-08",
        "yesterday_month": yesterday.strftime("%Y-%m"),
    }


@router.get("/api/data/inventory")
def get_inventory(refresh: bool = False):
    return DataManager().get_inventory(refresh=refresh)


@router.get("/api/data/klines/{symbol}/{interval}")
def get_kline_chart_data(
    symbol: str,
    interval: str,
    limit: int = 1000,
    start: str | None = None,
    end: str | None = None,
) -> dict[str, Any]:
    symbol = require_symbol(symbol)
    interval = require_interval(interval)
    if limit < 1 or limit > 5000:
        raise HTTPException(status_code=400, detail="limit must be between 1 and 5000")

    try:
        payload = DataManager().get_chart_data(
            symbol=symbol,
            interval=interval,
            limit=limit,
            start=start,
            end=end,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    if payload["rows"] == 0:
        raise HTTPException(status_code=404, detail="No chart data found")
    return payload


@router.delete("/api/data/{symbol}")
def delete_symbol_data(symbol: str):
    symbol = require_symbol(symbol)
    deleted_count, failed = DataManager().delete_symbol_data(symbol)
    return {
        "status": "partial" if failed else "deleted",
        "paths_removed": deleted_count,
        "paths_failed": failed,
    }
