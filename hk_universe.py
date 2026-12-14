#!/usr/bin/env python3
"""港股股票池来源：HKEX 证券名单（xlsx）解析 + 手动/自动排除清单的应用。

2026-12-14 重构要点：
- 类别/子类别/币种口径一律来自 config/universe_hk.yaml，不再硬编码在函数里。
- 下载 HKEX 名单失败时**不再静默回落到旧 xlsx**（那会让 manifest 看起来正常、池子其实是旧的）：
  只有显式打开 universe.hkex.allow_stale_workbook，或旧文件仍在 max_workbook_age_days 内才允许复用，
  并且返回值里明确标 stale，manifest 记下来。
- 同一代码在名单里出现多次（不同类别）时按 Equity > REIT > ETP 优先级保留一条，
  而不是按 xlsx 行序先到先得。
- 排除清单统一出口：手动（优先级最高）+ 月度永久排除 + pending（本轮暂缓、下轮重判）。
"""
from __future__ import annotations

import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import hk_data_utils as base

HKEX_SECURITIES_URL = base.DEFAULT_HKEX_URL

MONTHLY_EXCLUSION_FILENAME = "monthly_excluded_symbols.json"
MANUAL_EXCLUSION_FILENAME = "exclude_symbols.txt"
PENDING_FILENAME = "pending_symbols.json"

# 同一代码多行时的保留优先级（数值越小越优先）
CATEGORY_PRIORITY = {
    "Equity": 0,
    "Real Estate Investment Trusts": 1,
    "Exchange Traded Products": 2,
}


def normalize_stock_code(value: str) -> str:
    digits = "".join(ch for ch in str(value).strip() if ch.isdigit())
    if not digits:
        return ""
    return f"{int(digits):04d}"


def hk_yahoo_symbol(stock_code: str) -> str:
    code = normalize_stock_code(stock_code)
    if not code:
        return ""
    return f"{code}.HK"


def default_universe_cache_dir() -> Path:
    return Path(__file__).resolve().parent / "data" / "universe"


def default_config_dir() -> Path:
    return Path(__file__).resolve().parent / "config"


def _hkex_cfg(cfg: dict | None) -> dict:
    return (cfg or base.load_config(None))["universe"]["hkex"]


def parse_hkex_workbook(xlsx_path: Path, cfg: dict | None = None) -> pd.DataFrame:
    """解析 HKEX 证券名单，返回 stock_code/symbol/name/category/sub_category/currency。

    这里不按 ETF 开关过滤（ETF 取舍在脚本里做，才能统计 etf_excluded）。
    """
    hkex = _hkex_cfg(cfg)
    keep_categories = set(hkex["keep_categories"])
    exclude_subcategories = set(hkex["exclude_subcategories"])
    currency = str(hkex.get("currency", "HKD")).upper()

    df = pd.read_excel(xlsx_path, header=2)
    df = df.rename(columns={
        "Stock Code": "stock_code",
        "Name of Securities": "name",
        "Category": "category",
        "Sub-Category": "sub_category",
        "Trading Currency": "currency",
    })
    missing_cols = [c for c in ("stock_code", "name", "category", "sub_category", "currency")
                    if c not in df.columns]
    if missing_cols:
        raise RuntimeError(f"HKEX 名单缺少预期列 {missing_cols}，表结构可能变了，先核对再跑")

    df = df[df["stock_code"].notna()].copy()
    df["stock_code"] = df["stock_code"].astype(str).apply(normalize_stock_code)
    df = df[df["stock_code"].ne("")].copy()
    df["name"] = df["name"].fillna("").astype(str).str.strip()
    df["category"] = df["category"].fillna("").astype(str).str.strip()
    df["sub_category"] = df["sub_category"].fillna("").astype(str).str.strip()
    df["currency"] = df["currency"].fillna("").astype(str).str.strip().str.upper()

    df = df[df["category"].isin(keep_categories)].copy()
    df = df[~df["sub_category"].isin(exclude_subcategories)].copy()
    df = df[df["currency"].eq(currency)].copy()

    df["symbol"] = df["stock_code"].apply(hk_yahoo_symbol)
    df = df[df["symbol"].ne("")].copy()
    df["_priority"] = df["category"].map(lambda c: CATEGORY_PRIORITY.get(c, 9))
    df = (df.sort_values(["symbol", "_priority", "stock_code"])
            .drop_duplicates(subset=["symbol"], keep="first")
            .drop(columns=["_priority"])
            .reset_index(drop=True))
    cols = ["stock_code", "symbol", "name", "category", "sub_category", "currency"]
    return df[cols]


def workbook_age_days(target_path: Path) -> float | None:
    if not target_path.exists() or target_path.stat().st_size == 0:
        return None
    mtime = datetime.fromtimestamp(target_path.stat().st_mtime, tz=timezone.utc)
    return (datetime.now(timezone.utc) - mtime).total_seconds() / 86400.0


def download_hkex_workbook(target_path: Path, cfg: dict | None = None,
                           log_path: str | None = None) -> tuple[Path, str]:
    """下载 HKEX 名单，返回 (path, source)，source ∈ live / stale_cache。

    下载失败且旧文件不可接受时抛 RuntimeError —— 宁可不产出，也不要用一份过期名单假装正常。
    """
    hkex = _hkex_cfg(cfg)
    url = str(hkex.get("url") or HKEX_SECURITIES_URL)
    allow_stale = bool(hkex.get("allow_stale_workbook", False))
    max_age = float(hkex.get("max_workbook_age_days", 45))

    target_path.parent.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 Hermes-Agent/1.0"})
            with urllib.request.urlopen(req, timeout=90) as resp:
                data = resp.read()
            if len(data) < 50_000:
                raise RuntimeError(f"HKEX workbook too small ({len(data)} bytes), 可能是错误页")
            target_path.write_bytes(data)
            base.append_log(log_path, f"HKEX_WORKBOOK live bytes={len(data)} url={url}")
            return target_path, "live"
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            base.append_log(log_path, f"HKEX_WORKBOOK_RETRY attempt={attempt} "
                                      f"error={type(exc).__name__}: {exc}")
            if attempt < 3:
                time.sleep(3 * attempt)

    age = workbook_age_days(target_path)
    if age is not None and (allow_stale or age <= max_age):
        base.append_log(log_path, f"HKEX_WORKBOOK_STALE age_days={age:.1f} allow_stale={allow_stale} "
                                  f"max_workbook_age_days={max_age}")
        return target_path, "stale_cache"
    raise RuntimeError(
        f"下载 HKEX 名单失败，且本地没有可接受的旧文件（age_days={age}, "
        f"max_workbook_age_days={max_age}, allow_stale_workbook={allow_stale}）: {last_error}"
    )


def load_cached_universe(cache_dir: Path) -> pd.DataFrame | None:
    csv_path = cache_dir / "hk_symbols.csv"
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return None
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    required = ["stock_code", "symbol", "name", "category", "sub_category", "currency"]
    if not set(required).issubset(set(df.columns)):
        return None
    df = df[required].copy()
    df["stock_code"] = df["stock_code"].astype(str).apply(normalize_stock_code)
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    df = df[df["symbol"].str.endswith(".HK")].reset_index(drop=True)
    return df


def _normalize_exclusion_entry(raw: str) -> tuple[str, str] | None:
    text = str(raw).strip()
    if not text or text.startswith("#"):
        return None
    text = text.split("#", 1)[0].strip()
    if not text:
        return None
    symbol = ""
    stock_code = normalize_stock_code(text)
    upper = text.upper()
    if upper.endswith(".HK"):
        symbol = upper
        if not stock_code:
            stock_code = normalize_stock_code(upper[:-3])
    elif stock_code:
        symbol = hk_yahoo_symbol(stock_code)
    if not stock_code and not symbol:
        return None
    return stock_code, symbol


def read_manual_codes(config_dir: Path) -> set[str]:
    """手动排除清单 → 规范化代码集合；空行、注释、# 之后的内容都忽略。"""
    path = config_dir / MANUAL_EXCLUSION_FILENAME
    out: set[str] = set()
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        normalized = _normalize_exclusion_entry(line)
        if not normalized:
            continue
        stock_code, symbol = normalized
        out.add(stock_code or normalize_stock_code(symbol))
    out.discard("")
    return out


def load_symbol_exclusions(cache_dir: Path | None = None, config_dir: Path | None = None) -> dict:
    """汇总三类排除：手动（config）、月度永久（generated）、本轮暂缓（pending）。"""
    cache_dir = (cache_dir or default_universe_cache_dir()).expanduser().resolve()
    config_dir = (config_dir or default_config_dir()).expanduser().resolve()
    stock_codes: set[str] = set()
    symbols: set[str] = set()
    deferred: set[str] = set()

    manual_path = config_dir / MANUAL_EXCLUSION_FILENAME
    if manual_path.exists():
        for line in manual_path.read_text(encoding="utf-8").splitlines():
            normalized = _normalize_exclusion_entry(line)
            if not normalized:
                continue
            stock_code, symbol = normalized
            if stock_code:
                stock_codes.add(stock_code)
            if symbol:
                symbols.add(symbol)

    generated_path = cache_dir / MONTHLY_EXCLUSION_FILENAME
    if generated_path.exists() and generated_path.stat().st_size > 0:
        payload = json.loads(generated_path.read_text(encoding="utf-8"))
        for raw in payload.get("generated_symbols") or []:
            normalized = _normalize_exclusion_entry(raw)
            if not normalized:
                continue
            stock_code, symbol = normalized
            if stock_code:
                stock_codes.add(stock_code)
            if symbol:
                symbols.add(symbol)

    pending_path = cache_dir / PENDING_FILENAME
    if pending_path.exists() and pending_path.stat().st_size > 0:
        try:
            pending_payload = json.loads(pending_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - pending 文件坏了不该让取池整轮失败
            pending_payload = {}
        for raw in (pending_payload.get("pending") or {}):
            normalized = _normalize_exclusion_entry(raw)
            if normalized and normalized[1]:
                deferred.add(normalized[1])

    return {
        "stock_codes": stock_codes,
        "symbols": symbols,
        "deferred_symbols": deferred,
        "count": len(symbols | {hk_yahoo_symbol(code) for code in stock_codes if code}),
        "deferred_count": len(deferred - symbols),
        "manual_path": str(manual_path),
        "generated_path": str(generated_path),
        "pending_path": str(pending_path),
    }


def apply_symbol_exclusions(df: pd.DataFrame, exclusions: dict | None = None) -> pd.DataFrame:
    """按代码剔除：手动 + 永久排除 + 本轮暂缓（暂缓这轮也不扫，但不算永久剔除）。"""
    exclusions = exclusions or {}
    stock_codes = set(exclusions.get("stock_codes") or [])
    symbols = {str(x).strip().upper() for x in (exclusions.get("symbols") or []) if str(x).strip()}
    symbols |= {str(x).strip().upper() for x in (exclusions.get("deferred_symbols") or []) if str(x).strip()}
    if not stock_codes and not symbols:
        return df.reset_index(drop=True)
    out = df.copy()
    out["stock_code"] = out["stock_code"].astype(str).apply(normalize_stock_code)
    out["symbol"] = out["symbol"].astype(str).str.strip().str.upper()
    mask = (~out["stock_code"].isin(stock_codes)) & (~out["symbol"].isin(symbols))
    return out.loc[mask].reset_index(drop=True)


def fetch_hk_universe(cache_dir: Path | None = None, prefer_cache: bool = True,
                      cfg: dict | None = None) -> tuple[pd.DataFrame, str]:
    """取港股池：优先本地 hk_symbols.csv（已是可扫池），否则下载并解析 HKEX 名单。

    source ∈ local_cache / live_hkex / stale_hkex_workbook
    """
    cache_dir = (cache_dir or default_universe_cache_dir()).expanduser().resolve()
    exclusions = load_symbol_exclusions(cache_dir=cache_dir)
    if prefer_cache:
        cached = load_cached_universe(cache_dir)
        if cached is not None and len(cached) > 0:
            return apply_symbol_exclusions(cached, exclusions), "local_cache"
    xlsx_path = cache_dir / "hkex_ListOfSecurities.xlsx"
    path, source = download_hkex_workbook(xlsx_path, cfg=cfg)
    df = parse_hkex_workbook(path, cfg=cfg)
    return apply_symbol_exclusions(df, exclusions), ("live_hkex" if source == "live" else "stale_hkex_workbook")
