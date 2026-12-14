#!/usr/bin/env python3
"""港股股票池月度更新（唯一真源：ogtyik/hk-data-share）。

流水线（单进程一次跑完，与美股仓同一套判定标准）：
  HKEX 名单 → 类别/币种口径 → ETF 开关 → 手动排除（最高优先级）
  → 取 30 日行情 → 流动性 / 新鲜度 / 价格门槛，逐档留痕
  → 取不到行情的进 pending 两轮确认 → 写可扫池 + 排除清单 + manifest + 漏斗断言

原则：
1. 任何一档被剔除都必须有 reason，写进月度排除清单与 filter_decisions.csv。
2. 取数失败（超时 / 报错 / 返回空）不等于「退市」，也不等于「不合格」：
   整批失败先拆小批重试、单档救援，仍取不到只挂 pending，连续 confirm_runs 轮才写永久排除。
3. 手动排除（config/exclude_symbols.txt）优先级最高：命中的标的只留一条 manual_exclusion，
   不再追加流动性记录、也不进 pending —— 否则同一档会被算两次，漏斗等式必炸。
4. 质量闸不过（下载缺失比例过高、漏斗对不上）就整轮失败，不产出新池子。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import hk_data_utils as base  # noqa: E402
import hk_universe as uni  # noqa: E402

DEFAULT_PERIOD = "2mo"
ETF_CATEGORY = "Exchange Traded Products"
REQUIRED_CACHE_FILES = (
    "hk_symbols.csv",
    "hk_universe_all.csv",
    "monthly_excluded_symbols.json",
    "monthly_excluded_symbols.csv",
    "monthly_excluded_symbols.txt",
    "manifest.json",
)


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def ensure_manual_file(config_dir: Path) -> Path:
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / uni.MANUAL_EXCLUSION_FILENAME
    if not path.exists():
        path.write_text("# 一行一個股票代號，可寫 0001 或 0001.HK\n", encoding="utf-8")
    return path


def out_dir_from_args(args, cfg: dict) -> Path:
    if getattr(args, "workspace_dir", ""):
        return Path(args.workspace_dir)
    return ROOT / str(cfg["paths"]["universe_dir"])


def cache_is_fresh(out_dir: Path, *, skip_if_fresh_days: float) -> tuple[bool, str]:
    if skip_if_fresh_days <= 0:
        return False, "skip disabled"
    manifest_path = out_dir / "manifest.json"
    if not manifest_path.exists():
        return False, "manifest missing"
    missing = [name for name in REQUIRED_CACHE_FILES if not (out_dir / name).exists()]
    if missing:
        return False, f"missing cache files: {', '.join(missing)}"
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        updated_dt = datetime.fromisoformat(str(payload.get("updated_at_utc", "")).replace("Z", "+00:00"))
    except Exception as exc:  # noqa: BLE001
        return False, f"invalid manifest timestamp: {exc}"
    age = now_utc() - updated_dt.astimezone(timezone.utc)
    threshold = timedelta(days=skip_if_fresh_days)
    return (age <= threshold, f"cache age {age} vs threshold {threshold}")


def apply_etf_switch(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """ETF/ETP 开关：默认关闭（include=False 时从池里剔除，并单独留一份清单备查）。"""
    include_etf = bool(cfg["universe"]["etf"].get("include", False))
    is_etp = df["category"].eq(ETF_CATEGORY)
    if include_etf:
        return df.reset_index(drop=True), df.iloc[0:0].reset_index(drop=True)
    return df[~is_etp].reset_index(drop=True), df[is_etp].reset_index(drop=True)


def split_manual(df: pd.DataFrame, manual_codes: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not manual_codes:
        return df.reset_index(drop=True), df.iloc[0:0].reset_index(drop=True)
    hit = df["stock_code"].isin(manual_codes)
    return df[~hit].reset_index(drop=True), df[hit].reset_index(drop=True)


def build_liquidity_rows(df: pd.DataFrame, *, period: str, cfg: dict, stderr_path: str, phase: str):
    """对候选池取数并逐档判定；取不到行情的单独返回，交给 pending 两轮确认。"""
    liq = cfg["universe"]["liquidity"]
    window = int(liq["window_days"])
    empty_stats = {"requested": 0, "ok": 0, "missing": 0, "missing_by_kind": {},
                   "failed_batches": [], "failed_batch_count": 0,
                   "recovered_in_sub_batch": 0, "recovered_in_rescue": 0, "missing_ratio": 0.0}
    if df is None or len(df) == 0:
        return [], [], [], {}, empty_stats, None

    symbols = df["symbol"].astype(str).tolist()
    bars, missing, stats = base.download_with_retry(symbols, period, stderr_path, cfg, phase)

    meta = {str(r["symbol"]): r for r in df.to_dict("records")}
    rows: list[dict] = []
    tradeable: list[str] = []
    missing_symbols: list[str] = []
    max_last = None

    for symbol in symbols:
        m = meta[symbol]
        price_df = bars.get(symbol)
        if price_df is None:
            missing_symbols.append(symbol)
            continue
        x = price_df.dropna(subset=["Close", "Volume"]).reset_index(drop=True)
        if len(x) == 0:
            missing_symbols.append(symbol)
            continue
        last_ts = pd.Timestamp(x["Date"].iloc[-1])
        last_iso = str(last_ts.date())
        if max_last is None or last_iso > max_last:
            max_last = last_iso
        age = base.bar_age_days(last_ts)
        valid_days = base.valid_days_in_window(x, days=window)
        turnover = base.trailing_avg_turnover(x, len(x) - 1, days=window)
        last_close = float(x["Close"].iloc[-1])
        decision, detail = base.classify_liquidity(
            avg_turnover=turnover, valid_days=valid_days, age_days=age,
            last_close=last_close, cfg=cfg)
        if decision == "kept":
            tradeable.append(symbol)
            continue
        rows.append({
            "stock_code": m.get("stock_code", ""),
            "symbol": symbol,
            "name": m.get("name", ""),
            "category": m.get("category", ""),
            "reason": decision,
            "avg_turnover_30d_hkd": None if turnover is None else round(float(turnover), 2),
            "last_close_hkd": round(last_close, 4),
            "valid_days": int(valid_days),
            "last_bar_date": last_iso,
            "detail": detail,
        })

    missing_kinds = {s: missing.get(s, base.MISS_KIND_EMPTY) for s in missing_symbols}
    return rows, tradeable, missing_symbols, missing_kinds, stats, max_last


def load_pending(out_dir: Path) -> dict:
    path = out_dir / uni.PENDING_FILENAME
    if not path.exists():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}
    return payload.get("pending") or {}


def run(args, cfg: dict) -> dict:
    out_dir = out_dir_from_args(args, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    config_dir = ROOT / str(cfg["paths"]["config_dir"])
    manual_path = ensure_manual_file(config_dir)
    stderr_path = str(args.stderr_path or (ROOT / ".tmp" / "universe_update" / "monthly_update.stderr.log"))
    Path(stderr_path).parent.mkdir(parents=True, exist_ok=True)
    Path(stderr_path).write_text("", encoding="utf-8")

    if not args.force_refresh:
        fresh, reason = cache_is_fresh(out_dir, skip_if_fresh_days=args.skip_if_fresh_days)
        if fresh:
            payload = {"status": "skipped_fresh_cache", "reason": reason,
                       "skip_if_fresh_days": args.skip_if_fresh_days, "out_dir": str(out_dir)}
            print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
            return payload

    # ---- 1. HKEX 名单 ----
    xlsx_path = out_dir / "hkex_ListOfSecurities.xlsx"
    workbook_path, workbook_source = uni.download_hkex_workbook(xlsx_path, cfg=cfg, log_path=stderr_path)
    workbook_bytes = workbook_path.read_bytes()
    workbook_age = uni.workbook_age_days(workbook_path)
    df_all = uni.parse_hkex_workbook(workbook_path, cfg=cfg)
    if args.max_symbols and args.max_symbols > 0:  # 冒烟用：把 discovered 本身截断，漏斗才不会失真
        df_all = df_all.head(args.max_symbols).copy().reset_index(drop=True)
    discovered = len(df_all)
    if discovered == 0:
        raise RuntimeError("HKEX 名单解析结果为空（类别/币种口径可能写错了），不产出新池子")

    # ---- 2. ETF 开关 ----
    df_eq, etf_rows = apply_etf_switch(df_all, cfg)

    # ---- 3. 手动排除（优先级最高，先剔除，省掉无谓取数）----
    manual_codes = uni.read_manual_codes(config_dir)
    df_cand, manual_rows = split_manual(df_eq, manual_codes)

    # ---- 4. 取数 + 流动性/新鲜度/价格判定 ----
    rows, tradeable, missing_symbols, missing_kinds, stats, max_last = build_liquidity_rows(
        df_cand, period=args.period, cfg=cfg, stderr_path=stderr_path, phase="LIQ")

    max_missing_ratio = float(cfg["universe"]["quality"]["max_missing_ratio"])
    min_sample = int(cfg["universe"]["quality"]["min_missing_sample"])
    if stats["requested"] >= min_sample and stats["missing_ratio"] > max_missing_ratio:
        raise RuntimeError(
            f'下载缺失比例 {stats["missing_ratio"]:.2%} > {max_missing_ratio:.2%} '
            f'({stats["missing"]}/{stats["requested"]}, by_kind={stats["missing_by_kind"]}, '
            f'failed_batches={stats["failed_batch_count"]}); 详见 {stderr_path} 的 LIQ_SUMMARY / LIQ_RESCUE'
        )

    # ---- 5. 手动排除行（只一条，不叠加其它原因）----
    for rec in manual_rows.to_dict("records"):
        rows.append({
            "stock_code": rec.get("stock_code", ""),
            "symbol": rec.get("symbol", ""),
            "name": rec.get("name", ""),
            "category": rec.get("category", ""),
            "reason": base.REASON_MANUAL,
            "avg_turnover_30d_hkd": None,
            "last_close_hkd": None,
            "valid_days": 0,
            "last_bar_date": "",
            "detail": "in config/exclude_symbols.txt",
        })
    manual_set = set(manual_rows["symbol"].tolist()) if len(manual_rows) else set()
    missing_symbols = [s for s in missing_symbols if s not in manual_set]
    manual_not_in_universe = sorted(manual_codes - set(df_all["stock_code"].tolist()))

    # ---- 6. 缺失两轮确认 ----
    confirm_runs = int(cfg["universe"]["missing"]["confirm_runs"])
    old_pending = load_pending(out_dir)
    new_pending: dict[str, dict] = {}
    confirmed: list[str] = []
    for symbol in sorted(missing_symbols):
        prev = old_pending.get(symbol, {})
        runs = int(prev.get("runs", 0)) + 1
        if runs >= confirm_runs:
            confirmed.append(symbol)
            continue
        new_pending[symbol] = {
            "runs": runs,
            "kind": missing_kinds.get(symbol, prev.get("kind", base.MISS_KIND_EMPTY)),
            "first_seen": prev.get("first_seen", now_utc().isoformat()),
            "last_seen": now_utc().isoformat(),
        }
    for symbol in confirmed:
        meta = df_cand[df_cand["symbol"] == symbol]
        rec = meta.to_dict("records")[0] if len(meta) else {}
        rows.append({
            "stock_code": rec.get("stock_code", ""),
            "symbol": symbol,
            "name": rec.get("name", ""),
            "category": rec.get("category", ""),
            "reason": base.REASON_MISSING_CONFIRMED,
            "avg_turnover_30d_hkd": None,
            "last_close_hkd": None,
            "valid_days": 0,
            "last_bar_date": "",
            "detail": f"no usable bars in {confirm_runs} consecutive runs",
        })
        new_pending.pop(symbol, None)

    # ---- 7. 防呆：排除清单里同一标的只能出现一次 ----
    dup_counter: dict[str, int] = {}
    for row in rows:
        dup_counter[row["symbol"]] = dup_counter.get(row["symbol"], 0) + 1
    dupes = {k: v for k, v in dup_counter.items() if v > 1}
    if dupes:
        raise RuntimeError(f"排除清单里同一标的出现多次（会让漏斗双算）: {dict(sorted(dupes.items())[:10])}")

    rows.sort(key=lambda r: (r["reason"], r["symbol"]))
    excluded_symbols = {r["symbol"] for r in rows}
    tradeable = sorted(set(tradeable) - excluded_symbols - set(new_pending))
    generated_symbols = sorted(excluded_symbols)

    # ---- 8. 漏斗 ----
    counts = {
        "discovered": int(discovered),
        "etf_excluded": int(len(etf_rows)),
        "manual_exclusion": int(len(manual_rows)),
        "gate_kept": int(len(df_cand)),
        "avg_turnover_below_min_hkd": int(sum(1 for r in rows if r["reason"] == base.REASON_TURNOVER)),
        "stale_bars": int(sum(1 for r in rows if r["reason"] == base.REASON_STALE)),
        "insufficient_bars": int(sum(1 for r in rows if r["reason"] == base.REASON_INSUFFICIENT)),
        "price_below_min_hkd": int(sum(1 for r in rows if r["reason"] == base.REASON_PRICE)),
        "no_price_data_confirmed": int(sum(1 for r in rows if r["reason"] == base.REASON_MISSING_CONFIRMED)),
        "pending": int(len(new_pending)),
        "tradeable": int(len(tradeable)),
        "generated_exclusions": int(len(generated_symbols)),
    }
    base.assert_funnel(counts)

    # ---- 9. 写盘 ----
    all_csv = out_dir / "hk_universe_all.csv"
    df_all.to_csv(all_csv, index=False, encoding="utf-8")

    pool_csv = out_dir / "hk_symbols.csv"
    pool_df = df_eq[df_eq["symbol"].isin(set(tradeable))].copy().sort_values("symbol").reset_index(drop=True)
    pool_df.to_csv(pool_csv, index=False, encoding="utf-8")

    etf_csv = out_dir / "etf_excluded.csv"
    etf_rows.to_csv(etf_csv, index=False, encoding="utf-8")
    (out_dir / "etf_excluded.txt").write_text(
        "\n".join(sorted(etf_rows["symbol"].tolist())) + ("\n" if len(etf_rows) else ""), encoding="utf-8")

    thresholds = {
        "min_avg_turnover_30d_hkd": cfg["universe"]["liquidity"]["min_avg_turnover_30d_hkd"],
        "window_days": cfg["universe"]["liquidity"]["window_days"],
        "min_valid_days": cfg["universe"]["liquidity"]["min_valid_days"],
        "max_bar_age_days": cfg["universe"]["liquidity"]["max_bar_age_days"],
        "min_close_hkd": cfg["universe"]["price"].get("min_close_hkd", 0.0),
        "etf_include": bool(cfg["universe"]["etf"].get("include", False)),
        "allow_stale_workbook": bool(cfg["universe"]["hkex"].get("allow_stale_workbook", False)),
        "max_workbook_age_days": cfg["universe"]["hkex"].get("max_workbook_age_days", 45),
        "confirm_runs": confirm_runs,
        "market_data_period": args.period,
        "thresholds_source": "config/universe_hk.yaml",
    }
    exclusion_payload = {
        "updated_at_utc": now_utc().isoformat(),
        "thresholds": thresholds,
        "counts": counts,
        "by_reason": {k: int(sum(1 for r in rows if r["reason"] == k)) for k in base.EXCLUSION_REASONS},
        "generated_symbols": generated_symbols,
        "pending_symbols": sorted(new_pending),
        "rows": rows,
    }
    excl_json = out_dir / uni.MONTHLY_EXCLUSION_FILENAME
    write_json(excl_json, exclusion_payload)
    excl_csv = out_dir / "monthly_excluded_symbols.csv"
    pd.DataFrame(rows).to_csv(excl_csv, index=False, encoding="utf-8")
    excl_txt = out_dir / "monthly_excluded_symbols.txt"
    excl_txt.write_text("\n".join(generated_symbols) + ("\n" if generated_symbols else ""), encoding="utf-8")

    write_json(out_dir / uni.PENDING_FILENAME, {
        "updated_at_utc": now_utc().isoformat(),
        "confirm_runs": confirm_runs,
        "pending": new_pending,
        "pending_symbols": sorted(new_pending),
    })

    decisions_csv = out_dir / "filter_decisions.csv"
    decisions = []
    for row in rows:
        decisions.append({
            "symbol": row["symbol"], "stock_code": row["stock_code"], "name": row["name"],
            "category": row["category"], "decision": row["reason"],
            "avg_turnover_30d_hkd": row["avg_turnover_30d_hkd"],
            "valid_days": row["valid_days"], "last_bar_date": row["last_bar_date"],
            "detail": row["detail"],
        })
    for symbol in tradeable:
        m = df_eq[df_eq["symbol"] == symbol]
        rec = m.to_dict("records")[0] if len(m) else {}
        decisions.append({"symbol": symbol, "stock_code": rec.get("stock_code", ""),
                          "name": rec.get("name", ""), "category": rec.get("category", ""),
                          "decision": "kept", "avg_turnover_30d_hkd": None,
                          "valid_days": None, "last_bar_date": "", "detail": ""})
    pd.DataFrame(decisions).sort_values(["decision", "symbol"]).to_csv(
        decisions_csv, index=False, encoding="utf-8")

    manifest = build_manifest(
        out_dir=out_dir, workbook_path=workbook_path, workbook_source=workbook_source,
        workbook_age=workbook_age, workbook_bytes=workbook_bytes,
        pool_csv=pool_csv, all_csv=all_csv, excl_json=excl_json, excl_csv=excl_csv, excl_txt=excl_txt,
        counts=counts, thresholds=thresholds, generated_symbols=generated_symbols,
        download_stats=stats, max_last=max_last, pending=new_pending,
        extra_files={"filter_decisions.csv": decisions_csv,
                     "pending_symbols.json": out_dir / uni.PENDING_FILENAME,
                     "etf_excluded.txt": out_dir / "etf_excluded.txt",
                     "etf_excluded.csv": etf_csv},
    )
    write_json(out_dir / "manifest.json", manifest)

    payload = {
        "status": "updated",
        "out_dir": str(out_dir),
        "counts": counts,
        "workbook_source": workbook_source,
        "workbook_age_days": workbook_age,
        "download_stats": stats,
        "manual_not_in_universe": manual_not_in_universe,
        "pending_symbols": sorted(new_pending),
        "stderr_path": stderr_path,
        "manual_path": str(manual_path),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return payload


def build_manifest(*, out_dir: Path, workbook_path: Path, workbook_source: str, workbook_age,
                   workbook_bytes: bytes, pool_csv: Path, all_csv: Path, excl_json: Path,
                   excl_csv: Path, excl_txt: Path, counts: dict, thresholds: dict,
                   generated_symbols: list[str], download_stats: dict, max_last, pending: dict,
                   extra_files: dict) -> dict:
    def entry(p: Path):
        return {"sha256": sha256_bytes(p.read_bytes()), "bytes": p.stat().st_size}

    files = {
        "hkex_ListOfSecurities.xlsx": {"sha256": sha256_bytes(workbook_bytes), "bytes": len(workbook_bytes)},
        "hk_symbols.csv": entry(pool_csv),
        "hk_universe_all.csv": entry(all_csv),
        "monthly_excluded_symbols.json": entry(excl_json),
        "monthly_excluded_symbols.csv": entry(excl_csv),
        "monthly_excluded_symbols.txt": entry(excl_txt),
    }
    for name, p in extra_files.items():
        if p.exists():
            files[name] = entry(p)

    return {
        "updated_at_utc": now_utc().isoformat(),
        "sources": {
            "hkex_list_of_securities_xlsx": base.DEFAULT_HKEX_URL,
            "yahoo_finance_daily_bars": "yfinance",
        },
        "rules": {
            "universe_filter": "HKEX 名單：Equity / REIT（ETF 依 etf.include 開關）+ HKD 計價",
            "pre_scan_generated_exclusions": "30日平均成交額門檻、K線新鮮度、最少有效交易日、取數失敗（兩輪確認）、手動排除",
            **thresholds,
        },
        "counts": counts,
        "workbook": {
            "source": workbook_source,
            "age_days": None if workbook_age is None else round(float(workbook_age), 2),
            "allow_stale": bool(thresholds.get("allow_stale_workbook", False)),
        },
        "download": {
            "requested": download_stats.get("requested"),
            "ok": download_stats.get("ok"),
            "missing": download_stats.get("missing"),
            "missing_by_kind": download_stats.get("missing_by_kind"),
            "failed_batches": download_stats.get("failed_batch_count"),
            "recovered_in_sub_batch": download_stats.get("recovered_in_sub_batch"),
            "recovered_in_rescue": download_stats.get("recovered_in_rescue"),
            "missing_ratio": round(float(download_stats.get("missing_ratio") or 0.0), 5),
            "last_bar_date_max": max_last,
        },
        "pending": {"count": len(pending), "symbols": sorted(pending)},
        "files": files,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Update HK universe cache and monthly exclusion list.")
    parser.add_argument("--config", default=str(ROOT / "config" / "universe_hk.yaml"))
    parser.add_argument("--workspace-dir", default="", help="Override output dir (default: data/universe).")
    parser.add_argument("--max-symbols", type=int, default=0, help="Optional cap for smoke tests.")
    parser.add_argument("--batch", type=int, default=0, help="Override universe.quality.bars_batch.")
    parser.add_argument("--period", default=DEFAULT_PERIOD)
    parser.add_argument("--stderr-path", default="")
    parser.add_argument("--skip-if-fresh-days", type=float, default=0,
                        help="Skip rebuild if manifest/cache files are newer than this many days.")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore freshness guard.")
    parser.add_argument("--allow-stale-workbook", action="store_true",
                        help="Allow reusing a stale HKEX workbook when download fails.")
    args = parser.parse_args()

    cfg = base.load_config(args.config)
    if args.batch and args.batch > 0:
        cfg["universe"]["quality"]["bars_batch"] = int(args.batch)
    if args.allow_stale_workbook:
        cfg["universe"]["hkex"]["allow_stale_workbook"] = True
    run(args, cfg)


if __name__ == "__main__":
    main()
