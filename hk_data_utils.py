#!/usr/bin/env python3
"""港股股票池共用工具：口径配置、流动性判定、yfinance 取数（重试 + 失败分类）。

2026-12-14 重构，与美股 ogtyik/data-share 同一套标准：
- yfinance 只在真正取数时才 import；纯判定逻辑可在无网络、无 yfinance 的环境里单测。
- 取数失败分三类：empty（返回空）/ timeout（超时）/ error（其它异常）。
  整批失败不再直接写「疑似退市」永久排除，而是拆小批重试、单档救援，最后进 pending 两轮确认。
- 任何一档被剔除都必须带 reason；漏斗必须自洽（assert_funnel 不通过就整轮失败）。
"""
from __future__ import annotations

import copy
import random
import signal
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

DEFAULT_HKEX_URL = (
    "https://www.hkex.com.hk/eng/services/trading/securities/securitieslists/ListOfSecurities.xlsx"
)

# ---------------------------------------------------------------------------
# 剔除原因（写进排除清单，下游可据此统计）
# ---------------------------------------------------------------------------
REASON_MANUAL = "manual_exclusion"                 # config/exclude_symbols.txt 命中，优先级最高
REASON_TURNOVER = "avg_turnover_below_min_hkd"     # 30 日平均成交额不足
REASON_STALE = "stale_bars"                        # 最后一根 K 线太旧
REASON_INSUFFICIENT = "insufficient_bars"          # 有效交易日不足
REASON_PRICE = "price_below_min_hkd"               # 收盘价低于门槛（默认关）
REASON_MISSING_CONFIRMED = "no_price_data_confirmed"  # 连续多轮取不到行情

EXCLUSION_REASONS = (
    REASON_MANUAL,
    REASON_TURNOVER,
    REASON_STALE,
    REASON_INSUFFICIENT,
    REASON_PRICE,
    REASON_MISSING_CONFIRMED,
)

# 取数缺失在 pending 里的分类
MISS_KIND_EMPTY = "empty"
MISS_KIND_TIMEOUT = "timeout"
MISS_KIND_ERROR = "error"


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: dict = {
    "universe": {
        "hkex": {
            "url": DEFAULT_HKEX_URL,
            "keep_categories": ["Equity", "Exchange Traded Products", "Real Estate Investment Trusts"],
            "exclude_subcategories": ["Depositary Receipts", "Trading Only Securities"],
            "currency": "HKD",
            "allow_stale_workbook": False,
            "max_workbook_age_days": 45,
        },
        "etf": {
            "include": False,
        },
        "liquidity": {
            "min_avg_turnover_30d_hkd": 15_000_000,
            "window_days": 30,
            "min_valid_days": 15,
            "max_bar_age_days": 10,
        },
        "price": {
            "min_close_hkd": 0.0,  # 0 = 关闭；港股细价股多，默认不动口径
        },
        "quality": {
            "bars_batch": 60,
            "bars_hard_timeout_s": 30,
            "bars_inner_timeout_s": 15,
            "bars_retries": 2,
            "bars_backoff_s": [5, 20, 60],
            "bars_sub_batch": 10,
            "bars_sub_attempts": 2,
            "bars_rescue_batch": 1,
            "bars_rescue_attempts": 2,
            "bars_rescue_pause_s": 5.0,
            "batch_pause_s": [0.15, 0.4],
            "max_missing_ratio": 0.05,
            "min_missing_sample": 20,
        },
        "missing": {
            "confirm_runs": 2,
        },
    },
    "paths": {
        "universe_dir": "data/universe",
        "config_dir": "config",
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path | None = None) -> dict:
    """读 config/universe_hk.yaml，缺省字段用 DEFAULT_CONFIG 补齐。

    - 给了路径但文件不存在 → 直接炸（否则 --config 指错就是静默改口径）；
    - PyYAML 没装 → 给出可执行的报错，而不是裸 ModuleNotFoundError；
    - 返回值永远是深拷贝，调用方改 cfg 不会污染 DEFAULT_CONFIG。
    """
    if not path:
        return copy.deepcopy(DEFAULT_CONFIG)
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"config 文件不存在: {p}")
    try:
        import yaml
    except ModuleNotFoundError as exc:  # pragma: no cover - 只在缺依赖时走到
        raise RuntimeError(
            f"读 {p.name} 需要 PyYAML，但当前环境没有安装（{exc}）。"
            f"请确认 requirements.txt 里含 `PyYAML>=6,<7` 并重新 pip install -r requirements.txt"
        ) from None
    payload = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return _deep_merge(copy.deepcopy(DEFAULT_CONFIG), payload)


def append_log(log_path: str | None, message: str) -> None:
    if not log_path:
        return
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p = Path(log_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {message}\n")


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# 纯判定逻辑（无网络，可单测）
# ---------------------------------------------------------------------------

def bar_age_days(last_date, asof: datetime | None = None):
    """最后一根 bar 距今天数（自然日）。"""
    if last_date is None:
        return None
    asof = asof or now_utc()
    try:
        ts = pd.Timestamp(last_date)
    except Exception:
        return None
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return max(0.0, (asof - ts.tz_convert("UTC")).total_seconds() / 86400.0)


def trailing_avg_turnover(df: pd.DataFrame, idx: int, days: int = 30):
    """成交额口径：Close × Volume 的 N 日均值（港股为 HKD）。"""
    if df is None or idx < 0 or idx >= len(df):
        return None
    left = max(0, idx - days + 1)
    seg = df.iloc[left: idx + 1].dropna(subset=["Close", "Volume"])
    if len(seg) == 0:
        return None
    turnover = seg["Close"].astype(float) * seg["Volume"].astype(float)
    if len(turnover) == 0:
        return None
    return float(turnover.mean())


def valid_days_in_window(df: pd.DataFrame, days: int = 30) -> int:
    if df is None or len(df) == 0:
        return 0
    left = max(0, len(df) - days)
    seg = df.iloc[left:].dropna(subset=["Close", "Volume"])
    return int(len(seg))


def classify_liquidity(*, avg_turnover, valid_days: int, age_days, last_close, cfg: dict):
    """流动性 / 新鲜度 / 价格判定。返回 (decision, detail)，decision='kept' 表示通过。

    顺序有意如此：先判断「数据本身可不可信」（太旧、天数太少），再判断「够不够格」。
    否则一只停牌半年的股票会被一根旧价格算出的成交额误判成「流动性不足」，理由就记错了。
    """
    liq = cfg["universe"]["liquidity"]
    max_age = float(liq["max_bar_age_days"])
    min_days = int(liq["min_valid_days"])
    min_turnover = float(liq["min_avg_turnover_30d_hkd"])
    min_close = float(cfg["universe"]["price"].get("min_close_hkd", 0.0) or 0.0)

    if age_days is not None and age_days > max_age:
        return REASON_STALE, f"last_bar={age_days:.0f}d_ago > {max_age:.0f}d"
    if valid_days < min_days:
        return REASON_INSUFFICIENT, f"valid_days={valid_days} < {min_days}"
    if avg_turnover is None:
        return REASON_INSUFFICIENT, "no turnover data"
    if min_close > 0 and last_close is not None and float(last_close) < min_close:
        return REASON_PRICE, f"close={float(last_close):.3f} < {min_close:.3f}"
    if float(avg_turnover) < min_turnover:
        return REASON_TURNOVER, f"turnover30d={float(avg_turnover):,.0f} < {min_turnover:,.0f}"
    return "kept", ""


def assert_funnel(counts: dict) -> None:
    """漏斗自洽断言：任何一段对不上就抛 AssertionError，整轮不产出新池子。"""
    discovered = int(counts["discovered"])
    etf_excluded = int(counts["etf_excluded"])
    manual = int(counts[REASON_MANUAL])
    gate_kept = int(counts["gate_kept"])
    tradeable = int(counts["tradeable"])
    pending = int(counts["pending"])
    excluded = sum(int(counts.get(k, 0)) for k in EXCLUSION_REASONS if k != REASON_MANUAL)

    if etf_excluded + manual + gate_kept != discovered:
        raise AssertionError(
            f"funnel: etf_excluded({etf_excluded}) + manual({manual}) + gate_kept({gate_kept}) "
            f"!= discovered({discovered})"
        )
    if tradeable + excluded + pending != gate_kept:
        raise AssertionError(
            f"funnel: tradeable({tradeable}) + excluded({excluded}) + pending({pending}) "
            f"!= gate_kept({gate_kept})"
        )
    if int(counts.get("generated_exclusions", excluded + manual)) != excluded + manual:
        raise AssertionError(
            f"funnel: generated_exclusions({counts.get('generated_exclusions')}) != "
            f"excluded({excluded}) + manual({manual})"
        )


# ---------------------------------------------------------------------------
# yfinance 取数（延迟 import；带重试、分类、救援）
# ---------------------------------------------------------------------------

def _yf():
    import yfinance as yf
    return yf


def _hard_timeout_handler(signum, frame):
    raise TimeoutError("hard timeout waiting for yfinance download")


def run_with_hard_timeout(seconds, fn):
    """给 yfinance 调用套硬超时。

    Linux/CI 用 SIGALRM（能真正打断）；Windows 没有 SIGALRM，退化成守护线程 join，
    超时后放弃等待（线程丢弃），至少不会整轮挂死。
    """
    seconds = float(seconds or 0)
    if seconds <= 0:
        return fn()
    if hasattr(signal, "SIGALRM"):
        previous = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _hard_timeout_handler)
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            return fn()
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)

    box: dict = {}

    def runner():
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - 原样转交给主线程
            box["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        raise TimeoutError("hard timeout waiting for yfinance download")
    if "error" in box:
        raise box["error"]
    return box.get("value")


def _frame_with_date(sub: pd.DataFrame) -> pd.DataFrame:
    """把日线索引落成 Date 列。yfinance 有时返回无名索引，reset_index 会给个 'index'，
    下游按列名找 Date 就会全判成空 —— 这里统一兜住。"""
    if isinstance(sub.index, pd.DatetimeIndex) and sub.index.name != "Date":
        sub = sub.copy()
        sub.index = sub.index.rename("Date")
    return sub.reset_index()


def _extract_frames(data, group):
    """把 yfinance 返回拆成 (frames, missing, reason)。reason 非空表示整批无法解析。

    yfinance 的列索引两种布局都见过：(Ticker, Price)（group_by='ticker' 且多档）与
    (Price, Ticker)（单档或旧版本）。这里先判断哪一层是代码，再用 xs 取，而不是
    假定 data[sym] 一定成立 —— 否则「价格在前」的布局会把整批判成失败。
    """
    frames: list[tuple[str, pd.DataFrame]] = []
    missing: set[str] = set()
    if data is None or len(data) == 0:
        return [], set(group), MISS_KIND_EMPTY

    if isinstance(data.columns, pd.MultiIndex):
        if data.columns.nlevels != 2:
            return [], set(group), "multiindex_depth"
        level_values = [set(map(str, data.columns.get_level_values(i))) for i in (0, 1)]
        ticker_level = -1
        for lvl in (0, 1):
            if any(str(s) in level_values[lvl] for s in group):
                ticker_level = lvl
                break
        if ticker_level < 0:
            if len(group) == 1:  # 单档：整体当作这一档的行情
                df = data.copy()
                df.columns = [c[0] for c in df.columns]
                return [(group[0], _frame_with_date(df))], set(), None
            return [], set(group), "unknown_layout"
        for sym in group:
            try:
                sub = data.xs(sym, axis=1, level=ticker_level)
            except KeyError:
                missing.add(sym)
                continue
            if len(sub.dropna(how="all")) == 0:
                missing.add(sym)
                continue
            frames.append((sym, _frame_with_date(sub)))
        return frames, missing, None

    if len(group) == 1:
        return [(group[0], _frame_with_date(data))], set(), None
    return [], set(group), "single_level"


def normalize_frame(df: pd.DataFrame):
    """统一成 Date/Open/High/Low/Close/Volume，去空、按日排序、去时区。"""
    cols = {str(c).lower(): c for c in df.columns}
    needed = [cols.get(k) for k in ("date", "open", "high", "low", "close", "volume")]
    if any(c is None for c in needed):
        return None
    sdf = df[needed].copy()
    sdf.columns = ["Date", "Open", "High", "Low", "Close", "Volume"]
    sdf = sdf.dropna(subset=["Date"]).sort_values("Date")
    if len(sdf) == 0 or sdf[["Open", "High", "Low", "Close"]].dropna(how="all").empty:
        return None
    sdf["Date"] = pd.to_datetime(sdf["Date"], errors="coerce").dt.tz_localize(None)
    sdf = sdf.dropna(subset=["Date"]).reset_index(drop=True)
    return sdf if len(sdf) else None


def chunked(seq, n):
    n = max(1, int(n))
    for i in range(0, len(seq), n):
        yield seq[i: i + n]


def _download_batch(group: list[str], *, period: str, cfg: dict, stderr_path: str | None, phase: str):
    """下一批。返回 (bars, missing_reasons: dict[symbol -> empty/timeout/error])。"""
    q = cfg["universe"]["quality"]
    hard = float(q["bars_hard_timeout_s"])
    inner = int(q["bars_inner_timeout_s"])
    retries = int(q["bars_retries"])
    backoff = [float(x) for x in (q.get("bars_backoff_s") or [5, 20, 60])]

    yf = _yf()
    tickers = " ".join(group)
    data, kind = None, None
    for attempt in range(1, retries + 2):
        try:
            data = run_with_hard_timeout(
                hard,
                lambda: yf.download(
                    tickers=tickers, period=period, interval="1d", auto_adjust=False,
                    group_by="ticker", progress=False, threads=False, prepost=False,
                    timeout=inner,
                ),
            )
            if data is not None and len(data) != 0:
                kind = None
                break
            kind = MISS_KIND_EMPTY
        except TimeoutError:
            kind = MISS_KIND_TIMEOUT
        except Exception as exc:  # noqa: BLE001 - 分类后重试
            msg = f"{type(exc).__name__}: {exc}"
            kind = MISS_KIND_TIMEOUT if "timeout" in msg.lower() else MISS_KIND_ERROR
        append_log(stderr_path, f"{phase}_RETRY attempt={attempt} size={len(group)} kind={kind} sample={group[:3]}")
        if attempt <= retries:
            time.sleep(backoff[min(attempt - 1, len(backoff) - 1)] + random.uniform(0.0, 1.0))

    if data is None or len(data) == 0:
        append_log(stderr_path, f"{phase}_BATCH_FAIL size={len(group)} kind={kind} sample={group[:5]}")
        return {}, {s: (kind or MISS_KIND_EMPTY) for s in group}

    frames, missing, reason = _extract_frames(data, group)
    if reason:
        append_log(stderr_path, f"{phase}_BATCH_FAIL size={len(group)} kind={reason}")
        return {}, {s: reason for s in group}

    bars: dict = {}
    for sym, df in frames:
        nd = normalize_frame(df)
        if nd is None:
            missing.add(sym)
        else:
            bars[sym] = nd
    return bars, {s: MISS_KIND_EMPTY for s in missing}


def download_with_retry(symbols: list[str], period: str, stderr_path: str | None, cfg: dict, phase: str,
                        downloader=None):
    """三段式取数：整批 → 失败批拆小批重试 → 单档慢速救援。

    返回 (bars, missing_reasons, stats)。取不到的档由上层决定「挂 pending」还是「剔除」，
    这一层只负责分类，绝不写永久排除。
    """
    q = cfg["universe"]["quality"]
    batch = int(q["bars_batch"])
    sub_batch = int(q["bars_sub_batch"])
    sub_attempts = int(q.get("bars_sub_attempts", 2))
    rescue_batch = int(q.get("bars_rescue_batch", 1))
    rescue_attempts = int(q.get("bars_rescue_attempts", 0))
    rescue_pause = float(q.get("bars_rescue_pause_s", 0.0))
    pauses = (q.get("batch_pause_s") or [0.15, 0.4])
    pause_lo, pause_hi = float(pauses[0]), float(pauses[1] if len(pauses) > 1 else pauses[0])
    downloader = downloader or (lambda group: _download_batch(
        group, period=period, cfg=cfg, stderr_path=stderr_path, phase=phase))

    total = len(symbols)
    bars: dict = {}
    missing: dict[str, str] = {}
    failed_batches: list[dict] = []
    recovered_sub = 0
    recovered_rescue = 0

    groups = list(chunked(symbols, batch))
    for idx, group in enumerate(groups, start=1):
        append_log(stderr_path, f"{phase}_BATCH_START batch={idx}/{len(groups)} size={len(group)}")
        b, m = downloader(group)
        bars.update(b)
        for sym, kind in m.items():
            missing[sym] = kind
        if len(b) == 0 and m:
            failed_batches.append({"batch": idx, "size": len(group),
                                   "kind": sorted(set(m.values())), "sample": group[:5]})
        missing = {s: k for s, k in missing.items() if s not in bars}
        time.sleep(pause_lo + random.uniform(0.0, pause_hi))

    # 第二轮：失败批拆小批重试（同一批里通常只有 1~2 档是硬骨头，不该拖累整批）
    retry_pool = [s for s in symbols if s in missing]
    for _ in range(max(0, sub_attempts)):
        if not retry_pool:
            break
        append_log(stderr_path, f"{phase}_SUBBATCH_PASS remaining={len(retry_pool)} size={sub_batch}")
        still: list[str] = []
        for group in chunked(retry_pool, sub_batch):
            b, m = downloader(group)
            bars.update(b)
            recovered_sub += len(b)
            still.extend(s for s in m if s not in b)
        missing = {s: k for s, k in missing.items() if s not in bars}
        retry_pool = still

    # 第三轮：还剩的多半撞上 IP 限流窗口，改成单档慢速扫
    if retry_pool and rescue_attempts > 0:
        append_log(stderr_path, f"{phase}_RESCUE start failed={len(retry_pool)} "
                                f"pause={rescue_pause}s attempts={rescue_attempts}")
        for attempt in range(rescue_attempts):
            still = []
            for group in chunked(retry_pool, rescue_batch):
                b, m = downloader(group)
                bars.update(b)
                recovered_rescue += len(b)
                still.extend(s for s in m if s not in b)
                if rescue_pause:
                    time.sleep(rescue_pause)
            append_log(stderr_path, f"{phase}_RESCUE attempt={attempt + 1} "
                                    f"recovered={len(retry_pool) - len(still)} still={len(still)}")
            retry_pool = still
            missing = {s: k for s, k in missing.items() if s not in bars}
            if not retry_pool:
                break
            time.sleep(5.0 * (attempt + 1))

    missing = {s: k for s, k in missing.items() if s not in bars}
    stats = {
        "requested": total,
        "ok": len(bars),
        "missing": len(missing),
        "missing_by_kind": {k: sum(1 for v in missing.values() if v == k) for k in
                            (MISS_KIND_EMPTY, MISS_KIND_TIMEOUT, MISS_KIND_ERROR)},
        "failed_batches": failed_batches,
        "failed_batch_count": len(failed_batches),
        "recovered_in_sub_batch": recovered_sub,
        "recovered_in_rescue": recovered_rescue,
        "missing_ratio": (len(missing) / total) if total else 0.0,
    }
    append_log(stderr_path, f"{phase}_SUMMARY requested={total} ok={stats['ok']} missing={stats['missing']} "
                            f"by_kind={stats['missing_by_kind']} failed_batches={stats['failed_batch_count']}")
    return bars, missing, stats
