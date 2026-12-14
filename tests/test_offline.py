#!/usr/bin/env python3
"""离线自测：不需要网络、不需要 yfinance、不需要 openpyxl。

覆盖：
1) 纯判定逻辑（流动性/新鲜度/价格分类、成交额与有效天数口径、漏斗断言、取数返回结构解析）
2) 取数三段式（整批失败 → 拆小批 → 单档救援）与失败分类
3) HKEX 表口径（类别/币种/子类别、同码去重的优先级、手动排除清单解析）
4) 端到端：名单 → ETF 开关 → 手动排除 → 流动性判定 → pending 两轮确认 → 漏斗断言 → 出池
5) 配置契约：config/universe_hk.yaml 认得全、requirements.txt 不缺依赖
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import hk_data_utils as base  # noqa: E402
import hk_universe as uni  # noqa: E402
import update_symbol_universe as upd  # noqa: E402


def make_bars(*, days_ago: int, n: int, close: float, volume: float) -> pd.DataFrame:
    end = datetime.now(timezone.utc).date() - timedelta(days=days_ago)
    dates = pd.bdate_range(end=end, periods=n)
    return pd.DataFrame({
        "Date": dates, "Open": close, "High": close, "Low": close, "Close": close, "Volume": volume,
    })


def fast_cfg(**overrides) -> dict:
    cfg = base.load_config(None)
    cfg["universe"]["quality"].update({
        "bars_batch": 5, "bars_sub_batch": 2, "bars_sub_attempts": 2,
        "bars_rescue_batch": 1, "bars_rescue_attempts": 2, "bars_rescue_pause_s": 0.0,
        "batch_pause_s": [0.0, 0.0], "bars_backoff_s": [0.0], "bars_retries": 0,
        "max_missing_ratio": 0.9, "min_missing_sample": 100,
    })
    for key, value in overrides.items():
        cfg["universe"][key].update(value) if isinstance(value, dict) else cfg["universe"].__setitem__(key, value)
    return cfg


class PureLogicTests(unittest.TestCase):
    def setUp(self):
        self.cfg = base.load_config(None)

    def test_liquidity_classification(self):
        c = self.cfg
        kept = base.classify_liquidity(avg_turnover=5e8, valid_days=30, age_days=1, last_close=10, cfg=c)
        self.assertEqual(kept[0], "kept")
        self.assertEqual(base.classify_liquidity(avg_turnover=1e6, valid_days=30, age_days=1,
                                                last_close=10, cfg=c)[0], base.REASON_TURNOVER)
        self.assertEqual(base.classify_liquidity(avg_turnover=5e8, valid_days=30, age_days=60,
                                                last_close=10, cfg=c)[0], base.REASON_STALE)
        self.assertEqual(base.classify_liquidity(avg_turnover=5e8, valid_days=5, age_days=1,
                                                last_close=10, cfg=c)[0], base.REASON_INSUFFICIENT)
        self.assertEqual(base.classify_liquidity(avg_turnover=None, valid_days=30, age_days=1,
                                                last_close=10, cfg=c)[0], base.REASON_INSUFFICIENT)

    def test_stale_beats_turnover(self):
        """停牌半年的票不能被一根旧价格算出的成交额冠上「流动性不足」的理由。"""
        decision, detail = base.classify_liquidity(avg_turnover=1e3, valid_days=30, age_days=200,
                                                   last_close=1, cfg=self.cfg)
        self.assertEqual(decision, base.REASON_STALE)
        self.assertIn("last_bar", detail)

    def test_price_gate_off_by_default(self):
        decision, _ = base.classify_liquidity(avg_turnover=5e8, valid_days=30, age_days=1,
                                              last_close=0.05, cfg=self.cfg)
        self.assertEqual(decision, "kept")
        on = base.load_config(None)
        on["universe"]["price"]["min_close_hkd"] = 1.0
        self.assertEqual(base.classify_liquidity(avg_turnover=5e8, valid_days=30, age_days=1,
                                                last_close=0.05, cfg=on)[0], base.REASON_PRICE)

    def test_threshold_comes_from_config(self):
        cfg = base.load_config(None)
        cfg["universe"]["liquidity"]["min_avg_turnover_30d_hkd"] = 100_000_000
        self.assertEqual(base.classify_liquidity(avg_turnover=5e7, valid_days=30, age_days=1,
                                                last_close=10, cfg=cfg)[0], base.REASON_TURNOVER)

    def test_turnover_and_valid_days_use_hkd_amount(self):
        df = make_bars(days_ago=1, n=40, close=10.0, volume=2_000_000)
        self.assertAlmostEqual(base.trailing_avg_turnover(df, len(df) - 1, days=30), 2e7, places=0)
        self.assertEqual(base.valid_days_in_window(df, days=30), 30)  # 40 行里取最后 30 行
        self.assertIsNone(base.trailing_avg_turnover(df, -1))

    def test_funnel_assert(self):
        ok = {
            "discovered": 10, "etf_excluded": 1, "manual_exclusion": 1, "gate_kept": 8,
            "avg_turnover_below_min_hkd": 3, "stale_bars": 1, "insufficient_bars": 1,
            "price_below_min_hkd": 0, "no_price_data_confirmed": 0,
            "tradeable": 2, "pending": 1, "generated_exclusions": 6,
        }
        base.assert_funnel(ok)  # 2 tradeable + 5 excluded + 1 pending == 8 gate_kept

        bad = dict(ok, tradeable=3)
        with self.assertRaises(AssertionError):
            base.assert_funnel(bad)

        # 同一档被算两次（手动排除 + 又被记成流动性）→ 必须炸
        dup = dict(ok, manual_exclusion=2, generated_exclusions=7)
        with self.assertRaises(AssertionError):
            base.assert_funnel(dup)

    def test_normalize_frame(self):
        raw = pd.DataFrame({
            "Date": ["2026-01-05", "2026-01-02"], "Open": [1, 1], "High": [1, 1],
            "Low": [1, 1], "Close": [1, 1], "Volume": [10, 20],
        })
        out = base.normalize_frame(raw)
        self.assertEqual(list(out.columns), ["Date", "Open", "High", "Low", "Close", "Volume"])
        self.assertEqual(str(out["Date"].iloc[0].date()), "2026-01-02")  # 已按日排序
        self.assertIsNone(base.normalize_frame(pd.DataFrame({"Date": ["2026-01-02"]})))

    def test_extract_frames_multiindex(self):
        """两种列布局都要能拆开：(Ticker, Price) 与 (Price, Ticker)。"""
        idx = pd.date_range("2026-01-01", periods=3)
        prices = ["Open", "High", "Low", "Close", "Volume"]

        ticker_first = pd.DataFrame(
            1.0, index=idx, columns=pd.MultiIndex.from_product([["0001.HK", "0005.HK"], prices]))
        frames, missing, reason = base._extract_frames(ticker_first, ["0001.HK", "0005.HK"])
        self.assertIsNone(reason)
        self.assertEqual(sorted(s for s, _ in frames), ["0001.HK", "0005.HK"])
        self.assertEqual(missing, set())

        price_first = pd.DataFrame(
            1.0, index=idx, columns=pd.MultiIndex.from_product([prices, ["0001.HK", "0005.HK"]]))
        frames2, missing2, reason2 = base._extract_frames(price_first, ["0001.HK", "0005.HK"])
        self.assertIsNone(reason2)
        self.assertEqual(sorted(s for s, _ in frames2), ["0001.HK", "0005.HK"])

        # 一档全空 → 归到 missing，另一档要保住
        hollow = price_first.copy()
        for col in price_first.columns:
            if col[1] == "0005.HK":
                hollow[col] = float("nan")
        frames3, missing3, _ = base._extract_frames(hollow, ["0001.HK", "0005.HK"])
        self.assertEqual([s for s, _ in frames3], ["0001.HK"])
        self.assertEqual(missing3, {"0005.HK"})

        # 单档 + 已被摊平的列名
        flat = pd.DataFrame({"Open": 1, "High": 1, "Low": 1, "Close": 1, "Volume": 1}, index=idx)
        frames4, _, reason4 = base._extract_frames(flat, ["0001.HK"])
        self.assertIsNone(reason4)
        self.assertEqual(len(frames4), 1)

        # 索引没名字时 reset_index 会给 'index'，必须兜住成 Date，否则整批会被判空
        unnamed = pd.DataFrame(
            {("A.HK", f): 1.0 for f in prices}, index=pd.DatetimeIndex(idx))
        frames5, _, _ = base._extract_frames(unnamed, ["A.HK"])
        self.assertEqual(frames5[0][1].columns[0], "Date")
        self.assertIsNotNone(base.normalize_frame(frames5[0][1]))

    def test_hard_timeout(self):
        self.assertEqual(base.run_with_hard_timeout(5, lambda: 42), 42)
        with self.assertRaises(TimeoutError):
            base.run_with_hard_timeout(0.2, lambda: time.sleep(2))


class DownloadRetryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.log = str(Path(self.tmp) / "dl.log")
        self.cfg = fast_cfg()

    def test_whole_batch_failure_recovers_in_sub_batch(self):
        symbols = [f"{i:04d}.HK" for i in range(1, 6)]

        def downloader(group):
            if len(group) > 2:  # 整批失败（模拟一次 timeout 拖垮整批）
                return {}, {s: base.MISS_KIND_TIMEOUT for s in group}
            return {s: make_bars(days_ago=1, n=40, close=10.0, volume=1e7) for s in group}, {}

        bars, missing, stats = base.download_with_retry(symbols, "2mo", self.log, self.cfg, "TEST",
                                                       downloader=downloader)
        self.assertEqual(len(bars), 5)
        self.assertEqual(missing, {})
        self.assertEqual(stats["failed_batch_count"], 1)
        self.assertEqual(stats["recovered_in_sub_batch"], 5)

    def test_rescue_round_saves_stubborn_symbol(self):
        symbols = ["AAA.HK", "BBB.HK", "CCC.HK"]

        def downloader(group):
            if len(group) == 1:
                return {group[0]: make_bars(days_ago=1, n=40, close=5.0, volume=1e7)}, {}
            return {}, {s: base.MISS_KIND_ERROR for s in group}

        bars, missing, stats = base.download_with_retry(symbols, "2mo", self.log, self.cfg, "TEST",
                                                       downloader=downloader)
        self.assertEqual(set(bars), set(symbols))
        self.assertEqual(missing, {})
        self.assertGreater(stats["recovered_in_rescue"], 0)

    def test_dead_symbol_stays_classified_missing(self):
        def downloader(group):
            return {}, {s: base.MISS_KIND_EMPTY for s in group}

        bars, missing, stats = base.download_with_retry(["AAA.HK"], "2mo", self.log, self.cfg, "TEST",
                                                       downloader=downloader)
        self.assertEqual(bars, {})
        self.assertEqual(missing, {"AAA.HK": base.MISS_KIND_EMPTY})
        self.assertEqual(stats["missing_ratio"], 1.0)


class UniverseParseTests(unittest.TestCase):
    def setUp(self):
        self.cfg = base.load_config(None)

    def _workbook(self):
        return pd.DataFrame({
            "Stock Code": ["1", "1", "5", "900", "2999", "8001", "700", "9999"],
            "Name of Securities": ["CKH", "CKH ETP", "HSBC", "USD counter", "DR", "Trading only",
                                   "Tencent", "Bond"],
            "Category": ["Equity", "Exchange Traded Products", "Equity", "Equity", "Equity",
                         "Equity", "Equity", "Debt Securities"],
            "Sub-Category": ["", "", "", "", "Depositary Receipts", "Trading Only Securities", "", ""],
            "Trading Currency": ["HKD", "HKD", "HKD", "USD", "HKD", "HKD", "HKD", "HKD"],
        })

    def test_parse_applies_category_currency_and_dedupe_priority(self):
        with mock.patch.object(uni.pd, "read_excel", return_value=self._workbook()):
            df = uni.parse_hkex_workbook(Path("dummy.xlsx"), cfg=self.cfg)
        symbols = set(df["symbol"])
        self.assertEqual(symbols, {"0001.HK", "0005.HK", "0700.HK"})  # 900 USD / 2999 DR / 8001 trading-only 被剔
        self.assertEqual(df.loc[df["symbol"] == "0001.HK", "category"].iloc[0], "Equity")  # 同码保留 Equity

    def test_parse_raises_on_changed_schema(self):
        bad = pd.DataFrame({"Stock Code": ["1"], "Name of Securities": ["X"]})
        with mock.patch.object(uni.pd, "read_excel", return_value=bad):
            with self.assertRaises(RuntimeError):
                uni.parse_hkex_workbook(Path("dummy.xlsx"), cfg=self.cfg)

    def test_manual_codes_normalization(self):
        tmp = Path(tempfile.mkdtemp())
        (tmp / uni.MANUAL_EXCLUSION_FILENAME).write_text(
            "# comment\n0001\n5.HK\n9988 # inline note\n\n", encoding="utf-8")
        self.assertEqual(uni.read_manual_codes(tmp), {"0001", "0005", "9988"})

    def test_stale_workbook_is_reused_only_when_allowed(self):
        tmp = Path(tempfile.mkdtemp())
        target = tmp / "hkex.xlsx"
        target.write_bytes(b"x" * 1000)  # 1KB 的假文件
        import os
        old = time.time() - 100 * 86400
        os.utime(target, (old, old))

        cfg = base.load_config(None)
        cfg["universe"]["hkex"]["url"] = "http://127.0.0.1:9/never"   # 必失败
        with mock.patch.object(uni.time, "sleep", return_value=None):
            with self.assertRaises(RuntimeError):            # 默认：宁可失败也不用 100 天前的名单
                uni.download_hkex_workbook(target, cfg=cfg)
            cfg["universe"]["hkex"]["allow_stale_workbook"] = True
            path, source = uni.download_hkex_workbook(target, cfg=cfg)
        self.assertEqual(source, "stale_cache")
        self.assertEqual(path, target)


class ConfigContractTests(unittest.TestCase):
    def test_repo_config_parses(self):
        path = ROOT / "config" / "universe_hk.yaml"
        self.assertTrue(path.exists(), "config/universe_hk.yaml 不存在")
        cfg = base.load_config(path)
        self.assertFalse(cfg["universe"]["etf"]["include"])
        self.assertEqual(cfg["universe"]["liquidity"]["min_avg_turnover_30d_hkd"], 15_000_000)
        self.assertEqual(cfg["universe"]["missing"]["confirm_runs"], 2)
        self.assertFalse(cfg["universe"]["hkex"]["allow_stale_workbook"])

    def test_repo_config_has_no_unknown_keys(self):
        import yaml
        raw = yaml.safe_load((ROOT / "config" / "universe_hk.yaml").read_text(encoding="utf-8")) or {}

        def walk(node, ref, path=""):
            for k, v in (node or {}).items():
                here = f"{path}.{k}" if path else k
                self.assertIn(k, ref, f"config/universe_hk.yaml 里的 {here} 在默认配置里不存在（拼错就静默失效）")
                if isinstance(v, dict):
                    walk(v, ref[k], here)

        walk(raw, base.DEFAULT_CONFIG)

    def test_missing_config_path_raises(self):
        with self.assertRaises(FileNotFoundError):
            base.load_config(ROOT / "config" / "does-not-exist.yaml")

    def test_load_config_does_not_share_state(self):
        a = base.load_config(None)
        a["universe"]["quality"]["bars_batch"] = 999
        self.assertNotEqual(base.load_config(None)["universe"]["quality"]["bars_batch"], 999)

    def test_requirements_cover_runtime(self):
        req = ROOT / "requirements.txt"
        deps = [ln.strip().lower() for ln in req.read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")]
        for need in ("yfinance", "pandas", "numpy", "openpyxl", "pyyaml"):
            self.assertTrue(any(d.startswith(need) for d in deps), f"requirements.txt 缺 {need}：{deps}")


class EndToEndTests(unittest.TestCase):
    BARS = {
        "0001.HK": make_bars(days_ago=1, n=40, close=60.0, volume=2e7),   # 大成交额，留
        "0005.HK": make_bars(days_ago=1, n=40, close=60.0, volume=1e4),   # 成交额不足
        "0010.HK": make_bars(days_ago=90, n=40, close=60.0, volume=2e7),  # 太旧
        "0020.HK": make_bars(days_ago=1, n=5, close=60.0, volume=2e7),    # 天数不足
        "0700.HK": make_bars(days_ago=1, n=40, close=300.0, volume=2e6),  # 大成交额，留
    }  # 0030.HK 故意没有行情 → pending；0999.HK 是 ETF

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        (self.root / "config").mkdir(parents=True, exist_ok=True)
        (self.root / "data" / "universe").mkdir(parents=True, exist_ok=True)
        self.workbook = self.root / "data" / "universe" / "hkex_ListOfSecurities.xlsx"
        self.workbook.parent.mkdir(parents=True, exist_ok=True)
        self.workbook.write_bytes(b"fake-xlsx-bytes")

        rows = [
            ("0001", "CKH", "Equity", "HKD"),
            ("0005", "SMALL", "Equity", "HKD"),
            ("0010", "STALE", "Equity", "HKD"),
            ("0020", "NEWCO", "Equity", "HKD"),
            ("0030", "GONE", "Equity", "HKD"),
            ("0700", "TENCENT", "Equity", "HKD"),
            ("0999", "TRACKER", "Exchange Traded Products", "HKD"),
        ]
        self.universe = pd.DataFrame([
            {"stock_code": c, "symbol": f"{c}.HK", "name": n, "category": cat,
             "sub_category": "", "currency": cur}
            for c, n, cat, cur in rows
        ])
        self.cfg = fast_cfg()
        self.patches = [
            mock.patch.object(upd, "ROOT", self.root),
            mock.patch.object(uni, "download_hkex_workbook",
                              side_effect=lambda target, cfg=None, log_path=None: (self.workbook, "live")),
            mock.patch.object(uni, "parse_hkex_workbook", side_effect=lambda path, cfg=None: self.universe.copy()),
            mock.patch.object(base, "download_with_retry", side_effect=self._fake_download),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.tmpdir.cleanup()

    def _fake_download(self, symbols, period, stderr_path, cfg, phase, downloader=None):
        bars = {s: self.BARS[s] for s in symbols if s in self.BARS}
        missing = {s: base.MISS_KIND_EMPTY for s in symbols if s not in self.BARS}
        stats = {
            "requested": len(symbols), "ok": len(bars), "missing": len(missing),
            "missing_by_kind": {base.MISS_KIND_EMPTY: len(missing), base.MISS_KIND_TIMEOUT: 0,
                                base.MISS_KIND_ERROR: 0},
            "failed_batches": [], "failed_batch_count": 0,
            "recovered_in_sub_batch": 0, "recovered_in_rescue": 0,
            "missing_ratio": (len(missing) / len(symbols)) if symbols else 0.0,
        }
        return bars, missing, stats

    def _run(self, cfg=None):
        args = upd.argparse.Namespace(
            config="", workspace_dir="", max_symbols=0, batch=0, period="2mo",
            stderr_path=str(self.root / ".tmp" / "u.log"), skip_if_fresh_days=0, force_refresh=True,
            allow_stale_workbook=False,
        )
        return upd.run(args, cfg or self.cfg)

    def test_pipeline_pending_and_two_run_confirmation(self):
        out = self._run()
        counts = out["counts"]
        base.assert_funnel(counts)
        self.assertEqual(counts["discovered"], 7)
        self.assertEqual(counts["etf_excluded"], 1)             # 0999 被 ETF 开关剔掉
        self.assertEqual(counts["gate_kept"], 6)
        self.assertEqual(counts["avg_turnover_below_min_hkd"], 1)   # 0005
        self.assertEqual(counts["stale_bars"], 1)                   # 0010
        self.assertEqual(counts["insufficient_bars"], 1)            # 0020
        self.assertEqual(counts["pending"], 1)                      # 0030 第一轮
        self.assertEqual(counts["tradeable"], 2)                    # 0001 + 0700

        pool = pd.read_csv(self.root / "data" / "universe" / "hk_symbols.csv")
        self.assertEqual(set(pool["symbol"]), {"0001.HK", "0700.HK"})

        etf_txt = (self.root / "data" / "universe" / "etf_excluded.txt").read_text(encoding="utf-8")
        self.assertIn("0999.HK", etf_txt)

        pending = json.loads((self.root / "data" / "universe" / "pending_symbols.json").read_text(encoding="utf-8"))
        self.assertEqual(pending["pending_symbols"], ["0030.HK"])
        self.assertEqual(pending["pending"]["0030.HK"]["runs"], 1)

        manifest = json.loads((self.root / "data" / "universe" / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"], counts)
        self.assertEqual(manifest["thresholds_source"] if "thresholds_source" in manifest else
                         manifest["rules"]["thresholds_source"], "config/universe_hk.yaml")

        # 第二轮：0030 由 pending 转永久排除
        out2 = self._run()
        c2 = out2["counts"]
        base.assert_funnel(c2)
        self.assertEqual(c2["pending"], 0)
        self.assertEqual(c2["no_price_data_confirmed"], 1)
        self.assertEqual(c2["tradeable"], 2)
        excl = json.loads(
            (self.root / "data" / "universe" / "monthly_excluded_symbols.json").read_text(encoding="utf-8"))
        self.assertIn("0030.HK", excl["generated_symbols"])
        self.assertEqual(excl["pending_symbols"], [])

    def test_manual_exclusion_overrides_liquidity_and_pending(self):
        """手动排除命中「已被流动性剔」和「本来会进 pending」的标的时只能算一次。"""
        (self.root / "config" / uni.MANUAL_EXCLUSION_FILENAME).write_text(
            "# manual\n0005\n0030.HK\n", encoding="utf-8")
        out = self._run()
        counts = out["counts"]
        base.assert_funnel(counts)                       # 修前这里会炸：同一档被算两次
        self.assertEqual(counts["manual_exclusion"], 2)  # 0005 + 0030
        self.assertEqual(counts["avg_turnover_below_min_hkd"], 0)  # 0005 改记 manual，不再叠加
        self.assertEqual(counts["pending"], 0)                     # 手动排除立即生效，不等两轮
        self.assertEqual(counts["tradeable"], 2)                   # 0001 + 0700

        excl = json.loads(
            (self.root / "data" / "universe" / "monthly_excluded_symbols.json").read_text(encoding="utf-8"))
        reasons = {r["symbol"]: r["reason"] for r in excl["rows"]}
        self.assertEqual(reasons["0005.HK"], base.REASON_MANUAL)
        self.assertEqual(reasons["0030.HK"], base.REASON_MANUAL)
        self.assertEqual(len(reasons), len(excl["rows"]))  # 每档只有一行

        # 再跑一轮：手动排除不会因为两轮确认被改记成 no_price_data_confirmed
        out2 = self._run()
        base.assert_funnel(out2["counts"])
        self.assertEqual(out2["counts"]["manual_exclusion"], 2)
        self.assertEqual(out2["counts"]["no_price_data_confirmed"], 0)

    def test_missing_ratio_gate_raises(self):
        strict = fast_cfg()
        strict["universe"]["quality"]["max_missing_ratio"] = 0.01
        strict["universe"]["quality"]["min_missing_sample"] = 1
        with self.assertRaises(RuntimeError):
            self._run(strict)

    def test_skip_if_fresh(self):
        self._run()
        args = upd.argparse.Namespace(
            config="", workspace_dir="", max_symbols=0, batch=0, period="2mo",
            stderr_path=str(self.root / ".tmp" / "u.log"), skip_if_fresh_days=25, force_refresh=False,
            allow_stale_workbook=False,
        )
        out = upd.run(args, self.cfg)
        self.assertEqual(out["status"], "skipped_fresh_cache")


if __name__ == "__main__":
    unittest.main(verbosity=2)
