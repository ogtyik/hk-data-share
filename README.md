# hk-data-share

港股股票池的唯一真源仓。每月由 GitHub Actions 跑一次，产出**当月可扫的港股池**，供上游各个扫描器直接读取；
池子之外的一切（被剔除的标的、被暂缓的标的）都必须有据可查。

---

## 1. 产出物

| 文件 | 说明 |
| --- | --- |
| `data/universe/hk_symbols.csv` | **可扫池**（本仓唯一对外契约）。列：`stock_code, symbol, name, category, sub_category, currency` |
| `data/universe/hk_universe_all.csv` | 解析后的完整名单（含 ETF、含被剔除的），只用于审计与复算 |
| `data/universe/monthly_excluded_symbols.json` | 月度排除清单（含 thresholds / counts / by_reason / 逐档 rows / generated_symbols） |
| `data/universe/monthly_excluded_symbols.csv` | 同上，逐档一行，给人看 |
| `data/universe/monthly_excluded_symbols.txt` | 只有代码，给下游脚本用 |
| `data/universe/pending_symbols.json` | 取不到行情、还没确认的标的（**不是排除**，本月不扫、下月重判） |
| `data/universe/filter_decisions.csv` | 每一档的判定结果（kept 或某个 reason + detail），拿它就能回答「为什么这档不在池里」 |
| `data/universe/etf_excluded.{csv,txt}` | 被 ETF 开关剔掉的清单 |
| `data/universe/manifest.json` | 来源、口径、counts（漏斗）、download 统计、每个文件的 sha256 |
| `data/universe/hkex_ListOfSecurities.xlsx` | 本轮用到的 HKEX 原始名单 |

> **契约变更（2026-12-14）**：`hk_symbols.csv` 以前是「HKEX 全名单」，现在是「过滤后的可扫池」。
> 想拿全名单请读 `hk_universe_all.csv`。下游若原本自己再叠一遍排除清单，叠了也无害（幂等）。

---

## 2. 口径契约（全部在 `config/universe_hk.yaml`）

| 项 | 默认 | 后果 |
| --- | --- | --- |
| `universe.hkex.keep_categories` | Equity / ETP / REIT | 名单里只有这三类进池 |
| `universe.hkex.exclude_subcategories` | Depositary Receipts / Trading Only | ADR、仅交易证券不进池 |
| `universe.hkex.currency` | HKD | 美元/人民币柜台不进池（避免同一标的双计） |
| `universe.etf.include` | **false** | 关：池里没有 ETF（278 档 ETP 被剔，留清单备查）。开：ETF 与正股同标准 |
| `universe.liquidity.min_avg_turnover_30d_hkd` | 15,000,000 | 30 日平均成交额（HKD）低于此值 → `avg_turnover_below_min_hkd` |
| `universe.liquidity.window_days` | 30 | 成交额与有效天数的窗口 |
| `universe.liquidity.min_valid_days` | 15 | 窗口内有效交易日不足 → `insufficient_bars` |
| `universe.liquidity.max_bar_age_days` | 10 | 最后一根 K 线超过 N 天 → `stale_bars`（停牌/退市嫌疑） |
| `universe.price.min_close_hkd` | 0.0（关） | 设成 1.0 就剔掉 1 港元以下的细价股 → `price_below_min_hkd` |
| `universe.missing.confirm_runs` | 2 | 取不到行情要连续 N 轮才写永久排除；=1 就退回「一次失误就踢掉」 |
| `universe.quality.max_missing_ratio` | 0.05 | 下载缺失比例超闸 → 整轮失败，不产出新池子 |
| `universe.hkex.allow_stale_workbook` | false | 下载 HKEX 名单失败时是否允许复用旧 xlsx |

判定顺序是刻意的：**先判数据可信度（太旧 / 天数太少），再判够不够格（价格 / 成交额）**。
否则一只停牌半年的票会被一根旧价格算出的成交额贴上「流动性不足」的错误理由。

手动排除：`config/exclude_symbols.txt`，一行一个（写 `0001` 或 `0001.HK` 都行，`#` 后是注释）。
**手动排除优先级最高**：命中的标的本轮直接不取数，排除清单里只留一条 `manual_exclusion`，
不会同时被记成流动性不足、也不会进 pending。

---

## 3. 取数失败怎么处理（本次修复的核心）

旧逻辑的病灶：`yfinance` 一批（默认 80 档）里只要有一个硬超时把整批打断，代码就把**整批**打上
`download_miss_or_possibly_delisted` 写进排除清单。2026-12-01 那轮日志里 `1050.HK`、`3435.HK` 等
至少 2 档就是这样被误判成「疑似退市」的。

现在改成三段式：

1. **整批下载** → 失败分三类：`empty` / `timeout` / `error`（不再混成一个 misses）。
2. **失败批拆小批重试**（`bars_sub_batch`，默认 10 档，2 轮）—— 一批里通常只有 1~2 档是硬骨头。
3. **单档慢速救援**（`bars_rescue_attempts`，默认 2 轮，每档之间停 `bars_rescue_pause_s`）—— 撞 IP 限流时加并发只会更糟。

三轮之后仍取不到的：

- 进 `pending_symbols.json`，`runs=1`，本月**不扫但不算排除**；
- 下个月还在 → `runs=2` → 写 `no_price_data_confirmed` 永久排除；
- 恢复了 → 自动回池（排除清单每月重写，不是累加）。

`pending` 的档同时被 `fetch_hk_universe` 当「暂缓」剔出池子，所以扫描器不会去扫没数据的票。

---

## 4. 漏斗（`assert_funnel` 不通过就整轮失败）

```
discovered = etf_excluded + manual_exclusion + gate_kept
gate_kept  = tradeable + excluded(五类) + pending
generated_exclusions = excluded + manual_exclusion
```

`counts` 是 manifest 与排除清单共用的同一份，任何一段对不上都不会写出新池子。
另外写盘前会查重：同一标的在排除清单里出现两次直接 `RuntimeError`（那种情况漏斗必炸）。

---

## 5. 运行

```bash
# 全量（默认读 config/universe_hk.yaml，输出到 data/universe）
python scripts/update_symbol_universe.py

# 25 天内跑过就跳过（workflow 用的就是这个；手动重跑加 --force-refresh）
python scripts/update_symbol_universe.py --skip-if-fresh-days 25
python scripts/update_symbol_universe.py --force-refresh

# 小样本冒烟
python scripts/update_symbol_universe.py --max-symbols 50 --force-refresh

# 离线自测（不需要网络 / yfinance）
python -m unittest discover -s tests -p "test_offline.py" -v
```

自测必须带 `-p "test_offline.py"`：本机常同时存在别的仓的历史用例，`discover -s tests` 会把它们一起扫进来。

workflow：`.github/workflows/update-universe-cache.yml`（每月 1 日 01:00 UTC，含依赖校验 + 离线自测）。
任何一步失败都会让整轮失败，**不会**带着半成品池子提交。

---

## 6. 迁移说明（从 2026-12 旧版升级）

- 剔除原因改名：`avg_turnover_30d_below_15m_hkd` → `avg_turnover_below_min_hkd`（阈值搬到 config，名字里不再写死金额）；
  `download_miss_or_possibly_delisted` / `empty_bars_or_possibly_delisted` → 拆成 `pending`（未确认）+ `no_price_data_confirmed`（确认后）。
- `download_hkex_workbook()` 现在返回 `(path, source)`，`source ∈ live / stale_cache`，并记进 manifest。
- `hk_symbols.csv` 语义变成可扫池（见第 1 节），全名单改读 `hk_universe_all.csv`。
- 新增依赖：`PyYAML`（读 config）、`openpyxl`（读 xlsx）。`requirements.txt` 已补齐并锁大版本。

---

## 7. 已知限制

- 港股无「市值」门槛：本仓只取日线，不额外打行情接口；需要市值/价格过滤时用 `universe.price.min_close_hkd`，或在下游加。
- 5 位代码（如人民币柜台）不做特殊映射：Yahoo 侧取得到就用，取不到进 pending。
- 停牌复牌的票会在 `stale_bars` 与 `tradeable` 之间来回跳，这是口径的正常行为，不是抖动 bug。
