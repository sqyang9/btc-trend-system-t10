# BTC 趋势系统 T10

BTC-USDT-SWAP 的 4 小时 Core、S1、S2 策略。代码来自服务器实际运行的 T10 发布版。用于本地计算信号、回测和演练风控，可使用合成行情或自备 OKX 5 分钟 CSV。复现入口使用模拟账户，通过进程内模拟成交验证订单和保护单。

## 安装

使用 Python 3.13 和 macOS、Linux 或 Windows WSL。推荐新建虚拟环境。

```bash
git clone https://github.com/sqyang9/btc-trend-system-t10.git
cd btc-trend-system-t10
python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python -B reproduce.py test
.venv/bin/python -B reproduce.py replay --demo --out runs/demo
```

安装依赖后，测试和回放可离线运行，无需 API 密钥。每次回放用一个新的 `--out` 目录，避免覆盖历史结果。

## 使用实际行情

准备按 UTC 升序排列的 BTC-USDT-SWAP 5 分钟 K 线，列名为 `timestamp,open,high,low,close,volume`。时间戳为开盘时刻，例如 `2024-01-01T00:05:00Z`。提供至少 180 天连续历史和第一根完整 4 小时线之前的 5 分钟数据。用同一份长期历史可保留 Core 状态和分腿预热。回放过滤截止时刻尚未收盘的 K 线，并对完整输入检查缺口、重复和 OHLCV。

```bash
.venv/bin/python -B reproduce.py replay --csv /path/to/btc_usdt_swap_5m.csv --out runs/custom
```

增加 `--as-of 2026-12-19T03:30:00Z` 固定数据截止时间，并用 `--expect-sha256 <CSV摘要>` 验证输入。省略截止时刻时，使用文件最后一根 5 分钟 K 线的收盘时刻。公共行情原始文件可从个人备份提取，固定摘要见 `source_manifest.json`。也可从允许使用的数据来源获取 CSV。OKX 提供官方历史行情下载及历史 K 线接口。 [历史行情](https://www.okx.com/historical-data) · [接口文档](https://www.okx.com/docs-v5/en/)

将自备 CSV 命名为 `btc_usdt_swap_5m.csv` 放进 `data/`，即可用原 T10 数据层增量更新。更新需要联网，命令只读取公开 5 分钟行情。更新前请另存希望逐字节保留的行情版本。

```bash
.venv/bin/python -B reproduce.py refresh --data-dir data
```

## 复现内容

| 模块 | 代码入口 | 回放结果 |
| --- | --- | --- |
| 数据层 | `okx_launch_l1/data.py`、`runtime_v2/data_quality.py` | 数据哈希、时间范围及质量检查 |
| 策略层 | `runtime_enhanced/strategy.py`、`runtime_enhanced/budget.py` | Core、S1、S2 和共享资金分配 |
| 信号层 | `okx_launch_l1/signals.py` | `signal.json` 和 `targets_4h.csv` |
| 风控和执行 | `okx_launch_l1/engine.py`、`protection.py`、`broker.py`、`store.py` | `risk.json` 和模拟订单账本 |
| 历史账本 | `runtime_enhanced/ledger.py` | `equity_4h.csv`、`model_fills.csv`、`summary.json` |

T10 将 3% 日损和 25% 峰值回撤记作状态预警，超过 3 倍按 S2、S1、Core 顺序减仓，超过 3.10 倍触发持久停机。模拟同时核验分腿保护单覆盖。历史账本沿用 E3 的 5 分钟执行口径，实时 T10 风控由独立模拟场景及回归测试复现。历史资金费缺失时，明示为未计入。权益、成交和回撤为模型输出。

`source_manifest.json` 列出保持原字节的源码和上游发布摘要，复现入口在运行前校验。运行说明、虚拟环境依赖、离线入口及模拟合约规格是公开复现补充件。完整服务器发布目录、原始 K 线、真实状态及账户文件由本地独立备份管理。

如果持有与此版本配套的个人备份，可以用同一份行情逐字节复现。将压缩包从原电脑私下复制到目标电脑并执行以下命令。

```bash
.venv/bin/python -B extract_backup.py /path/to/hk-strategies-complete.tar.gz restored --market-only
.venv/bin/python -B reproduce.py replay --csv restored/market/btc_usdt_swap_5m.csv --expect-sha256 eee3c939da12e0e99620b9dfee96f3526df6d623099e12d7c6448044c2d4c9f9 --out runs/hk-snapshot
```
