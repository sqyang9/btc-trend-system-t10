# T10R1 后续研究归档

[研究说明、结果与复现步骤](research/README.md) · [全 USDT 永续八组对照](research/usdt/results/comparison.html) · [现货与合约双路径仿真](research/t11/results/T11.html)

截至 2026-12-23。仅供离线研究，沿用原交易规则。图表请下载后在浏览器中打开。

# T10 本地审计候选

本目录为离线评审副本，禁止私有传输和工作进程启动。上游为 b9bd714。原发布契约与 source_manifest.json 仅作来源证据。当前代码由 local_manifest.json 校验，不能沿用原授权。不要覆盖运行目录或导入真实账本。

## 离线验证

使用 Python 3.13.7 和 requirements.txt 锁定的依赖。在本目录执行以下命令，输出目录必须全新。

```bash
python -B reproduce.py test
python -B reproduce.py replay --demo --out runs/demo
```

标准合成样例应有 2,189 根 4h、1,632 笔模型成交，模型期末权益 12,508.987935844738。合成样例与配套行情摘要命中时核验黄金输出，数值绝对误差上限 0.000001，见 verification.json。

历史模型初始权益 10,000，risk_policy=False。模型不模拟本批 IOC、故障、盘中 3.10x 停机和真实撮合。可在 replay 命令中同时加 --funding-csv 和 --funding-hours，CSV 列为 timestamp,rate,mark，时间带 UTC 时区，费率用小数，标记价为结算时价格。按固定 1、2、4 或 8 小时 UTC 网格提供从首根完整 4h 开始到末根结束的所有结算点。变频结算须另做时间表核验。缺少输入时不会推测或填零。合成行情与自备行情均为本地输入，不随代码分发真实行情。

## 执行候选边界

- BTC 4h 信号与 E2 参数保持不变。3% 日损、25% 回撤仅预警，超过 3x 减仓、超过 3.10x 持久停机。Core 保持原设计，无原生止损。
- 收盘后 300 秒内才允许策略增加敞口。买入 IOC 限价为该计划首次参考价上浮 10bp，退出为只减仓市价。价格保护是待评估的试值。真实 IOC 附带止损组合和并发成交均未验收。
- 暂停只减仓。恢复请求绑定本次暂停，60 秒内经授权及健康核对生效。停机永不自动清除。结果不明订单进入 REVIEW 后继续回查，同腿未知卖单不可重复发出。无法确认订单、账本不一致或保护状态未知时须人工核对，不得按已平仓处理。
- 独立监控模块 okx_launch_l1.watchdog 可读取隔离模拟状态目录，单次检查返回 0 表示正常，1 表示告警，2 表示本机投递失败。没有部署、手机通知或定时任务。连续失效 900 秒后持久暂停；不会因数据中断而擅自全平。
- 停机后先确认交易所实际持仓、普通挂单、保护子单、成交和账单，核对持仓所属、账户绑定与新授权。处理所有差异后另建批次评审。严禁清空旧状态重启、恢复过时仓位或直接复用原批次。备份只供核对，保留于私有状态区。
- 止损以信号收盘为初始参考，按实际成交锚点收紧。成交所在的未完整 5m 不回填成交前高点。历史模型与实际成交轨迹可能不同。

## 使用实际行情

准备按 UTC 升序排列的 BTC-USDT-SWAP 5 分钟 K 线，列名为 `timestamp,open,high,low,close,volume`。时间戳为开盘时刻，例如 `2024-01-01T00:05:00Z`。提供至少 180 天连续历史和第一根完整 4 小时线之前的 5 分钟数据。用同一份长期历史可保留 Core 状态和分腿预热。回放过滤截止时刻尚未收盘的 K 线，并对完整输入检查缺口、重复和 OHLCV。

```bash
.venv/bin/python -B reproduce.py replay --csv /path/to/btc_usdt_swap_5m.csv --out runs/custom
```

增加 `--as-of 2026-12-19T03:30:00Z` 固定数据截止时间，并用 `--expect-sha256 <CSV摘要>` 验证输入。省略截止时刻时，使用文件最后一根 5 分钟 K 线的收盘时刻。公共行情原始文件可从个人备份提取，固定摘要见 `source_manifest.json`。也可从允许使用的数据来源获取 CSV。OKX 提供官方历史行情下载及历史 K 线接口。 [历史行情](https://www.okx.com/historical-data) · [接口文档](https://www.okx.com/docs-v5/en/)

## 复现内容

| 模块 | 代码入口 | 回放结果 |
| --- | --- | --- |
| 数据层 | `okx_launch_l1/data.py`、`runtime_v2/data_quality.py` | 数据哈希、时间范围及质量检查 |
| 策略层 | `runtime_enhanced/strategy.py`、`runtime_enhanced/budget.py` | Core、S1、S2 和共享资金分配 |
| 信号层 | `okx_launch_l1/signals.py` | `signal.json` 和 `targets_4h.csv` |
| 风控和执行 | `okx_launch_l1/engine.py`、`protection.py`、`broker.py`、`store.py` | `risk.json` 和模拟订单账本 |
| 历史账本 | `runtime_enhanced/ledger.py` | `equity_4h.csv`、`model_fills.csv`、`summary.json` |

T10 将 3% 日损和 25% 峰值回撤记作状态预警，超过 3 倍按 S2、S1、Core 顺序减仓，超过 3.10 倍触发持久停机。模拟同时核验分腿保护单覆盖。历史账本沿用 E3 的 5 分钟执行口径，实时 T10 风控由独立模拟场景及回归测试复现。历史资金费缺失时，明示为未计入。权益、成交和回撤为模型输出。

