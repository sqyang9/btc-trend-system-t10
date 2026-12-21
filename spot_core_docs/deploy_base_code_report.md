# 方案 A 代码整合报告（deploy-base，离线未接线）

日期 2026-12-20。endu 已批准（“走”；此前已在知晓执行风险检查后确认本地
离线副本运行分支测试）。约束遵守：离线、不连实盘、不下单、不部署、
不动 GitHub、信号定义/参数冻结、手机告警不加、`execution_allowed=False`。

## 产出

- `deploy-base/`：`github-branch/` 只读基底复制（排除 `.git`/`__pycache__`/
  `runs`，基底 136 文件），新增 3 文件、改 1 文件（见下）。
- `deploy-base.diff`：相对 `github-branch/` 的 unified diff（916 行，4 个文件）。
- 本报告。

## 改动（diff 证明：信号/引擎零改动）

`diff -rq` 相对基底只有四项，`signals.py`/`engine.py`/`broker.py` 等
已有逻辑一字未动：

1. **新增 `okx_launch_l1/spot_core_overlay.py`**（纯逻辑，无执行层 import，
   不读账户、不下单、不告警）：
   - `plan_legs(core, s1, s2, equity, reserved_cash, price, stale_cycles,
     current_weights, current_total_delta_x, params)`：目标权重 → Core 现货 /
     S1·S2 永续分腿计划（权重、名义额、可选数量、reasons）。流水线顺序：
     信号失效分级 → S 保证金锚上限 → 2.95x trim。Core 权重 >1 直接报错
     （现货不可杠杆）。
   - **保证金锚** `s_margin_cap`：S 上限 =
     `min(2.0×权益, k×(现货抵押价值×(1-折扣)+预留现金))`，k/折扣参数化，
     默认 k=2.0、折扣 10%，代码与返回值均标注 `params_unverified`，
     **待 OKX 统一保证金规则 + demo 核对**。注意默认值的实际效果：
     Core=1、无预留现金时 S 上限 1.8x（非 2.0x）、总 delta 2.8x——这是
     保守占位，不是校准结论，契约前必须用 demo 实测值替换，不能默默
     沿用也不能默默改回 2.0x。
   - **Core 退出联动** `core_exit_actions`：卖现货前按卖后剩余现货+预留
     现金算覆盖，不足先减 S（S2→S1）再卖现货，输出带 seq 的有序动作列表；
     Core=0 时 S 只靠预留现金（无预留则 S 全减后才卖现货）。保守假设写死：
     **卖出现货的回款不计入保证金**（可能未结算/被提走；OKX 是否即时计入
     是 demo 核对项，不作假设）。
   - **现货再平衡** `spot_rebalance`：容忍带宽（默认 2% 权益）+ 尘埃单
     过滤（默认 25 USDT）均参数化；全退出（目标=0）豁免两道过滤，
     保证 Core=0 真正清零现货。默认值是治理占位，契约时定死。
   - **trim/停机** `trim_exposure`/`exposure_status`：总 delta >2.95x 按
     S2→S1→Core 减到 2.95x；3.10x 停机保留（与 engine guard 一致，
     严格 >3.10 才 kill，=3.10 不 kill），overlay 只产标志，
     flatten 仍走现有 engine kill 路径。
   - **信号失效分级** `staleness_grade`：≥1 周期禁开仓（给了当前权重时
     把每腿钳制到不高于当前，减仓放行）、≥3 周期砍 S+Core 降至 ≤0.5、
     ≥6 周期全平。周期数须为非负整数。
   - **纪律** `discipline_check`：日损 ≤-3% 只产记录、回撤 ≤-40% 产人工
     复核标志、连续 3 日 -3% 产复核标志；`trade_actions` 恒为空，
     与输入多差无关。
2. **新增 `okx_launch_l1/test_spot_core_overlay.py`**：45 个测试，覆盖每条
   规则及边界（锚定/硬顶绑定、Core=0 有无预留、退出顺序与恰好覆盖、
   带宽边缘/尘埃/全退出豁免、trim 顺序 S2→S1→Core、2.95/3.10 边界、
   失效 0/1/2/3/5/6/10 周期、纪律 -3%/-40% 含等号与极端输入不交易、
   非法输入、overlay 无执行层 import）。
3. **新增 `DISCIPLINE.md`**（deploy-base 根目录）：日损 -3% 只记录不操作、
   回撤 -25% 不动作、-40% 人工复核（只查故障/数据/敞口，不查信号对错）、
   连续 3 日 -3% 看状态页、盘中不临场改、手机告警不用。
4. **改 `local_manifest.json`（唯一改动的已有文件，属最小接线）**：
   登记上述 3 个新文件的 SHA256 并加入 `changed_from_verbatim`。
   原因：`provenance.verify()` 拒绝未登记的 .py 模块，不登记则原有
   provenance 测试必挂。模式仍 `OFFLINE_REVIEW_ONLY`，实测
   `verify()` 返回 `execution_allowed=False`、source_files 138。
   manifest 哈希变化意味着新契约评审时以此为准，不能沿用旧契约哈希。

测试接线：`reproduce.py test` 本就自动发现 `okx_launch_l1/test_*.py`，
新增测试自动纳入，无需改 reproduce。

## 测试结果（实跑）

环境复用 `btc-t10-repair/.venv` Python 3.13.18，离线：

- 新增单独跑：`python -B -m unittest okx_launch_l1.test_spot_core_overlay`
  → **Ran 45 tests, OK**。
- 全量：`python -B reproduce.py test` → **Ran 306 tests in 11.020s, OK**
  （原 261 + 新增 45）。日志中 argparse error 是原测试故意触发的拒绝
  路径，非失败（与分支实跑报告一致）。
- `provenance.verify()` 实测通过，`execution_allowed=False`。
- 未重跑回放：信号/引擎零改动（diff 证明）、manifest golden 未动，
  回放结果必然与分支实跑一致；本任务只要求测试全跑。

## 未接线项（部署前必须逐项评审，overlay 现在不影响任何运行路径）

1. **engine 未调用 overlay**：`engine.cycle` 仍按全永续目标下单，
   Core 现货分腿、保证金锚、退出联动、失效分级、纪律记录都未进入
   运行路径。接线须改 engine/broker 并重新评审+故障注入测试。
2. **engine 的 CAP 仍是 3.0**（`CAP_X=EXPOSURE_TRIM_TRIGGER_X=3.0`）：
   overlay 的 2.95 trim 只在计划层；接线时须决定是 overlay 预 trim
   目标权重、还是改 engine 漂移 trim 触发/目标，两处口径要对齐写进契约。
3. **现货交易通道不存在**：broker 只认 BTC-USDT-SWAP；现货 instrument、
   maker 限价、现货手续费/最小单、现货与永续的对账（`aligned_account`
   的 base_qty 恒等式）都要新写并 demo 验证。
4. **统一保证金未核对**：k、抵押折扣、回款是否即时计保证金、预留现金
   的隔离方式与金额（治理参数，未定数值）、Core=0 时 S 保证金来源，
   全部待 OKX 规则+demo key 实测；默认值不得直接上契约。
5. **入场顺序未定**：`plan_legs` 按目标现货价值算锚，实际执行须先买
   现货再开 S（或证明其他顺序覆盖足够），接线时写死并测故障中间态。
6. **纪律/失效的本地落盘未接**：记录与复核标志目前只由纯函数产出，
   无日志落盘、无状态页展示（手机告警按 endu 决定不加）。
7. **授权路径未开**：新契约评审、IOC 等行为变更拍板、demo 订单状态
   语义实测、停机换 cohort——与分支实跑报告的四件待办相同，
   本次整合不改变其状态。`execution_allowed=False` 保持。

## 一句话结论

方案 A 的结构规则已落成可测的纯逻辑 + 纪律文本，306 测试全过、
信号冻结未动、离线不可执行；它现在是部署基底的计划层，
不是可部署系统——接线、demo 核对 k/折扣/预留现金、新契约三件做完前，
不得据此下单或部署。
