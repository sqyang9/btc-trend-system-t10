# T10 部署基底候选（方案 A）落地状态

日期：2026-12-20 夜。endu 指示“走”后推进。基底：GitHub 分支
codex/t10-offline-audit-20261220（28ceefa）。整合：单 4H 冻结信号 +
Core 现货 + S 腿 USDT 永续 BTC 抵押 + trim 2.95x + 信号失效分级
（1 周期禁开仓 / 3 周期砍 S 腿+Core 降 0.5 / 6 周期全平）+
保证金锚与 Core 退出联动顺序写死 + 现货再平衡带宽。
日损只记录不操作、回撤 -40% 人工复核写成纪律。手机告警不加。

硬约束遵守：不动 GitHub 仓库、不连实盘账号、不下单、不部署服务器、
信号定义参数冻结、execution_allowed=False 保持。

## 已落地

### 代码副本
- `deploy-base/`：github-branch 只读复制（排除 .git/__pycache__/runs），
  136→139 文件。信号/引擎/broker 一字未动。
- 新增 `deploy-base/okx_launch_l1/spot_core_overlay.py` 纯逻辑：
  目标权重→Core 现货/S 永续分腿计划（失效分级→保证金锚→trim 流水线）；
  S 上限 = min(2.0x 权益, k×(现货抵押×(1-折扣)+预留现金))，
  k=2.0/折扣 10% 参数化保守占位（默认 Core=1 时 S 上限 1.8x、总 2.8x，
  是占位非校准，待 OKX 统一保证金规则+demo 核对）；
  Core 退出联动顺序写死：卖现货前算覆盖，不足先减 S2→S1 再卖现货，
  输出有序动作列表，Core=0 靠预留现金，回款不计保证金（保守）；
  现货带宽 2% 权益+尘埃 25 USDT 参数化、全退出豁免；
  trim 2.95x 按 S2→S1→Core，3.10x 停机保留；
  失效三档纯函数；discipline_check 日损 -3% 只记录、回撤 -40% 人工
  复核标志、trade_actions 恒空。
- 新增 `deploy-base/DISCIPLINE.md` 纪律文件。
- 改 `local_manifest.json` 登记 3 个新文件哈希（provenance 要求，
  模式仍 OFFLINE_REVIEW_ONLY）。
- 改动清单：`deploy-base.diff`（916 行，相对 github-branch，只有上述 4 项）。

### 测试（实跑）
- 新增 overlay 测试 45 个全过；全量 `reproduce.py test`
  **Ran 306 tests（原 261+新增 45），OK**。
- `provenance.verify()` 通过，execution_allowed=False 实测保持。

### 回放对账（样本内、严格成本、相对比较）
- 对账精确：spot_trim（Core 现货+trim2.95，带宽 0）=
  **226.08x / DD -53.1% / 夏普 1.35**，与整合研究报告逐项一致。
- 现货再平衡带宽：0.5%→228.40x、1%→229.84x、2%（overlay 默认）
  →232.28x，Core 交易 5083→857 笔；DD/夏普基本不变，效应在噪声
  标尺内，采纳理由是少尘埃单机制。
- **关键差异归因**：226x 口径不含保证金锚。按 overlay 默认锚
  （k=2/折扣 10%）+带宽 2% 全口径：预留现金 0→**185.4x / -51.3% /
  夏普 1.33**；预留 10% 权益→**203.4x / -52.0% / 1.34**（未扣现金
  闲置成本，乐观口径）。锚代价集中在 Core 空仓反转入场，与一致性门
  机制相同。失效分级正常期零影响。
  **结论：锚参数 demo 定死前，方案 A 终值应引 185–203x，不用 226x。**
- 详见 `deploy_base_replay_report.md` 与 `deploy_base_replay.json`。

### 契约与迁移演练
- `deploy_contract.json`：新发布契约，execution_allowed=False，
  打开须 endu 评审；锚 k/折扣标注 params_unverified。
- `deploy_manifest.json`：deploy-base 139 文件 SHA256 清单，
  manifest SHA256 `dc1efb5f…421c0c7a`。deploy-base 再改须重跑
  `deploy_contract_rehearsal.py`。
- `migration_rehearsal_deploy.md`：临时目录停机→快照→换 cohort→
  验哈希（139 文件一致）→篡改检出→还原→回滚，8 步全通过。

### Demo 验证脚本（待 key，未执行）
- `demo_validation.py`：按 8 项清单骨架，key 只经环境变量注入、
  强制 x-simulated-trading:1+显式确认；无 key 实测明确报错 exit 2、
  未发请求。清单：拒单形态、回查迟到进簿、幽灵单终局、保护单
  四状态、amend/cancel、IOC 附带止损、kill/pause、demo 与实盘差异。

## 待 key / 待 endu 部署动作

1. **demo key 安全录入**（P0 前置）：录入后跑 demo_validation.py 8 项
   真实故障验证，与假设不符处先改本地状态机。
2. **锚参数定死**：k/折扣/预留现金比例按 OKX 统一保证金规则+demo
   实测核对——这决定终值引用 185x 还是 203x 量级，也决定 Core=0 时
   S 腿能维持多少。
3. **IOC 采纳否**：分支行为变更单独拍板。
4. **新契约评审**：打开 execution 授权路径须 endu 评审，不能改开关。
5. **停机换 cohort**：定部署窗口与回滚版本，endu 执行部署动作。
6. 未接线项：engine 未调用 overlay、engine CAP 仍 3.0 与 overlay
   2.95 口径待对齐、现货交易通道/对账不存在、入场顺序（先买现货
   再开 S）未定、纪律/失效本地落盘未接。它是计划层基底，
   不是可部署系统。

## 一句话状态

部署基底候选已在本地落地：代码整合完成、306 测试全过、回放对账
精确、契约哈希与迁移回滚演练通过。还差 demo key 真实验证、锚参数
定死、IOC 拍板、契约评审与停机换版——这五件清完才从候选变实盘。
