# Core 现货整合基底（计划层，离线审查）

本分支在 codex/t10-offline-audit-20261220 基础上加入 Core 现货整合层：
单 4H 冻结信号 + Core 现货 + S 腿 USDT 永续 BTC 抵押 + trim 2.95x +
信号失效分级（1 周期禁开仓 / 3 周期砍 S 腿+Core 降 0.5 / 6 周期全平）+
保证金锚与 Core 退出联动顺序 + 现货再平衡带宽 2%。

## 状态标注（重要）
- 这是**计划层基底，不是可部署系统**：engine 未接线 overlay，
  现货交易通道不存在。
- `execution_allowed=False` 保持，provenance 仍 OFFLINE_REVIEW_ONLY，
  误部署也下不了单。
- **demo 未验证**：OKX demo 真实故障验证未执行（验证脚本见
  spot_core_docs/demo_validation.py），锚参数 k/折扣为保守占位，
  待 OKX 统一保证金规则 + demo 核对定死。
- 终值口径：含保证金锚全口径 **185–203x**（样本内、严格成本），
  不用不含锚的 226x；回撤约 -51%~-53%。样本内迭代数字，
  真 edge 待冻结前瞻验证。
- 信号定义与参数冻结，未动信号/引擎/broker。
- 手机告警按 endu 决定不加，已知缺口认账。

## 本分支新增/修改
- `okx_launch_l1/spot_core_overlay.py` 纯逻辑整合层
- `okx_launch_l1/test_spot_core_overlay.py` 新增 45 测试（全量 306 全过）
- `DISCIPLINE.md` 日损/回撤纪律
- `local_manifest.json` 登记新文件哈希
- `spot_core_docs/` 部署基底报告、回放对账、契约、迁移演练、demo 验证脚本

## 待办
demo key 安全录入后跑真实故障验证；锚参数定死；IOC 拍板；
新契约评审打开授权路径；停机换 cohort 部署。
