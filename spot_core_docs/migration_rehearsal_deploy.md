# 迁移/回滚演练记录（方案A deploy-base，2026-12-20T15:32:30+00:00 UTC）

临时目录演练，未触碰 GitHub/服务器/账户，未部署。真实换版仍须：
endu 评审新契约、demo 验证、停机窗口、目标机验哈希。

- deploy-base 文件数：139（排除 __pycache__/.git）
- 清单：`deploy_manifest.json`，manifest SHA256 `dc1efb5fdf61215f99042b2c8540f1d58b0a5d9460f2dfa15c46e938421c0c7a`
- 契约：`deploy_contract.json`，`execution_allowed=False`（打开须 endu 评审）
- 重跑：`python3 deploy_contract_rehearsal.py`（deploy-base 改动后必须重跑，旧哈希失效）

| 步骤 | 结果 | 备注 |
|---|---|---|
| 停机标记 | 通过 |  |
| 快照旧cohort | 通过 |  |
| 换入新cohort(deploy-base副本) | 通过 |  |
| 验哈希:新cohort与清单一致 | 通过 | 139 files |
| 契约 execution_allowed=False | 通过 |  |
| 篡改检出 | 通过 |  |
| 还原后哈希复原 | 通过 |  |
| 回滚恢复旧cohort | 通过 |  |
| 临时目录清理(演练不留状态) | 通过 | /tmp/t10-cohort-rehearsal-kf7uqrxh |

结论：停机→快照→换 cohort→验哈希（含篡改检出与还原）→回滚全流程通过。
