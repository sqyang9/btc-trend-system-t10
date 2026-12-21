#!/usr/bin/env python3
"""P0 Demo 故障验证脚本骨架（待 endu demo key，未执行）。

依据 priority/demo_validation_plan.md 8 项。硬约束：
- 只连 OKX demo 环境（请求头 x-simulated-trading: 1），绝不连实盘；
- key 只经环境变量注入（OKX_DEMO_API_KEY / OKX_DEMO_API_SECRET /
  OKX_DEMO_PASSPHRASE，由 endu 经安全录入后注入运行环境），
  本脚本不读取任何文件里的 key、不打印 key；
- 无 key 时明确报错退出（exit 2），不假装执行、不发任何请求；
- 有 key 时也须显式传 --i-understand-demo-only 才进入逐项验证，
  每项原始请求/返回留档到 demo_validation_runs/<时间戳>/（key 脱敏）。

8 项与状态机假设的对应（验收：与假设不符先改本地状态机再谈部署）：
1. 拒单形态（余额不足/价格偏离/最小量）-> H1 拒单白名单是否够
2. APIError/超时后 clOrdId 回查迟到进簿时延 -> H2 释放阈值
3. UNKNOWN 幽灵单终局判定
4. 保护单 pause/partially_effective/order_failed/partially_failed
   触发与子单可见时序 -> H3 repair 时序
5. amend/cancel 失败码、限频、cxlOnFail -> H4
6. IOC +10bp 附带止损组合成交/部分成交（分支自述未验收项）
7. kill flatten 全流程、pause/resume digest、信号过期暂停
8. demo 与实盘差异记录（撮合、费率、资金费结算时点）

当前状态：骨架。每项验证函数为 TODO 占位——拿到 key 后逐项实现并
实跑，禁止在未实跑时把任何一项标为通过。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REQUIRED_ENV = ("OKX_DEMO_API_KEY", "OKX_DEMO_API_SECRET", "OKX_DEMO_PASSPHRASE")
DEMO_BASE = "https://www.okx.com"  # demo 与实盘同域名，靠 header 区分
DEMO_HEADER = {"x-simulated-trading": "1"}  # 缺此头即实盘——所有请求必须带


def require_demo_credentials() -> dict[str, str]:
    """无 key 明确报错退出；绝不回退到任何实盘 key 或文件。"""
    missing = [k for k in REQUIRED_ENV if not os.environ.get(k)]
    if missing:
        print(
            "ERROR: 缺少 demo 凭据环境变量: " + ", ".join(missing) + "\n"
            "本脚本待 endu 经安全录入提供 OKX demo key（只读+交易 demo 权限，"
            "禁提现）后注入环境变量再运行。未发送任何请求，未假装执行。",
            file=sys.stderr,
        )
        raise SystemExit(2)
    return {k: os.environ[k] for k in REQUIRED_ENV}


class DemoClient:
    """OKX demo REST 客户端骨架。所有请求强制带 x-simulated-trading: 1。

    TODO(key 到位后): 实现签名（HMAC-SHA256, OK-ACCESS-* 头）、
    GET/POST、原始返回留档（脱敏）、限频退避。签名与请求细节以
    OKX 官方文档为准，实跑前逐项核对，不凭记忆写死。
    """

    def __init__(self, creds: dict[str, str], run_dir: Path):
        self._creds = creds  # 只存内存，不落盘、不打印
        self.run_dir = run_dir
        self.headers = dict(DEMO_HEADER)

    def request(self, method: str, path: str, body: dict | None = None) -> dict:
        raise NotImplementedError(
            "TODO: demo key 到位后实现签名请求；骨架阶段不发请求。"
        )


# ---- 8 项验证（骨架：每项写明步骤与断言，实现待 key）----

def item1_reject_shapes(c: DemoClient) -> dict:
    """1. 三类拒单（余额不足/价格偏离/最小量）：记录 code 与 clOrdId
    回查结果，断言 H1 白名单覆盖全部观测到的拒单码。"""
    raise NotImplementedError("待 demo key")


def item2_clordid_late_fill(c: DemoClient) -> dict:
    """2. 制造超时/APIError 后按 clOrdId 回查，测订单迟到进簿最长时延，
    与 H2 释放阈值（本地 3 次+60s vs 分支 6 次 REVIEW）比对。"""
    raise NotImplementedError("待 demo key")


def item3_unknown_ghost(c: DemoClient) -> dict:
    """3. 人为制造 UNKNOWN 幽灵单，验证终局判定路径不误释放。"""
    raise NotImplementedError("待 demo key")


def item4_algo_order_states(c: DemoClient) -> dict:
    """4. 保护单 pause/partially_effective/order_failed/partially_failed
    触发与子单可见时序，核对 H3 repair 时序假设。"""
    raise NotImplementedError("待 demo key")


def item5_amend_cancel(c: DemoClient) -> dict:
    """5. amend/cancel 失败码、限频响应、cxlOnFail 行为，核对 H4。"""
    raise NotImplementedError("待 demo key")


def item6_ioc_attached_stop(c: DemoClient) -> dict:
    """6. IOC +10bp 附带止损：全成/部分成/未成三种结果下止损单
    是否正确挂出、数量是否跟随实际成交。"""
    raise NotImplementedError("待 demo key")


def item7_kill_pause_resume(c: DemoClient) -> dict:
    """7. kill flatten 全流程（含保护单先撤）、pause/resume digest
    一致性、信号过期暂停触发。"""
    raise NotImplementedError("待 demo key")


def item8_demo_vs_live_notes(c: DemoClient) -> dict:
    """8. 记录 demo 与实盘差异：撮合深度、费率档位、资金费结算时点、
    现货/统一保证金抵押折扣（方案A保证金锚参数 k 与折扣在此核对）。"""
    raise NotImplementedError("待 demo key")


ITEMS = [
    item1_reject_shapes, item2_clordid_late_fill, item3_unknown_ghost,
    item4_algo_order_states, item5_amend_cancel, item6_ioc_attached_stop,
    item7_kill_pause_resume, item8_demo_vs_live_notes,
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--i-understand-demo-only", action="store_true",
                    help="确认只连 demo 环境（x-simulated-trading: 1）")
    ap.add_argument("--items", default="1-8", help="要跑的项，如 1,2,6（默认全部）")
    args = ap.parse_args()

    creds = require_demo_credentials()  # 无 key 在此明确报错退出
    if not args.i_understand_demo_only:
        print("ERROR: 须显式传 --i-understand-demo-only 确认只连 demo 环境。",
              file=sys.stderr)
        return 2

    run_dir = Path(__file__).parent / "demo_validation_runs" / time.strftime("%Y%m%dT%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    client = DemoClient(creds, run_dir)
    results = {}
    for i, fn in enumerate(ITEMS, 1):
        try:
            results[i] = {"status": "done", "detail": fn(client)}
        except NotImplementedError as e:
            results[i] = {"status": "TODO", "detail": str(e)}
        except Exception as e:  # 单项失败不掩盖其余项，原始错误留档
            results[i] = {"status": "error", "detail": repr(e)}
        print(f"item{i} {fn.__name__}: {results[i]['status']}")
    (run_dir / "summary.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False))
    print(f"留档: {run_dir}")
    return 0 if all(r["status"] == "done" for r in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
