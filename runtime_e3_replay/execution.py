"""Correct only pre-existing protective stop fills across an opening gap.
The legacy stop update order, triggers, thresholds, quantity and fees are retained.
Scoped monkeypatch is offline/single-process only; never share it with live workers.
"""
from contextlib import contextmanager
from unittest.mock import patch
import math
from v85_backtest_engine_v2 import PositionManager,Direction,ExitReason

@contextmanager
def gap_aware_execution(corrections=None):
    original=PositionManager._legacy_bar_extrema
    def corrected(self,bar,atr,time):
        direction=None if self.position is None else self.position.direction
        opening=float(bar['open'])
        if not math.isfinite(opening) or opening<=0:raise ValueError('invalid bar open')
        triggers=original(self,bar,atr,time);out=[]
        for reason,price,qty,ts in triggers:
            new=price
            if reason in (ExitReason.SL,ExitReason.BE,ExitReason.TRAIL):
                new=min(price,opening) if direction==Direction.LONG else max(price,opening)
            if corrections is not None and new!=price:
                corrections.append({'time':str(ts),'direction':direction.value,'reason':reason.value,'old_raw_price':price,'new_raw_price':new,'bar_open':opening})
            out.append((reason,new,qty,ts))
        return out
    with patch.object(PositionManager,'_legacy_bar_extrema',corrected):yield
