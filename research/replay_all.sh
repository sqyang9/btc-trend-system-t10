#!/bin/sh
# Usage from repo root: sh research/replay_all.sh MARKET_DIRECTORY NEW_OUTPUT_DIRECTORY
set -eu
test "$#" -eq 2
market=$1
out=$2
test -f "$market/btc_usdt_swap_5m.csv"
mkdir "$out"
t="$out/t11"
u="$out/usdt"
mkdir "$t" "$u" "$t/strict"
python3 -B research/t11/history.py "$t" "$market" > "$t/input.json"
python3 -B research/usdt/source.py "$u" "$market"
python3 -B research/usdt/compare.py "$u" "$u" main coarse zero negative cost fixed5 fixed10
python3 -B research/usdt/attribution.py "$u" "$u"
python3 -B research/usdt/report.py "$u"
python3 -B research/t11/replay.py "$t" "$t" > "$t/replay.json"
python3 -B research/t11/replay.py "$t" "$t/strict" .10 > "$t/strict/replay.json"
python3 -B research/t11/stress.py > "$t/stress.json"
python3 -B research/t11/report.py "$t"
python3 -B research/t11/switch_cost.py "$t/signals.json" > "$t/switch_cost.json"
python3 -B - "$out" <<'PY'
import hashlib,json,sys
from pathlib import Path
out=Path(sys.argv[1])
for path,meta,key in [('usdt/closed.csv','usdt/inputs','closed'),('usdt/prices.npy','usdt/inputs','ohlc'),('t11/bars.csv','t11/results/input','bars_sha256'),('t11/signals.json','t11/results/input','signals_sha256')]:
    expected=json.loads(Path('research/'+meta+'.json').read_text())[key]
    if hashlib.sha256((out/path).read_bytes()).hexdigest()!=expected:
        raise ValueError('Changed inputs: '+path)
    print('MATCH',path)
for name in ('usdt','t11'):
    base=Path('research',name,'results')
    for p in sorted(base.rglob('*')):
        if p.is_file() and p.name not in ('initial_5pct.json','input.json'):
            q=out/name/p.relative_to(base)
            if p.read_bytes()!=q.read_bytes():raise ValueError('Output differs: '+str(p))
            print('MATCH',p)
PY
