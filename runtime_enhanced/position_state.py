"""Original trade entry anchor survives quantity/basis changes and restart."""
import json,math
def entry_price(position):
 state=json.loads(position['metadata']);value=float(state['entry_price'])
 if not math.isfinite(value) or value<=0:raise ValueError('initial entry fill anchor missing or invalid')
 return value
