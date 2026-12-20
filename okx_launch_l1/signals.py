"""Causal original enhanced signal path. No historical-equity import into live sizing.
Full frozen history retained to preserve stateful Core and ungated mother eligibility.
"""
from pathlib import Path
import time,sys,json,hashlib,datetime
import pandas as pd
from .common import ROOT,atomic,sha,iso,VARIANT,REVISION
sys.path[:0]=[str(ROOT),str(ROOT/'dashboard'),str(ROOT/'live_operating_layer')]
def parameters():return json.loads((ROOT/'project_governance/AUDITED_ENHANCED_CONTRACT_20261001_E2.json').read_text())['parameters']
def features(d5,d4,with_mothers=True):
 from volatility_background import build_volatility_background,normalize_atrvt_contract
 from v123_formal_launch_and_layer2_weight_audit import ADOPTED_SPEC,SCENARIOS
 from v90_asset_management_system_aligned import current_research_optimal
 from v121_coreonly_riskoff_sellside_ema_audit import build_indicators,build_instability_flags
 from independent_bitlanglang_phase_research_20260517.v001_phase_classifier_screen import build_phase_classifier
 from independent_jack_rosco_exhaustion_research_20260523.v001_jack_exhaustion_on_stack150 import build_jack_exhaustion_features,jack_bottom_signal
 from independent_profit_taking_research_20260518.v005_core_riskoff_bottom_reentry import build_bottom_signal
 from independent_profit_taking_research_20260518.v006_core_riskoff_half_bottom_stack import build_tp_reducer
 from independent_stack_research_20260519.v002_core_bottom_quality_filters import build_filtered_bottom_trace
 from v90_trend_long_mother import TrendLongParams,TrendLongMotherEngine
 from v95_range_rotation_mean_reversion_audit import RangeRotationMeanReversionEngine
 from s1_gate_background import build_s1_gate_features,normalize_s1_gate_contract
 from runtime_e3_replay.execution import gap_aware_execution
 from dataclasses import asdict
 p=parameters();assert p['Core']==ADOPTED_SPEC and p['scenario']==SCENARIOS[0]
 bg=build_volatility_background(d4);rp=current_research_optimal(**p['scenario']['riskoff_overrides']);ind=build_indicators(d4,rp,p['Core']['ema_len'],background=bg)
 inst=build_instability_flags(d5,d4,rp,ema_len=p['Core']['ema_len'],threshold=p['Core']['threshold'],flips30_threshold=p['Core']['flips30_threshold'],flips60_threshold=p['Core']['flips60_threshold'],hv_force_threshold=p['Core']['hv_force_threshold'],background=bg);idx=ind.index
 ph=build_phase_classifier(d4).set_index('timestamp').phase.reindex(idx).ffill().bfill().astype(int);enh=p['enhancement']
 jack=jack_bottom_signal(build_jack_exhaustion_features(d4),threshold=enh['jack_threshold'],lookback=enh['jack_lookback'],delta=enh['jack_delta']).rolling(enh['jack_recent_bars'],min_periods=1).max().fillna(False).astype(bool)
 bottom=build_bottom_signal(d4,idx)&jack.reindex(idx).fillna(False)
 trace=build_filtered_bottom_trace(ind,p['Core'],inst.instability_state,bottom,ph,confirm=enh['bottom_confirm'],phase6_veto=enh['phase6_veto'],max_wait=enh['bottom_max_wait']);tp=build_tp_reducer(d4,idx).reindex(idx).ffill().fillna(1.)
 out=trace.assign(core_target=trace.weight*tp,tp_reducer=tp,phase=ph,s1_phase_multiplier=ph.map({int(k):v for k,v in enh['phase_multiplier'].items()}))
 ac=normalize_atrvt_contract(p['allocation'])
 for leg in ('S1','S2'):
  spec=ac['atrvt_'+leg.lower()+'_spec'];out['atr_'+leg.lower()]=build_volatility_background(d4,**spec).atr_scale.reindex(idx).ffill().fillna(1.)
 engines={'S1':TrendLongMotherEngine(TrendLongParams(**p['S1'])),'S2':RangeRotationMeanReversionEngine(TrendLongParams(**p['S2']))};prepared={};flat={};plans={}
 for leg,e in engines.items():
  assert asdict(e.tp)==p[leg];prepared[leg]=e._prepare(d4).set_index('timestamp')
  if with_mothers:
   # Gate-rejected S1 trades still occupy its original mother model. Preserve this eligibility.
   with gap_aware_execution():res=e.run(d5,d4,close_on_end=False)
   flat[leg]=e.open_trade_meta is None;plans[leg]=res['trade_meta']
 gate=build_s1_gate_features(d4,normalize_s1_gate_contract(p['allocation'])).set_index('signal_bar')
 return {'trace':out,'engines':engines,'prepared':prepared,'mother_flat':flat,'mother_plans':plans,'gate':gate}
def load(data_dir,now=None):
 from runtime_v2.data_quality import inspect_bars,complete_resample
 now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now);path=Path(data_dir)/'btc_usdt_swap_5m.csv';d5=pd.read_csv(path);d5.timestamp=pd.to_datetime(d5.timestamp,utc=True)
 d5=d5[d5.timestamp+pd.Timedelta(minutes=5)<=now].reset_index(drop=True);quality=inspect_bars(d5,5,now=now,window_days=None,minimum_days=180)
 if not quality['valid']:raise RuntimeError('confirmed data gate: '+','.join(quality['reasons']))
 d4=complete_resample(d5,'4h',now=now)
 if d4.empty or d4.timestamp.iloc[-1]+pd.Timedelta(hours=4)<now.floor('4h'):raise RuntimeError('latest complete4h missing')
 return d5,d4,quality,path
def feature_fingerprint(d5,close):
 return hashlib.sha256(pd.util.hash_pandas_object(d5[d5.timestamp<close],index=False).values.tobytes()).hexdigest()
POSITION_DUST=1e-9
def position_entry(pos):
 """T6 (AUD-026): (qty, meta) for a REAL sleeve position; dust or incomplete entry
 metadata counts as flat. The 2026-10-21 kill left 1.73e-18 residue with metadata {},
 and produce() then raised KeyError('entry_time') every 5 minutes."""
 try:qty=float((pos or {}).get('qty') or 0.)
 except (TypeError,ValueError):qty=0.
 try:meta=json.loads((pos or {}).get('metadata') or '{}')
 except (TypeError,ValueError):meta={}
 if qty<=POSITION_DUST or not meta.get('entry_time') or meta.get('entry_price') is None or meta.get('entry_atr') is None or meta.get('initial_stop') is None:return 0.,{}
 return qty,meta
def produce(data_dir,state_dir,now=None,force=False):
 started=time.monotonic()
 now=pd.Timestamp.now(tz='UTC') if now is None else pd.Timestamp(now);d5,d4,quality,path=load(data_dir,now);s=Path(state_dir);out=s/'signal.json';close=d4.timestamp.iloc[-1]+pd.Timedelta(hours=4)
 positions=json.loads((s/'positions_snapshot.json').read_text()) if (s/'positions_snapshot.json').exists() else {}
 cached=json.loads(out.read_text()) if out.exists() else None
 # Fingerprint only inputs through the last completed4h. Appending forming4h
 # candles preserves the cache; corrections to any completed input invalidate it.
 completed=d5[d5.timestamp<close]
 feature_sha=feature_fingerprint(d5,close)
 floors={k:json.loads(positions.get(k,{}).get('metadata','{}')).get('confirmed_stop') for k in ('S1','S2')}
 origins={k:json.loads(positions.get(k,{}).get('metadata','{}')).get('origin_cid') for k in ('S1','S2')}
 if not force and cached and cached.get("revision")==REVISION and cached.get("variant")==VARIANT and cached['signal_at']==str(close) and cached.get('confirmed_stops',dict.fromkeys(floors))==floors and cached.get('position_origins')==origins and cached.get('feature_input_sha256')==feature_sha:
  cached.update(compute_seconds=time.monotonic()-started,cache_hit=True,generated_at_utc=iso(),data_close_at=str(d5.timestamp.iloc[-1]+pd.Timedelta(minutes=5)),data_sha256=sha(path),quality=quality);atomic(out,cached);return cached
 f=features(d5,d4);last=f['trace'].iloc[-1];latest=d4.timestamp.iloc[-1];result={'variant':VARIANT,'revision':REVISION,'signal_at':str(close),'generated_at_utc':iso(),'data_close_at':str(d5.timestamp.iloc[-1]+pd.Timedelta(minutes=5)),'data_sha256':sha(path),'quality':quality,'core_target':float(last.core_target),'phase_multiplier':float(last.s1_phase_multiplier),'position_origins':origins,'feature_input_sha256':feature_sha,'sleeves':{},'parameter_sha256':hashlib.sha256(json.dumps(parameters(),sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()}
 from v85_backtest_engine_v2 import PositionManager,Direction
 for leg,e in f['engines'].items():
  hist=f['prepared'][leg];row=hist.iloc[-1];cand=bool(e._entry_signal(row,hist.iloc[-2])) and bool(f['mother_flat'][leg]) and pd.notna(row['donchian_high_entry']) and pd.notna(row['structure_low'])
  if leg=='S1':cand=cand and bool(f['gate'].loc[latest,'s1_gate_pass'])
  # Original initial stop is referenced to the signal close, not a guessed live fill.
  stop=float(e._entry_stop(row,float(row['close'])));pos=positions.get(leg,{});qty,meta=position_entry(pos);trailing=None
  if qty>0:
   entry=pd.Timestamp(meta['entry_time']);anchor=float(meta['entry_price']);entry_index=int(hist.index.searchsorted(entry.floor('4h')))
   if entry.floor('4h') in hist.index:
    eligible=d5[(d5.timestamp>=entry)&(d5.timestamp<entry.floor('4h')+pd.Timedelta(hours=4))];hist=hist.copy();hist.loc[entry.floor('4h'),'high']=max(anchor,float(eligible.high.max()) if len(eligible) else anchor)
   pm=PositionManager(e.p);pm.open_position(Direction.LONG,anchor,qty,float(meta['entry_atr']),entry,entry.floor('4h'));pm.position.stop_loss_price=float(meta['initial_stop']);e.open_trade_meta={'entry_index':entry_index};e._update_stop_from_completed_history(pm,hist);trailing=max(float(pm.position.stop_loss_price),float(floors.get(leg) or 0.))
  result['sleeves'][leg]={'entry_candidate':cand,'mother_flat':bool(f['mother_flat'][leg]),'atr_scale':float(last['atr_'+leg.lower()]),'initial_stop':stop,'trailing_stop':trailing,'entry_atr':float(row['atr']),'signal_bar_open':str(latest)}
 result.update(confirmed_stops=floors,compute_seconds=time.monotonic()-started,cache_hit=False,generated_at_utc=iso())
 atomic(out,result);return result
