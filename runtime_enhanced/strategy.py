"""Preserve the documented Jack t35/EMA20/TP/phase14 enhancement."""
import copy
import pandas as pd
from v123_formal_launch_and_layer2_weight_audit import base_bundle,SCENARIOS,ADOPTED_SPEC
from independent_bitlanglang_phase_research_20260517.v001_phase_classifier_screen import build_phase_classifier
from independent_jack_rosco_exhaustion_research_20260523.v001_jack_exhaustion_on_stack150 import build_jack_exhaustion_features,jack_bottom_signal
from independent_profit_taking_research_20260518.v005_core_riskoff_bottom_reentry import build_bottom_signal
from independent_profit_taking_research_20260518.v006_core_riskoff_half_bottom_stack import build_tp_reducer
from independent_stack_research_20260519.v002_core_bottom_quality_filters import build_filtered_bottom_trace
from v90_asset_management_system_aligned import simulate_core,current_research_optimal

def augment(bundle,d5,d4):
 b=copy.copy(bundle);idx=b['core_indicators_4h'].index
 ph=build_phase_classifier(d4).set_index('timestamp').phase.reindex(idx).ffill().bfill().astype(int)
 jack=jack_bottom_signal(build_jack_exhaustion_features(d4),threshold=35,lookback=40,delta=8).rolling(18,min_periods=1).max().fillna(False).astype(bool)
 bottom=build_bottom_signal(d4,idx)&jack.reindex(idx).fillna(False)
 trace=build_filtered_bottom_trace(b['core_indicators_4h'],ADOPTED_SPEC,b['core_instability_4h'].instability_state,bottom,ph,confirm='ema20',phase6_veto=False,max_wait=30)
 tp=build_tp_reducer(d4,idx).reindex(idx).ffill().fillna(1.)
 params=current_research_optimal(**SCENARIOS[0]['riskoff_overrides'])
 b['core_target_4h']=trace.weight*tp
 b['core_sim']=simulate_core(d5,d4,b['core_target_4h'],params,params.entry_execution_mode)
 b['enhanced_phase_s1_multiplier']=ph.map({1:1.5,2:1.,3:1.,4:1.5,5:1.,6:1.})
 b['enhanced_core_trace']=trace;b['enhanced_tp']=tp;b['enhanced_phase']=ph
 return b

def build_bundle(d5,d4,spec):
 return augment(base_bundle(d5,d4,SCENARIOS[0],atrvt_spec=spec),d5,d4)
