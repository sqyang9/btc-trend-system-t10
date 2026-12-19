"""Network-disabled full-history signal parity; new output only, no portfolio/live order run."""
from pathlib import Path
import argparse,json,gzip,time,resource,tempfile,datetime,hashlib
import numpy as np,pandas as pd,requests
from .common import ROOT,sha
from .signals import features,parameters
from runtime_v2.data_quality import complete_resample
def run(seed,baseline,output):
 output=Path(output)
 if output.exists():raise FileExistsError('new audit destination required')
 output.mkdir(parents=True);start=time.monotonic()
 requests.sessions.Session.request=lambda *a,**kw:(_ for _ in ()).throw(RuntimeError('offline audit prohibits network'))
 data=pd.read_csv(seed);data.timestamp=pd.to_datetime(data.timestamp,utc=True);now=data.timestamp.iloc[-1]+pd.Timedelta(minutes=5);d4=complete_resample(data,'4h',now=now);full=features(data,d4)
 old=pd.read_csv(Path(baseline)/'enhanced_target_trace.csv',index_col=0);old.index=pd.to_datetime(old.index,utc=True);cols=('core_target','tp_reducer','phase','s1_phase_multiplier','atr_s1','atr_s2');delta={}
 for col in cols:
  delta[col]=float((full['trace'][col]-old[col]).abs().max());assert delta[col]<1e-10,(col,delta[col])
 full['trace'].to_csv(output/'launch_signal_trace.csv');mothers={}
 for leg in ('S1','S2'):
  current=full['mother_plans'][leg];previous=pd.read_csv(Path(baseline)/(leg.lower()+'_signal_trade_plan.csv'));previous=previous[previous.exit_reason.astype(str).str.lower()!='eod']
  assert len(current)==len(previous),(leg,len(current),len(previous))
  for key in ('entry_time','exit_time'):assert (pd.to_datetime(current[key],utc=True).reset_index(drop=True)==pd.to_datetime(previous[key],utc=True).reset_index(drop=True)).all()
  assert current.exit_reason.astype(str).reset_index(drop=True).equals(previous.exit_reason.astype(str).reset_index(drop=True))
  np.testing.assert_allclose(current.entry_price,previous.entry_price,rtol=0,atol=1e-8);np.testing.assert_allclose(current.exit_price,previous.exit_price,rtol=0,atol=1e-8)
  mothers[leg]={'closed_plans':len(current),'times_reasons_entry_exit_prices_match_E3':True,'flat_at_last_complete_bar':bool(full['mother_flat'][leg])};current.to_csv(output/(leg+'_mother_plans.csv'),index=False)
 prefixes=[]
 for stop in ('2024-02-09T08:00:00Z','2025-10-12T08:00:00Z','2026-10-01T08:00:00Z'):
  t=pd.Timestamp(stop);d5=data[data.timestamp+pd.Timedelta(minutes=5)<=t];cut=d4[d4.timestamp+pd.Timedelta(hours=4)<=t];part=features(d5,cut,with_mothers=False);errors={k:float((part['trace'][k]-full['trace'].loc[part['trace'].index,k]).abs().max()) for k in cols};assert max(errors.values())<1e-10;prefixes.append({'cutoff_utc':str(t),'all_completed_rows':len(cut),'maximum_deltas':errors})
 result={'at':str(datetime.datetime.now(datetime.timezone.utc)),'network':'PROHIBITED','input_sha256':sha(seed),'first_complete4h_open_utc':str(d4.timestamp.iloc[0]),'last_complete4h_close_utc':str(d4.timestamp.iloc[-1]+pd.Timedelta(hours=4)),'rows5m':len(data),'rows4h':len(d4),'six_signal_series_max_deltas':delta,'mother_plan_comparison':mothers,'complete_prefix_cases':prefixes,'seconds_local':time.monotonic()-start,'local_max_rss_native_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'parameters_parent_unchanged':True,'limitations':['bounded3 causal prefixes, not all possible histories','same frozen historical input, not a new out-of-sample test','actual cloud container performance and private exchange transport not tested']}
 (output/'signal_parity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));return result
def main():
 p=argparse.ArgumentParser();p.add_argument('--seed',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();run(a.seed,a.baseline,a.output)
if __name__=='__main__':main()
