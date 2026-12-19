"""Only the reviewed enhanced identity; never inherits environment defaults."""
VARIANT='enhanced_mainline_202605'
REVISION='enhanced_audit_E2'
def resolve(variant=None):
 if variant not in (None,VARIANT):raise ValueError('identity not allowed in enhanced paper engine: '+str(variant))
 return {'id':VARIANT,'revision':REVISION,'research_key':'stack150_ema20_jack_t35','accounting_mode':'shared_net_equity_quantity_ledger_v2','scope':'PAPER_ONLY_NOT_LIVE_APPROVAL','execution_allowed':False,'paper_execution_allowed':True}
