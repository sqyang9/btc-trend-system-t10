"""One strategy identity across paper signals, display, risk and order intents."""
import os
LOCKED='locked_mainline'
def resolve(variant=None):
 selected=variant or os.getenv('TREND_MAINLINE_VARIANT',LOCKED)
 if selected!=LOCKED:raise ValueError('variant lacks audited quantity-account and paper execution evidence: '+selected)
 return {'id':LOCKED,'accounting_mode':'shared_net_equity_quantity_ledger_v2','scope':'PAPER_ONLY_NOT_LIVE_APPROVAL','execution_allowed':False,'paper_execution_allowed':True}
