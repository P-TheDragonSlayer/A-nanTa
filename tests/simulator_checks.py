"""Regression tests for notebook v8 simulator and release checks.
Requires numpy and pandas. No notebook or market data is modified.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from dataclasses import replace
root=Path(__file__).resolve().parent.parent
nb=json.loads((root/'A_nanTa_Colab.ipynb').read_text())
def cell(i): return ''.join(nb['cells'][i]['source'])
SLIPPAGE_BP,COMMISSION_BP=.2,0.
DATA,seed,length='synthetic',42,512
sizes,minutes,DECISION_TICKS=(32,128,512,1024,4096),(1,5,15),128
SESSION_CLOSE_MINUTE,SESSION_OPEN_MINUTE,CALENDAR_FILE=16*60+55,18*60,None
ticks=pd.DataFrame(dict(time_msc=[1767308400000,1767308400100],bid=[50000.]*2,ask=[50002.]*2))
exec(cell(10).split('n = len(fine)')[0],globals())
for i in (23,25,27,29):
    exec(compile(cell(i),f'cell{i}','exec'),globals())
rules=replace(rules,initial_balance=10000.,leverage=20.,long_carry_bp_day=0.)
exec(cell(37).split('seeds =')[0],globals())
exec(cell(40).split('def forecast_drift')[0],globals())
ts=np.arange(1024,dtype=np.int64)*100+1767308400000
px=np.full(len(ts),50000.)
cfg=replace(rules,compound=False,slippage_bp=0.,commission_bp=1.,close_on_break=False)
e=Simulator(127,len(ts)-1,cfg,simple,42,(ts,px,px))
for a in (.5,None,-.5,None,-.5,None,0.,None):
    e.step(a)
assert e.units==0 and e.loss_cooldown_until>ts[e.k]
np.testing.assert_allclose(sum(t['net_pnl'] for t in e.completed_trades),e.balance-cfg.initial_balance,atol=1e-8)
e.step(.5); e.step(None)
assert e.units==0
assert rejection_reasons(dict(net_return=np.nan),0.)
e=Simulator(127,128,cfg,replace(simple,latency_ms=5000),42,(ts,px,px))
row=e.step(.5,liquidate=False)
assert e.done and e.pending is not None and row['status']=='unresolved_end'
print('PASS: reversal, cooldown, ledger, nonfinite rejection, pending end')
# Forced orders face the same execution constraints and retry after rejection.
e=Simulator(127,len(ts)-1,cfg,simple,42,(ts,px,px))
e.step(.5); e.step(None)
e.halt='emergency'
e.ex=replace(simple,rejection=1.)
for _ in range(5): e.step(None)
assert e.units!=0 and e.pending is None
e.ex=simple
for _ in range(3): e.step(None)
assert e.units==0
# The known close is acted on before the break, with no future price access.
times=np.arange(1024,dtype=np.int64)*100+utc_ms('2026-01-13T21:53:40Z')
e=Simulator(127,len(times)-1,replace(cfg,close_on_break=True),simple,42,(times,px,px))
e.step(.5); e.step(None)
assert e.units>0
while e.k<240: e.step(None)
assert e.units==0 and e.completed_trades[0]['exit_time']<utc_ms('2026-01-13T22:00:00Z')
print('PASS: rejected emergency exit retries and scheduled pre-close')
