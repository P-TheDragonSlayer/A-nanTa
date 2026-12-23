"""Compare every causal Shadow branch to independent tick-by-tick Simulator paths."""
from pathlib import Path
import runpy
from collections import deque
import numpy as np
from dataclasses import replace
ns=runpy.run_path(str(Path(__file__).with_name('counterfactual_v101.py')))
ns['deque']=deque
s=ns['cell'](31)
exec(s[s.index('class ShadowTracker:'):s.index('def advance_with_shadow')],ns)
Tracker=ns['ShadowTracker']; Simulator=ns['Simulator']; fork=ns['fork_env']
BUY,SELL,CLOSE=ns['BUY'],ns['SELL'],ns['CLOSE']
N=10000; ts=np.arange(N,dtype=np.int64)*100+1767308400000
px=50000+np.sin(np.arange(N)/13)*10
cfg=replace(ns['rules'],initial_balance=10000.,leverage=20.,long_carry_bp_day=0.,close_on_break=False,slippage_bp=.4,commission_bp=.5)
grid=np.full(ns['SIZE_BINS'],cfg.min_units*4,dtype=np.int32)
for ex in (replace(ns['simple'],rejection=0.,latency_ms=350),replace(ns['simple'],rejection=0.,partial=1.,latency_ms=350),replace(ns['simple'],rejection=1.)):
 e=Simulator(4223,6000,cfg,ex,42,(ts,px,px+2)); t=Tracker(); t.record(e,grid)
 assert len(t._open)==1
 assert all(not b['started'] and b['env'].k==e.k for b in t._open[0]['branches'])
 refs=[]
 for side in (1,-1):
  for profile in range(ns['PROFILE_COUNT']):
   b=fork(e,e.end); refs.append([b,(BUY if side>0 else SELL,side*int(grid[0]),profile),False,False,False])
 for k in range(e.k+1,e.k+5*ns['DECISION_TICKS']+2):
  for state in refs:
   b,action,started,done,valid=state
   while not done and b.k<k:
    if b.done or (b.reset and started): done=True; break
    if started and not b.units and not b.pending:
     done=True;valid=bool(b.completed_trades);break
    if b.k>=e.k+5*ns['DECISION_TICKS']:done=True;break
    a=action if not started else None
    if started and b.k>=e.k+ns['DECISION_TICKS'] and b.units and not b.pending and ns['decision_due'](b.k):a=(CLOSE,0)
    b.step(a);started=True
    if b.reset or not ns['available'](b):done=True;break
    if not b.units and not b.pending:done=True;valid=bool(b.completed_trades)
   if not done and b.done:done=True
   state[2:]=[started,done,valid]
  t.settle(k)
  if not t._open:break
 assert not t._open
 assert t.features()[5] == float(any(x[4] for x in refs))
 if not ex.rejection:
  sample_features=t.features()
  values=[float(np.clip(1e4*ns['growth'](e.reward_equity,x[0].reward_equity),-100,100)) for x in refs]
  np.testing.assert_allclose(t.features()[0],values[1]/10.,atol=1e-9)
  np.testing.assert_allclose(t.features()[1],values[5]/10.,atol=1e-9)
 else: assert t.features()[5]==0.
print('PASS: Shadow matches eight Simulator branches with latency, commission, partial fills and rejection')
# Reject the first horizon close, then require an actual retry and completed fill.
ex=replace(ns['simple'],rejection=.1,latency_ms=0,partial=0)
e=Simulator(4223,6000,cfg,ex,42,(ts,px,px+2)); e._rand=np.full((4096,6),.5); e._ri=0; e._rand[128,1]=0.
t=Tracker(); t.record(e,grid)
for k in range(4224,4482):t.settle(k)
assert not t._open and t.features()[5]==1. and all(t.features()[6:14])
old_age=t.features(4481)[-1]; assert t.features(5481)[-1]>old_age
print('PASS: rejected close retries on next decision; shadow age increases')
# Partial completion retains valid branches and exposes masks.
e=Simulator(4223,6000,cfg,ex,42,(ts,px,px+2)); t=Tracker(); t.record(e,grid)
item=t._open[0]
for j,b in enumerate(item['branches']):
 b['done']=True; b['valid']=j!=2
 b['env'].reward_equity=item['equity']*(1.+j*.0001)
t.settle(4224); v=t.features()
assert v[5]==1. and v[8]==0. and sum(v[6:14])==7.
assert v[0]!=0. and v[1]!=0.
print('PASS: valid branches remain visible when one branch is invalid')
