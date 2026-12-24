import sys,types
numba=types.ModuleType('numba')
def njit(*args,**kwargs):
 if args and callable(args[0]): return args[0]
 return lambda f:f
numba.njit=njit;sys.modules['numba']=numba
import json,copy
from pathlib import Path
import numpy as np,pandas as pd
from dataclasses import replace
n=json.load(open(Path(__file__).resolve().parents[1]/'A_nanTa_Colab.ipynb'))
def cell(i):return ''.join(n['cells'][i]['source'])
SLIPPAGE_BP,COMMISSION_BP=.2,0.
DATA,seed,length='synthetic',42,512
sizes,minutes,DECISION_TICKS=(32,128,512,1024,4096),(1,5,15),128
SESSION_CLOSE_MINUTE,SESSION_OPEN_MINUTE,CALENDAR_FILE=16*60+55,18*60,None
ticks=pd.DataFrame(dict(time_msc=[1767308400000,1767308400100],bid=[50000.]*2,ask=[50002.]*2))
exec(cell(10).split('n = len(fine)')[0],globals())
for i in (23,25,27,29): exec(compile(cell(i),f'cell{i}','exec'),globals())
s=cell(33);exec(s[s.index('def fork_env'):s.index('def monitor_bounds')],globals())
N=10000; ts=np.arange(N,dtype=np.int64)*100+1767308400000; px=50000+np.sin(np.arange(N)/13)*10
cfg=replace(rules,initial_balance=10000.,leverage=20.,long_carry_bp_day=0.,close_on_break=False,slippage_bp=0.,commission_bp=0.)
mask=np.ones(4,bool); grid=np.ones(SIZE_BINS,dtype=np.int32)*(cfg.min_units+cfg.unit_step*4)
for ex in (replace(simple,rejection=1.),replace(simple,rejection=0.),replace(simple,rejection=0.,partial=1.)):
 e=Simulator(4223,6000,cfg,ex,42,(ts,px,px+2))
 labels,valid,prof_y,prof_v=counterfactual(e,6000,mask,grid)
 print('rejection',ex.rejection,'valid',valid,'profiles valid',prof_v,'profile',prof_y)
 if ex.rejection: assert valid.all() and prof_v.all() and not labels.any() and not prof_y.any()
 else:
  assert prof_v.sum()==8
  for col,side in enumerate((1,-1)):
   for profile in range(PROFILE_COUNT):
    b=fork_env(e, min(6000,e.k+512+DECISION_TICKS))
    b.step((BUY if side>0 else SELL,side*int(grid[0]),profile))
    while not b.done and (b.units or b.pending):
     close=(CLOSE,0) if b.k>=e.k+512 and b.units and not b.pending and decision_due(b.k) else None
     b.step(close)
    assert not b.units and not b.pending
    np.testing.assert_allclose(prof_y[col,profile],np.clip(1e4*growth(e.reward_equity,b.reward_equity),-100,100),rtol=1.e-5,atol=1.e-5)
  print('8 profile paths match tick-by-tick simulator equity')
print('PASS')
# A data gap must invalidate both ordinary and profile counterfactuals.
gap_ts=ts.copy(); gap_ts[4230:]+=int(rules.max_gap_ms)+10000
gap_env=Simulator(4223,6000,cfg,simple,42,(gap_ts,px,px+2))
_,gap_valid,_,gap_profile_valid=counterfactual(gap_env,6000,mask,grid)
assert not gap_valid.any() and not gap_profile_valid.any()
print('PASS: counterfactuals are censored after a feed gap')
