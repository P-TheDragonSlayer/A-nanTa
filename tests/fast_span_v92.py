"""Differential tests against ordinary Simulator.step, including order and risk boundaries."""
import runpy
from pathlib import Path
import numpy as np
from dataclasses import replace

scope=runpy.run_path(str(Path(__file__).with_name("simulator_checks.py")))
globals().update(scope)
rng=np.random.default_rng(447)
fast_ticks=events=0
for i in range(20):
    n=8193
    ts=utc_ms("2026-01-13T21:45:00Z")+np.arange(n)*100
    if i%3==0: ts[4000:]+=220000
    px=50000.+rng.normal(0,1,n).cumsum()
    if i%4==0: px[3328:]-=2500.
    spread=rng.uniform(.1,4,n)
    feed=ts,px,px+spread
    ex=replace(stress,outage=.001) if i%2 else normal
    cfg=replace(Rules(),commission_bp=.15,short_carry_bp_day=-.25,close_on_break=i%3!=0)
    a,b=(Simulator(127,n-1,cfg,ex,42+i,feed) for _ in range(2))
    while not a.done:
        assert a.k==b.k
        if not decision_due(a.k):
            start=a.k
            expected=np.zeros(128)
            count,total,_,_=fast_span((b,),a.k+128-(a.k+1)%128,True,0.,expected)
            if count:
                fast_ticks+=count
                values=[a.step(None,True)["reward"] for _ in range(count)]
                np.testing.assert_array_equal(values,expected[:count])
                accumulated=0.
                for value in values: accumulated+=value
                assert accumulated==total
                for key in vars(a):
                    if key not in ('rng','_rand','t','asks','bids','risk'):
                        assert getattr(a,key)==getattr(b,key),(i,start,key,getattr(a,key),getattr(b,key))
                continue
        action=float(rng.choice([-.9,-.5,0.,.6,1.])) if decision_due(a.k) else None
        left,right=a.step(action,True),b.step(action,True)
        assert left==right,(i,a.k,left,right)
        events+=int(left["fills"]>0)
    assert a.completed_trades==b.completed_trades
assert events>0 and fast_ticks>50000
print('PASS exact per-tick rewards, state, execution and ledger',fast_ticks,events)

# Fast paths may never borrow a different feed or run past a shorter sibling.
ts=utc_ms("2026-01-13T15:00:00Z")+np.arange(1025)*100
px=np.full(len(ts),50000.)
feed=ts,px,px+1.
cfg=replace(Rules(),close_on_break=False)
a=Simulator(127,512,cfg,normal,42,feed)
b=Simulator(127,256,cfg,normal,42,feed)
c=Simulator(127,512,cfg,normal,42,(ts.copy(),px,px+1.))
for branch in (a,b,c): branch.step(None)
b._rand=c._rand=a._rand
assert fast_span((a,c),512)[0]==0
assert fast_span((a,b),512)[0]==128 and b.done and a.k==256
print("PASS: multi-branch feed and endpoint guards")
