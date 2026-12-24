"""Check causal features, execution labels, and per-profile memory without a GPU."""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from collections import deque
from dataclasses import replace

ns=runpy.run_path(str(Path(__file__).with_name("counterfactual_v101.py")))
cell=ns["cell"]
exec(cell(6))
base=np.zeros((64,24))
base[:,2:5]=[.01,-.01,.02]
base[32,2]=.02
base[33,0]=.03
result=structure(base)
assert np.isnan(result[:32]).all()
np.testing.assert_allclose(result[32],[.5,.5,0.,-.5,.5,0.])
np.testing.assert_allclose(result[33,2],.5)
base[34:]=900
np.testing.assert_allclose(result[:34],structure(base)[:34],equal_nan=True)
s=cell(31)
ns["deque"]=deque
exec(s[s.index("class ShadowTracker:"):s.index("def advance_with_shadow")],ns)
exec(s[s.index("def trade_outcome"):s.index("def ev_samples")],ns)
sim=ns["Simulator"]
cfg=replace(ns["cfg"],commission_bp=1.,slippage_bp=.5)
feed=(ns["ts"],ns["px"],ns["px"]+2)
def make(rejection=0.,quotes=feed):
    return sim(4223,4863,cfg,replace(ns["simple"],rejection=rejection,partial=0.),42,quotes)
env=make()
env.fill(5,50000.,50002.,.5)
price=50002.*1.00005
np.testing.assert_allclose(env.execution_cost,.05*(price*.0001+price-50002.+1))
before=env.execution_cost
env.clear_costs()
env.fill(5,49000.,49002.,.5)
assert env.execution_cost==before
assert ns["trade_outcome"](make(1.),1,5)==(0.,0.,0.,0.)
gap=list(feed)
gap[0]=gap[0].copy()
gap[0][4224:]+=600000
assert ns["trade_outcome"](make(quotes=tuple(gap)),1,5) is None
for side in (1,-1):
    bp,profit,down,filled=ns["trade_outcome"](make(),side,5)
    assert filled and profit==(bp>0) and down==max(-bp,0)
tracker=ns["ShadowTracker"]()
for i in range(33):
    tracker.record(make(),np.array([5]))
    assert tracker.memory()[3]==i/32.
    item=tracker._open[0]
    for j,b in enumerate(item["branches"]):
        b.update(done=True,valid=(j==0))
        b["env"].reward_equity=item["equity"]*np.exp(i*1e-4)
    tracker.settle(4224)
np.testing.assert_allclose(tracker.memory()[:4],[1.65,np.std(np.arange(1,33)/10),1.,1.])
assert not any(tracker.memory()[4:])
tracker.reset()
assert not any(tracker.memory())
print("PASS: structure prefix, costs, no-fill and gap labels, settled-only rolling memory")
