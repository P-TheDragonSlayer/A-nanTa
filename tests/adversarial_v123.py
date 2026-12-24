"""Adversarial regression fixtures; CPU only, no real trading or GPU benchmark."""
import ast
import hashlib
import json
import runpy
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import optax
from dataclasses import dataclass, replace
from functools import lru_cache
from types import SimpleNamespace

cells=json.loads((Path(__file__).resolve().parents[1]/"A_nanTa_Colab.ipynb").read_text())["cells"]
def source(i): return "".join(cells[i]["source"])
def extract(i,name,ns):
    node=next(x for x in ast.parse(source(i)).body if isinstance(x,ast.FunctionDef) and x.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),name,"exec"),ns)
    return ns[name]
def reject(fn):
    try: fn()
    except ValueError: return
    raise AssertionError("invalid input accepted")

# Real simulator, no arbitrary hidden data or external files.
sim=runpy.run_path(str(Path(__file__).with_name("simulator_checks.py")))
Simulator=sim["Simulator"]; Rules=sim["Rules"]; simple=sim["simple"]
BUY,SELL,HOLD,CLOSE=(sim[k] for k in ("BUY","SELL","HOLD","CLOSE"))
cfg=replace(Rules(),unit_step=2,min_units=6,close_on_break=False)
ts=sim["utc_ms"]("2026-01-13T15:00:00Z")+np.arange(1025)*100
px=np.full(len(ts),50000.)
feed=(ts,px,px+1.)
e=Simulator(127,1024,cfg,simple,42,feed)
before=(e.k,e.balance,e.equity,e.pending,e.rng.bit_generator.state)
for invalid in ((-1,0),(BUY,7),(BUY,6.,0),(BUY,6,-1),(BUY,6,4),(CLOSE,0,0),(SELL,6),(True,6)):
    reject(lambda:e.step(invalid))
    assert before==(e.k,e.balance,e.equity,e.pending,e.rng.bit_generator.state)
reject(lambda:e.fill(7,50000,50001,0))
reject(lambda:e.fill(6,50000,50001,-10))
reject(lambda:e.risk.target(e,7,50000,50001))
e.step(None)
out=np.zeros(3,dtype=np.float64)
assert sim["fast_span"]((e,),800,rewards=out)[0]==3
assert e.k==131
reject(lambda:sim["fast_span"]((e,e),800,rewards=out))
bad=Simulator(127,1024,cfg,replace(simple,min_spread_pts=200000),42,feed)
reject(lambda:bad.quote(bad.k))
print("PASS: malformed commands, lot/price integrity, atomic command rejection, short reward buffer")

# Full exact joint KL differs when the sampled action's log probability is unchanged.
ns=dict(globals(),SIZE_BINS=8,PROFILE_COUNT=4)
for name in ("masked_log_probs","distributions","choose"):
    extract(33,name,ns)
for name in ("hybrid_stats","hybrid_kl"):
    extract(34,name,ns)
grids=np.array([6,8,0,0,0,0,0,0])
legal=np.array([True,True,True,False])
old=np.zeros(16)
new=old.copy()
# HOLD probability stays 1/3; BUY/SELL probability mass redistributes.
new[1:3]=np.log([1.8,.2])
act=np.array([HOLD,0,0])
stats=ns["hybrid_stats"]
np.testing.assert_allclose(stats(old,legal,grids,act,np)[0],stats(new,legal,grids,act,np)[0])
kl=ns["hybrid_kl"]
assert kl(old,new,legal,grids,True,np)>.1
changed=old.copy();changed[12:]=[12.,-12.,-12.,-12.]
assert kl(old,changed,legal,grids,True,np)>1.
assert kl(old,changed,legal,grids,False,np)==0.
masked=old.copy();masked[3]=1e6;masked[6:12]=1e6
assert kl(old,masked,legal,grids,True,np)==0.
rng=np.random.default_rng(99)
for _ in range(16):
    logits=rng.normal(size=16)
    logits[BUY]=100.
    a,idx,pidx,lp=ns["choose"](logits,np.array([True,True,False,True]),grids,6,rng)
    assert a[0]==BUY and pidx==0
    np.testing.assert_allclose(lp,stats(logits,np.array([True,True,False,True]),grids,np.array([a[0],idx,pidx]),np,profile_used=False)[0])
print("PASS: exact KL detects unseen action drift; masked commands and inactive profiles excluded")

# Adversarial padded row targets cannot change IC or gradients for the real batch.
fns=dict(globals(),horizons=(4,16,64),focal_gamma=.5,ic_loss_weight=.15)
for name in ("unpack","supervised_loss"): extract(15,name,fns)
loss=fns["supervised_loss"]
rng=np.random.default_rng(7)
p=jnp.asarray(rng.normal(size=(4,3,12)),jnp.float32)
y=np.asarray(rng.normal(size=(4,3,4)),np.float32)
y[:,:,[1,3]]=rng.integers(0,3,size=(4,3,2))
w=jnp.array([1.,2.,3.,4.])
def objective(p,y,w):return (loss(p,y,w)*w).sum()/w.sum()
a,ga=jax.value_and_grad(objective)(p,y,w)
padded=jnp.concatenate([p,jnp.full((3,3,12),200.)])
yp=np.concatenate([y,np.zeros((3,3,4),np.float32)])
wp=jnp.r_[w,jnp.zeros(3)]
b,gb=jax.value_and_grad(objective)(padded,yp,wp)
np.testing.assert_allclose(a,b,rtol=2e-6,atol=2e-6)
np.testing.assert_allclose(ga,gb[:4],rtol=2e-5,atol=2e-6)
np.testing.assert_array_equal(gb[4:],0.)
print("PASS: zero-weight padding cannot change IC/loss/gradients")

# Batched recurrent projections preserve original per-step mathematical behavior.
ns.update(width=8,portfolio_names=["a","b"],observation_size=10,
          ppo=SimpleNamespace(hidden=16,head_width=8),
          adapted=lambda p,z,xp:(z*p["gain"]+p["shift"],None),
          decode=lambda z,ignored,xp:z)
for name in ("init_policy","policy_gelu","policy_head","policy_inputs","policy_recur","policy_step"):
    extract(33,name,ns)
extract(34,"policy_sequence",ns)
params=ns["init_policy"](42)
rng=np.random.default_rng(8)
data=dict(obs=rng.normal(size=(2,8,10)).astype("f"),memory=rng.normal(size=(2,16)).astype("f"),
          resets=np.zeros((2,8),"f"),observed=np.ones((2,8),"f"))
data["resets"][0,3]=1.;data["observed"][1,2:4]=0.
h=data["memory"].copy();expected=[]
for i in range(8):
    h=h*(1-data["resets"][:,i,None])
    h,_=ns["policy_step"](params,h,data["obs"][:,i],np)
    expected.append(h.copy())
    h*=data["observed"][:,i,None]
actual=ns["policy_sequence"](params,data)
np.testing.assert_allclose(np.stack(expected,axis=1),actual,rtol=2e-5,atol=2e-6)
print("PASS: vectorized GRU parity across resets, unavailable observations and chunk state")

# Holdout overlap detection, including equivalent time zone spellings.
reserve=extract(41,"reserve_holdout",dict(globals()))
with tempfile.TemporaryDirectory() as root:
    p=Path(root)/"run";p.mkdir()
    end=int(pd.Timestamp("2026-11-01T00:00:00Z").timestamp()*1000)
    reserve(p,"US30c","2026-09-20T00:00:00Z","original",end)
    reject(lambda:reserve(p,"US30c","2026-09-20T07:00:00+07:00","other",end))
    reject(lambda:reserve(p,"US30c","2026-10-01T00:00:00Z","other",end+1000))
    reserve(p,"US30c","2026-11-02T00:00:00Z","new",end+86400000*3)
print("PASS: cutoff spelling and overlapping holdout guards")

# Candidate offset sampler never enters unready intervals or exceeds fold end.
ready=extract(25,"readiness_index",dict(globals()))
starts,ends=ready({128:512,256:384,896:1024})
ns.update(_recovery_starts=starts,_recovery_ends=ends,DECISION_TICKS=128,sizes=(32,),fine=np.ones((128,7)))
candidate=extract(33,"rollout_candidates",ns)
sample=extract(33,"sample_rollout_start",ns)
offsets,cdf,rv=candidate(128,2048,2)
assert not np.any((offsets<512)|((offsets>=896)&(offsets<1024)))
for prob in (0.,1.):
    for _ in range(100):
        k=sample(rng,offsets,cdf,rv,1536,prob)
        assert k in offsets and k<=1536
print("PASS: cached causal rollout sampling bounded to ready training windows")

# Runtime verification must not pass if executed simulator source differs from bundle.
history=["# antanta-cell-27\nvalue=1"]
shell=SimpleNamespace(history_manager=SimpleNamespace(input_hist_raw=history))
live=extract(19,"verify_live_sources",dict(globals(),get_ipython=lambda:shell,
    _verify_bundle={"cells":{"27":history[0]}}))
live()
history[0]="# antanta-cell-27\nvalue=2"
try:live()
except RuntimeError:pass
else:raise AssertionError("modified simulator source passed preflight")
print("PASS: live simulator source mismatch fails closed")
