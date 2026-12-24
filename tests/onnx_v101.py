"""Check v12.2 forecast and recurrent policy against ONNX Runtime without training."""
from pathlib import Path
import json
import runpy
import numpy as np
import jax
import jax.numpy as jnp
from flax import linen as nn
from dataclasses import dataclass

cells=json.loads((Path(__file__).resolve().parents[1]/"A_nanTa_Colab.ipynb").read_text())["cells"]
def source(i):
    return "".join(cells[i]["source"])

exec(source(2).split("seed = 42",1)[1].split("device =")[0].strip())
seed=42
exec(source(13))
model=Forecast()
exec(source(6))
X=np.zeros((length,len(stream_names),2*len(names)+1),np.float32)
best_params=model.init(jax.random.PRNGKey(seed),jnp.asarray(X[None]),return_aux=True)["params"]
exec(source(23)[source(23).index("PROFILES = ("):source(23).index("def profile_bp")])
exec(source(31).split("@jax.jit")[0])
exec(source(31)[source(31).index("head = jax.tree_util"):].split('report_market(report_ids,')[0])
exec(source(27)[source(27).index("HOLD,BUY,SELL,CLOSE=range"):])
exec(source(33).split("def collect")[0])
for i in (44,46,48):
    exec(source(i))
shadow_example=runpy.run_path(str(Path(__file__).with_name("shadow_tracker_v101.py")))["sample_features"]
assert (length,width,layers,heads,asset_dim)==(512,384,8,12,64)
assert (ppo.hidden,ppo.head_width,observation_size)==(512,256,517)
assert best_params["asset_out"]["kernel"].shape==(192,384)
p=init_policy(seed)
assert sum(v.size for v in jax.tree_util.tree_leaves(best_params))==16_418_879
assert sum(v.size for v in jax.tree_util.tree_leaves(p))==2_641_440
rng=np.random.default_rng(seed)
cal_temp=np.array([.7,1.3,2.1],"f")
cal_offset=np.array([.12,.51,1.4],"f")
ev_head,_=fit_trade_head(rng.normal(size=(512,36)),rng.uniform(size=(512,2,4)))
assert len(portfolio_names)==79 and market_width==438 and X.shape[-1]==93
p["gain"]+=rng.normal(0,.02,width).astype("f")
p["shift"]+=rng.normal(0,.02,width).astype("f")
def session(blob):
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    return ort.InferenceSession(blob,options,providers=["CPUExecutionProvider"])
forecast=session(export_forecast(merged_forecaster(best_params,p)))
p["actor_2_bias"][:4]=[0,3,2,1]
agent=session(export_agent(best_params,p))
def check(actual,expected):
    np.testing.assert_allclose(actual,np.asarray(expected).reshape(actual.shape),atol=1e-4,rtol=1e-4)
hidden=np.zeros((1,512),"f")
reference=hidden.copy()
jax_hidden=jnp.asarray(hidden)
for step in range(4):
    features=rng.normal(size=(1,*X.shape)).astype("f")
    features[:,:,8:,46:]=(features[:,:,8:,46:]>0)
    if step==0: features[:,:,8:]=0
    if step==1: features[:,:,10:]=0
    _,context=model.apply({"params":best_params},features,return_context=True)
    expected=markets(p,np.asarray(context))
    cache=forecast.run(None,{"features":features})[0]
    check(cache,expected)
    pf=rng.normal(size=(1,len(portfolio_names))).astype("f")
    start=portfolio_names.index("shadow_buy_bp_lag")
    pf[0,start:start+len(shadow_example)]=shadow_example
    obs=np.concatenate([expected,pf],axis=1)
    reference,(mean,value)=policy_step(p,reference,obs,np)
    jax_hidden,(mu,val)=policy_step(p,jax_hidden,jnp.asarray(obs),jnp)
    check(reference,jax_hidden)
    check(mean,mu)
    check(value,val)
    mask=np.array([[1,0,0,0],[1,1,1,0],[1,0,1,0],[1,0,0,1]][step],bool)
    grid=np.array([5,0,0,0,24,0,0,100] if step in (1,2) else [0]*8)
    current=[-10,0,0,12][step]
    selected,_,_,_=choose(mean[0],mask,grid,current)
    assert selected[0]==step
    for refresh in (0,1):
        inputs=dict(features=features if refresh else np.zeros_like(features),
                    hidden=hidden,market_cache=np.zeros_like(cache) if refresh else cache,
                    portfolio=pf,refresh=np.array([[refresh]],"f"))
        inputs.update(action_mask=mask[None].astype("f"),lot_units=grid[None].astype("f"),
                      current_units=np.array([[current]],"f"))
        action,target,prof,v,next_hidden,market=agent.run(None,inputs)
        assert (action.item(),target.item())==selected[:2]
        assert int(prof.item()) == int(np.argmax(mean[0,12:12+PROFILE_COUNT]))
        for actual,ref in zip((v,next_hidden,market),(value,reference,expected)):
            check(actual,ref)
    hidden=next_hidden
print("PASS: v12.2 forecast and recurrent policy NumPy/JAX/ONNX parity, all actions and both refresh branches")
