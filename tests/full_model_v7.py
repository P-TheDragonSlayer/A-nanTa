"""Verify full-size v7 model counts, recurrent state and ONNX branches without training."""
from pathlib import Path
import json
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
X=np.zeros((length,len(stream_names),65),np.float32)
best_params=model.init(jax.random.PRNGKey(seed),jnp.asarray(X[None]))["params"]
exec(source(31).split("@jax.jit")[0])
exec(source(31)[source(31).index("head = jax.tree_util"):])
exec(source(33).split("def collect")[0])
assert training_counts==dict(forecast=5299880,ppo=2528771,total=7828651)
assert (ssl_epochs,supervised_epochs,ppo.updates,ppo.episodes,ppo.chunk,ppo.chunks)==(2,10,200,4,64,8)
assert (observation_size,ppo.hidden,ppo.head_width,DECISION_TICKS)==(320,512,256,128)
for i in (44,46,48):
    exec(source(i))
p=init_policy(seed)
rng=np.random.default_rng(seed)
p["gain"]+=rng.normal(0,.02,width).astype("f")
p["shift"]+=rng.normal(0,.02,width).astype("f")
def session(blob):
    options=ort.SessionOptions()
    options.intra_op_num_threads=2
    return ort.InferenceSession(blob,options,providers=["CPUExecutionProvider"])
forecast=session(export_forecast(merged_forecaster(best_params,p)))
agent=session(export_agent(best_params,p))
def check(actual,expected):
    np.testing.assert_allclose(actual,np.asarray(expected).reshape(actual.shape),atol=1e-4,rtol=1e-4)
hidden=np.zeros((1,512),"f")
reference=hidden.copy()
jax_hidden=jnp.asarray(hidden)
for step in range(4):
    features=rng.normal(size=(1,*X.shape)).astype("f")
    _,context=model.apply({"params":best_params},features,return_context=True)
    expected=markets(p,np.asarray(context))
    cache=forecast.run(None,{"features":features})[0]
    check(cache,expected)
    pf=rng.normal(size=(1,len(portfolio_names))).astype("f")
    obs=np.concatenate([expected,pf],axis=1)
    reference,(mean,value)=policy_step(p,reference,obs,np)
    jax_hidden,(mu,val)=policy_step(p,jax_hidden,jnp.asarray(obs),jnp)
    check(reference,jax_hidden)
    check(mean,mu)
    check(value,val)
    for refresh in (0,1):
        inputs=dict(features=features if refresh else np.zeros_like(features),
                    hidden=hidden,market_cache=np.zeros_like(cache) if refresh else cache,
                    portfolio=pf,refresh=np.array([[refresh]],"f"))
        action,v,next_hidden,market=agent.run(None,inputs)
        for actual,ref in zip((action,v,next_hidden,market),(np.tanh(mean),value,reference,expected)):
            check(actual,ref)
    hidden=next_hidden
print("PASS: full v7 parameter count, NumPy/JAX and recurrent ONNX parity")
