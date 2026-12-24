"""One CPU gradient step with the production architecture and two synthetic examples."""
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax.training.train_state import TrainState

cells=json.loads((Path(__file__).resolve().parents[1]/"A_nanTa_Colab.ipynb").read_text())["cells"]
def source(i):
    return "".join(cells[i]["source"])

exec(source(2).split("seed = 42",1)[1].split("device =")[0].strip())
seed=42
device=jax.devices()[0]
is_a100=False
batch=2
rng=np.random.default_rng(seed)
X=rng.normal(size=(length,len(stream_names),93)).astype("f")
X[...,46:92]=1
for i in (6,13,15,16):
    exec(source(i))
x=np.stack([X,X[::-1]])
params=model.init(jax.random.PRNGKey(seed),jnp.asarray(x[:1]),return_aux=True)["params"]
print("Forecast parameters",sum(v.size for v in jax.tree_util.tree_leaves(params)))
state=TrainState.create(apply_fn=model.apply,params=params,tx=optax.adamw(supervised_lr))
y=rng.normal(size=(batch,22)).astype("f")
y[:,[1,3,5,7,9,11]]=rng.integers(0,3,(batch,6))
y[:,14]=.5
y[:,-1]=1
updated,(loss,weight)=make_step(False)(jax.device_put(state,replicated),None,
    jax.device_put(x,by_batch),jax.device_put(y,by_batch),jax.device_put(np.ones(batch,"f"),by_batch))
assert int(updated.step)==1 and np.isfinite(float(loss)) and float(weight)==batch
for layer in ("asset_token","asset_gate","asset_out","blk_7_q","cross_target","forecast"):
    w=np.asarray(updated.params[layer]["kernel"])
    assert np.isfinite(w).all() and not np.array_equal(w,params[layer]["kernel"]),layer
print("PASS: full-width 512-step supervised update, both heads and asset attention")
