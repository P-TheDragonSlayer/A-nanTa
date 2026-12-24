"""Run with JAX_NUM_CPU_DEVICES=4 to exercise data parallelism without a TPU."""
import json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import linen as nn
from flax.training.train_state import TrainState
cells=json.loads((Path(__file__).resolve().parents[1]/"A_nanTa_Colab.ipynb").read_text())["cells"]
def source(index):
    return "".join(cells[index]["source"])

exec(source(2).split("seed = 42",1)[1].split("device =")[0].strip())
seed=42
exec(source(6))
device=jax.devices()[0]
is_a100=False
rng=np.random.default_rng(20)
batch,length,width,heads,layers=8,8,16,2,1
horizons=(1,4,16)
X=rng.normal(size=(80,11,93)).astype("f")
X[...,46:92]=1
Y_barrier=np.zeros((80,3),"f")
Y_market=np.ones((80,7),"f")
Y=rng.normal(size=(80,3,4)).astype("f")
Y[:,:,[1,3]]=rng.integers(0,3,(80,3,2))
weights=np.linspace(.5,1.5,80,dtype="f")
valid=np.arange(10,23)
for i in (13,15,16):
    exec(source(i))
params=model.init(jax.random.PRNGKey(0),jnp.asarray(X[None,:length]),return_aux=True)["params"]
initial=TrainState.create(apply_fn=model.apply,params=params,tx=optax.sgd(.001))
initial=jax.device_put(initial,replicated)
cached=jax.device_put(X.reshape(len(X),-1),replicated)
assert len(cached.addressable_shards)==len(devices)
for ssl in [True,False]:
    update=make_step(ssl)
    outputs=[]
    for X_dev in (None,cached):
        state=initial
        for x,y,w,count in device_batches(valid,ssl,True):
            assert len(x.addressable_shards)==len(devices)
            state,(loss,weight)=update(state,X_dev,x,y,w)
            assert np.isfinite(float(loss))
        assert int(state.step)==2
        pred=np.concatenate(list(infer_batches(predict,state.params,valid)))
        expected=model.apply({"params":state.params},jnp.asarray(X[valid[:,None]+_window_offsets]))[0]
        np.testing.assert_allclose(pred,expected,atol=1e-5,rtol=1e-5)
        value=validation_loss(state.params)
        # IC is a batchwise statistic. Match the same padding and batch boundaries.
        ref=0.
        for lo in range(0,len(valid),batch):
            pr=expected[lo:lo+batch]
            y=Y[valid[lo:lo+batch]]
            pad=np.minimum(np.arange(batch),len(y)-1)
            ref+=float(supervised_loss(pr[pad],y[pad])[:len(y)].sum())
        np.testing.assert_allclose(value,ref/len(valid),rtol=1e-5)
        outputs.append((pred,loss))
    for a,b in zip(*outputs):
        np.testing.assert_allclose(a,b,atol=1e-5,rtol=1e-5)
print("PASS: parallel host and cached SSL, supervised updates, padded validation and prediction")
