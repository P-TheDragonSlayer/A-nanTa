"""Regression checks for v12.2 guardrails and training-only attention dispatch."""
import ast
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from flax import linen as nn

cells=json.loads((Path(__file__).resolve().parents[1]/"A_nanTa_Colab.ipynb").read_text())["cells"]
def source(i): return "".join(cells[i]["source"])
def extract(i,name,ns):
    node=next(x for x in ast.parse(source(i)).body if isinstance(x,ast.FunctionDef) and x.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),name,"exec"),ns)
    return ns[name]

ns=globals()
read=extract(4,"_read_tick_file",dict(ns,SYMBOL="US30c",TIMEZONE="UTC",gzip=__import__("gzip")))
dedupe=extract(4,"adjacent_duplicates",ns)
reserve=extract(41,"reserve_holdout",ns)
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    df=pd.DataFrame(dict(time_msc=[1700000000000,1700000000001,1700000000000],bid=[1.,np.nan,2.],ask=[2.,3.,3.],flags=6))
    f=folder/"bad.csv";df.to_csv(f,index=False)
    try: read(f)
    except ValueError as e: assert "Unsorted" in str(e)
    else: raise AssertionError("unordered quotes accepted")
    df=df.iloc[[0,0,1]].copy()
    np.testing.assert_array_equal(dedupe(df),[True,False,True])
    cutoff="2026-09-20T00:00:00Z"
    old=folder/"run_us30m_to_us30c_cent_ppo128_v12_1";old.mkdir()
    new=folder/"run_us30m_to_us30c_cent_ppo128_v12_2";new.mkdir()
    (old/"config.json").write_text(json.dumps(dict(cutoff_utc=cutoff)))
    (old/"locked_test.json").write_text(json.dumps(dict(fingerprint="old")))
    try: reserve(new,"US30c",cutoff,"new")
    except ValueError: pass
    else: raise AssertionError("old final test reused")
    (old/"locked_test.json").unlink()
    reserve(new,"US30c",cutoff,"new");reserve(new,"US30c",cutoff,"new")
    try: reserve(new,"US30c",cutoff,"different")
    except ValueError: pass
    else: raise AssertionError("shared holdout lock bypassed")
print("PASS: unordered ticks, duplicate mask, cross-version holdout reservation")

length,width,heads,layers,asset_dim,horizons=8,32,4,1,8,(4,16,64)
exec(source(13))
x=jax.random.normal(jax.random.PRNGKey(1),(2,length,11,93)).at[...,46:92].set(1.)
ref=Forecast()
fused=Forecast(attention_backend="xla")
p=ref.init(jax.random.PRNGKey(2),x,return_aux=True)["params"]
def loss(m,p):
    return sum(jnp.mean(y**2) for y in m.apply({"params":p},x,training=True,return_aux=True))
a,ga=jax.value_and_grad(lambda p:loss(ref,p))(p)
b,gb=jax.value_and_grad(lambda p:loss(fused,p))(p)
np.testing.assert_allclose(a,b,atol=2e-6,rtol=2e-5)
for l,r in zip(jax.tree_util.tree_leaves(ga),jax.tree_util.tree_leaves(gb)):
    np.testing.assert_allclose(l,r,atol=2e-5,rtol=2e-4)
for l,r in zip(ref.apply({"params":p},x),fused.apply({"params":p},x)):
    np.testing.assert_array_equal(l,r)
print("PASS: causal XLA attention reference parity, gradients and unchanged inference (not cuDNN)")
