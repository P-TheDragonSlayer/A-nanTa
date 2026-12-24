"""UTC alignment, missing intervals, training-only statistics and SSL masking."""
from pathlib import Path
import json
import tempfile

import numpy as np
import pandas as pd
import jax.numpy as jnp

cells=json.loads((Path(__file__).resolve().parents[1]/"A_nanTa_Colab.ipynb").read_text())["cells"]
def code(i):
    return "".join(cells[i]["source"])
s=code(11)
exec(s[s.index("# UTC close times"):s.index("context_key,context_files=")])
exec(code(16)[code(16).index("def mask_assets"):code(16).index("@jax.jit\ndef forecast_state_finite")])
minutes=(1,5,15)
stream_names=list(range(11))
t=np.arange(1800)*60000+12000
clock=np.sort(np.r_[t-12001,t-12000])
cut=1800

def build(path,shock):
    frames=[]
    for j in range(3):
        px=1000+np.sin(np.arange(len(t))*.01*(j+1))
        if j==2: px[1200:]+=shock
        df=pd.DataFrame(dict(time_msc=t,bid=px,ask=px+1))
        if j==1: df=df.drop(910)
        frames.append(minute_quotes(df))
    files=[]
    for m in minutes:
        f=path/f"{m}.npz"
        np.savez(f,**build_context(frames,m))
        files.append(f)
    x=np.zeros((len(clock),11,93),"f")
    stats,source=write_context(x,clock,cut,files)
    return x,stats,market_labels(source,64)

with tempfile.TemporaryDirectory() as folder:
    x,fit,y=build(Path(folder),0.)
    z,other,changed=build(Path(folder),100.)
    assert fit==other
    # The quote in minute 1200 must not affect any observation before minute 1201 closes.
    boundary=2*1201+1
    np.testing.assert_array_equal(x[:boundary],z[:boundary])
    assert not np.array_equal(x[boundary],z[boundary])
    np.testing.assert_array_equal(y[:boundary-64],changed[:boundary-64])
    assert x[2*911,9,46] and not x[2*911+1,9,46]
    assert not x[2*912+1,9,46] and x[2*913+1,9,46]
    assert x[2*911+1,10,46] and x[2*911+1,8,46]
    assert not x[2*911+1,8,49]
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert sum(len(row)-2 for row in CONTEXT_LAYOUT)==24
ones=jnp.ones((3,4,11,93))
masked=np.asarray(mask_assets(ones,jnp.eye(3,dtype=bool)))
for j in range(3):
    assert not masked[j,:,8+j].any()
    assert not masked[j,:,8,2:6].any()
assert not masked[0,:,:8].any() and not masked[0,:,9:,2:12].any()
assert masked[1,:,10,2:12].all() and masked[2,:,9,2:12].all()
print("PASS: closed UTC bars, causal normalization, gaps, future labels and asset masking")
