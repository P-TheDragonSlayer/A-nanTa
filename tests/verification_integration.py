"""Exercise the notebook's opportunity report against synthetic simulator data."""
import contextlib
import io
import json
import runpy
from collections import deque
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

root=Path(__file__).resolve().parents[1]
with contextlib.redirect_stdout(io.StringIO()):
    ns=runpy.run_path(str(root/'tests/simulator_checks.py'))
import sys
sys.path.insert(0,str(root/'tests'))
import verification_opportunity as opportunity
cells=json.loads((root/'A_nanTa_Colab.ipynb').read_text())['cells']
ns.setdefault('deque', deque)
ns.setdefault('log', log)
cell31=''.join(cells[31]['source'])
exec(cell31[cell31.index('def _sim_barrier_tick'):cell31.index('def portfolio(')],ns)
exec('import copy'+''.join(cells[33]['source']).split('import copy',1)[1].split('def monitor_bounds')[0],ns)
report_source=''.join(cells[38]['source']).split('def opportunity_report(',1)[1]
exec('def opportunity_report('+report_source,ns)
with TemporaryDirectory() as tmp:
    ticks=200000
    ts=1768316400000+np.arange(ticks,dtype=np.int64)*100
    bid=50000+np.arange(ticks)*.001
    feed=(ts,bid,bid+1.)
    simulator=ns['Simulator']
    ns.update(AUDIT_LIMIT=320,Simulator=lambda k,end,cfg,ex,seed: simulator(k,end,cfg,ex,seed,feed),
              close_tick=lambda i:(i+1)*32-1,bar_at=lambda k:(k+1)//32-1,
              forecast_end=1000,policy_end=3000,width=1,seed=42,
              base_context=np.zeros((2000,37),np.float32),
              markets=lambda p,ctx:ctx,verification_module=lambda name:opportunity,
              out=Path(tmp),save=lambda path,data:path.write_bytes(data))
    result=ns['opportunity_report'](None,np.zeros((2000,37),np.float32),3000,5000,'synthetic')
    assert result['status']=='DESCRIPTIVE' and result['evaluation_rows']>0
    assert json.loads((Path(tmp)/'opportunity_synthetic.json').read_text())==result
print('PASS: notebook opportunity report with synthetic execution and chronological splits')
