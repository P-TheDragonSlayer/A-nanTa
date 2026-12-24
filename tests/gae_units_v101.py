"""Exercise actual notebook GAE function on known raw-unit transitions."""
import ast,json
from pathlib import Path
import numpy as np
nb=json.loads((Path(__file__).resolve().parents[1]/'A_nanTa_Colab.ipynb').read_text())
def source(i):return ''.join(nb['cells'][i]['source'])
tree=ast.parse(source(33))
f=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='compute_advantages')
ns={'np':np};exec(compile(ast.Module(body=[f],type_ignores=[]),'gae','exec'),ns)
g=ns['compute_advantages'];r=np.array([2.,3.]);v=np.array([10.,20.]);d=np.ones(2);resets=np.zeros(2)
np.testing.assert_allclose(g(r,v,resets,d,d,1,30.,True),[25.,13.])
np.testing.assert_allclose(g(r,v,resets,d,d,1,30.,False),[-5.,-17.])
resets[1]=1.;np.testing.assert_allclose(g(r,v,resets,d,d,1,30.,True),[25.,13.])
assert '_ret_norm = data["returns"]' in source(34)
assert 'data["returns"][data["age"] > 0]' in source(35)
print('PASS: raw reward units, reset/bootstrap and padding guards')
