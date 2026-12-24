"""Check that runtime switches preserve the checkpoint source fingerprint."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

nb=json.loads((Path(__file__).resolve().parent.parent/'A_nanTa_Colab.ipynb').read_text())
source=''.join(nb['cells'][18]['source'])
definitions=source[:source.index('def source_fingerprint')]
history=['# antanta-cell-2\nRESUME = False\nRUN_TEST = False\nwidth = 256\n',
         '# antanta-cell-18\n'+definitions]
shell=SimpleNamespace(history_manager=SimpleNamespace(input_hist_raw=history))
scope={'hashlib':hashlib,'json':json,'get_ipython':lambda:shell}
exec(definitions,scope)
digest=scope['notebook_source_digest']
original=digest((2,18))
history[0]=history[0].replace('False','True')
assert digest((2,18))==original
history[0]=history[0].replace('256','512')
assert digest((2,18))!=original
try:
    digest((99,))
except RuntimeError:
    pass
else:
    raise AssertionError('Missing source must fail')
print('PASS: runtime switches, source changes, missing source')

# Exercise the actual control cell without importing Colab or starting training.
from tempfile import TemporaryDirectory
control=''.join(nb['cells'][2]['source'])
history[0]=control
original=digest((2,18))
history[0]=control.replace('RUN_TEST = False','RUN_TEST = True')
assert digest((2,18))==original
history[0]=control.replace('DECISION_TICKS = 128','DECISION_TICKS = 256')
assert digest((2,18))!=original
exec(control[control.index('def detect_resume'):control.index('RESUME = detect_resume')],scope)
with TemporaryDirectory() as temp:
    folder=Path(temp)
    detect=scope['detect_resume']
    assert not detect(folder)
    (folder/'latest.msgpack').touch()
    try:
        detect(folder)
    except FileExistsError:
        pass
    else:
        raise AssertionError('Orphaned checkpoints must be preserved')
    (folder/'config.json').write_text(json.dumps({'version':'ppo128-v10.4.1'}))
    try:
        detect(folder)
    except ValueError:
        pass
    else:
        raise AssertionError('Old version checkpoint must not resume')
    (folder/'config.json').write_text(json.dumps({'version':'ppo128-v11.0'}))
    assert detect(folder)
print('PASS: automatic start, orphan protection and resume detection')
