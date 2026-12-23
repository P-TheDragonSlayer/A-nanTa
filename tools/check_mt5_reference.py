"""Compare MT5-generated float32 tensors to the notebook's exported reference ZIP.
Usage: python3 check_mt5_reference.py model.zip mt5_tensors/
Files in mt5_tensors/ must use names such as 0_features.f32, 0_action.f32.
Requires numpy. Input and output tensors are little-endian, row-major float32.
"""
import argparse, json, zipfile
from pathlib import Path
import numpy as np

def compare(archive_path,actual_dir,atol=1e-5,rtol=1e-4):
    errors=[]
    with zipfile.ZipFile(archive_path) as z:
        manifest=json.loads(z.read('reference/manifest.json'))
        if not manifest: raise ValueError('Empty reference manifest')
        for step,items in manifest.items():
            for key,info in items.items():
                name=f'{step}_{key}.f32'
                if info['dtype']!='float32-le': raise ValueError(info['dtype'])
                expected=np.frombuffer(z.read('reference/'+name),dtype='<f4').reshape(info['shape'])
                path=Path(actual_dir)/name
                if not path.is_file():
                    errors.append(name+': missing')
                    continue
                actual=np.fromfile(path,dtype='<f4')
                if actual.size!=expected.size or not np.isfinite(actual).all():
                    errors.append(name+': size or nonfinite')
                    continue
                actual=actual.reshape(expected.shape)
                if not np.allclose(actual,expected,atol=atol,rtol=rtol,equal_nan=False):
                    errors.append(f'{name}: max_abs_error={np.max(np.abs(actual-expected)):.8g}')
    return errors

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive')
    parser.add_argument('actual_dir')
    parser.add_argument('--atol',type=float,default=1e-5)
    parser.add_argument('--rtol',type=float,default=1e-4)
    args=parser.parse_args()
    errors=compare(args.archive,args.actual_dir,args.atol,args.rtol)
    print('\n'.join(errors) if errors else 'PASS: all reference tensors match')
    raise SystemExit(bool(errors))
