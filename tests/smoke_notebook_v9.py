"""CPU smoke test for v9. Requires notebook dependencies and ONNX Runtime.
Uses a real-data prefix and temporary outputs. Set US30M_DATA_DIR if needed.
"""
import json, linecache, tempfile, gc, os
from pathlib import Path
root=Path(__file__).resolve().parent.parent
nb=json.loads((root/'A_nanTa_Colab.ipynb').read_text())
assert "ppo128-v9.2" in "".join(nb["cells"][18]["source"]), "Expected v9 notebook"
assert '"run_us30m_to_us30c_cent_ppo128_v9_2_a100"' in "".join(nb["cells"][2]["source"]), "Temporary output override missing"
with tempfile.TemporaryDirectory() as tmp:
    def run(i):
        print('CELL',i,flush=True)
        s=''.join(nb['cells'][i]['source'])
        if i==10:
            globals()["source_boundary"]=(len(ticks)//2//max(sizes))*max(sizes)
            globals()["cutoff_ms"]=int(ticks.time_msc.iloc[source_boundary])
        if i==40:
            s=s.split('walk_rows = []')[0]
        if i==49:
            s=s.split('mt5_zip = None')[0]
        if i==2:
            start=s.index('_local_candidates =')
            end=s.index('out = Path(OUTPUT)',start)
            s=s[:start]+f"DATA = 'smoke'\nOUTPUT = {str(Path(tmp)/'run')!r}\n\n"+s[end:]
        linecache.cache[str(i)]=(len(s),None,s.splitlines(True),str(i))
        exec(compile(s,str(i),'exec'),globals())
    run(2)
    length,width,layers,heads,batch=16,32,1,4,32
    ssl_epochs=supervised_epochs=1
    data_dir=Path(os.environ.get('US30M_DATA_DIR',root.parent/'US30m_MT5'))
    sample=Path(os.environ.get('US30M_SAMPLE_CSV',data_dir/'US30m_202601.csv.gz'))
    ticks=pd.read_csv(sample,nrows=3_000_000)
    DROP_EXACT_DUPES=False
    for i in (6,8,10,11,23,25,27,29,13,15,16,18,19,21,31,33,34,35,37,38,40,44,46,48):
        run(i)
    assert len(list(out.glob("throughput_*.json")))==2
    assert forecast_end < policy_end < validation_end <= cut2
    assert close_tick(validation_end-1)<source_boundary<=close_tick(cut2)
    assert not np.any(missing_bar[cut2:cut2+1])
    assert np.max(train)+max(horizons)<cut
    assert np.min(test)>=cut2
    assert all(f<=validation_end for f in folds)
    print("PASS: training and evaluation source boundaries")
    p=init_policy(seed)
    if os.environ.get("COMPARE_V91"):
        exec((root/"tests/compare_v91.py").read_text(),globals())
    data=collect(p,40,policy_end,seed)
    agent=TrainState.create(apply_fn=policy_step,params=p,tx=optax.adam(ppo.lr))
    agent,loss=scan_passes(jax.device_put(agent,replicated),jax.device_put(data,by_batch),np.float32(1))
    assert np.isfinite(loss)
    assert data['cf_valid'].any() and not np.array_equal(p['cf'],agent.params['cf'])
    probe=dict(p,actor_2_bias=np.array([99]+[0]*11,'f'))
    assert monitor_policy(probe,policy_end,seed,10)['status']=='NO_TRADE_COLLAPSE'
    p=jax.tree_util.tree_map(np.asarray,agent.params)
    stop=policy_end+500
    ctx=base_context[policy_end-forecast_end:stop-forecast_end]
    rows=assess(p,ctx,policy_end,stop,'smoke',seed,False)
    assert len(rows)==18 and not passes_gate(rows)
    assert all(r["activity"] for r in rows if r["method"]=="ppo")
    assert activity_status(32,0.,32,0,False)=="NO_FILLS"
    assert activity_status(31,1.,0,0,False)=="INSUFFICIENT_OPPORTUNITIES"
    assert not RESUME and detect_resume(out)
    assert len(list((out/'replays').glob('*.json')))==16
    def unexpected_replay():
        raise AssertionError('Cache miss')
    for result in (out/'replays').glob('*.json'):
        assert cached_replay(result.stem,unexpected_replay)['weekly_returns']
    saved_metadata=metadata
    RESUME=detect_resume(out)
    run(18)
    run(19)
    assert start_epoch==2 and metadata==saved_metadata
    print('PASS: automatic checkpoint resume and replay reuse')
    def session(blob):
        return ort.InferenceSession(blob,providers=['CPUExecutionProvider'])
    verify_export(session(export_agent(best_params,p)),p,session(export_forecast(merged_forecaster(best_params,p))))
    print('PASS: simulator, PPO update, assessment rejection, ONNX parity',flush=True)
    # Exercise packaging with a synthetic approval only inside the temporary directory.
    import hashlib, zipfile
    run(49)
    champion=p
    fingerprint=hashlib.sha256(policy_metadata+metadata+serialization.to_bytes(champion)).hexdigest()
    gate=dict(status='APPROVED',walk_forward=True,test=True,fingerprint=fingerprint,release=True)
    walk_ok=test_ok=True
    save(out/'decision.json',json.dumps(gate).encode())
    archive_path=export_mt5()
    with zipfile.ZipFile(archive_path) as archive:
        assert {'Forecast.onnx','A_nanTa.onnx','reference/ticks.bin','reference/ticks.json',
                'reference/manifest.json'} <= set(archive.namelist())
        spec=json.loads(archive.read('reference/ticks.json'))
        assert len(archive.read('reference/ticks.bin'))==spec['record_bytes']*(spec['end_tick_index']-spec['start_tick_index']+1)
    print('PASS: export package and raw tick reference',flush=True)
