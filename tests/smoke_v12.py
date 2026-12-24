"""CPU integration test. No Drive, broker, external tick files or locked test evaluation."""
import gc, json, linecache, tempfile
from pathlib import Path
cells=json.loads((Path(__file__).resolve().parents[1]/"A_nanTa_Colab.ipynb").read_text())["cells"]
def run(i):
    print("Cell",i,flush=True)
    s="".join(cells[i]["source"])
    if i==2:
        s=s[:s.index("_local_candidates =")]+f"DATA='{tmp}/US30c_MT5'\nOUTPUT='{tmp}/run'\n"+s[s.index('out = Path(OUTPUT)'):]
    if i==4:
        s=s.split("cutoff_ms=int")[0]
    if i==40:
        s=s.split("walk_rows = []")[0]
    filename=f"smoke_cell_{i}"
    linecache.cache[filename]=(len(s),None,s.splitlines(True),filename)
    exec(compile(s,filename,'exec'),globals())

with tempfile.TemporaryDirectory() as tmp:
    run(2)
    assert not RUN_TEST
    source_boundary=4096*272
    cutoff_ms=1768316400000+source_boundary*300
    t=np.arange(source_boundary+4096*152,dtype=np.int64)
    px=50000+np.random.default_rng(421).normal(0,.45,len(t)).cumsum()
    ticks=pd.DataFrame(dict(time_msc=1768316400000+t*300,bid=px,ask=px+1,flags=6))
    run(4)
    for j,symbol in enumerate(CONTEXT_SYMBOLS):
        folder=Path(tmp)/(symbol+"_MT5")
        folder.mkdir()
        peer=ticks.iloc[j::30].copy()
        peer["symbol"]=symbol
        peer["bid"]+=np.cos(peer.index/200)*(j+1)
        peer["ask"]=peer.bid+1
        peer.to_csv(folder/"ticks.csv",index=False)
    DROP_EXACT_DUPES=False
    length,width,layers,heads,batch=16,32,1,4,32
    market_width=width+36+len(MARKET_EXTRA)
    ssl_epochs=supervised_epochs=DISTILL_EPOCHS=1
    EV_LIMIT=192
    for i in (6,8,10,11,13,15,16):
        run(i)
    assert X.shape[1:]==(11,93)
    assert valid[-1]+hmax<cal_ids[0] and cal_ids[-1]+hmax<calibration_end
    assert np.all(X[cut-100:cut,8:,46]==1)
    assert Y_market[train,-1].mean()>.95
    before=[p.stat().st_mtime_ns for p in context_files]
    assert context_cache()[0]==context_key
    assert before==[p.stat().st_mtime_ns for p in context_files]
    train=train[:96]
    for i in (18,19,21,23,25,27,29,31,33):
        run(i)
    assert len(json.loads((out/"market_validation.json").read_text())["rows"])==6
    assert ev_meta["last"]+20<report_ids[0] and report_ids[-1]+hmax<forecast_end
    assert min(ev_meta["counts"])>=128
    frozen=(out/"calibration_meta.json").read_bytes()
    evaluate(report_ids[:8],"probe")
    assert frozen==(out/"calibration_meta.json").read_bytes()
    ppo=replace(ppo,hidden=32,head_width=16,chunk=8,chunks=2,episodes=2,passes=1)
    for i in (34,35,37,38,40):
        run(i)
    p=init_policy(seed)
    data=collect(p,40,policy_end,seed)
    assert np.all(data["execution_bp"]>=0) and data["execution_bp"].max()>0
    agent=TrainState.create(apply_fn=policy_step,params=p,tx=optax.adam(ppo.lr))
    agent,loss,kl=scan_passes(jax.device_put(agent,replicated),jax.device_put(data,by_batch),1.,.02,.1,1.,0.,1.)
    assert np.isfinite([loss,kl]).all() and int(agent.step)>0
    assert float(kl)<=ppo.target_kl
    dd=jax.device_put(data,by_batch)
    logits=policy_head(p,policy_sequence(p,dd),"actor",jnp)
    assert float(policy_kl(logits,dd))<1e-6
    # Legacy shaping coefficient cannot affect the actor objective any more.
    a,_=ppo_loss(p,dd,0.,.02,0.)
    b,_=ppo_loss(p,dd,0.,.02,100.)
    np.testing.assert_array_equal(a,b)
    assert np.all(data["mask"]<=data["observed"])
    frozen_agent=TrainState.create(apply_fn=policy_step,params=p,tx=optax.adamw(ppo.lr,weight_decay=.1))
    frozen_agent=jax.device_put(frozen_agent,replicated)
    frozen_next,loss,kl=ppo_update(frozen_agent,jax.device_put(data,by_batch),0.,.02,.1,0.)
    assert int(frozen_next.step)>0 and float(kl)<=ppo.target_kl
    for k in p:
        if k in ("gain","shift") or k.startswith("actor_"):
            np.testing.assert_array_equal(frozen_next.params[k],p[k])
    forecast_drift(p,base_context[:256],forecast_end,forecast_end+256)
    assert not (out/"locked_test.json").exists()
    print("PASS: synthetic Forecast, calibration, EV, PPO update and drift")
    RESUME=detect_resume(out)
    original=metadata
    run(18)
    run(19)
    assert _forecast_done and metadata==original
    print("PASS: v12 Forecast checkpoint resume")
