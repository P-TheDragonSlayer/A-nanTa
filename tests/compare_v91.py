"""Optional paired benchmark loaded by smoke_notebook_v9.py with COMPARE_V91=path."""
def compare_v91():
    import time
    from pathlib import Path
    ref=json.loads(Path(os.environ["COMPARE_V91"]).read_text())["cells"]
    assert 'ppo128-v9.1"' in ''.join(ref[18]['source'])
    old=globals().copy()
    for i in (27,33,34,38):
        code=''.join(ref[i]['source']).split('def audit_learning')[0]
        exec(code,old)
    def timed(fn,*args):
        t=time.perf_counter()
        v=fn(*args)
        jax.block_until_ready(v)
        return v,time.perf_counter()-t
    def check(a,b):
        for x,y in zip(jax.tree.leaves(a),jax.tree.leaves(b),strict=True):
            np.testing.assert_array_equal(np.asarray(x),np.asarray(y))
    def report(name,a,b):
        print('BENCH',name,'v9.1',a,'v9.2',b,'time reduction %',100*(1-b/a),flush=True)
    for iteration in (40,130,180):
        stats1,stats2=[],[]
        a,ta=timed(old['collect'],p,iteration,policy_end,seed,stats1)
        b,tb=timed(collect,p,iteration,policy_end,seed,stats2)
        assert stats1==stats2
        for key in a: check(a[key],b[key])
        report('collect '+str(iteration),ta,tb)
        print('episodes',stats2)
    stop=policy_end+2000
    ctx=base_context[policy_end-forecast_end:stop-forecast_end]
    for method in ('ppo','rule','flat'):
        for ex in (normal,stress):
            args=(p,ctx,policy_end,stop,method,ex,seed)
            a1,t1=timed(old['replay'],*args)
            b1,t2=timed(replay,*args)
            assert a1==b1,[(k,a1[k],b1[k]) for k in a1 if a1[k]!=b1[k]]
            report(method,t1,t2)
    check(base_context,contexts(np.arange(forecast_end,validation_end)))
    initial=jax.device_put(TrainState.create(apply_fn=policy_step,params=p,
        tx=optax.chain(optax.clip_by_global_norm(.5),optax.adam(ppo.lr))),replicated)
    data_dev=jax.device_put(b,by_batch)
    def original(state,data,joint):
        for _ in range(ppo.passes):
            state,loss=old["ppo_update"](state,data,joint)
        return state,loss
    for joint in (0,1):
        args=initial,data_dev,np.float32(joint)
        check(original(*args),scan_passes(*args))
    for i in range(3):
        u,t1=timed(original,*args)
        v,t2=timed(scan_passes,*args)
        check(u,v)
        report("passes",t1,t2)
    print('PASS: v9.1 exact rollout, replay, cache and PPO state parity')
compare_v91()
