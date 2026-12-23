"""Focused v9 simulator and gate regressions on synthetic quotes."""
from pathlib import Path
import runpy
from dataclasses import replace
import numpy as np

g=runpy.run_path(str(Path(__file__).with_name("simulator_checks.py")))
globals().update(g)
gate_source=cell(40).split("def block_lower",1)[1].split("def audit_gate",1)[0]
exec("def block_lower"+gate_source,globals())
ts=np.arange(1024,dtype=np.int64)*100+utc_ms("2026-01-13T15:00:00Z")
px=np.full(len(ts),50000.)

# Entry costs must be allocated to a partial close before testing cooldown.
p=px.copy(); p[132:]+=6
cfg=replace(rules,compound=False,slippage_bp=0.,commission_bp=1.,close_on_break=False)
e=Simulator(127,1023,cfg,simple,42,(ts,p,p))
e.step(.5); e.step(None)
while e.k<133: e.step(None)
e.step(.25); e.step(None)
assert e.units==25 and e.loss_cooldown_until>ts[e.k]
e.step(0.); e.step(None)
assert e.completed_trades[-1]["net_pnl"]<0
np.testing.assert_allclose(e.balance-cfg.initial_balance,e.completed_trades[-1]["net_pnl"],atol=1e-8)
e.step(.5); e.step(None)
assert e.units==0

# A cap reduction retries after rejection and never opens new exposure.
p=px.copy(); p[132:]-=1000
cfg=replace(rules,slippage_bp=0.,commission_bp=0.,close_on_break=False)
e=Simulator(127,1023,cfg,simple,42,(ts,p,p))
e.step(1.); e.step(None)
e.ex=replace(simple,rejection=1.)
while e.k<136: e.step(None)
assert e.units==100 and equity_cap_units(cfg,e.equity)==90 and e.max_cap_excess>=10
e.ex=simple
for _ in range(4): e.step(None)
assert e.units==90 and e.cap_excess_ticks>0

# A gap can carry an explicit adverse execution cost in the stress scenario.
gap_times=ts.copy(); gap_times[132:]+=200000
def gap_exit(ex):
 e=Simulator(127,1023,cfg,ex,42,(gap_times,px,px))
 e.step(.5); e.step(None)
 while e.k<140: e.step(None)
 return e.completed_trades[0]["net_pnl"]
assert gap_exit(replace(simple,gap_slip_bp=5.))<gap_exit(simple)

# A forced close supersedes a queued cap reduction, even if its target is zero.
e=Simulator(127,1023,cfg,simple,42,(ts,px,px))
e.step(.5); e.step(None)
e._queue(0,.5,"reduce")
e.halt="emergency"
e.step(None)
assert e.units==0

# Equity recovering during a delayed exit cannot produce a reward rebound.
p=px.copy(); p[132]=39000.
e=Simulator(127,1023,cfg,simple,42,(ts,p,p))
rewards=[e.step(1.)["reward"],e.step(None)["reward"]]
e.ex=replace(simple,latency_ms=500)
after_insolvency=[]
while e.k<140:
 was_insolvent=e.insolvent
 reward=e.step(None)["reward"]
 rewards.append(reward)
 if was_insolvent: after_insolvency.append(reward)
assert e.insolvent and e.halt=="insolvency" and e.equity>0 and e.reward_equity==1e-10
assert after_insolvency and all(abs(r)<1e-12 for r in after_insolvency)
np.testing.assert_allclose(sum(rewards),growth(cfg.initial_balance,e.reward_equity),atol=1e-8)

# Known closing windows and end-of-episode windows do not train the actor.
times=np.arange(1024,dtype=np.int64)*100+utc_ms("2026-01-13T21:54:20Z")
e=Simulator(127,1023,replace(cfg,close_on_break=True),simple,42,(times,px,px))
assert available(e) and not policy_actionable(e)
e.step(.5); e.step(None)
assert e.units==0
e=Simulator(127,200,cfg,simple,42,(ts,px,px))
assert policy_actionable(e) and not policy_actionable(e,liquidate=True)

row=dict(method="ppo",failures="",net_return=.01,fills=2,open_units=0,pending_end=0,
 completed_trades=30,effective_trades=20.,active_days=25,observed_weeks=10,
 weekly_lower=.001,top_trade_removed=1.,active_tail=0.,trade_tail=0.,coverage=1.,
 missing=0,halt="",max_drawdown=.01,max_margin=.1,tail_loss=0.,interventions=0.,
 saturation=0.,sub_step=0.,side_concentration=0.,gain_share=0.,underwater=0.,
 calibration_degradation=0.,coverage_before=.8,coverage_after=.8,coverage_drop=0.,
 rule_utility=-.001,ppo_utility=0.,seed=42,scenario="base",window="test",execution_seed=42,
 weekly_returns={k:.01 for k in range(10)})
expected={("test",42,"base",42)}
assert passes_gate([row],expected)
for changes in (dict(rule_utility=10.),dict(calibration_degradation=100.),
                dict(coverage_drop=.9),dict(ppo_utility=1.),dict(net_return=np.nan)):
 assert not passes_gate([{**row,**changes}],expected),changes
print("PASS: net-cost cooldown, cap retries, insolvency latch, action mask, numeric gate")

# Cent contract values verified against MT5 order_calc_margin/order_calc_profit.
cent=replace(rules,initial_balance=1000.,leverage=1000.,unit_multiplier=.01,
             max_units=100,compound=True,commission_bp=0.,slippage_bp=0.)
assert equity_cap_units(cent,1000)==100 and equity_cap_units(cent,1500)==150
assert abs(5*cent.unit_multiplier*49945.7/cent.leverage-2.497285)<1e-9
assert abs(5*cent.unit_multiplier-0.05)<1e-12
e=Simulator(127,1023,cent,simple,42,(ts,px,px))
e.step(.05);e.step(None)
assert e.units==5
p2=px.copy();p2[130:]+=1
e=Simulator(127,1023,cent,simple,42,(ts,p2,p2))
e.step(.05);e.step(None); e.step(None)
np.testing.assert_allclose(e.equity-1000,.05,atol=1e-8)
print("PASS: USC lot sizing, equity compounding, margin and PnL")

# Hybrid policy tests without loading the forecast model.
exec("import copy"+cell(33).split("import copy",1)[1].split("def monitor_bounds")[0])
exec(cell(34).split("def ppo_loss")[0])
cfg=replace(rules,commission_bp=0.,slippage_bp=0.,close_on_break=False)
prices=px.copy()
prices[140:]+=20.
e=Simulator(127,1023,cfg,simple,42,(ts,prices,prices+1))
mask,grid=legal_actions(e)
assert mask.tolist()==[True,True,True,False] and len(set(grid))==8
assert (grid[0],grid[-1])==(5,100)
state=e.rng.bit_generator.state
labels,valid=counterfactual(e,1023,mask,grid)
assert valid.all() and (labels[:,0]>0).all() and (labels[:,1]<0).all() and not labels[:,2].any()
assert e.k==127 and not e.units and not e.completed_trades and e._rand is None
assert e.rng.bit_generator.state==state and e.equity==cfg.initial_balance
assert not counterfactual(e,255,mask,grid)[1].any()
assert not counterfactual(e,400,mask,grid)[1][1].any()
e.ex=replace(simple,latency_ms=500)
e.step((BUY,5))
assert legal_actions(e)[0].sum()==1
while e.pending: e.step(None)
assert e.units==5 and not legal_actions(e)[0][SELL]
assert e.step((HOLD,0))['requested']==5 and not e.pending
assert not counterfactual(e,1023,*legal_actions(e))[1].any()
assert legal_actions(e)[0][CLOSE]
e.ex=simple
e.step((CLOSE,0))
assert not e.units and e.loss_streak==1 and legal_actions(e)[0].sum()==1
e=Simulator(127,1023,cfg,simple,42,(ts,px,px+100))
assert legal_actions(e)[0].sum()==1 and not legal_actions(e)[1].any()
for streak,minutes in enumerate([2,5,15,30,30],1):
    e.fill(10,50000,50001,0.)
    e.fill(5,50000,50001,0.)
    assert e.loss_streak==streak-1
    e.fill(0,50000,50001,0.)
    assert e.loss_streak==streak and e.loss_cooldown_until==ts[e.k]+minutes*60000
e.fill(5,50000,50001,0.)
e.fill(0,50010,50011,0.)
assert not e.loss_streak
rng=np.random.default_rng(12)
for _ in range(100):
    logits=rng.normal(size=12)
    logits[3]=1e5
    (code,target),idx,lp=choose(logits,mask,grid,0,rng)
    assert code!=CLOSE and abs(target)==(0 if code==HOLD else grid[idx])
    ref,entropy=hybrid_stats(logits,mask,grid,np.array([code,idx]),np)
    assert abs(lp-ref)<1e-6 and entropy>=0
print("PASS: hybrid masks, conditional likelihood, counterfactual isolation and progressive cooldown")
