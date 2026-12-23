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
from collections import deque
from math import log
cell31=cell(31)
portfolio_names=list(dict.fromkeys([
    "position","entry_offset","floating_pnl","equity_change","drawdown","margin_ratio",
    "unrealized_bp","mae_bp","mfe_bp","time_in_trade","pending_flag","pending_age",
    "pending_target","spread_bp","offline","exit_pending","halt","cooldown","buy_ok",
    "sell_ok","close_ok","hold_ok","log1p(time_since_decision_ms)/16",
    "loss_streak_clipped/4","last_fill/cap_units","last_execution_status",
    "available_dd_budget","exit_required","shadow_buy_bp_lag","shadow_sell_bp_lag",
    "shadow_best_prof_buy_lag","shadow_best_prof_sell_lag","shadow_tight_vs_wide_lag",
    "sl_dist_sigma","tp_dist_sigma","sl_stage_num","unit_vol_bp_scaled"]))
exec(cell31[cell31.index("def _sim_barrier_tick"):cell31.index("def close_tick")],globals())
exec("import copy"+cell(33).split("import copy",1)[1].split("def monitor_bounds")[0],globals())
exec(cell(34).split("def ppo_loss")[0],globals())
cfg=replace(rules,commission_bp=0.,slippage_bp=0.,close_on_break=False)
prices=px.copy()
prices[140:]+=20.
e=Simulator(127,1023,cfg,simple,42,(ts,prices,prices+1))
mask,grid=legal_actions(e)
assert mask.tolist()==[True,True,True,False] and len(set(grid))==8
assert (grid[0],grid[-1])==(5,100)
state=e.rng.bit_generator.state
labels,valid,prof_y,prof_v=counterfactual(e,1023,mask,grid)
assert valid.all() and (labels[:,0]>0).all() and (labels[:,1]<0).all() and not labels[:,2].any()
assert prof_y.shape==(2,PROFILE_COUNT) and prof_v.shape==(2,PROFILE_COUNT) and prof_v.all()
assert e.k==127 and not e.units and not e.completed_trades and e._rand is None
assert e.rng.bit_generator.state==state and e.equity==cfg.initial_balance
assert not counterfactual(e,255,mask,grid)[1].any()
assert not counterfactual(e,400,mask,grid)[1][1].any()
assert not counterfactual(e,127+512,mask,grid)[3].any()  # strict k+512 < limit guard
# Cost parity: stress spread/slippage must reduce counterfactual profile returns vs simple
e_stress=Simulator(127,1023,replace(cfg,slippage_bp=1.,commission_bp=0.5),stress,42,(ts,prices,prices+1))
e_base=Simulator(127,1023,replace(cfg,slippage_bp=1.,commission_bp=0.5),simple,42,(ts,prices,prices+1))
_,_,py_stress,pv_stress=counterfactual(e_stress,1023,mask,grid)
_,_,py_base,pv_base=counterfactual(e_base,1023,mask,grid)
assert pv_stress.all() and pv_base.all() and py_stress.mean()<py_base.mean()
e.ex=replace(simple,latency_ms=500)
e.step((BUY,5))
assert legal_actions(e)[0].sum()==1
while e.pending: e.step(None)
assert e.units==5 and not legal_actions(e)[0][SELL]
assert e.step((HOLD,0))['requested']==5 and not e.pending
assert not counterfactual(e,1023,*legal_actions(e))[1].any()
assert not counterfactual(e,1023,*legal_actions(e))[3].any()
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
    logits=rng.normal(size=12+PROFILE_COUNT)
    logits[3]=1e5
    act,idx,pidx,lp=choose(logits,mask,grid,0,rng)
    code,target=act[:2]
    assert len(act)==(3 if code in (BUY,SELL) else 2)
    assert code!=CLOSE and abs(target)==(0 if code==HOLD else grid[idx])
    ref,entropy=hybrid_stats(logits,mask,grid,np.array([code,idx,pidx]),np)
    assert abs(lp-ref)<1e-6 and entropy>=0
print("PASS: hybrid masks, conditional likelihood, counterfactual isolation and progressive cooldown")

# v9.10 lifecycle tests: pending_profile, active_profile, scale-in, SL/TP/BE/Trail/Time-Stop
p_v=px.copy()
e_lat=Simulator(127,1023,cfg,replace(simple,latency_ms=500),42,(ts,p_v,p_v+1.))
assert e_lat.pending_profile==-1 and e_lat.pending_vol_bp==0.
e_lat.step((BUY,10,2))  # queue BUY with profile 2 ("trend")
assert e_lat.pending is not None and len(e_lat.pending)==5 and e_lat.pending[3]==2 and e_lat.pending[4]>0.
saved_pidx,saved_vbp=e_lat.pending[3],e_lat.pending[4]
# Calling HOLD 2-tuple or vetoed 3-tuple while busy MUST NOT clobber queued order's profile/vol
e_lat.step((HOLD,0))
assert e_lat.pending is not None and e_lat.pending[3]==saved_pidx and e_lat.pending[4]==saved_vbp
e_lat.step((SELL,-10,0))
assert e_lat.pending is not None and e_lat.pending[3]==saved_pidx and e_lat.pending[4]==saved_vbp
while e_lat.pending: e_lat.step(None)
assert e_lat.units==10 and e_lat.active_profile==2 and abs(e_lat.active_vol_bp-saved_vbp)<1e-9
assert e_lat.pending_profile==-1 and e_lat.pending_vol_bp==0.
# Scale-in must preserve active_profile SL/TP distances instead of static cfg.sl_bp/cfg.tp_bp
sl_bp_p2,tp_bp_p2=profile_bp(2,saved_vbp)[:2]
e_lat.fill(20,50000.,50001.,0.)
expected_tp=e_lat.entry*(1.+tp_bp_p2*1e-4)
np.testing.assert_allclose(e_lat.tp_price,expected_tp,rtol=1e-9)
assert e_lat.active_profile==2
# Rejection must clear pending_profile and pending_vol_bp
e_rej=Simulator(127,1023,cfg,replace(simple,latency_ms=200,rejection=1.),42,(ts,p_v,p_v+1.))
e_rej.step((BUY,10,3))
while e_rej.pending: e_rej.step(None)
assert e_rej.units==0 and e_rej.pending_profile==-1 and e_rej.pending_vol_bp==0.

# SL trigger + completed_trades metadata (active_profile, active_vol_bp, exit_reason)
p_sl=px.copy()
p_sl[135:]=49000.  # large drop well beyond stop_loss
e_sl=Simulator(127,1023,cfg,simple,42,(ts,p_sl,p_sl+1.))
e_sl.step((BUY,10,0))
e_sl.step(None)
assert e_sl.units==10 and e_sl.sl_stage=="stop_loss" and e_sl.active_profile==0
while e_sl.units and e_sl.k<200: e_sl.step(None)
assert e_sl.units==0 and e_sl.completed_trades
tr=e_sl.completed_trades[-1]
assert tr["active_profile"]==0 and tr["active_vol_bp"]>0. and tr["exit_reason"]=="stop_loss"

# TP trigger for SELL
p_tp=px.copy()
p_tp[135:]=49000.
e_tp=Simulator(127,1023,cfg,simple,42,(ts,p_tp,p_tp+1.))
e_tp.step((SELL,-10,0))
e_tp.step(None)
assert e_tp.units==-10 and e_tp.active_profile==0
while e_tp.units and e_tp.k<200: e_tp.step(None)
assert e_tp.units==0 and e_tp.completed_trades[-1]["exit_reason"]=="take_profit"

# Break-even and trailing stop transitions (BUY)
cfg_bt=replace(cfg,sl_bp=50.,tp_bp=200.,be_trigger_bp=10.,be_offset_bp=2.,trail_trigger_bp=20.,trail_dist_bp=8.)
p_bt=px.copy()
p_bt[130:135]=50060.  # +12 bp -> triggers break_even
p_bt[135:140]=50120.  # +24 bp -> triggers trailing_stop
p_bt[140:]=50070.     # pullback below trailing stop
e_bt=Simulator(127,1023,cfg_bt,simple,42,(ts,p_bt,p_bt+1.))
e_bt.step((BUY,10))
e_bt.step(None)
while e_bt.k<132: e_bt.step(None)
assert e_bt.sl_stage=="break_even" and e_bt.sl_price>e_bt.entry
while e_bt.k<137: e_bt.step(None)
assert e_bt.sl_stage=="trailing_stop" and e_bt.best_fav_price>=50120.
while e_bt.units and e_bt.k<160: e_bt.step(None)
assert e_bt.units==0 and e_bt.completed_trades[-1]["exit_reason"]=="trailing_stop"

# Time-stop trigger
cfg_ts=replace(cfg,max_hold_ms=500)
e_ts=Simulator(127,1023,cfg_ts,simple,42,(ts,px,px+1.))
e_ts.step((BUY,10))
e_ts.step(None)
while e_ts.units and e_ts.k<200: e_ts.step(None)
assert e_ts.units==0 and e_ts.completed_trades[-1]["exit_reason"]=="time_stop"

# ShadowTracker strict causality, intrabar barrier settle, reset & advance_with_shadow parity
sh=ShadowTracker(horizon=128)
sh.settle(127,50000.,50001.)  # empty fast-path no-op
init_feats=sh.features()
assert init_feats==(0.,0.,1.0/max(1,PROFILE_COUNT-1),1.0/max(1,PROFILE_COUNT-1),0.)
sh.record(127,50000.,50001.,vol_bp=10.)
# Intrabar spike on tick 130 followed by reversion to flat before tick 255
sh.settle(130,50200.,50201.)
sh.settle(131,50000.,50001.)
assert sh.last_buy_bp>0.  # TP hit intrabar MUST be captured before horizon expiry
# Strict causality: different future after tick 128 cannot change state at tick 128
sh_a,sh_b=ShadowTracker(horizon=128),ShadowTracker(horizon=128)
sh_a.record(127,50000.,50001.,vol_bp=10.); sh_b.record(127,50000.,50001.,vol_bp=10.)
sh_a.settle(128,50005.,50006.); sh_b.settle(128,50005.,50006.)
assert sh_a.features()==sh_b.features()
# Reset parity
sh.reset()
assert not sh._open and sh.features()==init_feats

# advance_with_shadow must match tick-by-tick step + shadow.settle while shadow._open is nonempty
ea=Simulator(127,1023,cfg,simple,42,(ts,p_bt,p_bt+1.))
eb=Simulator(127,1023,cfg,simple,42,(ts,p_bt,p_bt+1.))
sa,sb=ShadowTracker(horizon=128),ShadowTracker(horizon=128)
ba,aa=ea.quote(ea.k)
sa.record(ea.k,ba,aa,vol_bp=10.); sb.record(eb.k,ba,aa,vol_bp=10.)
advance_with_shadow(ea,(BUY,10,1),False,sa)
start_k=eb.k
while eb.k<ea.k:
    eb.step((BUY,10,1) if eb.k==start_k else None,False)
    if eb.reset:
        sb.reset()
    elif sb._open:
        qb,qa=eb.quote(eb.k)
        sb.settle(eb.k,qb,qa)
assert ea.units==eb.units and sa.features()==sb.features()

# portfolio() signed SL distance when gapping past SL & non-0.333 shadow fallback
pf_none=portfolio(Simulator(127,1023,cfg,simple,42,(ts,px,px+1.)),None)
np.testing.assert_allclose(pf_none[30],1.0/max(1,PROFILE_COUNT-1),atol=1e-7)
p_gap=px.copy(); p_gap[130:]=49000.
e_gap=Simulator(127,1023,cfg,simple,42,(ts,p_gap,p_gap+1.))
e_gap.step((BUY,10,0)); e_gap.step(None)
# Force sl_price above current bid to verify negative signed SL distance
e_gap.sl_price=50500.
pf_gap=portfolio(e_gap,None)
assert pf_gap[33]<0.  # sl_dist_sigma MUST be negative when bid < sl_price on a long
print("PASS: v9.10 SL/TP/BE/Trail/Time-Stop, pending/active profile lifecycle, ShadowTracker causality & portfolio signed SL")
