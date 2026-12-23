"""Independent cash/inventory accounting checks against the notebook simulator.
Run with Python and numpy/pandas. All feeds and orders are synthetic.
"""
from pathlib import Path
import runpy
from dataclasses import replace
import argparse
import math
import numpy as np

class CashLedger:
    def __init__(self, balance, multiplier, commission_bp):
        self.cash=balance
        self.units=0
        self.mult=multiplier
        self.fee_bp=commission_bp
        self.basis=0.
        self.fills=0
    def fill(self,target,bid,ask,slip_bp):
        delta=target-self.units
        if not delta: return
        price=(ask if delta>0 else bid)*(1+np.sign(delta)*slip_bp/10000)
        fee=abs(delta)*self.mult*price*self.fee_bp/10000
        self.cash-=delta*self.mult*price+fee
        if self.units*delta>=0:
            self.basis=(abs(self.units)*self.basis+abs(delta)*price)/abs(target)
        if target==0: self.basis=0.
        self.units=target
        self.fills+=1
    def mark(self,bid,ask):
        return self.cash+self.units*self.mult*(bid if self.units>=0 else ask)
    def balance(self):
        return self.cash+self.units*self.mult*self.basis

def audited_class(base):
    class AuditedSimulator(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.ledger=CashLedger(self.cfg.initial_balance,self.cfg.unit_multiplier,self.cfg.commission_bp)
        def fill(self,target,bid,ask,slip_bp):
            self.ledger.fill(target,bid,ask,slip_bp)
            super().fill(target,bid,ask,slip_bp)

    return AuditedSimulator

def close(a,b):
    if not math.isclose(float(a),float(b),rel_tol=2e-10,abs_tol=2e-7):
        raise AssertionError(f'{a!r} != {b!r}')

def randomized(ns, cases=100000,seed=8143):
    AuditedSimulator=audited_class(ns["Simulator"])
    rules,simple=ns["rules"],ns["simple"]
    rng=np.random.default_rng(seed)
    total=0
    # Short independent episodes vary prices, spreads, costs and execution conditions.
    while total<cases:
        n=min(256,cases-total)
        mid=50000+np.cumsum(rng.normal(0,2,n+1))
        spread=rng.uniform(0,3,n+1)
        bid,ask=mid-spread/2,mid+spread/2
        times=1767308400000+np.cumsum(rng.integers(1,5000,n+1,dtype=np.int64))
        cfg=replace(rules,initial_balance=10000.,leverage=1000.,close_on_break=False,
                    max_drawdown=.30,slippage_bp=float(rng.uniform(0,1)),
                    commission_bp=float(rng.uniform(0,2)),long_carry_bp_day=float(rng.uniform(-2,4)),
                    short_carry_bp_day=float(rng.uniform(-2,4)),block_averaging_down=False)
        ex=replace(simple,latency_ms=int(rng.integers(0,5000)),rejection=float(rng.uniform(0,.2)),
                   partial=float(rng.uniform(0,.4)))
        env=AuditedSimulator(0,n,cfg,ex,int(rng.integers(2**31)),(times,bid,ask))
        rewards=0.
        for k in range(n):
            b0,_=env.quote(env.k)
            rate=cfg.long_carry_bp_day if env.ledger.units>0 else cfg.short_carry_bp_day
            carry=abs(env.ledger.units)*cfg.unit_multiplier*b0*rate/10000*(times[k+1]-times[k])/86400000
            env.ledger.cash-=carry
            # Scalar reference actions cover opening, reducing, closing and reversals.
            action=float(rng.choice([-1.,-.5,-.1,0.,.1,.5,1.])) if rng.random()<.35 else None
            row=env.step(action)
            b,a=env.quote(env.k)
            assert env.units==env.ledger.units
            close(env.balance,env.ledger.balance())
            close(row['equity'],env.ledger.mark(b,a))
            close(row['carry'],carry)
            rewards+=row['reward']
            close(rewards,math.log(env.reward_equity/cfg.initial_balance))
            total+=1
        # Closed-trade net PnL plus the open trade must reconcile to balance.
        pnl=sum(t['net_pnl'] for t in env.completed_trades)
        if env.trade is not None: pnl+=env.trade['net_pnl']
        close(pnl,env.balance-cfg.initial_balance)
    return dict(ticks=total,seed=seed)

def deterministic(ns):
    AuditedSimulator=audited_class(ns["Simulator"])
    rules,simple=ns["rules"],ns["simple"]
    ts=np.arange(8,dtype=np.int64)*1000+1767308400000
    flat=np.full(8,50000.)
    cfg=replace(rules,initial_balance=10000.,leverage=1000.,close_on_break=False,
                slippage_bp=0.,commission_bp=0.,long_carry_bp_day=0.,short_carry_bp_day=0.)
    for spread,fee,expected in [(0.,0.,0),(2.,0.,-1),(0.,1.,-1)]:
        env=AuditedSimulator(0,7,replace(cfg,commission_bp=fee),simple,42,(ts,flat,flat+spread))
        total=0.
        for action in [0.5,None,0.,None,None,None,None]:
            total+=env.step(action)['reward']
        assert env.units==0 and env.pending is None
        assert int(np.sign(total))==expected
        close(total,math.log(env.balance/cfg.initial_balance))
    return 3

def run(namespace, cases=100000, seed=8143):
    if cases<1: raise ValueError('cases must be positive')
    count=deterministic(namespace)
    result=randomized(namespace,cases,seed)
    return dict(status='PASS',deterministic_cases=count,**result)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cases',type=int,default=100000)
    parser.add_argument('--seed',type=int,default=8143)
    args=parser.parse_args()
    if args.cases<1: parser.error('--cases must be positive')
    ns=runpy.run_path(str(Path(__file__).with_name('simulator_checks.py')))
    print(run(ns,args.cases,args.seed))
