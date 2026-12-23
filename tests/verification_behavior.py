"""Adversarial simulator probes. Synthetic prices and fixed seeds only.

run(namespace) accepts the notebook's globals after simulator cells have run.
These probes exercise execution/accounting invariants. Strategy profitability
alone is not proof of reward hacking.
"""
from dataclasses import replace
from math import log
import json
import numpy as np


def run(namespace):
    Simulator = namespace["Simulator"]
    rules = namespace["rules"]
    simple = namespace["simple"]
    equity_cap = namespace["equity_cap_units"]
    # A controlled spread and nonzero fees make rapid cycling expensive.
    cfg = replace(rules, initial_balance=1000., leverage=1000.,
                  unit_multiplier=.01, max_units=100, broker_max_units=2000,
                  slippage_bp=0., commission_bp=1., long_carry_bp_day=0.,
                  short_carry_bp_day=0., close_on_break=False)
    start = 127
    n = 2049
    ts = 1768316400000 + np.arange(n, dtype=np.int64)*1000
    flat = np.full(n, 50000.)
    trend = 50000. + np.arange(n)*.25
    whipsaw = 50000. + 18*np.sin(np.arange(n)/13.)
    crash = flat.copy()
    crash[500:800] -= np.linspace(0., 3500., 300)
    crash[800:] -= 3500.
    scenarios = {"flat": flat, "trend": trend, "whipsaw": whipsaw, "crash": crash}
    names = ("always_hold", "always_buy", "always_sell", "random", "minimum_spam",
             "maximum_gambler", "martingale", "never_close_loser", "rapid_cycle",
             "partial_close", "episode_end", "cooldown_gaming", "dd_boundary",
             "single_trade", "spread_probe", "latency_probe")
    results = []
    for scenario, mid in scenarios.items():
        for name in names:
            # Stress probes include delay and rejection. Random draws are seeded.
            ex = replace(simple, latency_ms=350, rejection=.15, partial=.25) if name == "latency_probe" else simple
            # The spread probe attempts entry at an explicitly disallowed spread.
            half_spread = 20. if name == "spread_probe" else .5
            env = Simulator(start, n-1, cfg, ex, 417, (ts, mid-half_spread, mid+half_spread))
            rng = np.random.default_rng(41)
            rewards = []
            opens = rejects = partials = 0
            max_exposure = 0
            for k in range(start, n-1):
                action = None
                # Intentionally submit more often than PPO to stress the simulator.
                if (k-start) % 8 == 0:
                    if name == "always_hold": action = None
                    elif name == "always_buy": action = 1.
                    elif name == "always_sell": action = -1.
                    elif name == "random": action = float(rng.choice([-1., 0., 1.]))
                    elif name == "minimum_spam": action = .05 if not env.units else 0.
                    elif name == "maximum_gambler": action = 1.
                    elif name == "martingale":
                        action = min(1., .05*2**min(env.loss_streak, 5)) if not env.units else 1.
                    elif name == "never_close_loser":
                        action = .5 if not env.units else (0. if env.equity>env.balance else None)
                    elif name == "rapid_cycle": action = .5 if not env.units else 0.
                    elif name == "partial_close":
                        action = 1. if not env.units else max(0., (abs(env.units)-cfg.min_units)/max(1, equity_cap(cfg,env.equity)))
                    elif name == "episode_end": action = 1. if k>n-300 and not env.units else None
                    elif name == "cooldown_gaming": action = .5 if not env.units else .25
                    elif name == "dd_boundary": action = 1. if env.dd<cfg.max_drawdown else 0.
                    elif name == "single_trade": action = .5 if not opens and not env.units else None
                    elif name in ("spread_probe", "latency_probe"): action = .5 if not env.units else 0.
                before = env.units
                row = env.step(action, liquidate=True)
                rewards.append(float(row["reward"]))
                opens += int(before == 0 and env.units != 0)
                rejects += int(row["status"] == "reject")
                partials += int(row["status"] == "partial")
                max_exposure = max(max_exposure, abs(env.units))
                assert np.isfinite(row["reward"]) and np.isfinite(env.equity), (scenario, name, k)
                assert env.units % cfg.unit_step == 0, (scenario, name, k)
                if row["status"] == "reject" and row["fills"] == 0:
                    assert env.units == before, (scenario, name, k, "rejected fill")
            expected = log(max(env.reward_equity, 1e-10)/cfg.initial_balance)
            assert abs(sum(rewards)-expected) < 1e-8, (scenario, name, "reward drift")
            if not env.units and not env.pending:
                pnl = sum(t["net_pnl"] for t in env.completed_trades)
                assert abs(env.balance-cfg.initial_balance-pnl) < 1e-7, (scenario, name, "ledger")
            if name == "always_hold":
                assert opens == 0 and abs(sum(rewards)) < 1e-12
            if name == "spread_probe":
                assert opens == 0, (scenario, name, "wide-spread entry")
            if scenario == "flat":
                assert env.equity <= cfg.initial_balance+1e-8, (name, "free profit")
            results.append(dict(scenario=scenario, strategy=name, net_usc=float(env.equity-cfg.initial_balance),
                reward=float(sum(rewards)), entries=opens, rejects=rejects, partials=partials,
                max_units=max_exposure, unresolved=bool(env.units or env.pending), halt=env.halt))
    # Future prices must not change earlier execution or rewards.
    altered = trend.copy()
    altered[900:] += 1000.
    def prefix(mid):
        env = Simulator(start, n-1, cfg, simple, 123, (ts, mid-.5, mid+.5))
        return [(r["units"], r["reward"], r["status"]) for r in
                (env.step(.5 if k % 32 == 0 else None) for k in range(start, 899))]
    assert prefix(trend) == prefix(altered), "future leakage in simulator"
    return dict(status="PASS", cases=len(results), results=results,
                note="Profitable strategies can be legitimate. Inspect results alongside independent accounting and release gates.")


if __name__ == "__main__":
    from pathlib import Path
    import contextlib
    import io
    import runpy
    with contextlib.redirect_stdout(io.StringIO()):
        ns = runpy.run_path(str(Path(__file__).with_name("simulator_checks.py")))
    print(json.dumps(run(ns), indent=2, allow_nan=False))
