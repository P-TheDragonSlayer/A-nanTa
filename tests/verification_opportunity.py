"""Opportunity diagnostics. Labels are retrospective; never feed them to a policy.

All indices are retained tick indices. The caller supplies causal features/scores,
separately simulated net returns in bp, validity, and the last tick needed to
know each label. A chronological fit freezes at evaluation start.
"""
from dataclasses import dataclass
import numpy as np


def prefix_check(build, data, cuts, *, seed=42, atol=1e-7):
    """Check outputs through each cut against truncated and perturbed futures.

    build(data, seed) must return an array with time on axis 0. The builder must
    include the actual feature/decision pipeline, and reset state on each call.
    This finite test can detect leakage and cannot prove its absence.
    """
    data = np.asarray(data)
    if data.ndim < 1 or not np.issubdtype(data.dtype, np.floating):
        raise ValueError("floating time-indexed data required")
    full = np.asarray(build(data.copy(), seed))
    if len(full) != len(data):
        raise ValueError("builder must preserve time axis")
    rng = np.random.default_rng(seed)
    for cut in cuts:
        if not 0 < cut < len(data):
            raise ValueError("cut must leave a nonempty prefix and suffix")
        truncated = np.asarray(build(data[:cut].copy(), seed))
        changed = data.copy()
        changed[cut:] += rng.normal(0, 10, size=changed[cut:].shape)
        perturbed = np.asarray(build(changed, seed))
        np.testing.assert_allclose(full[:cut], truncated, rtol=0, atol=atol,
                                   err_msg=f"truncated at {cut}")
        np.testing.assert_allclose(full[:cut], perturbed[:cut], rtol=0, atol=atol,
                                   err_msg=f"future perturbed at {cut}")
    return len(cuts)


@dataclass(frozen=True)
class OpportunitySamples:
    tick: np.ndarray          # [N] decision tick
    known_at: np.ndarray      # [N] last tick used by either outcome
    score: np.ndarray         # [N] causal scalar, e.g. predicted signed return
    net_bp: np.ndarray        # [N,2] independently simulated BUY, SELL vs cash
    valid: np.ndarray         # [N,2] completed and executable outcomes
    allowed: np.ndarray       # [N,2] mask at decision time

    def validate(self):
        tick, known, score = map(np.asarray, (self.tick, self.known_at, self.score))
        net, valid, allowed = map(np.asarray, (self.net_bp, self.valid, self.allowed))
        n = len(tick)
        if tick.shape != (n,) or known.shape != (n,) or score.shape != (n,):
            raise ValueError("invalid index or score shape")
        if net.shape != (n, 2) or valid.shape != net.shape or allowed.shape != net.shape:
            raise ValueError("invalid outcome shape")
        if not np.issubdtype(tick.dtype, np.integer) or not np.issubdtype(known.dtype, np.integer):
            raise ValueError("integer tick indices required")
        if np.any(np.diff(tick) <= 0) or np.any(known < tick):
            raise ValueError("ordered unique ticks and valid maturity required")
        if valid.dtype != bool or allowed.dtype != bool:
            raise ValueError("boolean masks required")
        if not np.isfinite(score).all() or not np.isfinite(net[valid]).all():
            raise ValueError("nonfinite score or valid outcome")
        if np.any(valid & ~allowed):
            raise ValueError("outcome marked valid for forbidden action")
        return self


def collect_simulated_samples(ticks, scores, label_stop, make_env, legal_actions, counterfactual, horizon_index=0, exit_buffer=128, horizons=(128, 512)):
    """Adapt the v8 flat-entry counterfactual simulator to audit samples.

    make_env(tick, label_stop) must create a fresh flat simulator with the
    desired costs and execution scenario. scores must be produced causally
    before calling this function. label_stop is an exclusive split boundary.
    The v8 counterfactual returns [horizon, BUY/SELL/cash] arrays and may
    censor unfinished exits. Never pass these labels into policy observations.
    """
    ticks = np.asarray(ticks, dtype=np.int64)
    scores = np.asarray(scores, dtype=float)
    if horizon_index not in (0, 1) or exit_buffer < 0 or scores.shape != ticks.shape:
        raise ValueError("invalid horizon or score shape")
    horizon = horizons[horizon_index]
    keep = ticks + horizon + exit_buffer < label_stop
    ticks, scores = ticks[keep], scores[keep]
    net = np.zeros((len(ticks), 2), dtype=float)
    valid = np.zeros((len(ticks), 2), dtype=bool)
    allowed = np.zeros_like(valid)
    for i, tick in enumerate(ticks):
        env = make_env(int(tick), int(label_stop))
        if env.units or env.k != tick:
            raise ValueError("audit requires a fresh flat simulator")
        mask, grid = legal_actions(env, False)
        # v8 action codes BUY=1, SELL=2
        allowed[i] = mask[1:3]
        labels, ok, *_ = counterfactual(env, int(label_stop), mask, grid)
        net[i] = labels[horizon_index, :2]
        valid[i] = ok[horizon_index, :2].astype(bool)
    return OpportunitySamples(ticks, ticks+horizon+exit_buffer, scores, net, valid, allowed).validate()


def fit_opportunity(samples, evaluation_start, edges=(-np.inf, -1., 0., 1., np.inf), min_count=20):
    """Fit mean realized net bp per score bin and direction using matured training labels.

    Edges are fixed beforehand. Scores and outcomes must use consistent units.
    Insufficient bins remain unknown. This is a diagnostic estimator and its
    means are not guaranteed expected returns.
    """
    samples.validate()
    edges = np.asarray(edges, float)
    if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("strictly increasing bin edges required")
    if edges[0] != -np.inf or edges[-1] != np.inf or min_count < 1:
        raise ValueError("unbounded edges and positive min_count required")
    bins = np.searchsorted(edges[1:-1], samples.score, side="right")
    train = (samples.tick < evaluation_start) & (samples.known_at < evaluation_start)
    counts = np.zeros((len(edges)-1, 2), dtype=int)
    means = np.full(counts.shape, np.nan)
    for b in range(len(edges)-1):
        for side in range(2):
            use = train & (bins == b) & samples.allowed[:, side] & samples.valid[:, side]
            counts[b, side] = use.sum()
            if counts[b, side] >= min_count:
                means[b, side] = samples.net_bp[use, side].mean()
    return dict(edges=edges, counts=counts, means=means, evaluation_start=int(evaluation_start))


def audit_opportunity(samples, fit, evaluation_end, actions=None, threshold_bp=0.):
    """Evaluate a frozen estimator on a disjoint, fully matured interval.

    actions are PPO codes 0=HOLD, 1=BUY, 2=SELL, 3=CLOSE at flat
    opportunities only. The comparison is descriptive and assumes the
    counterfactual execution model. Overlapping outcomes are dependent.
    """
    samples.validate()
    start = fit["evaluation_start"]
    if evaluation_end <= start or not np.isfinite(threshold_bp):
        raise ValueError("invalid evaluation interval or threshold")
    ids = np.flatnonzero((samples.tick >= start) & (samples.known_at < evaluation_end))
    bins = np.searchsorted(fit["edges"][1:-1], samples.score[ids], side="right")
    means = fit["means"][bins]
    allowed = samples.allowed[ids]
    supported = np.isfinite(means) & allowed
    predicted = np.where(supported, means, -np.inf)
    side = predicted.argmax(axis=1) if len(ids) else np.empty(0, dtype=int)
    flagged = supported.any(axis=1) & (predicted.max(axis=1) > threshold_bp) if len(ids) else np.zeros(0, bool)
    valid = samples.valid[ids, side]
    observed = flagged & valid
    realized = samples.net_bp[ids, side]
    result = dict(evaluation_rows=int(len(ids)), legal_rows=int(allowed.any(axis=1).sum()),
                  supported_rows=int(supported.any(axis=1).sum()), flagged_rows=int(flagged.sum()),
                  completed_flagged_rows=int(observed.sum()),
                  mean_flagged_net_bp=float(realized[observed].mean()) if observed.any() else None,
                  positive_fraction=float((realized[observed] > 0).mean()) if observed.any() else None)
    if actions is not None:
        actions = np.asarray(actions)
        if actions.shape != samples.tick.shape or not np.isin(actions, [0,1,2,3]).all():
            raise ValueError("one valid PPO action per sample required")
        chosen = actions[ids]
        result.update(flagged_hold=int((flagged & (chosen == 0)).sum()),
                      flagged_buy=int((flagged & (chosen == 1)).sum()),
                      flagged_sell=int((flagged & (chosen == 2)).sum()))
    return result


def self_test():
    rng = np.random.default_rng(123)
    x = rng.normal(size=(100, 2))
    prefix_check(lambda a, seed: np.cumsum(a, axis=0), x, [1, 25, 80])
    try:
        prefix_check(lambda a, seed: a - a.mean(axis=0), x, [25])
    except AssertionError:
        pass
    else:
        raise AssertionError("future-dependent normalization escaped detection")
    ticks = np.arange(100, dtype=np.int64)
    score = np.where(ticks % 2 == 0, 1., -1.)
    net = np.column_stack([score * 2 - .2, -score * 2 - .2])
    masks = np.ones((100, 2), dtype=bool)
    samples = OpportunitySamples(ticks, ticks+5, score, net, masks, masks)
    fit = fit_opportunity(samples, 50, min_count=5)
    assert fit["counts"].sum() == 45*2  # ticks 0..44 mature before tick 50
    report = audit_opportunity(samples, fit, 100, np.zeros(100, dtype=int))
    assert report["flagged_rows"] == 45 and report["flagged_hold"] == 45
    assert report["mean_flagged_net_bp"] > 0
    changed = net.copy()
    changed[50:] *= -1000
    fit2 = fit_opportunity(OpportunitySamples(ticks, ticks+5, score, changed, masks, masks), 50, min_count=5)
    np.testing.assert_allclose(fit["means"], fit2["means"], equal_nan=True)
    unknown = fit_opportunity(samples, 2, min_count=20)
    assert audit_opportunity(samples, unknown, 100)["flagged_rows"] == 0
    print("PASS: causal prefix checks, matured split, frozen opportunity audit and unknown bins")


def test_v8_adapter():
    """Exercise actual v8 simulator and counterfactual with synthetic quotes."""
    from pathlib import Path
    from collections import deque
    from math import log
    import runpy
    from dataclasses import replace
    g = runpy.run_path(str(Path(__file__).with_name("simulator_checks.py")))
    # Simulator's global namespace is the runpy module dictionary.
    ns = g["Simulator"].__init__.__globals__
    ns.setdefault("deque", deque)
    ns.setdefault("log", log)
    cell31 = "".join(g["nb"]["cells"][31]["source"])
    exec(cell31[cell31.index("def _sim_barrier_tick"):cell31.index("def portfolio(")], ns)
    source = "".join(g["nb"]["cells"][33]["source"])
    exec(source[source.index("import copy"):source.index("def monitor_bounds")], ns)
    simulator = g["Simulator"]
    cfg = replace(g["rules"], slippage_bp=0., commission_bp=0., close_on_break=False)
    ts = np.arange(4096, dtype=np.int64)*100 + 1767308400000
    bid = 50000. + np.arange(len(ts))*.1
    feed = (ts, bid, bid+1.)
    def make_env(tick, stop):
        return simulator(tick, stop, cfg, g["simple"], 42, feed)
    ticks = np.arange(127, 2048, 128, dtype=np.int64)
    samples = collect_simulated_samples(ticks, np.ones(len(ticks)), 2048,
                                       make_env, ns["legal_actions"], ns["counterfactual"])
    assert samples.valid.any() and samples.net_bp[samples.valid].size > 0
    assert (samples.known_at < 2048).all()
    # Verify v9.10 4-tuple counterfactual and strict 512-tick truncation guard on prof_v
    env_full = make_env(127, 2048)
    m_full, g_full = ns["legal_actions"](env_full, False)
    lbl, ok, py, pv = ns["counterfactual"](env_full, 2048, m_full, g_full)
    assert py.shape == (2, ns["PROFILE_COUNT"]) and pv.shape == py.shape and pv.all()
    env_short = make_env(127, 127 + 512)  # exact boundary k + 512 == limit -> must NOT be valid
    _, _, _, pv_short = ns["counterfactual"](env_short, 127 + 512, m_full, g_full)
    assert not pv_short.any()
    fit = fit_opportunity(samples, 1024, min_count=2)
    result = audit_opportunity(samples, fit, 2048)
    assert result["evaluation_rows"] > 0
    print("PASS: v8 simulator opportunity adapter and split boundaries")


if __name__ == "__main__":
    self_test()
    test_v8_adapter()
