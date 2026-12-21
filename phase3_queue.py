"""
phase3_queue.py  --  the QUEUE-domain comparison: STATIC vs REDEPLOYED.

Phase 3 evaluates the committed roster against days that do not go to plan.  It
does so in two domains, and this file is the queueing one:

  shortfall domain (phase3_orchestrator.py) : unmet COVERAGE, in effective
                                              server-hours
  queue domain     (this file)              : patient BACKLOG, in queue-hours

Two policies are compared, and they use the SAME staff on the SAME committed
shifts with the SAME realised absences:

  STATIC      the committed hourly plan, built on the planning mean day and
              worked unchanged.  Routine duties (ward rounds) happen because
              they are in the plan; nothing is re-optimised when the day turns
              out busier, quieter or short-staffed.

  REDEPLOYED  the committed roster (shifts, base stations, float rights) held
              FIXED, with the hourly station placement re-optimised for the day
              as it actually turns out.  Nobody is added and no shift changes --
              only where people stand, hour by hour.

The difference between them is therefore the value of RE-PLANNING against the
realised day, measured as patient backlog rather than as unmet coverage.  It is
the same policy pair the orchestrator scores, so the two files answer the same
question in the two units that matter.

Backlog carries within the day:  Q_{n,h+1} = max(0, Q_{n,h} + A_{n,h} - S_{n,h}),
with S ~ Poisson(mu_n * c_{n,h}) and c the EFFECTIVE (productivity-weighted)
servers actually present.  Each day starts empty.
"""
import numpy as np
from scipy.stats import poisson

import queueing_planner as qp
import roster as pr
import scenario as sc
import model_schema as schema
import phase3_orchestrator as orch
import service_level as SL
from staff_roles import NP, POOL_NAMES, PIDX

MU = np.array([qp.MU[POOL_NAMES[n]] for n in range(NP)], float)
SHIFT_HOURS = pr.SHIFT_HOURS
ALL_HOURS = range(24)
OP_HOURS = pr.OP_HOURS          # operating hours (from the roster engine)


# ----------------------------------------------------------------------------
# realised day : arrival rates and a Poisson sample
# ----------------------------------------------------------------------------
def node_lambda(scn, volume, shock_hours, shock_mult):
    lam = qp.node_arrivals(sc.planner_params(scn, volume))["lam_node"].copy()
    for h in (shock_hours or ()):
        for nm in scn["shock_nodes"]:
            n = schema.NIDX[nm]
            lam[n, h] *= shock_mult
    return lam


def draw_arrivals(lam, rng):
    return rng.poisson(lam)


# ----------------------------------------------------------------------------
# queue recursion : score any staffing schedule on a fixed arrival sample
# ----------------------------------------------------------------------------
def service_capacity(c_eff, rng=None, stochastic=True, mu_scale=1.0, u=None):
    """Number of service completions available in one hour.

    Completions delivered by c continuously-busy servers in one hour are
    Poisson(c*mu) under exponential service.  mu is scaled by mu_scale so that
    scenario service-speed perturbations (the LHS mu_scale factor) are reflected
    in the queue evaluation, not just in the sizing.

    Common random numbers: if `u` (one uniform per node) is given, the draw is
    the Poisson inverse CDF at u.  The same u with the same coverage gives the
    same number of completions, whatever happens at the other nodes, and more
    coverage never gives fewer completions (monotone coupling).
    """
    mean = c_eff * MU * mu_scale
    if stochastic and u is not None:
        k = poisson.ppf(u, np.maximum(mean, 1e-12))
        return np.where(mean > 0, np.maximum(k, 0.0), 0.0).astype(float)
    if stochastic and rng is not None:
        return rng.poisson(mean).astype(float)
    return np.floor(mean)


def simulate(c_sched, A, rng=None, stochastic=True, mu_scale=1.0):
    """Backlog-carrying queue recursion.  Returns total queue-hours AND the
    node-level detail (queue-hours per node, peak backlog per node and when it
    occurs), so bottlenecks are visible, not just the aggregate (review 3)."""
    Q = np.zeros(NP)
    qh_total = 0.0
    qh_node = np.zeros(NP)                    # queue-hours accumulated per node
    peak_node = np.zeros(NP)                  # worst backlog seen per node
    peak_hour = np.full(NP, -1, int)          # model hour of that worst backlog
    # Common random numbers per (node, hour): all uniforms are drawn up front, so
    # the random stream no longer depends on the coverage being evaluated.  Two
    # plans with the same coverage at a node and hour get the same number of
    # service completions there (the earlier version drew Poisson variates in
    # sequence, which let a change at one node shift the draws at every other).
    U = rng.random((NP, len(ALL_HOURS))) if (stochastic and rng is not None) else None
    for h in ALL_HOURS:
        cap = service_capacity(c_sched[:, h], rng, stochastic, mu_scale=mu_scale,
                               u=None if U is None else U[:, h])
        inflow = Q + A[:, h]
        served = np.minimum(inflow, cap)
        Q = inflow - served
        qh_total += Q.sum()
        qh_node += Q
        for n in range(NP):
            if Q[n] > peak_node[n]:
                peak_node[n] = Q[n]; peak_hour[n] = h
    return dict(total=float(qh_total), by_node=qh_node,
                peak_node=peak_node, peak_hour=peak_hour, left=float(Q.sum()))


def simulate_total(c_sched, A):
    """Convenience: just the scalar total queue-hours."""
    return simulate(c_sched, A)["total"]


# ----------------------------------------------------------------------------
# schedules
# ----------------------------------------------------------------------------
def base_nodes(committed, workers):
    """Committed base node per worker (w -> node), read from the roster's z.
    NOTE: for the STATIC/LIVE comparison prefer plan_nodes(), which returns the
    committed mean-day HOURLY placement (including routine ward rounds) so both
    policies start from the same schedule as the shortfall experiment."""
    return {w: n for w, (n, s) in pr.base_placement(committed["roster"], workers).items()}


def plan_nodes(committed):
    """Committed mean-day HOURLY plan: w -> {hour: node}, straight from the
    first-stage solve.  This is the schedule STATIC freezes and the schedule the
    LIVE controller departs from, so 'static' means the same thing in the queue
    experiment as in the shortfall experiment (Reading B)."""
    return committed.get("worker_nodes", {})


def static_schedule(base, fix, unavail=None):
    """DEPRECATED (body count).  Prefer roster.static_effective_coverage, which is
    productivity-weighted and matches the shortfall domain.  Kept for old callers."""
    unavail = unavail or set()
    c = np.zeros((NP, 24))
    for w, n in base.items():
        s = fix[w]
        if s is None:
            continue
        for h in SHIFT_HOURS[s]:
            if (w, h) not in unavail:
                c[n, h] += 1
    return c


def present_at(fix, h, unavail):
    return [w for w, s in fix.items()
            if s is not None and h in SHIFT_HOURS[s] and (w, h) not in unavail]

def _eff(worker, n):
    """Effective capacity one worker delivers at node n (q_role,node x eta_worker)."""
    return schema.prod(worker["role"], POOL_NAMES[n]) * worker.get("eta", 1.0)


# ----------------------------------------------------------------------------
# evaluate : play realised days, score both policies in queue-hours
# ----------------------------------------------------------------------------
def evaluate(scn, mp=None, day_limit_s=5.0, verbose=True):
    mp = mp or dict(max_blocks=2, c_slack=200, time_limit_s=90.0)
    workers, month = orch.build_committed_roster(scn, mp=mp)
    if not month["feasible"]:
        return dict(feasible=False, monthly=month)
    pattern = month["pattern"]
    W = len(workers)
    vol, shk = orch.sample_factors(scn)
    rp = pr.default_roster_params()
    rp["time_limit_s"] = day_limit_s
    mean_req = orch.c_req_for(scn, scn["daily_volume"])
    wr = orch.ward_rounds_of(scn)
    mu_scale = float(scn.get("mu_scale", 1.0))

    rows, attempted, failed = [], 0, 0
    for d in range(scn["n_eval_days"]):
        attempted += 1
        day_shifts = {w: (pattern[w][d] if pattern[w][d] != "-" else None)
                      for w in range(W)}

        # first stage: the committed plan (mean day).  This IS the static schedule.
        committed = pr.solve_day(mean_req, workers, rp=rp,
                                 fix_shifts=day_shifts, ward_rounds=wr)
        if not committed["feasible"]:
            failed += 1
            rows.append(dict(d=d, failed=True, failure_stage="commit",
                             solver_status=committed["status"]))
            continue

        # the realised day -- shared streams, so the same seed and day give the
        # identical realised day here and in the orchestrator and the sweep.
        streams = orch.day_streams(scn, d)
        shock_on = streams["shock"].random() < scn["shock_prob"]
        shock_hours = ()
        if shock_on:
            h0 = int(streams["shock"].integers(0, 12 - scn["shock_len"] + 1))
            shock_hours = tuple(range(h0, h0 + scn["shock_len"]))
        beta = float(shk[d]) if shock_on else 1.0
        whole, mid_who, unavail = orch.realised_absences(scn, day_shifts, streams)

        creq = orch.c_req_for(scn, scn["daily_volume"] * vol[d])
        if shock_on:
            creq = orch.apply_shock(creq, scn, shock_hours[0], beta)

        # second stage: REDEPLOYED -- committed roster fixed, hourly placement re-optimised
        solR = pr.solve_day(creq, workers, rp=rp, fix_roster=committed["roster"],
                            unavail=unavail, ward_rounds=wr)
        if not solR["feasible"]:
            failed += 1
            rows.append(dict(d=d, failed=True, failure_stage="recourse",
                             solver_status=solR["status"]))
            continue

        # realised arrivals, shared by both policies
        lam = node_lambda(scn, scn["daily_volume"] * vol[d], shock_hours, beta)
        A = draw_arrivals(lam, streams["arrival"])
        srv_seed = int(scn["seed"]) * 1000 + d      # common random numbers

        cov_static = pr.static_plan_coverage(committed["worker_nodes"], workers, unavail)
        d_static = simulate(cov_static, A,
            rng=np.random.default_rng(srv_seed), mu_scale=mu_scale)
        d_redep = simulate(solR["assign_eff"], A,
                           rng=np.random.default_rng(srv_seed), mu_scale=mu_scale)

        # CLOSED LOOP: push the DELIVERED staffing back through the queueing model
        # to report the service level patients actually experienced.  Queue-hours
        # say how much backlog accumulated; this says how long the average patient
        # waited, and whether any station saturated (rho >= 1).
        sl_s = SL.achieved_service_level(lam, cov_static, scn["W_bar"], mu_scale=mu_scale)
        sl_r = SL.achieved_service_level(lam, solR["assign_eff"], scn["W_bar"],
                                         mu_scale=mu_scale)

        rows.append(dict(
            d=d, mult=float(vol[d]), shock=(beta if shock_on else 1.0),
            absent=len(whole), mid=len(mid_who),
            qh_static=d_static["total"], qh_redeploy=d_redep["total"],
            static_by_node=d_static["by_node"], redeploy_by_node=d_redep["by_node"],
            moves=solR.get("redeployments", 0),
            ward_round_shortfall=solR.get("ward_round_shortfall", 0),
            min_consult_shortfall=solR.get("min_consult_shortfall", 0),
            operationally_feasible=solR.get("operationally_feasible", True),
            wait_static=sl_s["mean_wait"], wait_redeploy=sl_r["mean_wait"],
            met_static=sl_s["pct_patients_target_met"],
            met_redeploy=sl_r["pct_patients_target_met"],
            sat_static=sl_s["n_station_hours_saturated"],
            sat_redeploy=sl_r["n_station_hours_saturated"]))
        if verbose:
            sh = f"surge x{beta:.1f}" if shock_on else "no surge "
            print(f"  day {d:2d} | vol x{vol[d]:.2f} | {sh} | queue-hours  "
                  f"static {d_static['total']:6.0f}  redeployed {d_redep['total']:6.0f} "
                  f"| wait {sl_s['mean_wait']*60:5.1f}m -> {sl_r['mean_wait']*60:5.1f}m "
                  f"| moves {solR.get('redeployments', 0):3d}")

    return dict(feasible=True, rows=rows, workers=workers, monthly=month,
                days_attempted=attempted, days_solved=attempted - failed,
                days_failed=failed, summary=_summary(rows))


def _summary(rows):
    ok = [r for r in rows if not r.get("failed")]
    if not ok:
        return dict(n=0)
    S = np.mean([r["qh_static"] for r in ok])
    R = np.mean([r["qh_redeploy"] for r in ok])
    by_node = np.mean([r["redeploy_by_node"] for r in ok], axis=0)
    ws = np.mean([r["wait_static"] for r in ok]); wr_ = np.mean([r["wait_redeploy"] for r in ok])
    return dict(
        n=len(ok), qh_static=float(S), qh_redeploy=float(R),
        queue_gain_pct=float(100.0 * (S - R) / S) if S > 0 else 0.0,
        d_qh=float(S - R),
        mean_moves=float(np.mean([r["moves"] for r in ok])),
        wait_static=float(ws), wait_redeploy=float(wr_),
        wait_saved_min=float((ws - wr_) * 60),
        met_static=float(np.mean([r["met_static"] for r in ok])),
        met_redeploy=float(np.mean([r["met_redeploy"] for r in ok])),
        sat_static=float(np.mean([r["sat_static"] for r in ok])),
        sat_redeploy=float(np.mean([r["sat_redeploy"] for r in ok])),
        by_node=by_node, worst_node=int(np.argmax(by_node)),
        n_surge=int(sum(r["shock"] > 1.0 for r in ok)),
        mean_absent=float(np.mean([r["absent"] for r in ok])),
        days_ward_round_met=int(sum(r["ward_round_shortfall"] == 0 for r in ok)),
        days_min_consult_met=int(sum(r["min_consult_shortfall"] == 0 for r in ok)),
        days_operationally_feasible=int(sum(r["operationally_feasible"] for r in ok)))


def main():
    print("=== Phase 3 (queue domain) : STATIC vs REDEPLOYED ===")
    scn = sc.make_scenario(n_eval_days=28)
    print(f"mean volume {scn['daily_volume']:.0f}/day | surge p={scn['shock_prob']:.0%} "
          f"x{scn['shock_mult_lo']}-{scn['shock_mult_hi']} | score = queue-hours of backlog\n")
    res = evaluate(scn, day_limit_s=10.0)
    if not res["feasible"]:
        print("monthly roster not solved."); return
    s = res["summary"]
    if s["n"] == 0:
        print("no day produced a usable solution."); return

    print("\n=== mean queue-hours across realised days ===")
    print(f"  evaluated days              : {s['n']} "
          f"({s['n_surge']} with a surge, mean {s['mean_absent']:.1f} absent/day)")
    print(f"  STATIC     (committed plan) : {s['qh_static']:7.0f}")
    print(f"  REDEPLOYED (re-planned day) : {s['qh_redeploy']:7.0f}"
          f"   ({s['queue_gain_pct']:.0f}% below static)")
    print(f"  backlog avoided             : {s['d_qh']:7.0f} queue-hours/day, "
          f"at {s['mean_moves']:.1f} moves/day")
    print(f"\n  --- achieved service level (closed loop) ---")
    print(f"  mean wait, STATIC           : {s['wait_static']*60:6.1f} min "
          f"({s['met_static']:.0f}% of patients within target)")
    print(f"  mean wait, REDEPLOYED       : {s['wait_redeploy']*60:6.1f} min "
          f"({s['met_redeploy']:.0f}% within target)")
    print(f"  waiting time saved          : {s['wait_saved_min']:6.1f} min/patient")
    print(f"  saturated station-hours     : {s['sat_static']:.1f} -> {s['sat_redeploy']:.1f} per day")
    print(f"  operational targets met     : ward rounds {s['days_ward_round_met']}/{s['n']}"
          f" | min-Consulting {s['days_min_consult_met']}/{s['n']}")
    if res["days_failed"]:
        print(f"  solver outcomes             : {res['days_solved']} solved, "
              f"{res['days_failed']} failed")

    print("\n  remaining backlog by node under REDEPLOYED (queue-hours/day):")
    for n in range(NP):
        print(f"     {schema.DISPLAY.get(POOL_NAMES[n], POOL_NAMES[n]):<14}{s['by_node'][n]:7.1f}")
    print(f"  -> bottleneck: {schema.DISPLAY.get(POOL_NAMES[s['worst_node']], POOL_NAMES[s['worst_node']])} "
          f"({s['by_node'][s['worst_node']]:.1f} queue-hours/day)")

    print("\n--- interpretation ---")
    print("  'Queue-hours' = patient-hours of backlog summed over the day (lower is")
    print("  better); arrivals are NHPP, service exponential (Poisson completions).")
    print("  STATIC follows the committed hourly plan, including routine ward rounds,")
    print("  and makes no reaction to the realised day.  REDEPLOYED keeps the same")
    print("  staff on the same shifts and only re-optimises where they stand, hour by")
    print("  hour, against the day as it actually turns out.  The gap between them is")
    print("  the value of RE-PLANNING -- no extra staff, no shift changes.")


if __name__ == "__main__":
    main()