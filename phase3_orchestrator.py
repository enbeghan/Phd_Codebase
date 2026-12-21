"""
phase3_orchestrator.py  --  Phase 3, first piece (functions-only).

This is the missing arrow.  It threads ONE scenario through the whole pipeline:

    scenario  ->  planner (c_req)  ->  committed monthly roster (first stage)
              ->  many LHS-sampled realised days  ->  per-day recourse
              ->  redeploy-vs-static metrics

Two-stage recourse, made operational:
  * FIRST  STAGE : build ONE committed monthly roster against the scenario MEAN.
  * SECOND STAGE : sample n_eval_days realised days (LHS over the across-day volume
                   multiplier  +  random per-worker absences), fix the roster, and
                   on each realised day measure two policies --
                     - REDEPLOY : full within-day recourse (floaters move to need)
                     - STATIC   : placement committed to the mean, no redeployment
                   The gap between them is what redeployment buys.

The MEAN scenario determines the first-stage roster; LHS-generated realised days
evaluate recourse performance under uncertainty (LHS drives the EVALUATION, not the
roster itself).
"""
import numpy as np
from scipy.stats import qmc

import queueing_planner as qp
import roster as pr
from staff_roles import NP, POOL_NAMES
import model_schema as schema
import scenario as sc
import service_level as SL

SHIFTS, SHIFT_HOURS, OP_HOURS = pr.SHIFTS, pr.SHIFT_HOURS, pr.OP_HOURS
HOUR_SHIFT = {h: s for s in SHIFTS for h in SHIFT_HOURS[s]}


# ----------------------------------------------------------------------------
# demand helpers  (planner stays the single demand engine)
# ----------------------------------------------------------------------------
def day_streams(scn, d):
    """Independent random streams for one realised day.

    Both Phase 3 modules call this so that the SAME scenario seed produces the
    SAME realised day (shock, absences) in the coverage-shortfall experiment and
    in the queue experiment.  Previously each module consumed one sequential RNG
    in a different order -- the orchestrator drew absences before arrivals, the
    live module drew arrivals first -- so identical seeds gave different absence
    days and the two experiments were not comparable.

    Returns a dict of generators keyed: shock, whole, mid, arrival, service.
    """
    ss = np.random.SeedSequence([int(scn["seed"]), int(d)])
    shock_ss, whole_ss, mid_ss, arrival_ss, service_ss = ss.spawn(5)
    return dict(shock=np.random.default_rng(shock_ss),
                whole=np.random.default_rng(whole_ss),
                mid=np.random.default_rng(mid_ss),
                arrival=np.random.default_rng(arrival_ss),
                service=np.random.default_rng(service_ss))


def realised_absences(scn, day_shifts, streams):
    """Whole-day and mid-shift absences for one realised day, drawn from the
    independent streams.  Mid-shift absentees are drawn ONLY from workers not
    already absent all day, so reported counts never double-count a worker."""
    whole = {w for w, s in day_shifts.items() if s is not None
             and streams["whole"].random() < scn["absence_rate"]}
    eligible_mid = {w: s for w, s in day_shifts.items() if w not in whole}
    unavail, mid_who = sample_mid_absences(scn, eligible_mid, streams["mid"])
    for w in whole:
        for h in SHIFT_HOURS[day_shifts[w]]:
            unavail.add((w, h))
    return whole, mid_who, unavail


def ward_rounds_of(scn):
    """(hours, load) for the SOFT (penalised) doctors-on-rounds target, or None.
    Handled directly in the roster engine as a penalised doctors-at-Ward target in
    the round window (not faked by inflating Ward demand).  It is SOFT: under genuine
    doctor scarcity it degrades and the shortfall is reported, rather than the day
    becoming infeasible (Reading A)."""
    load = scn.get("ward_round_load", 0)
    if load:
        return (tuple(scn.get("ward_round_hours", ())), int(load))
    return None


def c_req_for(scn, volume):
    """Hourly staffing requirement c_req[node, hour] at a given realised volume."""
    return qp.staffing_table(sc.planner_params(scn, volume), W_bar=scn["W_bar"])["c_req"].copy()


def scenario_shift_reqs(scn):
    """Shift-level requirements (peak within each shift) at the scenario MEAN."""
    c_req = c_req_for(scn, scn["daily_volume"])
    reqn, reqtot = {}, {}
    for s in SHIFTS:
        hrs = SHIFT_HOURS[s]
        for n in range(NP):
            reqn[n, s] = int(max(c_req[n, h] for h in hrs))
        reqtot[s] = int(max(sum(c_req[n, h] for n in range(NP)) for h in hrs))
    return reqn, reqtot


# ----------------------------------------------------------------------------
# FIRST STAGE : one committed monthly roster against the mean
# ----------------------------------------------------------------------------
def build_committed_roster(scn, mp=None):
    workers = pr.establishment_from_scenario(scn)
    reqn, reqtot = scenario_shift_reqs(scn)
    month = pr.build_monthly_roster(workers, reqn, reqtot, mp=mp)
    # n_eval_days must fit the ACTUAL horizon (which mp may override), else the
    # per-day pattern lookup pattern[w][d] would index past the string (review 6).
    if month.get("feasible") and scn["n_eval_days"] > month.get("horizon", 28):
        raise ValueError(f"n_eval_days={scn['n_eval_days']} exceeds monthly "
                         f"horizon={month.get('horizon')}")
    return workers, month


# ----------------------------------------------------------------------------
# SECOND STAGE : sample realised days, evaluate redeploy vs static
# ----------------------------------------------------------------------------
def sample_factors(scn):
    """LHS over (across-day volume multiplier, within-day surge magnitude)."""
    n = scn["n_eval_days"]
    u = qmc.LatinHypercube(d=2, seed=scn["seed"]).random(n)
    vol = scn["vol_mult_lo"] + u[:, 0] * (scn["vol_mult_hi"] - scn["vol_mult_lo"])
    shk = scn["shock_mult_lo"] + u[:, 1] * (scn["shock_mult_hi"] - scn["shock_mult_lo"])
    return vol, shk


def apply_shock(c_req, scn, h0, mult):
    """A transient surge: front-node demand x mult over a [h0, h0+len) daytime window."""
    c = c_req.copy()
    for h in range(h0, min(h0 + scn["shock_len"], 24)):
        for nm in scn["shock_nodes"]:
            n = schema.NIDX[nm]
            c[n, h] = int(np.ceil(c[n, h] * mult))
    return c


def sample_mid_absences(scn, fix, rng):
    """Present workers who step away for a contiguous block inside their shift."""
    unavail, who = set(), []
    for w, s in fix.items():
        if s is None:
            continue
        if rng.random() < scn["mid_absence_rate"]:
            hrs = SHIFT_HOURS[s]
            k = max(1, len(hrs) - scn["mid_absence_len"] + 1)
            i0 = int(rng.integers(0, k))
            for h in hrs[i0:i0 + scn["mid_absence_len"]]:
                unavail.add((w, h))
            who.append(w)
    return unavail, who


def _static_shortfall(committed, realized, unavail, workers):
    """Gap under the STATIC baseline (Reading B): the committed mean-day HOURLY
    plan is frozen -- including routine ward-round hours -- and makes NO change in
    response to realised surge or absence.  This is the fair 'do nothing adaptive'
    comparator: it keeps the planned schedule (not just base stations), so the
    redeployment gain reflects genuine reaction to realised demand, not merely the
    presence of an hourly plan.  Coverage is productivity-weighted (q x eta)."""
    wn = committed.get("worker_nodes")
    if wn:
        cov = pr.static_plan_coverage(wn, workers, unavail)
    else:
        # fall back to the base-station baseline if no hourly plan is available
        cov = pr.static_effective_coverage(committed["roster"], workers, unavail)
    short = 0.0
    for n in range(NP):
        for h in OP_HOURS:
            short += max(0.0, float(realized[n, h]) - cov[n, h])
    return short


def evaluate(scn, mp=None, day_limit_s=6.0, verbose=True):
    workers, month = build_committed_roster(scn, mp=mp)
    if not month["feasible"]:
        return dict(feasible=False, month_status=month["status"])

    pattern = month["pattern"]
    W = len(workers)
    vol, shk = sample_factors(scn)
    rng = np.random.default_rng(scn["seed"] + 1)
    rp = pr.default_roster_params()
    rp["time_limit_s"] = day_limit_s
    wr = ward_rounds_of(scn)                          # SOFT ward-round target (hours, load)
    mean_req = c_req_for(scn, scn["daily_volume"])   # planning mean (no surge)

    rows, attempted, failed = [], 0, 0
    for d in range(scn["n_eval_days"]):
        attempted += 1
        # who the monthly master rosters today (before any absence is known)
        day_shifts = {w: (pattern[w][d] if pattern[w][d] != "-" else None) for w in range(W)}

        # ---- FIRST STAGE: commit the daily roster (base nodes z + float f) on
        #      the MEAN day, knowing only the rostered shifts, not the surprises.
        committed = pr.solve_day(mean_req, workers, rp=rp, fix_shifts=day_shifts, ward_rounds=wr)
        if not committed["feasible"]:
            failed += 1
            rows.append(dict(d=d, failed=True, failure_stage="commit",
                             solver_status=committed["status"],
                             solve_time=committed.get("solve_time")))
            continue

        # ---- realised day: surge + whole-day and mid-shift absences ----
        # Independent per-day streams, shared with phase3_live, so the same seed
        # yields the same realised day (shock AND absences) in both experiments.
        streams = day_streams(scn, d)
        realized = c_req_for(scn, scn["daily_volume"] * vol[d])
        shock_on = streams["shock"].random() < scn["shock_prob"]
        shock_win = None
        if shock_on:
            h0 = int(streams["shock"].integers(0, 12 - scn["shock_len"] + 1))
            realized = apply_shock(realized, scn, h0, shk[d])
            h1 = h0 + scn["shock_len"] - 1
            start = schema.hour_label(h0).split("-")[0]
            end = schema.hour_label(h1).split("-")[1]
            shock_win = f"{start}-{end}"
        whole_absent, mid_who, unavail = realised_absences(scn, day_shifts, streams)

        # ---- SECOND STAGE: TRUE RECOURSE.  The committed roster (y,z,f,o) is
        #      FIXED; only hourly assignments x and moves m may adapt.
        solR = pr.solve_day(realized, workers, rp=rp,
                            fix_roster=committed["roster"], unavail=unavail, ward_rounds=wr)
        if not solR["feasible"]:
            # distinguish failure TYPE (proven infeasible vs solver did-not-converge)
            failed += 1
            rows.append(dict(d=d, failed=True, failure_stage="recourse",
                             solver_status=solR["status"],
                             solve_time=solR.get("solve_time")))
            continue

        # STATIC = the committed HOURLY plan, frozen, degraded by absences (Reading B)
        short_R = solR["total_shortfall"]
        short_S = _static_shortfall(committed, realized, unavail, workers)

        # CLOSED LOOP: shortfall counts unmet CAPACITY; this reports what that
        # meant for PATIENTS.  The two are not proportional -- waiting time is
        # convex in the server count, so a station just under its requirement
        # degrades gently while one at the stability edge saturates outright.
        lam_r = qp.node_arrivals(sc.planner_params(scn, scn["daily_volume"] * vol[d]))["lam_node"]
        if shock_on:
            for h in range(scn["shock_len"]):
                for nm in scn["shock_nodes"]:
                    lam_r[schema.NIDX[nm], h0 + h] *= float(shk[d])
        cov_s = pr.static_plan_coverage(committed["worker_nodes"], workers, unavail)
        sl_s = SL.achieved_service_level(lam_r, cov_s, scn["W_bar"])
        sl_r = SL.achieved_service_level(lam_r, solR["assign_eff"], scn["W_bar"])

        rows.append(dict(d=d, mult=float(vol[d]),
                         shock=(float(shk[d]) if shock_on else 1.0),
                         absent=len(whole_absent), mid=len(mid_who),
                         short_static=short_S, short_redeploy=short_R,
                         redeploys=solR["redeployments"],
                         # operational targets are SOFT: a solver-feasible day can
                         # still miss them, so report them explicitly.
                         ward_round_shortfall=solR.get("ward_round_shortfall", 0),
                         min_consult_shortfall=solR.get("min_consult_shortfall", 0),
                         operationally_feasible=solR.get("operationally_feasible", True),
                         wait_static=sl_s["mean_wait"], wait_redeploy=sl_r["mean_wait"],
                         met_static=sl_s["pct_patients_target_met"],
                         met_redeploy=sl_r["pct_patients_target_met"],
                         sat_static=sl_s["n_station_hours_saturated"],
                         sat_redeploy=sl_r["n_station_hours_saturated"]))
        if verbose:
            tag = f"surge x{shk[d]:.1f} ({shock_win})" if shock_on else "no surge "
            print(f"  day {d:>2} | vol x{vol[d]:.2f} | {tag} | "
                  f"away {len(whole_absent)}+{len(mid_who)}m | "
                  f"static {short_S:>4} -> redeploy {short_R:>4} | "
                  f"moves {solR['redeployments']:>3}")

    return dict(feasible=True, workers=W, rows=rows,
                month_status=month["status"],
                days_attempted=attempted, days_failed=failed, days_solved=attempted - failed,
                summary=_summary(rows))


def _summary(rows):
    ok = [r for r in rows if not r.get("failed") and not r.get("infeasible")]
    if not ok:
        return dict(n=0)
    n = len(ok)
    ms = np.mean([r["short_static"] for r in ok])
    mr = np.mean([r["short_redeploy"] for r in ok])
    return dict(
        n=n,
        mean_absent=float(np.mean([r["absent"] for r in ok])),
        mean_mid=float(np.mean([r["mid"] for r in ok])),
        n_surge=int(sum(r["shock"] > 1.0 for r in ok)),
        mean_short_static=float(ms),
        mean_short_redeploy=float(mr),
        shortfall_reduction=float(ms - mr),
        shortfall_reduction_pct=float(100.0 * (ms - mr) / ms) if ms > 0 else 0.0,
        mean_redeploys=float(np.mean([r["redeploys"] for r in ok])),
        wait_static=float(np.mean([r["wait_static"] for r in ok])),
        wait_redeploy=float(np.mean([r["wait_redeploy"] for r in ok])),
        met_static=float(np.mean([r["met_static"] for r in ok])),
        met_redeploy=float(np.mean([r["met_redeploy"] for r in ok])),
        sat_static=float(np.mean([r["sat_static"] for r in ok])),
        sat_redeploy=float(np.mean([r["sat_redeploy"] for r in ok])),
        days_full_static=int(sum(r["short_static"] == 0 for r in ok)),
        days_full_redeploy=int(sum(r["short_redeploy"] == 0 for r in ok)),
        # operational-target violations under recourse (soft constraints)
        days_ward_round_met=int(sum(r.get("ward_round_shortfall", 0) == 0 for r in ok)),
        days_min_consult_met=int(sum(r.get("min_consult_shortfall", 0) == 0 for r in ok)),
        days_operationally_feasible=int(sum(r.get("operationally_feasible", True) for r in ok)),
    )


def main():
    scn = sc.make_scenario(n_eval_days=28)
    print("=== Phase 3 orchestrator : committed roster vs many realised days ===")
    print(f"mean volume {scn['daily_volume']:.0f}/day | across-day x{scn['vol_mult_lo']:.2f}"
          f"-{scn['vol_mult_hi']:.2f} | surge p={scn['shock_prob']:.0%} "
          f"x{scn['shock_mult_lo']:.1f}-{scn['shock_mult_hi']:.1f} | "
          f"absence {scn['absence_rate']:.0%}+{scn['mid_absence_rate']:.0%}mid\n")

    res = evaluate(scn, mp=dict(max_blocks=2, c_slack=200, time_limit_s=60.0))
    if not res["feasible"]:
        print("monthly roster infeasible:", res["month_status"]); return

    s = res["summary"]
    if s.get("n", 0) == 0:
        print("No realised day produced a usable solution "
              f"({res['days_failed']}/{res['days_attempted']} failed) -- "
              "nothing to summarise.")
        return
    print("\n=== across the realised days ===")
    if res["days_failed"]:
        print(f"  solver outcomes        : {res['days_solved']} solved, "
              f"{res['days_failed']} failed of {res['days_attempted']} attempted")
        stages = {}
        for r in res["rows"]:
            if r.get("failed"):
                key = (r.get("failure_stage"), r.get("solver_status"))
                stages[key] = stages.get(key, 0) + 1
        for (stage, status), k in sorted(stages.items(), key=lambda kv: -kv[1]):
            print(f"      {k}x {stage} stage -> {status}")
    print(f"  evaluated days         : {s['n']}  "
          f"({s['n_surge']} with a surge; mean {s['mean_absent']:.1f} full + "
          f"{s['mean_mid']:.1f} mid-shift absent/day)")
    print(f"  mean shortfall static  : {s['mean_short_static']:.1f}  effective-server-hours short")
    print(f"  mean shortfall redeploy: {s['mean_short_redeploy']:.1f}  effective-server-hours short")
    print(f"  redeployment saves     : {s['shortfall_reduction']:.1f}  "
          f"effective-server-hours/day  ({s['shortfall_reduction_pct']:.0f}% less shortfall)")
    print(f"  mean within-shift moves: {s['mean_redeploys']:.1f}/day")
    print(f"\n  --- achieved service level (closed loop) ---")
    print(f"  mean wait  STATIC      : {s['wait_static']*60:6.1f} min  "
          f"({s['met_static']:.0f}% of patients within target)")
    print(f"  mean wait  REDEPLOYED  : {s['wait_redeploy']*60:6.1f} min  "
          f"({s['met_redeploy']:.0f}% within target)")
    print(f"  waiting saved          : {(s['wait_static']-s['wait_redeploy'])*60:6.1f} min/patient")
    print(f"  saturated station-hours: {s['sat_static']:.1f} -> {s['sat_redeploy']:.1f} per day")
    print(f"  fully-covered days     : static {s['days_full_static']}/{s['n']}  "
          f"-> redeploy {s['days_full_redeploy']}/{s['n']}")
    print(f"  operational targets met: ward rounds {s['days_ward_round_met']}/{s['n']} | "
          f"min-Consulting {s['days_min_consult_met']}/{s['n']} | "
          f"all coverage + both targets {s['days_operationally_feasible']}/{s['n']}")

    # ---- plain-language interpretation ----
    print("\n--- interpretation ---")
    print("  'Shortfall' is PRODUCTIVITY-WEIGHTED effective-server-hours of unmet")
    print("  coverage on the realised day -- not raw staff-hours: an assisting nurse")
    print("  contributes only q<1 effective servers at Consulting.")
    print("  STATIC freezes the committed mean-day HOURLY plan (including routine ward")
    print("  rounds) and makes no reaction to the realised day; REDEPLOY lets the")
    print("  committed roster's float rights move staff hour by hour.")
    print("  The mean scenario determines the first-stage roster; the LHS-generated")
    print("  realised days evaluate recourse performance under uncertainty.")
    print("  Ward-round and minimum-Consulting targets are SOFT (penalised), so a")
    print("  solver-feasible day can still miss them -- violations are reported above.")
    if s["mean_short_static"] > 0:
        print(f"  Redeployment removes {s['shortfall_reduction_pct']:.0f}% of the shortfall a rigid")
        print(f"  roster would suffer, at a cost of {s['mean_redeploys']:.0f} within-shift moves/day --")
        print("  i.e. the SAME establishment copes with disruption far better simply by")
        print("  being allowed to move, without hiring anyone extra.")
    else:
        print("  The establishment covers the mean day with room to spare under these settings.")


if __name__ == "__main__":
    main()