"""
paper2_experiments.py  --  the base-case experiments of Paper 2 on ONE roster.

    python paper2_experiments.py                  # base case, all policies, 28 days
    python paper2_experiments.py --days 7 --limit 5   # quick test

Every policy below is scored on the SAME committed monthly roster, the SAME
committed (mean-day) hourly plan of each day and the SAME realised days
(volume, surge, whole-day and mid-shift absences, arrivals and service draws),
so differences between rows come from the policy alone.

Policies (all re-planning policies keep the committed shifts; "anchored" ones
pay c_dev = 0.1 per worker-hour moved away from the committed plan, so the
plan closest to the published one is chosen among plans of equal coverage)
    static         the committed hourly plan, worked unchanged; absent hours removed
    replan_abs     anchored re-plan knowing only who is absent (mean-day requirement)
    redeploy_M0    anchored re-plan on the realised day, no within-shift moves
    redeploy_M2    ... at most 2 within-shift moves per hour
    redeploy       ... at most 15 within-shift moves per hour (the default)
    redeploy_free  as redeploy but not anchored: the policy of the Phase 4 sweep
    redeploy_wr8   as redeploy, ward-round weight 8 instead of 20

Metrics per day and policy
    shortfall     productivity-weighted server-hours short of the realised c_req
    queue_hours   backlog patient-hours (hourly recursion, Poisson service, CRN)
    wait, met     closed-loop mean wait (min) and % of patients within W_bar
    saturated     station-hours with rho >= 1 or not settling within the day
    moves         within-shift station changes
    deviation     present worker-hours placed at a different station than the
                  committed plan (changes at the start of a shift count too)
    wr_short      doctor-hours short of the ward-round target
    mc_short      hours with no doctor at Consulting

Output: paper2_results/ with days.csv (one row per day and policy),
summary.csv and summary.txt.
"""
from __future__ import annotations
import argparse, csv, os, time
import numpy as np

import roster as pr
import scenario as sc
import model_schema as schema
import phase3_orchestrator as orch
import phase3_queue as q
import service_level as SL
from staff_roles import NP, PIDX, POOL_NAMES

POLICIES = ["static", "replan_abs", "redeploy_M0", "redeploy_M2", "redeploy",
            "redeploy_free", "redeploy_wr8"]


def static_targets(worker_nodes, workers, unavail, wr):
    """Ward-round and minimum-Consulting shortfall of the frozen committed plan."""
    WARD, CONS = PIDX["Ward"], PIDX["Consulting"]
    docs = {w for w in range(len(workers)) if workers[w]["role"] == "Doctor"}
    wr_short = 0
    if wr:
        hours, load = wr
        for h in hours:
            n_doc = sum(1 for w in docs if worker_nodes.get(w, {}).get(h) == WARD
                        and (w, h) not in unavail)
            wr_short += max(0, load - n_doc)
    mc_short = 0
    for h in pr.OP_HOURS:
        n_doc = sum(1 for w in docs if worker_nodes.get(w, {}).get(h) == CONS
                    and (w, h) not in unavail)
        mc_short += max(0, 1 - n_doc)
    return wr_short, mc_short


def deviation(plan, committed_plan, unavail):
    dev = 0
    for w, hrs in plan.items():
        for h, n in hrs.items():
            if (w, h) in unavail:
                continue
            if committed_plan.get(w, {}).get(h) != n:
                dev += 1
    return dev


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", type=int, default=28)
    ap.add_argument("--limit", type=float, default=10.0, help="seconds per daily solve")
    ap.add_argument("--master-limit", type=float, default=90.0)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="paper2_results")
    a = ap.parse_args()

    out = a.out if os.path.isabs(a.out) else os.path.join(os.path.dirname(os.path.abspath(__file__)), a.out)
    os.makedirs(out, exist_ok=True)
    scn = sc.default_scenario()
    scn["n_eval_days"] = a.days
    mp = dict(max_blocks=2, c_slack=200, time_limit_s=a.master_limit)
    t0 = time.time()
    workers, month = orch.build_committed_roster(scn, mp=mp)
    print(f"master roster: {month['status']} in {time.time() - t0:.0f} s, {len(workers)} workers")
    pattern = month["pattern"]
    W = len(workers)
    vol, shk = orch.sample_factors(scn)
    wr = orch.ward_rounds_of(scn)
    mean_req = orch.c_req_for(scn, scn["daily_volume"])
    mu_scale = float(scn.get("mu_scale", 1.0))

    def rp_with(**ov):
        rp = pr.default_roster_params()
        rp["time_limit_s"] = a.limit
        rp["num_workers"] = a.threads
        rp.update(ov)
        return rp

    rows = []
    for d in range(a.days):
        day_shifts = {w: (pattern[w][d] if pattern[w][d] != "-" else None) for w in range(W)}
        committed = pr.solve_day(mean_req, workers, rp=rp_with(), fix_shifts=day_shifts,
                                 ward_rounds=wr)
        if not committed["feasible"]:
            print(f"day {d}: committed plan not found"); continue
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
        lam = q.node_lambda(scn, scn["daily_volume"] * vol[d], shock_hours, beta)
        A = q.draw_arrivals(lam, streams["arrival"])
        srv_seed = int(scn["seed"]) * 1000 + d
        cplan = committed["worker_nodes"]

        plans = {}
        cov = pr.static_plan_coverage(cplan, workers, unavail)
        wrs, mcs = static_targets(cplan, workers, unavail, wr)
        sh = sum(max(0.0, float(creq[n, h]) - cov[n, h]) for n in range(NP) for h in pr.OP_HOURS)
        plans["static"] = dict(cov=cov, shortfall=sh, moves=0, deviation=0,
                               wr_short=wrs, mc_short=mcs, status="COMMITTED")
        variants = {
            "replan_abs": (mean_req, rp_with(), cplan),
            "redeploy_M0": (creq, rp_with(Mmax=0), cplan),
            "redeploy_M2": (creq, rp_with(Mmax=2), cplan),
            "redeploy": (creq, rp_with(), cplan),
            "redeploy_free": (creq, rp_with(), None),
            "redeploy_wr8": (creq, rp_with(w_ward_round=8), cplan),
        }
        for name, (target, rp, anc) in variants.items():
            sol = pr.solve_day(target, workers, rp=rp, fix_roster=committed["roster"],
                               unavail=unavail, ward_rounds=wr, anchor=anc)
            if not sol["feasible"]:
                plans[name] = None; continue
            cov_v = sol["assign_eff"]
            # shortfall is always scored against the REALISED requirement
            sh = sum(max(0.0, float(creq[n, h]) - cov_v[n, h])
                     for n in range(NP) for h in pr.OP_HOURS)
            plans[name] = dict(cov=cov_v, shortfall=sh, moves=sol.get("redeployments", 0),
                               deviation=deviation(sol["worker_nodes"], cplan, unavail),
                               wr_short=sol.get("ward_round_shortfall", 0),
                               mc_short=sol.get("min_consult_shortfall", 0),
                               status=sol["status"])
        line = []
        for name in POLICIES:
            p = plans.get(name)
            if p is None:
                rows.append(dict(day=d, policy=name, solved=0)); continue
            sim = q.simulate(p["cov"], A, rng=np.random.default_rng(srv_seed), mu_scale=mu_scale)
            sl = SL.achieved_service_level(lam, p["cov"], scn["W_bar"], mu_scale=mu_scale)
            rows.append(dict(day=d, policy=name, solved=1, status=p["status"],
                             vol_mult=round(float(vol[d]), 3), surge=round(beta, 3),
                             absent_whole=len(whole), absent_mid=len(mid_who),
                             shortfall=round(p["shortfall"], 2),
                             queue_hours=round(sim["total"], 1),
                             wait_min=round(60 * sl["mean_wait"], 2),
                             met_pct=round(sl["pct_patients_target_met"], 1),
                             saturated=sl["n_station_hours_saturated"],
                             moves=p["moves"], deviation=p["deviation"],
                             wr_short=p["wr_short"], mc_short=p["mc_short"],
                             **{f"qh_{POOL_NAMES[n]}": round(float(sim["by_node"][n]), 1)
                                for n in range(NP)},
                             **{f"sh_{POOL_NAMES[n]}": round(sum(max(0.0, float(creq[n, h]) - p["cov"][n, h])
                                                                 for h in pr.OP_HOURS), 2)
                                for n in range(NP)}))
            line.append(f"{name} {p['shortfall']:.0f}/{sim['total']:.0f}")
        print(f"day {d:2d} vol x{vol[d]:.2f} {'surge x%.1f' % beta if shock_on else 'no surge':>10} | "
              + " | ".join(line), flush=True)
        write(out, rows)
    summarise(out, rows)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


def write(out, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(out, "days.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def summarise(out, rows):
    days = sorted({r["day"] for r in rows})
    ok = [d for d in days if all(any(r["day"] == d and r["policy"] == p and r.get("solved")
                                     for r in rows) for p in POLICIES)]
    S = []
    for p in POLICIES:
        R = [r for r in rows if r["policy"] == p and r["day"] in ok]
        m = lambda k: float(np.mean([r[k] for r in R]))
        S.append(dict(policy=p, days=len(R), shortfall=round(m("shortfall"), 1),
                      queue_hours=round(m("queue_hours"), 0), wait_min=round(m("wait_min"), 2),
                      met_pct=round(m("met_pct"), 1), saturated=round(m("saturated"), 1),
                      moves=round(m("moves"), 1), deviation=round(m("deviation"), 1),
                      wr_short=round(m("wr_short"), 2), mc_short=round(m("mc_short"), 2),
                      days_wr_met=sum(r["wr_short"] == 0 for r in R)))
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(S[0]))
        w.writeheader(); w.writerows(S)
    txt = [f"PAPER 2 BASE CASE ({len(ok)} days solved under every policy)", ""]
    for s in S:
        txt.append("  " + "  ".join(f"{k}={v}" for k, v in s.items()))
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
