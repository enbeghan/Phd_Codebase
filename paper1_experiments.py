"""
paper1_experiments.py  --  every number in Paper 1's computational section.

Run:  python paper1_experiments.py [--threads N] [--out results_paper1]

Writes (all into --out):
  environment.json          hardware, OS, Python, OR-Tools version, thread count
  stages.csv                solver benchmark: status, incumbent, bound, gap, time
  sizing_comparison.csv     E1: same-hour vs daily-total vs delayed-flow sizing
  coverage_comparison.csv   E2: headcount vs productivity-weighted coverage
  roster_vs_requirement.csv E3: queue-derived requirement vs what the roster covers
  roster_by_node.csv        E3 broken down by node and shift
  (progress is printed to stdout; redirect it to a .log file to keep a trace)

Nothing here depends on the redeployment policy: every plan is the COMMITTED
static plan (level (b) of the paper), solved against the mean-day requirement.
"""
from __future__ import annotations
import argparse, csv, json, os, platform, sys, time
import numpy as np

import queueing_planner as qp
import model_schema as schema
import scenario as sc
import roster as pr

NODES = schema.NODES
MU = np.array([schema.MU[n] for n in NODES], float)


# ---------------------------------------------------------------- utilities
def environment(threads):
    import ortools
    info = dict(python=sys.version.split()[0], platform=platform.platform(),
                processor=platform.processor() or "unknown",
                cpu_count=os.cpu_count(), ortools=ortools.__version__,
                cpsat_threads=threads)
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip(); break
    except OSError:
        pass
    return info


def write_csv(path, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def mean_day():
    scn = sc.default_scenario()
    pp = sc.planner_params(scn)
    return scn, pp, qp.staffing_table(pp, W_bar=scn["W_bar"])


# ------------------------------------------------ benchmark: master and daily
def run_stages(out, threads, limits=(30, 60, 90, 180)):
    scn, pp, st = mean_day()
    workers = pr.establishment_from_scenario(scn)
    reqn, reqtot = pr.shift_requirements(scn)
    rows, best = [], None
    for lim in limits:
        mp = pr.make_monthly_params(time_limit_s=float(lim), num_workers=threads)
        t0 = time.time()
        mon = pr.build_monthly(workers, reqn, reqtot, mp=mp)
        rows.append(dict(stage="master", limit_s=lim, status=mon["status"],
                         wall_s=round(time.time() - t0, 2),
                         solve_s=round(mon.get("solve_time", float("nan")), 2),
                         incumbent=mon.get("objective"), bound=mon.get("best_bound"),
                         gap_pct=None if mon.get("gap") is None else round(100 * mon["gap"], 2),
                         node_slack=mon.get("node_slack_total"),
                         body_slack=mon.get("body_slack_total"), threads=threads))
        if mon["feasible"]:
            best = mon
        print("[master]", rows[-1], flush=True)
    # daily commitment for day 0 of the longest master run
    if best is not None:
        for lim in limits:
            rp = dict(time_limit_s=float(lim), num_workers=threads)
            t0 = time.time()
            day = pr.realise_day(best, workers, 0, st["c_req"], rp=rp,
                                 ward_rounds=pr.ward_rounds_of(scn))
            gap = (abs(day["objective"] - day["best_bound"]) / max(1e-9, abs(day["objective"]))
                   if day.get("objective") else 0.0)
            rows.append(dict(stage="daily", limit_s=lim, status=day["status"],
                             wall_s=round(time.time() - t0, 2),
                             solve_s=round(day.get("solve_time", float("nan")), 2),
                             incumbent=day.get("objective"), bound=day.get("best_bound"),
                             gap_pct=round(100 * gap, 2), node_slack=None,
                             body_slack=None, threads=threads))
            print("[daily]", rows[-1], flush=True)
    write_csv(os.path.join(out, "stages.csv"), rows)
    return best, workers, scn, st


# ------------------------------------------------ E1: how demand is sized
def fluid_backlog(c, A):
    """Backlog-carrying hourly recursion: patient-hours left waiting."""
    Q = np.zeros(len(NODES)); qh = 0.0
    for h in range(24):
        inflow = Q + A[:, h]
        served = np.minimum(inflow, np.floor(c[:, h] * MU))
        Q = inflow - served
        qh += Q.sum()
    return float(qh)


def daily_total_creq(pp, W_bar):
    """Stationary sizing on the daily average: one level for operating hours,
    one for the night, per node (what a daily-total planner would roster)."""
    lam = qp.node_arrivals(pp)["lam_node"]
    c = np.zeros_like(lam, dtype=int)
    for n, name in enumerate(NODES):
        mu = schema.MU[name] * pp.get("mu_scale", 1.0)
        for hrs in (range(0, 12), range(12, 24)):
            avg = lam[n, list(hrs)].mean()
            k = qp.required_servers(avg, mu, W_bar)
            for h in hrs:
                c[n, h] = k
    return c


def run_sizing(out, n_days=500, seed=11):
    scn, pp, _ = mean_day()
    W = scn["W_bar"]
    rows = []
    rng = np.random.default_rng(seed)
    for lag_min in (10, 30, 60):
        p = dict(pp); p["wait_lag_h"] = lag_min / 60
        truth = qp.node_arrivals(p)["lam_node"]           # delayed flow = model truth
        pn = dict(p); pn["delay_mode"] = "none"
        profiles = {
            "same_hour": qp.staffing_table(pn, W_bar=W)["c_req"],
            "daily_total": daily_total_creq(p, W),
            "delayed": qp.staffing_table(p, W_bar=W)["c_req"],
        }
        days = [rng.poisson(truth) for _ in range(n_days)]
        for name, c in profiles.items():
            q = [fluid_backlog(c, A) for A in days]
            peak = [int(np.argmax(c[n])) for n in range(len(NODES))]
            rows.append(dict(lag_min=lag_min, sizing=name,
                             server_hours=int(c.sum()),
                             server_hours_operating=int(c[:, :12].sum()),
                             backlog_patient_hours_mean=round(float(np.mean(q)), 1),
                             backlog_patient_hours_p90=round(float(np.percentile(q, 90)), 1),
                             consult_peak_hour=peak[schema.NIDX["Consulting"]],
                             labresults_peak_hour=peak[schema.NIDX["LabResults"]]))
            print("[E1]", rows[-1], flush=True)
    write_csv(os.path.join(out, "sizing_comparison.csv"), rows)


# ------------------------------------------------ E2: headcount vs weighted
def true_effective(assign_workers, workers):
    eff = np.zeros((len(NODES), 24))
    for w, nodes_by_hour in assign_workers.items():
        for h, n in nodes_by_hour.items():
            if n is None:
                continue
            eff[n, h] += schema.prod(workers[w]["role"], NODES[n]) * workers[w].get("eta", 1.0)
    return eff


def worker_hour_nodes(day, workers):
    """{w: {h: node or None}} from the solved daily model."""
    wn = day.get("worker_nodes") or {}
    return {w: {h: wn.get(w, {}).get(h) for h in range(24)} for w in range(len(workers))}


def run_coverage(out, threads, day_limit=120.0, seeds=(None,), tie_break=True):
    """seeds: establishment draws (which workers are trainees / certified).
    None keeps the scenario's own seed. Each draw is solved under both rules."""
    scn, pp, st = mean_day()
    c_req = st["c_req"]
    rows = []
    for seed in seeds:
        for trainee_rate in (0.0, 0.2):
            s2 = dict(scn); s2["trainee_rate"] = trainee_rate
            if seed is not None:
                s2["seed"] = int(seed)
            workers = pr.establishment_from_scenario(s2)
            rp = dict(time_limit_s=day_limit, num_workers=threads)
            wr = pr.ward_rounds_of(s2)
            # (a) productivity-weighted planning (the model)
            weighted = pr.solve_day(c_req, workers, rp=rp, ward_rounds=wr)
            # (b) headcount planning: every eligible worker counts as one server
            saved = {r: dict(v) for r, v in schema.PRODUCTIVITY.items()}
            for r in schema.PRODUCTIVITY:
                for n in schema.PRODUCTIVITY[r]:
                    schema.PRODUCTIVITY[r][n] = 1.0
            hw = [dict(w, eta=1.0) for w in workers]
            # true productivities in tenths, for scoring headcount plans inside the solver
            true_tenths = {(w, n): int(round(10 * saved[workers[w]["role"]][schema.NODES[n]]
                                             * workers[w].get("eta", 1.0)))
                           for w in range(len(workers)) for n in workers[w]["elig"]}
            tie = {}
            try:
                headcount = pr.solve_day(c_req, hw, rp=rp, ward_rounds=wr)
                # Headcount has many optimal plans that differ under true productivity.
                # Report the best and worst true shortfall over ALL of them, so the
                # result does not depend on which optimum the solver returns.
                if headcount["status"] == "OPTIMAL" and tie_break:
                    for sense in ("min", "max"):
                        r_ = pr.solve_day(c_req, hw, rp=rp, ward_rounds=wr,
                                          tiebreak=dict(bound=headcount["objective"],
                                                        true_tenths=true_tenths, sense=sense))
                        tie[sense] = (r_["status"], r_.get("true_short_tenths"),
                                      r_.get("true_short_bound_tenths"))
            finally:
                for r in saved:
                    schema.PRODUCTIVITY[r] = saved[r]
            for label, day in (("productivity_weighted", weighted), ("headcount", headcount)):
                eff = true_effective(worker_hour_nodes(day, workers), workers)
                short = np.maximum(0.0, c_req - eff)
                planned_short = float(day.get("total_shortfall", float("nan")))
                cons = schema.NIDX["Consulting"]
                rows.append(dict(seed=s2.get("seed"), trainee_rate=trainee_rate, planning=label,
                                 status=day["status"],
                                 workers_rostered=day.get("workers_used"),
                                 planned_shortfall_server_hours=round(planned_short, 1),
                                 true_shortfall_server_hours=round(float(short.sum()), 1),
                                 true_shortfall_consulting=round(float(short[cons].sum()), 1),
                                 hours_with_true_shortfall=int((short > 1e-9).sum())))
                if label == "headcount" and tie:
                    for sense in ("min", "max"):
                        st_, val, bnd = tie[sense]
                        rows[-1][f"true_shortfall_{sense}_over_optima"] = (
                            None if val is None else round(val / 10, 1))
                        rows[-1][f"tiebreak_{sense}_status"] = st_
                        rows[-1][f"tiebreak_{sense}_bound"] = (
                            None if bnd is None else round(bnd / 10, 1))
                print("[E2]", rows[-1], flush=True)
    write_csv(os.path.join(out, "coverage_comparison.csv"), rows)


# ------------------------------------------------ E3: requirement vs roster
def run_roster(out, monthly, workers, scn, st, threads, day_limit=30.0, tag=""):
    c_req = st["c_req"]
    rows, node_rows = [], []
    wr = pr.ward_rounds_of(scn)
    node_short = np.zeros((len(NODES), 3))
    for d in range(monthly["horizon"]):
        day = pr.realise_day(monthly, workers, d, c_req,
                             rp=dict(time_limit_s=day_limit, num_workers=threads),
                             ward_rounds=wr)
        if "shortfall" not in day:          # no plan found: record it, do not crash
            rows.append(dict(day=d, status=day["status"], required_server_hours=int(c_req.sum()),
                             shortfall_server_hours=None, shortfall_operating_hours=None,
                             shortfall_night=None, ward_round_short_doctor_hours=None,
                             min_consult_short_doctor_hours=None, workers_on_duty=None))
            print("[E3]", rows[-1], flush=True)
            continue
        sf = np.asarray(day["shortfall"])
        for si, s in enumerate(pr.SHIFTS):
            node_short[:, si] += sf[:, pr.SHIFT_HOURS[s]].sum(axis=1)
        rows.append(dict(day=d, status=day["status"],
                         required_server_hours=int(c_req.sum()),
                         shortfall_server_hours=round(float(sf.sum()), 1),
                         shortfall_operating_hours=round(float(sf[:, :12].sum()), 1),
                         shortfall_night=round(float(sf[:, 12:].sum()), 1),
                         ward_round_short_doctor_hours=day.get("ward_round_shortfall"),
                         min_consult_short_doctor_hours=day.get("min_consult_shortfall"),
                         workers_on_duty=day.get("workers_used")))
        print("[E3]", rows[-1], flush=True)
    for n, name in enumerate(NODES):
        node_rows.append(dict(node=name, **{f"shortfall_{s}": round(float(node_short[n, i]), 1)
                                            for i, s in enumerate(pr.SHIFTS)},
                              required_per_day=int(c_req[n].sum())))
    write_csv(os.path.join(out, f"roster_vs_requirement{tag}.csv"), rows)
    write_csv(os.path.join(out, f"roster_by_node{tag}.csv"), node_rows)


# ------------------------------------------------ E3 with a rolling month boundary
def run_rolling(out, threads, limit=180.0):
    """Two consecutive months. Month 1 may spill night blocks into month 2;
    month 2 honours that spill-over (carry-in) and may spill into month 3.
    Month 2 is the representative month: it pays for what comes in and
    benefits from what goes out, so it is reported."""
    scn, pp, st = mean_day()
    workers = pr.establishment_from_scenario(scn)
    reqn, reqtot = pr.shift_requirements(scn)
    rows = []
    m1 = pr.build_monthly(workers, reqn, reqtot, mp=pr.make_monthly_params(
        time_limit_s=limit, num_workers=threads, boundary="rolling"))
    rows.append(dict(month=1, status=m1["status"], incumbent=m1.get("objective"),
                     bound=m1.get("best_bound"),
                     gap_pct=None if m1.get("gap") is None else round(100 * m1["gap"], 2),
                     blocks_spilling_out=sum(sum(c["q"])
                                             for c in m1.get("carry_out", {}).values())
                     if m1["feasible"] else None))
    print("[rolling]", rows[-1], flush=True)
    if not m1["feasible"]:
        write_csv(os.path.join(out, "rolling_months.csv"), rows); return
    m2 = pr.build_monthly(workers, reqn, reqtot, mp=pr.make_monthly_params(
        time_limit_s=limit, num_workers=threads, boundary="rolling",
        carry_in=m1["carry_out"]))
    rows.append(dict(month=2, status=m2["status"], incumbent=m2.get("objective"),
                     bound=m2.get("best_bound"),
                     gap_pct=None if m2.get("gap") is None else round(100 * m2["gap"], 2),
                     blocks_spilling_out=sum(sum(c["q"]) for c in m2.get("carry_out", {}).values())
                     if m2["feasible"] else None))
    print("[rolling]", rows[-1], flush=True)
    write_csv(os.path.join(out, "rolling_months.csv"), rows)
    if m2["feasible"]:
        # audit the labour rules ACROSS the month boundary on the joined patterns
        import re
        prow, viol = [], 0
        for w in range(len(workers)):
            joined = m1["pattern"][w] + m2["pattern"][w]
            ok = True
            for mt in re.finditer(r"N+", joined):
                L = mt.end() - mt.start()
                tail = joined[mt.end():mt.end() + 3]          # may be cut by the end of month 2
                if mt.end() < len(joined) and (L % 4 != 0 or tail != "-" * len(tail)):
                    ok = False
            if any("-" not in joined[i:i + 7] for i in range(len(joined) - 6)):
                ok = False
            viol += (not ok)
            prow.append(dict(worker=w, role=workers[w]["role"], month1=m1["pattern"][w],
                             month2=m2["pattern"][w], rules_ok=ok))
        write_csv(os.path.join(out, "rolling_patterns.csv"), prow)
        print(f"[rolling] cross-boundary rule violations: {viol}", flush=True)
        run_roster(out, m2, workers, scn, st, threads, tag="_rolling")


# ------------------------------------------------ one month at a time
def run_month(out, threads, limit=180.0, carry_in_path=None, save_carry_path=None, tag="_month"):
    """Solve ONE month with the rolling boundary. If carry_in_path is given, the
    month honours the previous month's spill-over saved in that file. The month's
    own spill-over is saved to save_carry_path, to be loaded next month."""
    scn, pp, st = mean_day()
    workers = pr.establishment_from_scenario(scn)
    reqn, reqtot = pr.shift_requirements(scn)
    carry = None
    if carry_in_path:
        with open(carry_in_path) as f:
            carry = {int(w): v for w, v in json.load(f)["carry_out"].items()}
        if len(carry) != len(workers):
            raise ValueError("carry-in file was made for a different establishment")
    mon = pr.build_monthly(workers, reqn, reqtot, mp=pr.make_monthly_params(
        time_limit_s=limit, num_workers=threads, boundary="rolling", carry_in=carry))
    row = dict(status=mon["status"], carry_in=bool(carry), incumbent=mon.get("objective"),
               bound=mon.get("best_bound"),
               gap_pct=None if mon.get("gap") is None else round(100 * mon["gap"], 2))
    print("[month]", row, flush=True)
    write_csv(os.path.join(out, f"month_summary{tag}.csv"), [row])
    if not mon["feasible"]:
        return
    if save_carry_path:
        with open(save_carry_path, "w") as f:
            json.dump(dict(horizon=mon["horizon"], carry_out=mon["carry_out"],
                           note="last 6 days: q = night-block starts, o = days off"), f)
        print(f"[month] spill-over saved to {save_carry_path}", flush=True)
    write_csv(os.path.join(out, f"month_patterns{tag}.csv"),
              [dict(worker=w, role=workers[w]["role"], pattern=mon["pattern"][w])
               for w in range(len(workers))])
    run_roster(out, mon, workers, scn, st, threads, tag=tag)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default="results_paper1")
    ap.add_argument("--limit", type=float, default=180.0,
                    help="time limit (s) for each master solve in the rolling experiment")
    ap.add_argument("--only", default="all", choices=["all", "sizing", "coverage", "stages", "rolling", "month"])
    ap.add_argument("--carry-in", default=None,
                    help="spill-over file saved by the previous month's run")
    ap.add_argument("--save-carry", default=None,
                    help="where to save this month's spill-over for next month")
    ap.add_argument("--seeds", default=None,
                    help="comma-separated establishment seeds for E2, e.g. 1,2,3,4,5")
    ap.add_argument("--tag", default="_month", help="suffix for this month's output files")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "environment.json"), "w") as f:
        json.dump(environment(a.threads), f, indent=2)
    if a.only in ("all", "sizing"):
        run_sizing(a.out)
    if a.only in ("all", "coverage"):
        seeds = tuple(int(x) for x in a.seeds.split(",")) if a.seeds else (None,)
        run_coverage(a.out, a.threads, seeds=seeds)
    if a.only in ("all", "stages"):
        best, workers, scn, st = run_stages(a.out, a.threads)
        if best is not None:
            run_roster(a.out, best, workers, scn, st, a.threads)
    if a.only == "month":
        run_month(a.out, a.threads, limit=a.limit, carry_in_path=a.carry_in,
                  save_carry_path=a.save_carry, tag=a.tag)
    if a.only in ("all", "rolling"):
        run_rolling(a.out, a.threads, limit=a.limit)


if __name__ == "__main__":
    main()
