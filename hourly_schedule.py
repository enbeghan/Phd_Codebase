"""
hourly_schedule.py  --  print the HOUR-BY-HOUR schedule for one week under all
three policies, next to the hourly requirement that drives them.

Run:
    python hourly_schedule.py            # week 1 (days 0-6)
    python hourly_schedule.py 2          # week 2 (days 7-13)

WHAT THE THREE SCHEDULES ARE
----------------------------
STATIC      The committed hourly plan from the mean-day solve, frozen.  Every day
            is worked to the SAME plan, including routine ward rounds.  It does
            not react to the realised day at all; absences simply remove
            worker-hours from it.  This is the "do nothing adaptive" baseline.

REDEPLOYED  The offline recourse solve for that realised day: the committed
            roster (who works which shift, and who holds float rights) is FIXED,
            but the hourly station placement is re-optimised with knowledge of
            the whole day's requirement.  It is what a perfect planner would do
            in the morning if they already knew the day.

LIVE        The myopic controller.  At each hour it sees only the CURRENT queue
            at each station plus this hour's arrivals, reserves the mandatory
            ward-round and minimum-Consulting duties, and then moves float-
            granted staff toward the worst-served stations.  It has no forecast.
            Its schedule therefore only makes sense next to the queue that
            produced it, so the live report prints the backlog at each hour
            beside the placement.

WHAT IS WRITTEN (per day of the week)
-------------------------------------
  1. REQUIREMENT vs PROVISION : station x hour, required effective servers and
     what each of the three policies actually delivered, with the shortfall.
  2. STAFF PLACEMENT          : worker x hour, station code, one block per policy.
  3. LIVE DECISION TRACE      : hour, backlog per station, and the moves the
     controller made that hour and why.

Outputs, per week:
    hourly_weekN.txt     printable
    hourly_weekN_provision.csv   requirement vs provision (long format, Excel)
    hourly_weekN_placement.csv   worker x hour placement for all three policies
    hourly_weekN.tex     requirement-vs-provision tables for the thesis appendix
"""
import sys
import csv
from pathlib import Path
import numpy as np

import roster as pr
import model_schema as schema
import phase3_live as live
import schedule_common as C
from staff_roles import POOL_NAMES, NP

DAYNAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
OP = list(pr.OP_HOURS)                      # model hours 0..11  ==  08:00..19:00
CLOCK = [f"{8 + h:02d}" for h in OP]
# short station codes so a 12-hour row fits on a page
CODE = {"Records": "Rec", "VitalCheck": "Vit", "Consulting": "Con", "Lab": "Lab",
        "LabResults": "LbR", "Payment": "Pay", "Pharmacy": "Phm", "Ward": "Wrd"}
OUTPUT_DIR = Path("/home/nanachief/Documents/Ph.D/My_model/files_recent_update")


def code_of(n):
    return CODE.get(POOL_NAMES[n], POOL_NAMES[n][:3]) if n is not None else "-"


def output_path(filename):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / filename


# ----------------------------------------------------------------------------
# LIVE trace.
# This mirrors the hourly loop inside phase3_live.live_run, but records the
# assignment and the backlog at each hour so the decisions can be printed.  It
# calls the SAME assign_hour / service_capacity primitives, so the only thing
# duplicated is the loop skeleton; if live_run's loop changes, update this too.
# ----------------------------------------------------------------------------
def live_trace(base, fix, workers, lam, A, Mmax, unavail, seed,
               mu_scale=1.0, float_grant=None, ward_rounds=None,
               cfix=None, min_consult=0, plan=None):
    rng = np.random.default_rng(seed)
    mu_eff = live.MU * mu_scale
    ratio = schema.CONSULT_SUPERVISION_RATIO
    if float_grant is None:
        def can_float(w):
            return workers[w].get("mobile", False)
    else:
        def can_float(w):
            return float_grant.get(w, False)
    WARD = live.PIDX["Ward"]
    CONS = live.PIDX["Consulting"]
    wr_hours, wr_load = (ward_rounds if ward_rounds else (None, 0))

    def planned(w, hour):
        if plan and w in plan and hour in plan[w]:
            return plan[w][hour]
        return base[w]

    Q = np.zeros(NP)
    prev = {}
    rows = []                                   # one record per hour
    for h in live.ALL_HOURS:
        present = live.present_at(fix, h, unavail)
        start = {w: prev.get(w, planned(w, h)) for w in present}
        q_before = Q.copy()
        assign, counts, wr_s, mc_s, sup_v, cap_v = live.assign_hour(
            present, start, workers, Q, lam[:, h], Mmax, mu_eff,
            can_float, ratio, wr_hours=wr_hours, wr_load=wr_load,
            min_consult=min_consult, h=h, WARD=WARD, CONS=CONS, cfix=cfix,
            planned_at=planned)
        moved = [(w, start[w], assign[w]) for w in present if start[w] != assign[w]]
        eff = np.zeros(NP)
        for w in present:
            eff[assign[w]] += live._eff(workers[w], assign[w])
        cap = live.service_capacity(eff, rng, True, mu_scale=mu_scale)
        inflow = Q + A[:, h]
        served = np.minimum(inflow, cap)
        Q = inflow - served
        prev = assign
        rows.append(dict(h=h, assign=dict(assign), eff=eff.copy(),
                         q_before=q_before, q_after=Q.copy(),
                         arrivals=A[:, h].copy(), moved=moved,
                         wr_short=wr_s, mc_short=mc_s))
    return rows


# ----------------------------------------------------------------------------
# build one realised day and score all three policies
#
# The committed (static) and redeployed solves are delegated to
# schedule_common's cached helpers, so this report solves the SAME committed
# plan and the SAME redeployment as schedule_static.py / schedule_redeploy.py
# for a given day, rather than an independently re-solved (and, since
# solve_day() searches in parallel, not necessarily identical) instance.
# Only the LIVE trace is unique to this report.
# ----------------------------------------------------------------------------
def realise(ctx, d):
    """Return the requirement, the three provision matrices, and the live trace."""
    scn, workers, rp = ctx["scn"], ctx["workers"], ctx["rp"]
    W = len(workers)

    committed, day_shifts = C.committed_plan(ctx, d)
    if committed is None:
        return None

    # the realised day: shared streams so this matches Phase 3 / Phase 4 exactly
    real = C.realised_day(ctx, d, day_shifts)
    streams, unavail, creq = real["streams"], real["unavail"], real["creq"]
    shock_hours, beta = real["surge"], real["beta"]

    # second stage: offline recourse == the REDEPLOYED schedule
    solR = C.redeployed_plan(ctx, d, committed, real)
    if not solR["feasible"]:
        return None

    # provision matrices (effective servers), NP x 24
    prov_static = pr.static_plan_coverage(committed["worker_nodes"], workers, unavail)
    prov_redeploy = solR["assign_eff"]

    # LIVE
    mu_scale = float(scn.get("mu_scale", 1.0))
    lam = live.node_lambda(scn, real["vol"] * scn["daily_volume"], shock_hours, beta)
    A = live.draw_arrivals(lam, streams["arrival"])
    r0 = committed["roster"]
    float_grant = {w: bool(day_shifts[w] is not None
                           and r0["f"].get((w, day_shifts[w]), 0))
                   for w in range(W)}
    cfix_arr = np.array([rp["cfix"][POOL_NAMES[n]] for n in range(NP)])
    trace = live_trace(live.base_nodes(committed, workers), day_shifts, workers,
                       lam, A, rp["Mmax"], unavail,
                       seed=int(scn["seed"]) * 1000 + d,
                       mu_scale=mu_scale, float_grant=float_grant,
                       ward_rounds=ctx["wr"], cfix=cfix_arr,
                       min_consult=int(rp.get("min_consult_doctors", 1)),
                       plan=live.plan_nodes(committed))
    prov_live = np.zeros((NP, 24))
    for rec in trace:
        prov_live[:, rec["h"]] = rec["eff"]

    return dict(d=d, creq=creq, static=prov_static, redeploy=prov_redeploy,
                live=prov_live, trace=trace, committed=committed, solR=solR,
                day_shifts=day_shifts, unavail=unavail, surge=shock_hours,
                vol=real["vol"], beta=real["beta"])


# ----------------------------------------------------------------------------
# writers
# ----------------------------------------------------------------------------
def block_provision(f, day):
    """Table 1: required vs provided, station x hour, for the three policies."""
    f.write("REQUIRED vs PROVIDED EFFECTIVE SERVERS  (req | static | redeployed | live)\n")
    f.write(f"{'station':<12}" + "".join(f"{c:>18}" for c in CLOCK) + "\n")
    f.write("-" * (12 + 18 * len(OP)) + "\n")
    for n in range(NP):
        name = schema.DISPLAY.get(POOL_NAMES[n], POOL_NAMES[n])
        cells = []
        for h in OP:
            cells.append(f"{day['creq'][n, h]:.0f}|{day['static'][n, h]:.1f}|"
                         f"{day['redeploy'][n, h]:.1f}|{day['live'][n, h]:.1f}")
        f.write(f"{name:<12}" + "".join(f"{c:>18}" for c in cells) + "\n")
    f.write("\nSHORTFALL (required minus provided, effective servers; 0 = covered)\n")
    f.write(f"{'policy':<12}" + "".join(f"{c:>8}" for c in CLOCK) + f"{'TOTAL':>9}\n")
    for lbl, key in [("static", "static"), ("redeployed", "redeploy"), ("live", "live")]:
        per_h = [max(0.0, (day["creq"][:, h] - day[key][:, h]).clip(min=0).sum()) for h in OP]
        f.write(f"{lbl:<12}" + "".join(f"{v:>8.1f}" for v in per_h)
                + f"{sum(per_h):>9.1f}\n")
    f.write("\n")


def block_placement(f, day, workers, policy, label):
    """Table 2: worker x hour station codes for one policy."""
    f.write(f"STAFF PLACEMENT -- {label}\n")
    f.write(f"{'staff':<7}{'role':<12}" + "".join(f"{c:>5}" for c in CLOCK) + "\n")
    f.write("-" * (19 + 5 * len(OP)) + "\n")
    order = sorted(range(len(workers)), key=lambda w: (workers[w]["role"], w))
    last = None
    for w in order:
        if day["day_shifts"][w] is None:
            continue
        cells = []
        any_on = False
        for h in OP:
            n = policy.get(w, {}).get(h)
            if (w, h) in day["unavail"]:
                cells.append("abs")
            elif n is None:
                cells.append(".")
            else:
                cells.append(code_of(n)); any_on = True
        if not any_on:
            continue
        if workers[w]["role"] != last:
            f.write(f"{workers[w]['role']}\n"); last = workers[w]["role"]
        f.write(f"W{w:02d}    {'':<12}" + "".join(f"{c:>5}" for c in cells) + "\n")
    f.write("\n")


def block_live_trace(f, day):
    """Table 3: what the live controller saw and did, hour by hour."""
    f.write("LIVE CONTROLLER DECISION TRACE\n")
    f.write("  backlog = patients waiting at the START of the hour (this is what the\n")
    f.write("  controller reacts to; it has no forecast of later hours)\n\n")
    names = [schema.DISPLAY.get(POOL_NAMES[n], POOL_NAMES[n])[:6] for n in range(NP)]
    f.write(f"{'hr':<5}" + "".join(f"{s:>8}" for s in names) + "   moves this hour\n")
    f.write("-" * (5 + 8 * NP + 20) + "\n")
    for rec in day["trace"]:
        if rec["h"] not in OP:
            continue
        q = "".join(f"{rec['q_before'][n]:>8.0f}" for n in range(NP))
        mv = ", ".join(f"W{w:02d} {code_of(a)}->{code_of(b)}" for w, a, b in rec["moved"][:4])
        if len(rec["moved"]) > 4:
            mv += f" (+{len(rec['moved']) - 4} more)"
        flag = ""
        if rec["wr_short"]:
            flag += f" [ward short {rec['wr_short']}]"
        if rec["mc_short"]:
            flag += f" [min-Cons short {rec['mc_short']}]"
        f.write(f"{8 + rec['h']:<5}" + q + "   " + (mv or "-") + flag + "\n")
    f.write("\n")


def write_week(week, days, workers):
    path = output_path(f"hourly_week{week + 1}.txt")
    with open(path, "w") as f:
        f.write(f"HOURLY SCHEDULE -- WEEK {week + 1}\n")
        f.write("Station codes: Rec=Records Vit=Vital-check Con=Consulting Lab=Laboratory\n")
        f.write("               LbR=Lab-results Pay=Payment Phm=Pharmacy Wrd=Ward\n")
        f.write("'abs' = absent that hour, '.' = not on shift\n")
        f.write("=" * 100 + "\n\n")
        for i, day in enumerate(days):
            if day is None:
                f.write(f"### {DAYNAMES[i % 7]} : day not solved\n\n"); continue
            surge = (f"surge x{day['beta']:.1f} at "
                     f"{8 + day['surge'][0]:02d}:00-{8 + day['surge'][-1] + 1:02d}:00"
                     if day["surge"] else "no surge")
            f.write("=" * 100 + "\n")
            f.write(f"### {DAYNAMES[i % 7]}  (day {day['d']})   "
                    f"volume x{day['vol']:.2f} | {surge}\n")
            f.write("=" * 100 + "\n\n")
            block_provision(f, day)
            block_placement(f, day, workers, day["committed"]["worker_nodes"],
                            "STATIC (committed plan, frozen)")
            block_placement(f, day, workers, day["solR"]["worker_nodes"],
                            "REDEPLOYED (offline recourse on the realised day)")
            live_pl = {}
            for rec in day["trace"]:
                for w, n in rec["assign"].items():
                    live_pl.setdefault(w, {})[rec["h"]] = n
            block_placement(f, day, workers, live_pl,
                            "LIVE (myopic, queue-driven)")
            block_live_trace(f, day)
    print("wrote", path)


def write_csv_provision(week, days):
    path = output_path(f"hourly_week{week + 1}_provision.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["day", "dayname", "hour", "station", "required",
                    "static", "redeployed", "live"])
        for i, day in enumerate(days):
            if day is None:
                continue
            for n in range(NP):
                nm = schema.DISPLAY.get(POOL_NAMES[n], POOL_NAMES[n])
                for h in OP:
                    w.writerow([day["d"], DAYNAMES[i % 7], 8 + h, nm,
                                f"{day['creq'][n, h]:.0f}",
                                f"{day['static'][n, h]:.2f}",
                                f"{day['redeploy'][n, h]:.2f}",
                                f"{day['live'][n, h]:.2f}"])
    print("wrote", path)


def write_csv_placement(week, days, workers):
    path = output_path(f"hourly_week{week + 1}_placement.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["day", "dayname", "policy", "staff", "role"] + [f"h{c}" for c in CLOCK])
        for i, day in enumerate(days):
            if day is None:
                continue
            live_pl = {}
            for rec in day["trace"]:
                for ww, n in rec["assign"].items():
                    live_pl.setdefault(ww, {})[rec["h"]] = n
            for label, pl in [("static", day["committed"]["worker_nodes"]),
                              ("redeployed", day["solR"]["worker_nodes"]),
                              ("live", live_pl)]:
                for ww in range(len(workers)):
                    if day["day_shifts"][ww] is None:
                        continue
                    cells = []
                    for h in OP:
                        n = pl.get(ww, {}).get(h)
                        cells.append("abs" if (ww, h) in day["unavail"]
                                     else ("" if n is None else code_of(n)))
                    if any(cells):
                        w.writerow([day["d"], DAYNAMES[i % 7], label,
                                    f"W{ww:02d}", workers[ww]["role"]] + cells)
    print("wrote", path)


def write_tex(week, days):
    path = output_path(f"hourly_week{week + 1}.tex")
    with open(path, "w") as f:
        for i, day in enumerate(days):
            if day is None:
                continue
            f.write("\\begin{table}[t]\\centering\\scriptsize\n")
            f.write(f"\\caption{{Hourly requirement and provision, {DAYNAMES[i % 7]} "
                    f"(day {day['d']}). Each cell gives required / static / redeployed / "
                    "live effective servers.}}\n")
            f.write(f"\\label{{tab:hourly-w{week + 1}-d{day['d']}}}\n")
            f.write("\\begin{tabular}{l" + "r" * len(OP) + "}\n\\toprule\n")
            f.write("Station & " + " & ".join(CLOCK) + "\\\\\n\\midrule\n")
            for n in range(NP):
                nm = schema.DISPLAY.get(POOL_NAMES[n], POOL_NAMES[n])
                cells = [f"{day['creq'][n,h]:.0f}/{day['static'][n,h]:.1f}/"
                         f"{day['redeploy'][n,h]:.1f}/{day['live'][n,h]:.1f}" for h in OP]
                f.write(f"{nm} & " + " & ".join(cells) + "\\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")
    print("wrote", path)


# ----------------------------------------------------------------------------
def main():
    week = (int(sys.argv[1]) - 1) if len(sys.argv) > 1 else 0
    # shared with schedule_static.py / schedule_redeploy.py: same scenario and
    # monthly params -> same cache key -> the identical committed master roster,
    # rather than a third independently-solved (and generally different) one.
    ctx = C.build_master()
    workers = ctx["workers"]

    d0 = week * 7
    days = []
    for d in range(d0, min(d0 + 7, ctx["scn"]["n_eval_days"])):
        print(f"  solving day {d} ...")
        days.append(realise(ctx, d))

    write_week(week, days, workers)
    write_csv_provision(week, days)
    write_csv_placement(week, days, workers)
    write_tex(week, days)
    print(f"\nWeek {week + 1} done. Files were saved to {OUTPUT_DIR}.\n"
          f"Open hourly_week{week + 1}.txt to read/print, "
          f"the *_provision.csv / *_placement.csv in Excel, or \\input the .tex.")


if __name__ == "__main__":
    main()
