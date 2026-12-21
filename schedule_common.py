"""
schedule_common.py  --  shared setup for the three schedule reports.

Not run directly.  It is imported by:
    schedule_static.py      the committed hourly plan, frozen
    schedule_redeploy.py    the offline recourse solve for the realised day
    schedule_live.py        the myopic queue-driven controller

Everything that all three need -- building the master roster, constructing a
realised day, and formatting station/hour tables -- lives here so the three
reports stay consistent with each other and with the Phase 3/4 experiments.
"""
import csv
import hashlib
import os
import pickle
import numpy as np

import scenario as sc
import roster as pr
import model_schema as schema
import phase3_orchestrator as orch
from staff_roles import POOL_NAMES, NP

DAYNAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
OP = list(pr.OP_HOURS)                       # model hours 0..11 == 08:00..19:00
CLOCK = [f"{8 + h:02d}" for h in OP]
CODE = {"Records": "Rec", "VitalCheck": "Vit", "Consulting": "Con", "Lab": "Lab",
        "LabResults": "LbR", "Payment": "Pay", "Pharmacy": "Phm", "Ward": "Wrd"}


def code_of(n):
    """Three-letter station code so a 12-hour row fits on a page."""
    if n is None:
        return "-"
    return CODE.get(POOL_NAMES[n], POOL_NAMES[n][:3])


def station_name(n):
    return schema.DISPLAY.get(POOL_NAMES[n], POOL_NAMES[n])


# ----------------------------------------------------------------------------
# master roster : built once, shared by every day of the week
#
# CACHED ACROSS PROCESSES.  build_monthly() solves with parallel CP-SAT search
# (num_search_workers=8); a fixed random_seed does NOT make separate solver
# runs reproduce the same optimum (only the objective is stable -- see the
# note in roster.build_monthly).  schedule_static.py, schedule_redeploy.py
# (and anything else calling build_master()) each used to re-solve the
# monthly master independently, so "same committed roster" was only true in
# intent, not in fact -- two runs could, and did, roster different people on
# different shifts.  Caching the solved master to disk, keyed on everything
# that determines it (the scenario, the monthly params, and the mtimes of the
# modules that define the model), makes every report generated for a given
# scenario reuse the literal same master roster, and auto-invalidates the
# cache the moment the model code changes.
# ----------------------------------------------------------------------------
_CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".master_cache")
_CACHE_SOURCE_FILES = ("roster.py", "model_schema.py", "scenario.py", "staff_roles.py")


def _master_cache_key(scn, mp):
    here = os.path.dirname(os.path.abspath(__file__))
    src_stamp = [os.path.getmtime(os.path.join(here, fn)) for fn in _CACHE_SOURCE_FILES]
    payload = repr(sorted(scn.items())) + "|" + repr(sorted(mp.items())) + "|" + repr(src_stamp)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def build_master(monthly_limit_s=300.0, day_limit_s=300.0, verbose=True, use_cache=True):
    scn = sc.make_scenario()
    workers = pr.establishment_from_scenario(scn)
    reqn, reqtot = pr.shift_requirements(scn)
    mp = dict(max_blocks=2, c_slack=200, time_limit_s=monthly_limit_s)
    master_key = _master_cache_key(scn, mp)

    cache_path = None
    monthly = None
    if use_cache:
        os.makedirs(_CACHE_DIR, exist_ok=True)
        cache_path = os.path.join(_CACHE_DIR, f"monthly_{master_key}.pkl")
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as fh:
                monthly = pickle.load(fh)
            if verbose:
                print(f"Reusing cached master roster ({cache_path}) -- "
                      f"same committed roster as any other report for this scenario.")

    if monthly is None:
        if verbose:
            print(f"Building master roster: {len(workers)} staff, "
                  f"{scn['n_eval_days']}-day horizon (about a minute) ...")
        monthly = pr.build_monthly(workers, reqn, reqtot, mp=mp)
        if not monthly["feasible"]:
            raise SystemExit(f"monthly roster not solved ({monthly['status']}); "
                             "raise monthly_limit_s and retry")
        if use_cache:
            with open(cache_path, "wb") as fh:
                pickle.dump(monthly, fh)
    elif not monthly["feasible"]:
        raise SystemExit(f"cached monthly roster not solved ({monthly['status']}); "
                         "delete .master_cache and retry")

    rp = pr.make_roster_params()
    rp["time_limit_s"] = day_limit_s
    ctx = dict(scn=scn, workers=workers, monthly=monthly, rp=rp,
               mean_req=orch.c_req_for(scn, scn["daily_volume"]),
               wr=orch.ward_rounds_of(scn),
               master_key=master_key, use_cache=use_cache)
    ctx["vol"], ctx["shk"] = orch.sample_factors(scn)
    return ctx


def shifts_for_day(ctx, d):
    pattern = ctx["monthly"]["pattern"]
    return {w: (pattern[w][d] if pattern[w][d] != "-" else None)
            for w in range(len(ctx["workers"]))}


# ----------------------------------------------------------------------------
# per-day solves : cached the same way as the master, and for the same reason.
#
# Once the master is fixed, everything solve_day() is given for day d (the
# mean-day committed solve, and the realised-day redeployment solve) is a
# PURE function of (scenario, master roster, d, roster params) -- day_shifts
# comes from the (now identical) monthly pattern, and the realised streams
# (surge / absences / volume) are seeded from scn and d alone.  So two
# processes solving "the same" day should get the same answer; the only
# thing that broke that was solve_day() itself also using parallel CP-SAT
# search (num_search_workers=8), which -- like build_monthly() -- does not
# reproduce bit-for-bit across separate runs even at a stable objective.
# Caching each day's solve, keyed on (master_key, tag, d, rp), removes that
# last source of cross-report drift: schedule_static.py, schedule_redeploy.py
# and hourly_schedule.py now all solve day d exactly once between them.
# ----------------------------------------------------------------------------
def _day_cache_path(ctx, d, tag):
    payload = repr((ctx["master_key"], tag, d, sorted(ctx["rp"].items())))
    key = hashlib.sha256(payload.encode()).hexdigest()[:16]
    return os.path.join(_CACHE_DIR, f"day_{key}.pkl")


def _cached_day_solve(ctx, d, tag, solve_fn):
    if not ctx.get("use_cache", True):
        return solve_fn()
    os.makedirs(_CACHE_DIR, exist_ok=True)
    path = _day_cache_path(ctx, d, tag)
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    sol = solve_fn()
    with open(path, "wb") as fh:
        pickle.dump(sol, fh)
    return sol


def committed_plan(ctx, d):
    """First stage: the committed hourly plan, solved on the MEAN day.
    This is the plan the static policy freezes and the other two depart from."""
    day_shifts = shifts_for_day(ctx, d)
    sol = _cached_day_solve(ctx, d, "committed", lambda: pr.solve_day(
        ctx["mean_req"], ctx["workers"], rp=ctx["rp"],
        fix_shifts=day_shifts, ward_rounds=ctx["wr"]))
    return (sol if sol.get("feasible") else None), day_shifts


def redeployed_plan(ctx, d, committed, real):
    """Second stage: committed roster FIXED, hourly placement re-optimised
    against the realised day.  Cached the same way as committed_plan."""
    return _cached_day_solve(ctx, d, "redeployed", lambda: pr.solve_day(
        real["creq"], ctx["workers"], rp=ctx["rp"],
        fix_roster=committed["roster"], unavail=real["unavail"],
        ward_rounds=ctx["wr"]))


def realised_day(ctx, d, day_shifts):
    """The day as it actually turns out: surge, absences, realised requirement.
    Uses the SAME shared random streams as Phase 3 and Phase 4, so a given seed
    and day produce the identical realised day in every report."""
    scn = ctx["scn"]
    streams = orch.day_streams(scn, d)
    shock_on = streams["shock"].random() < scn["shock_prob"]
    shock_hours = ()
    if shock_on:
        h0 = int(streams["shock"].integers(0, 12 - scn["shock_len"] + 1))
        shock_hours = tuple(range(h0, h0 + scn["shock_len"]))
    beta = float(ctx["shk"][d]) if shock_on else 1.0
    whole, mid_who, unavail = orch.realised_absences(scn, day_shifts, streams)
    creq = orch.c_req_for(scn, scn["daily_volume"] * ctx["vol"][d])
    if shock_on:
        creq = orch.apply_shock(creq, scn, shock_hours[0], beta)
    return dict(streams=streams, unavail=unavail, whole=whole, mid=mid_who,
                creq=creq, surge=shock_hours, beta=beta,
                vol=float(ctx["vol"][d]), shock_on=shock_on)


def day_header(f, d, i, real, title):
    surge = (f"surge x{real['beta']:.1f} at "
             f"{8 + real['surge'][0]:02d}:00-{8 + real['surge'][-1] + 1:02d}:00"
             if real["surge"] else "no surge")
    f.write("=" * 96 + "\n")
    f.write(f"### {DAYNAMES[i % 7]}  (day {d})   volume x{real['vol']:.2f} | {surge}"
            f"   [{title}]\n")
    f.write(f"    absent: {len(real['whole'])} whole-day, {len(real['mid'])} mid-shift\n")
    f.write("=" * 96 + "\n\n")


# ----------------------------------------------------------------------------
# shared table writers
# ----------------------------------------------------------------------------
def block_provision(f, creq, prov, label):
    """Station x hour: required effective servers vs what this policy delivered."""
    f.write(f"REQUIRED vs PROVIDED EFFECTIVE SERVERS -- {label}\n")
    f.write(f"{'station':<14}" + "".join(f"{c:>11}" for c in CLOCK) + "\n")
    f.write("-" * (14 + 11 * len(OP)) + "\n")
    for n in range(NP):
        cells = [f"{creq[n, h]:.0f} / {prov[n, h]:.1f}" for h in OP]
        f.write(f"{station_name(n):<14}" + "".join(f"{c:>11}" for c in cells) + "\n")
    short = [max(0.0, float((creq[:, h] - prov[:, h]).clip(min=0).sum())) for h in OP]
    f.write("-" * (14 + 11 * len(OP)) + "\n")
    f.write(f"{'SHORTFALL':<14}" + "".join(f"{v:>11.1f}" for v in short) + "\n")
    f.write(f"{'':<14}total shortfall this day: {sum(short):.1f} effective-server-hours\n\n")
    return short


def block_placement(f, workers, day_shifts, unavail, placement, label):
    """Worker x hour station codes for one policy."""
    f.write(f"STAFF PLACEMENT -- {label}\n")
    f.write(f"{'staff':<8}" + "".join(f"{c:>5}" for c in CLOCK) + "\n")
    f.write("-" * (8 + 5 * len(OP)) + "\n")
    order = sorted(range(len(workers)), key=lambda w: (workers[w]["role"], w))
    last = None
    for w in order:
        if day_shifts[w] is None:
            continue
        cells, on = [], False
        for h in OP:
            n = placement.get(w, {}).get(h)
            if (w, h) in unavail:
                cells.append("abs")
            elif n is None:
                cells.append(".")
            else:
                cells.append(code_of(n)); on = True
        if not on:
            continue
        if workers[w]["role"] != last:
            f.write(f"-- {workers[w]['role']} --\n"); last = workers[w]["role"]
        f.write(f"W{w:02d}     " + "".join(f"{c:>5}" for c in cells) + "\n")
    f.write("\n")


def legend(f):
    f.write("Station codes: Rec=Records  Vit=Vital-check  Con=Consulting  Lab=Laboratory\n")
    f.write("               LbR=Lab-results  Pay=Payment  Phm=Pharmacy  Wrd=Ward\n")
    f.write("'abs' = absent that hour   '.' = not on shift\n\n")


# ----------------------------------------------------------------------------
# shared CSV / LaTeX writers
# ----------------------------------------------------------------------------
def csv_provision(path, policy, records):
    """records: list of (d, i, creq, prov)"""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "day", "dayname", "hour", "station",
                    "required", "provided", "shortfall"])
        for d, i, creq, prov in records:
            for n in range(NP):
                for h in OP:
                    req, got = float(creq[n, h]), float(prov[n, h])
                    w.writerow([policy, d, DAYNAMES[i % 7], 8 + h, station_name(n),
                                f"{req:.0f}", f"{got:.2f}", f"{max(0.0, req - got):.2f}"])
    print("wrote", path)


def csv_placement(path, policy, records, workers):
    """records: list of (d, i, day_shifts, unavail, placement)"""
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["policy", "day", "dayname", "staff", "role"]
                   + [f"h{c}" for c in CLOCK])
        for d, i, day_shifts, unavail, pl in records:
            for ww in range(len(workers)):
                if day_shifts[ww] is None:
                    continue
                cells = []
                for h in OP:
                    n = pl.get(ww, {}).get(h)
                    cells.append("abs" if (ww, h) in unavail
                                 else ("" if n is None else code_of(n)))
                if any(cells):
                    w.writerow([policy, d, DAYNAMES[i % 7], f"W{ww:02d}",
                                workers[ww]["role"]] + cells)
    print("wrote", path)


def tex_provision(path, policy_label, records, week):
    with open(path, "w") as f:
        for d, i, creq, prov in records:
            f.write("\\begin{table}[t]\\centering\\scriptsize\n")
            f.write(f"\\caption{{{policy_label}: required / provided effective servers, "
                    f"{DAYNAMES[i % 7]} (day {d}).}}\n")
            f.write(f"\\label{{tab:{policy_label.lower().split()[0]}-w{week+1}-d{d}}}\n")
            f.write("\\begin{tabular}{l" + "r" * len(OP) + "}\n\\toprule\n")
            f.write("Station & " + " & ".join(CLOCK) + "\\\\\n\\midrule\n")
            for n in range(NP):
                cells = [f"{creq[n,h]:.0f}/{prov[n,h]:.1f}" for h in OP]
                f.write(f"{station_name(n)} & " + " & ".join(cells) + "\\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n\n")
    print("wrote", path)


def week_days(ctx, week):
    """Day indices belonging to the requested week."""
    d0 = week * 7
    return list(range(d0, min(d0 + 7, ctx["scn"]["n_eval_days"])))


def write_parameters(f, ctx, week, days):
    """Print the scenario / LHS parameters this schedule was built from, so the
    printout is self-documenting and reproducible."""
    scn = ctx["scn"]
    f.write("SCENARIO PARAMETERS USED FOR THIS SCHEDULE\n")
    f.write("-" * 78 + "\n")
    f.write(f"  seed                  {scn['seed']}          "
            f"horizon {scn['n_eval_days']} days, week {week + 1} = days {days[0]}-{days[-1]}\n")
    f.write("  DEMAND\n")
    f.write(f"    daily_volume        {scn['daily_volume']:.0f} patients/day (planning mean)\n")
    f.write(f"    peakedness          {scn['peakedness']:.2f}\n")
    f.write(f"    across-day variation x{scn['vol_mult_lo']:.2f}-{scn['vol_mult_hi']:.2f}\n")
    f.write(f"    surge               p={scn['shock_prob']:.2f}, "
            f"x{scn['shock_mult_lo']:.1f}-{scn['shock_mult_hi']:.1f}, "
            f"{scn['shock_len']}h, nodes {', '.join(scn['shock_nodes'])}\n")
    f.write("  SERVICE / WAITING\n")
    f.write(f"    W_bar (wait target)  {scn['W_bar'] * 60:.0f} min\n")
    f.write(f"    mu_scale             {scn['mu_scale']:.2f}\n")
    f.write(f"    wait_lag_h           {scn['wait_lag_h'] * 60:.0f} min transit between nodes\n")
    f.write(f"    lab_turnaround_h     {scn.get('lab_turnaround_h', 2.5):.1f} h sample->result\n")
    f.write("  ROUTING\n")
    f.write(f"    p_lab {scn['p_lab']:.2f}   p_pharm {scn['p_pharm']:.2f}   "
            f"p_ext {scn['p_ext']:.2f}   p_adm1 {scn['p_adm1']:.2f}\n")
    f.write(f"    p_lab_pay {scn['p_lab_pay']:.2f}   p_ready {scn['p_ready']:.2f} "
            f"(same-day lab results)\n")
    f.write("  WORKFORCE\n")
    est = scn["counts"]
    f.write(f"    establishment       {sum(est.values())} staff: "
            + ", ".join(f"{r} {c}" for r, c in est.items()) + "\n")
    f.write(f"    cert_rate {scn['cert_rate']:.2f}   trainee_rate {scn['trainee_rate']:.2f}"
            f"   trainee_eta {scn['trainee_eta']:.2f}\n")
    f.write(f"    absence             {scn['absence_rate']*100:.0f}% whole-day, "
            f"{scn['mid_absence_rate']*100:.0f}% mid-shift\n")
    f.write(f"    ward rounds         {scn['ward_round_load']} doctors, "
            f"{', '.join(f'{8+h:02d}:00' for h in scn['ward_round_hours'])}\n")
    f.write("-" * 78 + "\n\n")


def staffing_summary(f, ctx, recs, label):
    """How many staff are scheduled / available / deployed, per day."""
    workers = ctx["workers"]
    f.write(f"STAFFING LEVELS -- {label}\n")
    f.write(f"{'day':<6}{'rostered':>10}{'absent':>8}{'available':>11}"
            f"{'stations/staff':>16}{'moves':>8}\n")
    f.write("-" * 59 + "\n")
    tot_r = tot_a = 0
    for d, i, day_shifts, unavail, placement, moves in recs:
        rostered = sum(1 for w in range(len(workers)) if day_shifts[w] is not None)
        absent = len({w for (w, h) in unavail})
        avail = rostered - absent
        spans = [len(set(pl.values())) for pl in placement.values() if pl]
        mean_span = sum(spans) / len(spans) if spans else 0
        f.write(f"{DAYNAMES[i % 7]:<6}{rostered:>10}{absent:>8}{avail:>11}"
                f"{mean_span:>16.2f}{moves:>8}\n")
        tot_r += rostered; tot_a += avail
    n = len(recs)
    f.write("-" * 59 + "\n")
    f.write(f"{'MEAN':<6}{tot_r / n:>10.1f}{'':>8}{tot_a / n:>11.1f}\n\n")


def roster_grid(f, ctx, recs, label):
    """Worker x day: shift letter + the station they spend most of the day at."""
    workers = ctx["workers"]
    pattern = ctx["monthly"]["pattern"]
    f.write(f"STAFF ROSTER -- {label}\n")
    f.write("  M = 08:00-14:00   A = 14:00-20:00   N = 20:00-08:00\n\n")
    wdays = [DAYNAMES[i % 7] for (_, i, _, _, _, _) in recs]
    f.write(f"{'staff':<8}" + "".join(f"{d:<14}" for d in wdays) + "\n")
    f.write("-" * (8 + 14 * len(wdays)) + "\n")
    order = sorted(range(len(workers)), key=lambda w: (workers[w]["role"], w))
    last = None
    for w in order:
        cells = []
        for d, i, day_shifts, unavail, placement, _ in recs:
            s = pattern[w][d]
            if s == "-" or s is None:
                cells.append("off"); continue
            pl = placement.get(w, {})
            if not pl:
                cells.append(f"{s} --"); continue
            vals = list(pl.values())
            main = max(set(vals), key=vals.count)
            extra = len(set(vals)) - 1
            cells.append(f"{s} {code_of(main)}" + (f"+{extra}" if extra else ""))
        if all(c == "off" for c in cells):
            continue
        if workers[w]["role"] != last:
            f.write(f"-- {workers[w]['role']} --\n"); last = workers[w]["role"]
        f.write(f"W{w:02d}     " + "".join(f"{c:<14}" for c in cells) + "\n")
    f.write("\n  '+n' = also worked n other station(s) that day\n\n")
