"""
run_all.py  --  reproduce every number in Paper 1 with one command.

    python run_all.py                     # full run, about 25 to 30 minutes
    python run_all.py --quick             # short smoke test, a few minutes
    python run_all.py --steps sizing,months   # only some steps

Steps, in order (names for --steps):
    sizing    E1  delayed vs same-hour vs daily-total sizing        (Table 3)
    coverage  E2  headcount vs productivity-weighted, 5 draws       (Table 4)
    stages        solver benchmark + closed-boundary E3             (Tables 5, 6)
    months    E3  rolling boundary: month 1, then month 2 with the
                  spill-over of month 1                              (Table 5)

Everything goes into one folder (default: results_paper1/):
    environment.json, *.csv, one .log file per step, month1.json and
    month2.json (the spill-over "memory"), and SUMMARY.txt with the
    figures the paper quotes.

The script stops at the first failing step and says which log to read.
"""
from __future__ import annotations
import argparse, csv, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "paper1_experiments.py")
ALL_STEPS = ["sizing", "coverage", "stages", "months"]


def run(cmd, log_path):
    """Run one experiment, echo its output and save it to a log."""
    print("\n$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""))
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        proc.wait()
    mins = (time.time() - t0) / 60
    if proc.returncode != 0:
        sys.exit(f"\nFAILED after {mins:.1f} min. See {log_path}")
    print(f"... done in {mins:.1f} min", flush=True)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def audit_months(out):
    """Check the labour rules across the month boundary on the saved patterns."""
    p1, p2 = (os.path.join(out, f"month_patterns_m{i}.csv") for i in (1, 2))
    if not (os.path.exists(p1) and os.path.exists(p2)):
        return None
    a = {r["worker"]: r["pattern"] for r in read(p1)}
    b = {r["worker"]: r["pattern"] for r in read(p2)}
    bad = 0
    for w in a:
        j = a[w] + b.get(w, "")
        ok = True
        for m in re.finditer(r"N+", j):
            tail = j[m.end():m.end() + 3]
            if m.end() < len(j) and ((m.end() - m.start()) % 4 or tail != "-" * len(tail)):
                ok = False
        if any("-" not in j[i:i + 7] for i in range(len(j) - 6)):
            ok = False
        bad += not ok
    return bad


def e3_line(rows, label):
    rows = [r for r in rows if num(r["shortfall_server_hours"]) is not None]
    tot = sum(num(r["shortfall_server_hours"]) for r in rows)
    req = sum(num(r["required_server_hours"]) for r in rows)
    night = sum(num(r["shortfall_night"]) for r in rows)
    op = sum(num(r["shortfall_operating_hours"]) for r in rows)
    opdays = sum(num(r["shortfall_operating_hours"]) > 0 for r in rows)
    wr = sum(num(r["ward_round_short_doctor_hours"]) or 0 for r in rows)
    wrdays = sum((num(r["ward_round_short_doctor_hours"]) or 0) > 0 for r in rows)
    first = [int(num(r["shortfall_server_hours"])) for r in rows[:3]]
    last = [int(num(r["shortfall_server_hours"])) for r in rows[-3:]]
    return (f"  {label:<18} uncovered {tot:,.0f} of {req:,.0f} server-hours "
            f"({100 * tot / req:.1f}%); night {night:,.0f}; operating hours {op:,.0f} "
            f"on {opdays} days\n"
            f"  {'':<18} first 3 days {first}; last 3 nights {last}; "
            f"ward rounds {wr:,.0f} doctor-hours on {wrdays} days")


def summary(out):
    L = ["PAPER 1 SUMMARY", "=" * 60]
    f = os.path.join(out, "environment.json")
    if os.path.exists(f):
        L.append("Environment: " + open(f).read().replace("\n", " "))
    f = os.path.join(out, "sizing_comparison.csv")
    if os.path.exists(f):
        L += ["", "E1 sizing (Table 3)"]
        for r in read(f):
            L.append(f"  lag {r['lag_min']:>2} min  {r['sizing']:<12} server-hours "
                     f"{r['server_hours']} ({r['server_hours_operating']} operating)  "
                     f"backlog mean {r['backlog_patient_hours_mean']}, "
                     f"p90 {r['backlog_patient_hours_p90']}")
    f = os.path.join(out, "coverage_comparison.csv")
    if os.path.exists(f):
        L += ["", "E2 coverage (Table 4), over establishment draws"]
        rows = read(f)
        for tr in sorted({r["trainee_rate"] for r in rows}):
            for rule in ("productivity_weighted", "headcount"):
                g = [r for r in rows if r["trainee_rate"] == tr and r["planning"] == rule]
                if not g:
                    continue
                t = [num(r["true_shortfall_server_hours"]) for r in g]
                c = [num(r["true_shortfall_consulting"]) for r in g]
                h = [int(r["hours_with_true_shortfall"]) for r in g]
                wk = [int(r["workers_rostered"]) for r in g]
                ok = sum(r["status"] == "OPTIMAL" for r in g)
                L.append(f"  trainees {tr:<4} {rule:<22} workers {min(wk)}-{max(wk)}  "
                         f"true shortfall {min(t)}-{max(t)} (mean {sum(t) / len(t):.1f}), "
                         f"Consulting {min(c)}-{max(c)}, hours {min(h)}-{max(h)}  "
                         f"[{ok}/{len(g)} optimal]")
    f = os.path.join(out, "stages.csv")
    if os.path.exists(f):
        L += ["", "Solver behaviour (Table 6)"]
        for r in read(f):
            L.append(f"  {r['stage']:<7} limit {r['limit_s']:>4}s  {r['status']:<9} "
                     f"time {r['solve_s']}s  incumbent {r['incumbent']}  "
                     f"bound {r['bound']}  gap {r['gap_pct']}%")
    for i in (1, 2):
        f = os.path.join(out, f"month_summary_m{i}.csv")
        if os.path.exists(f):
            r = read(f)[0]
            L.append(f"  master rolling month {i}: {r['status']}  incumbent {r['incumbent']}  "
                     f"bound {r['bound']}  gap {r['gap_pct']}%")
    L += ["", "E3 roster versus requirement (Table 5)"]
    for fname, label in (("roster_vs_requirement.csv", "closed boundary"),
                         ("roster_vs_requirement_m1.csv", "rolling, month 1"),
                         ("roster_vs_requirement_m2.csv", "rolling, month 2")):
        f = os.path.join(out, fname)
        if os.path.exists(f):
            L.append(e3_line(read(f), label))
    f = os.path.join(out, "roster_by_node_m2.csv")
    if os.path.exists(f):
        L += ["", "E3 month 2 by station (server-hours: morning / afternoon / night)"]
        for r in read(f):
            L.append(f"  {r['node']:<11} {r['shortfall_M']:>6} / {r['shortfall_A']:>6} / "
                     f"{r['shortfall_N']:>6}")
    bad = audit_months(out)
    if bad is not None:
        L += ["", f"Labour rules across the month boundary: {bad} workers in violation "
                  f"(should be 0)"]
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "SUMMARY.txt"), "w") as fh:
        fh.write(text)
    print("\n" + text)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=8, help="CP-SAT search threads")
    ap.add_argument("--out", default="results_paper1", help="output folder")
    ap.add_argument("--steps", default=",".join(ALL_STEPS),
                    help="comma-separated subset of: " + ", ".join(ALL_STEPS))
    ap.add_argument("--seeds", default="1,2,3,4,5", help="establishment draws for E2")
    ap.add_argument("--month-limit", type=float, default=300.0,
                    help="seconds per master solve in the rolling months")
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: one E2 draw, 30-second months, no benchmark")
    a = ap.parse_args()

    steps = [s.strip() for s in a.steps.split(",") if s.strip()]
    unknown = set(steps) - set(ALL_STEPS)
    if unknown:
        sys.exit(f"Unknown step(s): {', '.join(sorted(unknown))}. Choose from {ALL_STEPS}")
    if a.quick:
        a.seeds, a.month_limit = "1", 30.0
        steps = [s for s in steps if s != "stages"]
        print("QUICK MODE: results are for testing only, not for the paper.")

    out = os.path.abspath(os.path.join(HERE, a.out) if not os.path.isabs(a.out) else a.out)
    os.makedirs(out, exist_ok=True)
    py = sys.executable
    base = [py, EXP, "--threads", str(a.threads), "--out", out]
    t0 = time.time()

    if "sizing" in steps:
        run(base + ["--only", "sizing"], os.path.join(out, "sizing.log"))
    if "coverage" in steps:
        run(base + ["--only", "coverage", "--seeds", a.seeds], os.path.join(out, "coverage.log"))
    if "stages" in steps:
        run(base + ["--only", "stages"], os.path.join(out, "stages.log"))
    if "months" in steps:
        m1, m2 = os.path.join(out, "month1.json"), os.path.join(out, "month2.json")
        run(base + ["--only", "month", "--limit", str(a.month_limit),
                    "--save-carry", m1, "--tag", "_m1"], os.path.join(out, "month1.log"))
        run(base + ["--only", "month", "--limit", str(a.month_limit),
                    "--carry-in", m1, "--save-carry", m2, "--tag", "_m2"],
            os.path.join(out, "month2.log"))

    print(f"\nAll steps finished in {(time.time() - t0) / 60:.1f} min. Results in {out}")
    summary(out)


if __name__ == "__main__":
    main()
