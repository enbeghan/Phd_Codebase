"""
run_pipeline.py  --  run the WHOLE model, phase by phase, with one command.

    python run_pipeline.py                     # everything (the sweep takes hours)
    python run_pipeline.py --quick             # short end-to-end test, ~15 min
    python run_pipeline.py --stages phase1,phase2,paper1
    python run_pipeline.py --from phase4       # resume from a stage onwards
    python run_pipeline.py --sweep-scenarios 50

Stages, in order (names for --stages / --from):

  checks   model_schema, scenario, staff_roles      data consistency checks
  phase1   queueing_planner                         demand -> c_req[node, hour]
           validate_steady_state                    queue engine vs Jackson network
           validate_priority                        Cobham sizing vs simulation
           validate_delays                          delayed vs same-hour propagation
  phase2   roster                                   master roster + daily station plan
  phase3   phase3_orchestrator                      static vs redeploy, shortfall domain
           phase3_queue                             static vs redeploy, queue domain
           service_level                            achieved service level of the roster
  phase4   phase4_sweep                             LHS sweep over scenarios (Paper 2)
  phase5   phase5_prcc                              PRCC sensitivity on the sweep (Paper 2)
  paper1   run_all.py                               every number in Paper 1
  paper2   paper2_experiments.py                    Paper 2 base case: static vs
                                                    re-planning variants on one roster
  schedule extract_day_schedule.py                  worker-by-hour static and re-planned
           day_metrics.py                           schedules of week 1, their queue
           make_day_tables.py                       metrics, and the thesis tables of
                                                    the illustrative day (Section 4.7)

Not run: phase3_live.py and hourly_schedule.py (the retired three-way
static/live/offline comparison). Add --include-live to run them as well.

Output: one folder per run, pipeline_runs/<date-time>/, with a log for every
script, the sweep CSV, the Paper 1 results and PIPELINE_SUMMARY.txt (which
script ran, how long it took, and whether it passed). A failing script is
recorded and the pipeline carries on, unless --stop-on-error is given.
"""
from __future__ import annotations
import argparse, datetime as dt, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["checks", "phase1", "phase2", "phase3", "phase4", "phase5", "paper1", "paper2", "schedule"]


def plan(a, run_dir):
    """(stage, label, argv) for every script, in order."""
    py = sys.executable
    sweep_csv = os.path.join(run_dir, "phase4_sweep_results.csv")
    prcc_input = a.prcc_csv or sweep_csv
    steps = [
        ("checks", "model_schema", [py, "model_schema.py"]),
        ("checks", "scenario", [py, "scenario.py"]),
        ("checks", "staff_roles", [py, "staff_roles.py"]),
        ("phase1", "queueing_planner", [py, "queueing_planner.py"]),
        ("phase1", "validate_steady_state", [py, "validate_steady_state.py"]),
        ("phase1", "validate_priority", [py, "validate_priority.py"]),
        ("phase1", "validate_delays", [py, "validate_delays.py"]),
        ("phase2", "roster", [py, "roster.py"]),
        ("phase3", "phase3_orchestrator", [py, "phase3_orchestrator.py"]),
        ("phase3", "phase3_queue", [py, "phase3_queue.py"]),
        ("phase3", "service_level", [py, "service_level.py"]),
    ]
    if a.include_live:
        steps += [("phase3", "phase3_live", [py, "phase3_live.py"]),
                  ("phase3", "hourly_schedule", [py, "hourly_schedule.py"])]
    steps += [
        ("phase4", "phase4_sweep", [py, "phase4_sweep.py", "--n-scen", str(a.sweep_scenarios),
                                    "--n-days", str(a.sweep_days), "--out", sweep_csv]),
        ("phase5", "phase5_prcc", [py, "phase5_prcc.py", prcc_input]),
    ]
    paper = [py, "run_all.py", "--threads", str(a.threads),
             "--out", os.path.join(run_dir, "results_paper1")]
    if a.quick:
        paper.append("--quick")
    steps.append(("paper1", "paper1 (run_all)", paper))
    p2 = [py, "paper2_experiments.py", "--threads", str(a.threads),
          "--out", os.path.join(run_dir, "results_paper2")]
    if a.quick:
        p2 += ["--days", "3", "--limit", "5", "--master-limit", "30"]
    steps.append(("paper2", "paper2 (base case)", p2))
    sched = os.path.join(run_dir, "week1_schedules.json")
    ex = [py, "extract_day_schedule.py", "--threads", str(a.threads), "--out", sched,
          "--days"] + (["3"] if a.quick else ["0", "1", "2", "3", "4", "5", "6"])
    if a.quick:
        ex += ["--limit", "5", "--master-limit", "30"]
    steps += [("schedule", "extract_day_schedule", ex),
              ("schedule", "day_metrics", [py, "day_metrics.py", sched,
                                           os.path.join(run_dir, "week1_metrics.json")]),
              ("schedule", "make_day_tables", [py, "make_day_tables.py", "3",
                                               os.path.join(run_dir, "thesis_tables"), sched])]
    return steps


def run_one(argv, log_path):
    env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""),
               PYTHONUNBUFFERED="1", MPLBACKEND="Agg")
    t0 = time.time()
    with open(log_path, "w") as log:
        log.write("$ " + " ".join(argv) + "\n\n")
        proc = subprocess.Popen(argv, cwd=HERE, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            sys.stdout.write("    " + line)
            log.write(line)
        proc.wait()
    return proc.returncode, time.time() - t0


def fmt(sec):
    return f"{sec / 60:.1f} min" if sec >= 60 else f"{sec:.0f} s"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", default=",".join(STAGES),
                    help="comma-separated stages to run: " + ", ".join(STAGES))
    ap.add_argument("--from", dest="start", default=None,
                    help="run this stage and every later one")
    ap.add_argument("--threads", type=int, default=8, help="CP-SAT search threads (Paper 1)")
    ap.add_argument("--sweep-scenarios", type=int, default=200, help="Phase 4 LHS scenarios")
    ap.add_argument("--sweep-days", type=int, default=28, help="realised days per scenario")
    ap.add_argument("--prcc-csv", default=None,
                    help="run Phase 5 on an existing sweep CSV instead of this run's")
    ap.add_argument("--include-live", action="store_true",
                    help="also run the retired three-way live/offline scripts")
    ap.add_argument("--stop-on-error", action="store_true",
                    help="stop at the first failing script")
    ap.add_argument("--quick", action="store_true",
                    help="end-to-end test: 12-scenario, 3-day sweep and quick Paper 1")
    ap.add_argument("--out", default="pipeline_runs", help="parent folder for run folders")
    ap.add_argument("--run-dir", default=None,
                    help="write into this existing run folder (to resume an interrupted run)")
    a = ap.parse_args()

    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    if a.start:
        if a.start not in STAGES:
            sys.exit(f"--from must be one of {STAGES}")
        stages = STAGES[STAGES.index(a.start):]
    bad = set(stages) - set(STAGES)
    if bad:
        sys.exit(f"Unknown stage(s) {sorted(bad)}. Choose from {STAGES}")
    if a.quick:
        a.sweep_scenarios, a.sweep_days = 12, 3
    if "phase5" in stages and "phase4" not in stages and not a.prcc_csv:
        default = os.path.join(HERE, "phase4_sweep_results.csv")
        if os.path.exists(default):
            a.prcc_csv = default
            print(f"Phase 5 will use the existing sweep: {default}")

    # Preflight: every package the stages need, checked BEFORE anything runs,
    # so a missing package fails in one second instead of half-way through.
    needs = {"numpy": STAGES, "ortools": ["phase2", "phase3", "phase4", "paper1", "paper2", "schedule"],
             "scipy": ["phase3", "phase4", "phase5", "paper2", "schedule"]}
    missing = []
    for pkg, used_by in needs.items():
        if set(used_by) & set(stages):
            try:
                __import__(pkg)
            except ImportError:
                missing.append(pkg)
    if missing:
        sys.exit(f"Missing package(s): {', '.join(missing)}. Install them into this Python "
                 f"({sys.executable}) with:\n    {sys.executable} -m pip install "
                 f"{' '.join(missing)}\nor:  pip install -r requirements.txt")

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    out_root = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    run_dir = (os.path.abspath(a.run_dir) if a.run_dir
               else os.path.join(out_root, stamp + ("_quick" if a.quick else "")))
    logs = os.path.join(run_dir, "logs")
    os.makedirs(logs, exist_ok=True)

    steps = [s for s in plan(a, run_dir) if s[0] in stages]
    print(f"Run folder: {run_dir}")
    print(f"{len(steps)} scripts in stages: {', '.join(stages)}")
    if "phase4" in stages and not a.quick:
        print(f"NOTE: the Phase 4 sweep ({a.sweep_scenarios} scenarios x {a.sweep_days} days) "
              f"can take many hours. Its CSV is saved after every scenario.")
    if a.quick:
        print("QUICK MODE: results are for testing only, not for the papers.")

    results, t_all = [], time.time()
    for i, (stage, label, argv) in enumerate(steps, 1):
        print(f"\n[{i}/{len(steps)}] {stage}: {label}", flush=True)
        log_path = os.path.join(logs, f"{i:02d}_{label.split()[0]}.log")
        code, secs = run_one(argv, log_path)
        status = "ok" if code == 0 else f"FAILED (exit {code})"
        print(f"  -> {status} in {fmt(secs)}   log: {os.path.relpath(log_path, HERE)}", flush=True)
        results.append((stage, label, status, secs, log_path))
        if code != 0 and a.stop_on_error:
            print("Stopping (--stop-on-error).")
            break

    lines = ["PIPELINE SUMMARY", "=" * 70,
             f"run folder : {run_dir}",
             f"started    : {stamp}",
             f"total time : {fmt(time.time() - t_all)}",
             f"mode       : {'quick (test only)' if a.quick else 'full'}", ""]
    for stage, label, status, secs, log_path in results:
        lines.append(f"  {stage:<8} {label:<24} {status:<18} {fmt(secs):>9}   "
                     f"{os.path.relpath(log_path, run_dir)}")
    failed = [r for r in results if r[2] != "ok"]
    lines += ["", f"{len(results) - len(failed)} of {len(results)} scripts passed."]
    p1 = os.path.join(run_dir, "results_paper1", "SUMMARY.txt")
    if os.path.exists(p1):
        lines.append(f"Paper 1 figures : {os.path.relpath(p1, run_dir)}")
    p2s = os.path.join(run_dir, "results_paper2", "summary.txt")
    if os.path.exists(p2s):
        lines.append(f"Paper 2 base case: {os.path.relpath(p2s, run_dir)}")
    sw = os.path.join(run_dir, "phase4_sweep_results.csv")
    if os.path.exists(sw):
        lines.append(f"Phase 4 sweep   : {os.path.relpath(sw, run_dir)}")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(run_dir, "PIPELINE_SUMMARY.txt"), "w") as f:
        f.write(text)
    print("\n" + text)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
