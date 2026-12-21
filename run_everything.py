"""
run_everything.py -- one command that reproduces every number in the thesis.

    python run_everything.py            # the full run (long: leave it overnight)
    python run_everything.py --quick    # a short end-to-end test (about 20 min)
    python run_everything.py --resume pipeline_runs/<folder> --from phase4
                                        # continue an interrupted run

What it does
  1. checks that Python and the pinned package versions are the ones in
     requirements.txt (results reproduce exactly only with those versions);
  2. runs every stage of run_pipeline.py in order: checks, phase1 to phase5
     (requirement, roster, evaluation, 200-scenario sweep, PRCC), paper1
     (experiments E1 to E3), paper2 (base case) and schedule (the illustrative
     day of Section 4.7);
  3. writes RESULTS_FINGERPRINT.json: a fingerprint of every result file with
     the run-time columns removed, so two runs can be compared.

Reproducibility
  Every random draw comes from fixed seeds, and every CP-SAT solve runs in
  deterministic mode (roster.configure_solver): fixed workers and seed,
  interleaved search, deterministic time limits.  Two full runs on any machine
  with the same package versions should give identical results; check with
      python verify_reproducible.py pipeline_runs/<run A> pipeline_runs/<run B>
"""
import argparse, hashlib, json, os, platform, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
PINS = {"numpy": "2.5.3", "scipy": "1.18.1", "ortools": "9.15.6755"}


def check_environment():
    ok = True
    print(f"Python {platform.python_version()} on {platform.platform()}")
    for mod, want in PINS.items():
        try:
            got = __import__(mod).__version__
        except ImportError:
            print(f"  {mod}: NOT INSTALLED (need {want}); run: pip install -r requirements.txt")
            ok = False
            continue
        flag = "ok" if got == want else f"DIFFERENT (thesis uses {want})"
        print(f"  {mod} {got}: {flag}")
        ok &= got == want
    import roster
    print(f"  deterministic solver: {roster.DETERMINISTIC}, workers {roster.SOLVER_WORKERS}, seed {roster.SOLVER_SEED}")
    if not roster.DETERMINISTIC:
        print("  WARNING: THESIS_DETERMINISTIC=0 is set; results will not reproduce.")
        ok = False
    return ok


def fingerprint(run_dir):
    sys.path.insert(0, HERE)
    from verify_reproducible import canonical
    out = {}
    for root, _, files in os.walk(run_dir):
        for f in sorted(files):
            if f.endswith((".csv", ".json")) and f != "RESULTS_FINGERPRINT.json":
                p = os.path.join(root, f)
                c = canonical(p)
                if c is not None:
                    out[os.path.relpath(p, run_dir)] = hashlib.sha256(c.encode()).hexdigest()[:16]
    with open(os.path.join(run_dir, "RESULTS_FINGERPRINT.json"), "w") as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="short end-to-end test, not thesis numbers")
    ap.add_argument("--resume", default=None, help="an existing run folder to continue")
    ap.add_argument("--from", dest="start", default=None, help="first stage to run when resuming")
    ap.add_argument("--force", action="store_true", help="run even if package versions differ")
    a = ap.parse_args()

    os.chdir(HERE)
    if not check_environment() and not a.force:
        sys.exit("\nStopping: install the pinned versions (pip install -r requirements.txt) "
                 "or re-run with --force (results may then differ from the thesis).")

    cmd = [sys.executable, "run_pipeline.py"]
    if a.quick:
        cmd.append("--quick")
    if a.resume:
        cmd += ["--run-dir", a.resume]
    if a.start:
        cmd += ["--from", a.start]
    t0 = time.time()
    print("\n$ " + " ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    run_dir = a.resume or _latest_run()
    if run_dir:
        fp = fingerprint(run_dir)
        print(f"\nRun folder: {run_dir}")
        print(f"Fingerprinted {len(fp)} result files -> RESULTS_FINGERPRINT.json")
    print(f"Total time {(time.time() - t0) / 3600:.1f} h; pipeline exit code {rc}")
    sys.exit(rc)


def _latest_run():
    base = os.path.join(HERE, "pipeline_runs")
    if not os.path.isdir(base):
        return None
    runs = sorted((os.path.join(base, d) for d in os.listdir(base)), key=os.path.getmtime)
    return runs[-1] if runs else None


if __name__ == "__main__":
    main()
