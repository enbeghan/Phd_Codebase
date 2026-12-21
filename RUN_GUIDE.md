# How to run the model (final, reproducible run)

## 1. Set up (once)

Use Python 3.13 if you can (3.11 or newer should work).

```
cd model_static_vs_redeploy
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy 2.5.3, scipy 1.18.1, ortools 9.15.6755 (exact)
```

## 2. Run everything with one command

```
python run_everything.py
```

That is all. It:

1. checks your package versions against `requirements.txt` and stops if they differ
   (results reproduce exactly only with the pinned versions);
2. runs every stage in order: checks, requirement, roster, evaluation, the
   200-scenario sweep, PRCC, experiments E1 to E3, the base case, and the
   illustrative-day schedules of Section 4.7;
3. writes everything to `pipeline_runs/<date-time>/`, with one log per script,
   `PIPELINE_SUMMARY.txt`, and `RESULTS_FINGERPRINT.json`.

The run is long (the deterministic solver is slower than the old settings).
Leave it overnight; it may need more than one night. Keep the laptop plugged in
and stop it from sleeping.

## 3. If the run stops part-way

Continue from the stage that was interrupted, in the same folder:

```
python run_everything.py --resume pipeline_runs/<date-time> --from phase4
```

Stages, in order: `checks, phase1, phase2, phase3, phase4, phase5, paper1, paper2, schedule`.

## 4. Check that it reproduces (optional)

Run it a second time, then compare the two run folders:

```
python verify_reproducible.py pipeline_runs/<run A> pipeline_runs/<run B>
```

It ignores run-time columns (seconds, wall time), which always differ, and prints
`MATCH` if every result is identical.

## 5. A short test first (recommended)

```
python run_everything.py --quick
```

This runs every script on a small problem to check your setup. Its numbers are
NOT thesis numbers.

## 6. What changed for reproducibility

* **Solver** (`roster.configure_solver`): fixed seed, a fixed 8 search workers
  whatever your machine, interleaved (deterministic) parallel search, and
  deterministic time limits, which count solver work instead of seconds, so the
  answer does not depend on how fast your computer is. Set the environment
  variable `THESIS_DETERMINISTIC=0` only if you want the old, faster,
  non-reproducible behaviour.
* **Backlog simulation** (`phase3_queue.simulate`): one random number per station
  and hour, drawn before the day is played, and service completions by Poisson
  inversion. Two plans with the same coverage at a station now get the same
  random service there (the old version let a change at one station shift the
  random draws at all others).
* **Re-plan warm start**: the re-plan starts from the committed plan (a solver
  hint). This changes the search, not the model.

## 7. After the run

Send the whole run folder (zip it). Every number in Chapter 4, the abstract and
the conclusion will be updated from it, and Section 4.7 will be rewritten from
the new schedules.

## 8. Files not used by the thesis

`phase3_live.py`, `hourly_schedule.py`, `schedule_static.py`,
`schedule_redeploy.py`, `schedule_common.py` and their `*_week1.*` outputs are
older versions kept for the record.
