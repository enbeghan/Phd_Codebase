# Healthcare Staffing: Static vs Redeployment

Research code for outpatient department (OPD) staffing, monthly rostering, and evaluation of static placement versus staff redeployment under uncertain demand and availability. The pipeline combines queue-based staffing requirements, OR-Tools CP-SAT optimisation, simulated realised days, and sensitivity analysis.

## Setup

Run commands from this repository's root directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

`requirements.txt` pins NumPy, SciPy, and OR-Tools. Use a Python version supported by these pinned packages. The reproduction runner checks installed package versions before starting.

## Run the model

Start with a shortened end-to-end run:

```bash
python run_everything.py --quick
```

This checks the environment, runs the pipeline, and creates result fingerprints. A quick run uses reduced experiment settings and does not reproduce the full thesis results. It still includes optimisation and may take tens of minutes, depending on hardware.

Run the full experiment suite:

```bash
python run_everything.py
```

Full runs include a 200-scenario sweep and can take hours. Resume an interrupted run using its output folder:

```bash
python run_everything.py --resume pipeline_runs/<run-folder> --from phase4
```

For direct control over pipeline stages:

```bash
python run_pipeline.py --stages checks,phase1,phase2
python run_pipeline.py --quick --stop-on-error
python run_pipeline.py --sweep-scenarios 50
```

Use `python run_pipeline.py --help` for stage selection, output directories, sweep settings, and optional live-policy evaluation. By default the pipeline records script failures and continues; `--stop-on-error` stops at the first failure.

## Model and policies

The model first translates demand and patient flows into staffing requirements, then commits a monthly roster against a mean planning day. It evaluates that roster on realised days with demand variation, absences, surges, and ward-round duties.

- **Static:** hourly placements are committed against the planning mean and remain fixed as the day unfolds; absences reduce available capacity.
- **Redeployed / offline recourse:** hourly placements are re-optimised using the realised day's requirements while keeping the committed roster and float rights fixed.
- **Live:** a myopic controller responds to current queues and arrivals without a forecast.

Offline recourse has knowledge of the realised day, so distinguish its results from live control. The live three-policy comparison is optional in the pipeline; enable it with `--include-live` when running `run_pipeline.py`.

## Source layout

| File | Purpose |
| --- | --- |
| `run_everything.py` | Environment checks, full pipeline execution, and result fingerprints |
| `run_pipeline.py` | Stage selection, subprocess logs, and per-run output organisation |
| `scenario.py` | Shared scenario defaults and validation |
| `model_schema.py`, `staff_roles.py` | Patient network, service definitions, staff pools, and eligibility |
| `queueing_planner.py` | Patient-flow propagation and staffing requirements |
| `roster.py` | Monthly roster and daily placement optimisation |
| `phase3_orchestrator.py`, `phase3_queue.py` | Realised-day evaluation of staffing shortfall and queues |
| `phase3_live.py` | Live redeployment controller |
| `service_level.py` | Service-level calculations |
| `run_all.py`, `paper1_experiments.py` | Paper 1 planning and roster experiments |
| `paper2_experiments.py` | Paper 2 base-case policy comparison |
| `phase4_sweep.py`, `phase5_prcc.py` | Latin Hypercube scenario sampling and PRCC sensitivity analysis |
| `extract_day_schedule.py`, `day_metrics.py`, `make_day_tables.py` | Illustrative schedules, queue metrics, and thesis tables |
| `verify_reproducible.py` | Comparison of results from two runs |

Change the baseline through `default_scenario()` in `scenario.py`. Scenario sweep factor ranges are defined in `phase4_sweep.py`.

## Results and reproducibility

Pipeline runs are stored in `pipeline_runs/<date-time>/` unless another destination is selected. Outputs include per-script logs, `PIPELINE_SUMMARY.txt`, the scenario sweep CSV, paper experiment results, and illustrative-day schedule exports. The reproduction runner also writes `RESULTS_FINGERPRINT.json`.

Compare two completed runs:

```bash
python verify_reproducible.py pipeline_runs/<run-A> pipeline_runs/<run-B>
```

The code provides fixed random seeds and deterministic solver settings. Keep package versions, configuration, and solver settings consistent when checking reproducibility; compare outputs rather than assuming they match across environments. Disabling deterministic mode with `THESIS_DETERMINISTIC=0` causes the reproduction runner's environment check to fail.

Some performance averages are conditional on solved days. Report feasibility, solved-day counts, solver limits, and statuses alongside performance metrics. PRCC analysis requires enough sweep observations relative to the number of factors; the script can run a synthetic self-test when the input is too small.

## Validation

Standalone checks cover delayed flow propagation, priority handling, steady-state queue behaviour, and flow integrality:

```bash
python validate_delays.py
python validate_priority.py
python validate_steady_state.py
python verify_flow_integrality.py
```

These validate specific mathematical or implementation properties. Hospital-specific assumptions still need to be checked against the intended application.
