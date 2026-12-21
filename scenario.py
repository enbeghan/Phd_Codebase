"""
scenario.py  --  Phase 3 shared scenario object (functions-only).

ONE place that defines an OPD scenario, so demand is no longer scattered as
`daily_volume=220` here, `=110` there, `120-360` in the LHS demo.  Every Phase-3
component reads its demand, establishment and uncertainty from a scenario dict.

A scenario holds three groups of knobs:

  (1) demand / planner   -- the MEAN day the roster is committed against
                            (daily_volume, peakedness, p_ready, ...)
  (2) establishment      -- how many of each role the OPD employs
  (3) uncertainty        -- across-day RATE variation (vol_mult_lo/hi)  + the
                            daily ABSENCE rate.  This is the rate uncertainty the
                            redeployment layer has to absorb.

  planner_params(scn, volume) turns a scenario (optionally at a different realised
  volume) into a planner parameter dict, so the planner stays the single demand
  engine for the whole pipeline.
"""
import queueing_planner as qp


def default_scenario() -> dict:
    return dict(
        # ---- (1) demand : the MEAN day the roster is committed against -------
        daily_volume=110.0,      # PRIMARY patients on an average day
        peakedness=1.0,          # 1.0 = baseline morning peak sharpness
        p_ready=0.60,            # lab results ready same day

        # ---- (2) establishment : employed head-count per role ----------------
        counts=dict(Clerk=6, Nurse=44, Doctor=15, LabTech=11,
                    Cashier=4, Pharmacist=5),   # Nurse = one pool (was 34 + 10 ward staff)

        # ---- per-worker skills (milestone 3) ---------------------------------
        # Not every nurse/ward-nurse holds every certifiable skill, and new staff
        # deliver less. These make the workforce heterogeneous and are LHS-swept.
        cert_rate=0.85,          # P(a worker holds each of their certifiable skills)
        trainee_rate=0.0,        # fraction of workers who are trainees
        trainee_eta=0.6,         # productivity multiplier for a trainee

        # ---- service speed + branch probabilities (uncertain -> LHS) ---------
        mu_scale=1.0,            # multiplies every service rate (1.0 = schema rates)
        # ---- phase-propagation delay (patients do not teleport) --------------
        delay_mode="convolve",   # "convolve" = sojourn-delayed flow; "none" = legacy
        slots_per_hour=4,        # fine grid for the convolution (15-minute slots)
        wait_lag_h=1.0 / 6.0,    # MEAN post-service TRANSIT lag between nodes (10 min); per-node via schema.LAG_WEIGHTS; LHS 5-60 min
        lab_turnaround_h=2.5,    # lab turnaround, sample->result, ~1-4h by test type; LHS-swept
        p_lab=0.30,              # P(consult-1 -> internal lab investigation)
        p_pharm=0.25,            # P(consult-1 -> straight to pharmacy)
        p_ext=0.10,              # P(consult-1 -> external lab -> returns later)
        p_adm1=0.05,             # P(consult-1 -> direct admission)
        p_lab_pay=0.85,          # P(can afford lab payment)
        # (p_drug_ok, p_pharm2, p_adm2 are deliberately FIXED baselines in the
        #  planner -- they have no schema uncertainty range and are not swept.)

        # ---- (3) uncertainty : what redeployment must absorb -----------------
        vol_mult_lo=0.80,        # a quiet day  = 0.80 x mean volume
        vol_mult_hi=1.40,        # a heavy day  = 1.40 x mean volume
        absence_rate=0.05,       # P(a rostered worker is absent the WHOLE day)

        # ---- within-day disruptions : engage the FINE redeployment lever -----
        # A transient surge concentrated in a few hours, and workers who step
        # away mid-shift, both create intra-day imbalance that a fixed base
        # placement cannot follow but within-shift moves can.
        shock_prob=0.6,          # P(a realised day carries a within-day surge)
        shock_mult_lo=1.5,       # surge multiplier on front-node demand ...
        shock_mult_hi=2.5,       # ... in the surge window
        shock_len=3,             # surge lasts this many hours
        shock_nodes=("Records", "VitalCheck", "Consulting"),  # front of house (by NAME)
        mid_absence_rate=0.08,   # P(a present worker steps away mid-shift)
        mid_absence_len=3,       # hours unavailable when they do

        # ---- ward rounds : doctors pulled to the inpatient ward AM -----------
        # Morning rounds (~09:00-12:00) draw doctors off OPD Consulting exactly
        # when arrivals crest -> a supply-side morning squeeze.  Load = doctor-
        # equivalents committed to Ward during round hours.
        ward_round_hours=(1, 2, 3),   # t1-3 = 09:00-12:00
        ward_round_load=4,            # doctor-equivalents on rounds

        # ---- service target + evaluation horizon -----------------------------
        W_bar=0.5,               # 30-min target wait a primary patient may queue (sizes c_req)
        n_eval_days=28,          # realised days played against the committed roster
        seed=7,
    )


def validate_scenario(scn) -> dict:
    """Reject impossible scenario values (review 1) -- not just unknown keys.
    Includes boundary and integer-type checks (follow-up review 1-8)."""
    import numbers
    import model_schema as schema
    P = []

    import math

    def _is_int(v):                       # python/numpy ints, but NOT bool (review 2)
        return isinstance(v, numbers.Integral) and not isinstance(v, bool)

    def _is_real(v):                       # finite numeric, not str/None/bool (reviews 1-3)
        return (isinstance(v, numbers.Real) and not isinstance(v, bool)
                and math.isfinite(float(v)))

    # numeric-type guards FIRST -- over every continuous field, probabilities
    # included -- so a string/None/bool/NaN gives a clean message not a TypeError.
    _num_fields = ("daily_volume", "peakedness", "W_bar", "mu_scale",
                   "vol_mult_lo", "vol_mult_hi", "shock_mult_lo", "shock_mult_hi",
                   "p_ready", "p_lab", "p_pharm", "p_ext", "p_adm1", "p_lab_pay",
                   "absence_rate", "mid_absence_rate", "cert_rate", "trainee_rate",
                   "trainee_eta", "shock_prob", "lab_turnaround_h")
    for k in _num_fields:
        if not _is_real(scn[k]):
            P.append(f"{k} must be a finite number, got {scn[k]!r}")
    if P:                                 # stop before any numeric comparison
        raise ValueError("invalid scenario:\n  " + "\n  ".join(P))

    if scn["daily_volume"] < 0: P.append("daily_volume < 0")
    if scn["peakedness"] <= 0: P.append("peakedness <= 0")
    if scn["W_bar"] <= 0: P.append("W_bar <= 0")                     # (2)
    for k in ("p_ready", "p_lab", "p_pharm", "p_ext", "p_adm1", "p_lab_pay",
              "absence_rate", "mid_absence_rate",
              "cert_rate", "trainee_rate", "trainee_eta", "shock_prob"):
        if not (0.0 <= scn[k] <= 1.0): P.append(f"{k}={scn[k]} outside [0,1]")
    # first-consult routing must be a feasible split (review 3)
    first = scn["p_lab"] + scn["p_pharm"] + scn["p_adm1"] + scn["p_ext"]
    if first > 1.0 + 1e-9: P.append(f"p_lab+p_pharm+p_adm1+p_ext = {first:.3f} > 1")
    # multipliers: ordered AND non-negative / positive (3)
    if scn["vol_mult_lo"] < 0: P.append("vol_mult_lo < 0")
    if scn["vol_mult_lo"] > scn["vol_mult_hi"]: P.append("vol_mult_lo > vol_mult_hi")
    if scn["shock_mult_lo"] <= 0: P.append("shock_mult_lo <= 0")
    if scn["shock_mult_lo"] > scn["shock_mult_hi"]: P.append("shock_mult_lo > shock_mult_hi")
    if scn["mu_scale"] <= 0: P.append("mu_scale <= 0")
    for nm in scn["shock_nodes"]:
        if nm not in schema.NODES: P.append(f"unknown shock node {nm!r}")
    for h in scn["ward_round_hours"]:
        if not (_is_int(h) and 0 <= h <= 23): P.append(f"ward_round_hour {h} invalid")
    if len(set(scn["ward_round_hours"])) != len(scn["ward_round_hours"]):
        P.append("ward_round_hours has duplicates")                          # (5)
    if not (_is_int(scn["ward_round_load"]) and scn["ward_round_load"] >= 0):
        P.append("ward_round_load must be a non-negative integer")           # (6)
    if scn["ward_round_load"] > 0 and not scn["ward_round_hours"]:            # (5)
        P.append("positive ward_round_load requires ward_round_hours")
    # integer disruption lengths, bounded to the sampling windows (6,7,8)
    if not (_is_int(scn["shock_len"]) and 1 <= scn["shock_len"] <= 12):
        P.append("shock_len must be an integer in 1..12")
    if not (_is_int(scn["mid_absence_len"]) and 1 <= scn["mid_absence_len"] <= 12):
        P.append("mid_absence_len must be an integer in 1..12 (capped by shift length)")
    if not _is_int(scn["seed"]): P.append("seed must be an integer")
    # role counts: known role and NON-NEGATIVE INTEGER (4).  DECISION: a role
    # absent from `counts` is allowed and means ZERO workers of that role (so
    # subset establishments are valid for experiments); unknown roles are rejected.
    for role, k in scn["counts"].items():
        if role not in schema.ROLES: P.append(f"unknown role {role}")
        if not _is_int(k): P.append(f"count for {role} must be an integer")
        elif k < 0: P.append(f"negative count for {role}")
    # n_eval_days must be an integer that fits the 28-day master horizon (1)
    if not _is_int(scn["n_eval_days"]) or not (1 <= scn["n_eval_days"] <= 28):
        P.append("n_eval_days must be an integer in 1..28 (the master-roster horizon)")
    # phase-propagation delay settings
    if scn["delay_mode"] not in ("convolve", "none"):
        P.append(f"delay_mode must be 'convolve' or 'none', got {scn['delay_mode']!r}")
    if not (_is_int(scn["slots_per_hour"]) and 1 <= scn["slots_per_hour"] <= 60):
        P.append("slots_per_hour must be an integer in 1..60")
    if not (_is_real(scn["wait_lag_h"]) and scn["wait_lag_h"] >= 0):
        P.append("wait_lag_h must be a finite, non-negative number")
    if P:
        raise ValueError("invalid scenario:\n  " + "\n  ".join(P))
    return scn

def make_scenario(**overrides) -> dict:
    scn = default_scenario()
    unknown = set(overrides) - set(scn)
    if unknown:
        raise KeyError(f"unknown scenario field(s): {sorted(unknown)}")
    scn.update(overrides)
    return validate_scenario(scn)


def planner_params(scn: dict, volume=None) -> dict:
    """Scenario -> planner params.  Re-validates the scenario (it may have been
    mutated since make_scenario) and the optional realised `volume`, then forwards
    every scenario-controlled routing probability (p_ready, p_lab, p_pharm, p_ext,
    p_adm1, p_lab_pay) and the service-speed multiplier so the LHS sweep shakes them.
    The remaining planner probabilities (p_drug_ok, p_pharm2, p_adm2) are fixed baselines."""
    validate_scenario(scn)                                   # catch post-mutation errors (review 1)
    if volume is not None:                                   # (review 2/4)
        import numbers, math
        if (not isinstance(volume, numbers.Real) or isinstance(volume, bool)
                or not math.isfinite(float(volume))):
            raise ValueError(f"volume must be a finite number, got {volume!r}")
        if volume < 0:
            raise ValueError("volume must be non-negative")
    return qp.make_params(
        daily_volume=float(volume if volume is not None else scn["daily_volume"]),
        peakedness=scn["peakedness"],
        p_ready=scn["p_ready"],
        p_lab=scn.get("p_lab", 0.30),
        p_pharm=scn.get("p_pharm", 0.25),
        p_ext=scn.get("p_ext", 0.10),
        p_adm1=scn.get("p_adm1", 0.05),
        p_lab_pay=scn.get("p_lab_pay", 0.85),
        mu_scale=scn.get("mu_scale", 1.0),
        delay_mode=scn.get("delay_mode", "convolve"),
        slots_per_hour=scn.get("slots_per_hour", 4),
        wait_lag_h=scn.get("wait_lag_h", 1.0 / 6.0),
        lab_turnaround_h=scn.get("lab_turnaround_h", 2.5),
        W_bar=scn.get("W_bar", 0.5),
    )


def main():
    """Print the resolved default scenario and confirm it validates -- a quick
    sanity check of the experiment configuration before running the pipeline."""
    import model_schema as schema
    scn = make_scenario()
    print("=== default OPD scenario (validated) ===\n")
    groups = {
        "demand":       ["daily_volume", "peakedness", "vol_mult_lo", "vol_mult_hi"],
        "waiting":      ["W_bar", "wait_lag_h", "delay_mode", "slots_per_hour"],
        "routing prob": ["p_lab", "p_pharm", "p_ext", "p_adm1", "p_lab_pay", "p_ready"],
        "service":      ["mu_scale"],
        "workforce":    ["cert_rate", "trainee_rate", "trainee_eta"],
        "disruptions":  ["absence_rate", "mid_absence_rate", "shock_prob",
                         "shock_mult_lo", "shock_mult_hi", "shock_len", "shock_nodes"],
        "ward rounds":  ["ward_round_hours", "ward_round_load"],
        "horizon":      ["n_eval_days", "seed"],
    }
    for g, keys in groups.items():
        print(f"  {g}")
        for k in keys:
            v = scn[k]
            note = ""
            if k in ("W_bar", "wait_lag_h") and isinstance(v, float):
                note = f"  ({v*60:.0f} min)"
            print(f"      {k:<18} = {v}{note}")
        print()
    print(f"  establishment: {sum(scn['counts'].values())} staff -> {scn['counts']}")
    print("\n  (These are the CENTRE of the LHS ranges; phase4_sweep.py varies them.)")
    print("  Interpretation: this file is the single, validated source of truth for one")
    print("  experiment. Any impossible value (bad probability, non-integer count, lag")
    print("  target < 0, ...) is rejected here BEFORE the planner or roster ever runs.")


if __name__ == "__main__":
    main()