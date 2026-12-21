"""
roster.py  --  THE general roster (OR-Tools CP-SAT), in ONE module.

Before, the roster lived in two files that did not actually connect:
  * phase2_monthly.py decided WHICH SHIFT each worker works each day, but its
    coverage check double-counted multi-skilled workers and it never called the
    daily engine (despite its docstring);
  * phase2_roster.py decided the hour-by-hour NODE placement for a single day.
They are two halves of one thing.  This module merges them and makes them talk:

  build_monthly()  -> the 28-day MASTER schedule (shifts + labour rules), with an
                      HONEST node-coverage check: a base-node assignment z means
                      each worker counts at EXACTLY ONE node, never several.
  solve_day()      -> the DAILY engine: hour-by-hour placement + redeployment
                      recourse for one realised day, given the master's shifts.
                      Coverage is PRODUCTIVITY-WEIGHTED (an assisting nurse is not
                      a whole doctor) and Consulting is supervised (needs doctors).
  realise_day()    -> the bridge: turns a master day into fix_shifts and runs
                      solve_day, so the daily engine really does run underneath.
  build_roster()   -> the whole flow end to end for one scenario.

Everything reads its structure (nodes, eligibility, productivity, service rates)
from model_schema.py, so nothing can drift.
"""
from __future__ import annotations
import numpy as np
from ortools.sat.python import cp_model

import queueing_planner as qp
import model_schema as schema
from staff_roles import ROLE_ELIGIBILITY, POOL_NAMES, PIDX, NP

# ---- shift calendar (roster-day t = 0 == 08:00, so a 12h night is contiguous)
SHIFTS = ["M", "A", "N"]
SHIFT_HOURS = {"M": list(range(0, 6)),     # 08:00-14:00
               "A": list(range(6, 12)),    # 14:00-20:00
               "N": list(range(12, 24))}   # 20:00-08:00 (12h)
SHIFT_LEN = {"M": 6, "A": 6, "N": 12}
HOUR_SHIFT = {h: s for s, hs in SHIFT_HOURS.items() for h in hs}
OP_HOURS = sorted(HOUR_SHIFT)
D_DEFAULT = 28


# ---------------------------------------------------------------------------
# establishment + parameters (with proper override-merging, review point)
# ---------------------------------------------------------------------------
def make_establishment(counts: dict | None = None, cert_rate: float = 1.0,
                       trainee_rate: float = 0.0, trainee_eta: float = 0.6,
                       seed: int = 0) -> list[dict]:
    """Build the worker list with PER-WORKER skills (milestone 3).

    Every worker holds their role's CORE skills.  Each CERTIFIABLE skill is held
    only with probability `cert_rate` -- so some nurses assist consulting and some
    do not, sampled individually (reproducibly, via `seed`).  A fraction
    `trainee_rate` of workers are trainees who deliver reduced productivity
    `trainee_eta` everywhere (new staff needing supervision).

    cert_rate=1.0, trainee_rate=0.0 reproduces the old uniform establishment, so
    callers that don't ask for heterogeneity are unaffected.
    """
    if counts is None:
        counts = {"Clerk": 6, "Nurse": 44, "Doctor": 15, "LabTech": 11,
                  "Cashier": 4, "Pharmacist": 5}
    for nm, v in (("cert_rate", cert_rate), ("trainee_rate", trainee_rate), ("trainee_eta", trainee_eta)):
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"{nm}={v} must lie in [0,1]")
    for role, k in counts.items():
        if role not in schema.ROLES:
            raise ValueError(f"unknown role in counts: {role}")
        if k < 0:
            raise ValueError(f"negative head-count for {role}: {k}")
    rng = np.random.default_rng(seed)
    workers, wid = [], 0
    for role, k in counts.items():
        core = schema.CORE_SKILLS[role]
        certifiable = schema.CERTIFIABLE_SKILLS[role]
        for _ in range(k):
            skills = list(core)
            for node in certifiable:
                if rng.random() < cert_rate:          # this individual is certified here
                    skills.append(node)
            elig = [PIDX[n] for n in skills]
            eta = trainee_eta if rng.random() < trainee_rate else 1.0
            workers.append(dict(id=wid, role=role, elig=elig,
                                mobile=len(elig) > 1, eta=eta))
            wid += 1
    return workers


def establishment_from_scenario(scn) -> list[dict]:
    """Build the establishment using the scenario's certification settings, so
    per-worker heterogeneity flows through the whole pipeline (not just the sweep)."""
    return make_establishment(scn["counts"],
                              cert_rate=scn.get("cert_rate", 1.0),
                              trainee_rate=scn.get("trainee_rate", 0.0),
                              trainee_eta=scn.get("trainee_eta", 0.6),
                              seed=scn.get("seed", 0))


def default_roster_params() -> dict:
    return {
        "c_shift": {"Doctor": 3, "Nurse": 2, "LabTech": 2, "Pharmacist": 2,
                    "Cashier": 1, "Clerk": 1},
        "c_move": 0.25, "M_xi": 100.0, "F_cap": 30, "Mmax": 15,
        "w_ward_round": 20,          # ward-round shortfall, in units of xi_unit.  At 20 a
                                     # missed ward doctor-hour costs 2 server-hours of
                                     # coverage, so rounds are protected under scarcity.
                                     # Lowering it lets the optimiser trade rounds for
                                     # clinic coverage: 8 roughly triples the measured
                                     # redeployment gain but leaves rounds short.  The
                                     # value is a POLICY choice, so it is exposed here.
        "w_min_consult": 30,         # min-Consulting shortfall, same units
        "free_planned_moves": True,   # a shift may be planned as SLOTS across any
                                      # eligible station, driven by hourly demand
        "min_consult_doctors": 1,
        "max_ward_doctors_offround": 0,   # doctors at Ward OUTSIDE the round window.
                                          # 0 = a physician attends Ward ONLY for rounds and
                                          # is otherwise in clinic; Ward's ongoing demand is
                                          # covered by nurses and ward staff.  Set to 1 if a
                                          # doctor must remain on the ward between rounds.   # rooms that MUST stay open during ward rounds
        "cfix": {"Records": 6, "VitalCheck": 12, "Consulting": 24, "Lab": 8,
                 "LabResults": 6, "Payment": 6, "Pharmacy": 6, "Ward": 8},
        "time_limit_s": 300.0,
        "num_workers": 8,             # CP-SAT search threads (logged by the benchmark)
    }


def make_roster_params(**ov) -> dict:
    """Merge overrides onto the full defaults.  Nested dicts (cfix, c_shift) are
    DEEP-merged, so make_roster_params(cfix={'Ward': 10}) changes only that node
    and keeps the rest (review 19), rather than replacing the whole dict."""
    p = default_roster_params()
    for k, v in ov.items():
        if isinstance(v, dict) and isinstance(p.get(k), dict):
            merged = dict(p[k]); merged.update(v); p[k] = merged
        else:
            p[k] = v
    return p


def default_monthly_params() -> dict:
    return dict(max_blocks=2, c_slack=200, time_limit_s=90.0, horizon=D_DEFAULT,
                num_workers=8,      # CP-SAT search threads (logged by the benchmark)
                # Month boundary:
                #   "closed"  : no night block may spill past the horizon (old rule;
                #               leaves the last nights uncoverable).
                #   "rolling" : a block may start on ANY day; nights and recovery days
                #               past the horizon carry out to the next month, and the
                #               previous month's spill-over (carry_in) is honoured.
                boundary="closed",
                carry_in=None)      # from a previous month's result["carry_out"]


# ----------------------------------------------------------------------------
# reproducible solver settings
# ----------------------------------------------------------------------------
# DETERMINISTIC = True makes every CP-SAT solve give the same answer on every run
# and every machine (same OR-Tools version):
#   * interleave_search + share_binary_clauses=False: deterministic parallel search
#     (the OR-Tools developers' recommended setting; slower than the default);
#   * a fixed number of workers, SOLVER_WORKERS, whatever the machine;
#   * the time limit is applied as a DETERMINISTIC time limit (a count of solver
#     work), so the stopping point does not depend on the speed of the computer;
#   * a fixed random seed.
# A wall-clock safety cap (WALL_CAP_FACTOR x the limit) stops a pathological
# solve; if it ever binds, the solve is flagged in the output (wall_cap_hit).
# Set the environment variable THESIS_DETERMINISTIC=0 to restore the old,
# faster, non-reproducible behaviour.
import os as _os
DETERMINISTIC = _os.environ.get("THESIS_DETERMINISTIC", "1") != "0"
SOLVER_WORKERS = 8
SOLVER_SEED = 1
WALL_CAP_FACTOR = 30.0


def configure_solver(solver, limit, workers=None):
    """Apply the reproducible (or the legacy) CP-SAT settings to `solver`.

    limit   : the time limit of the experiment, in seconds (legacy mode) or in
              deterministic time units (deterministic mode).
    workers : ignored in deterministic mode (SOLVER_WORKERS is always used, so
              the answer does not depend on the machine's core count).
    """
    p = solver.parameters
    p.random_seed = SOLVER_SEED
    if DETERMINISTIC:
        p.num_workers = SOLVER_WORKERS
        p.interleave_search = True
        p.share_binary_clauses = False
        p.max_deterministic_time = float(limit)
        p.max_time_in_seconds = max(60.0, WALL_CAP_FACTOR * float(limit))
    else:
        p.num_workers = int(workers or SOLVER_WORKERS)
        p.max_time_in_seconds = float(limit)
    return solver


def wall_cap_hit(solver, limit):
    """True if the wall-clock safety cap, not the deterministic limit, stopped the solve."""
    return DETERMINISTIC and solver.WallTime() >= 0.99 * max(60.0, WALL_CAP_FACTOR * float(limit))


def make_monthly_params(**ov) -> dict:
    p = default_monthly_params()
    p.update(ov)
    return p


# productivity of one worker (role) at a node, scaled to an integer (tenths) so
# CP-SAT can use it: a doctor at Consulting = 10, an assisting nurse = 5 (schema PRODUCTIVITY 0.5).
def _q10(role, node_idx) -> int:
    return int(round(10 * schema.prod(role, POOL_NAMES[node_idx])))


# per-WORKER version: role productivity x this individual's eta (trainees < 1).
def _q10w(worker, node_idx) -> int:
    return int(round(10 * schema.prod(worker["role"], POOL_NAMES[node_idx])
                     * worker.get("eta", 1.0)))


# ---------------------------------------------------------------------------
# demand -> shift requirements (scenario-driven, review point)
# ---------------------------------------------------------------------------
def shift_requirements(scn=None, daily_volume=None):
    """Peak per-node and per-shift requirements from the queue planner.
    Pass a scenario (preferred) so peakedness / p_ready / W_bar all flow in."""
    if scn is not None:
        import scenario as sc
        pr = sc.planner_params(scn)
        c_req = qp.staffing_table(pr, W_bar=scn["W_bar"])["c_req"]
    else:
        c_req = qp.staffing_table(qp.make_params(daily_volume=(110.0 if daily_volume is None else daily_volume)))["c_req"]
    reqn, reqtot = {}, {}
    for s in SHIFTS:
        hrs = SHIFT_HOURS[s]
        for n in range(NP):
            reqn[n, s] = int(max(c_req[n, h] for h in hrs))
        reqtot[s] = int(max(sum(c_req[n, h] for n in range(NP)) for h in hrs))
    return reqn, reqtot


# ===========================================================================
# DAILY ENGINE  --  hour-by-hour placement + redeployment for one day
# ===========================================================================
def solve_day(c_req, workers, rp=None, fix_roster=None, fix_shifts=None,
              no_float=False, unavail=None, ward_rounds=None, tiebreak=None,
              anchor=None):
    """tiebreak (optional, used by E2): dict with
         bound      -- an optimal objective value of this same model;
         true_tenths-- {(w, n): productivity in tenths} to score plans with;
         sense      -- "min" or "max".
    The model then keeps only plans whose objective is <= bound (that is, the
    optimal plans) and, among them, minimises or maximises the TRUE shortfall in
    tenths of a server-hour. This gives the best and worst true outcome over all
    optimal plans, independent of which one the solver happens to return.

    anchor (optional, used by Paper 2): worker_nodes of a committed plan,
    {w: {h: n}}.  Every present worker-hour placed at a different station than
    in that plan costs rp["c_dev"] (default 0.1, i.e. 10 per worker-hour against
    10,000 per server-hour of shortfall), so among plans of (nearly) equal
    coverage the one closest to the published plan is chosen and the number of
    changes it needs is meaningful."""
    rp = make_roster_params(**(rp or {}))
    unavail = set(unavail or ())            # {(w,h)}: worker gone mid-shift at hour h
    M = cp_model.CpModel()
    W = len(workers)

    y, f, o, z, x, m, xi = {}, {}, {}, {}, {}, {}, {}
    for w in range(W):
        o[w] = M.NewBoolVar(f"o_{w}")
        for s in SHIFTS:
            y[w, s] = M.NewBoolVar(f"y_{w}_{s}")
            f[w, s] = M.NewBoolVar(f"f_{w}_{s}")
            if not workers[w]["mobile"]:
                M.Add(f[w, s] == 0)
            for n in workers[w]["elig"]:
                z[w, n, s] = M.NewBoolVar(f"z_{w}_{n}_{s}")
        for h in OP_HOURS:
            m[w, h] = M.NewBoolVar(f"m_{w}_{h}")
            for n in workers[w]["elig"]:
                x[w, n, h] = M.NewBoolVar(f"x_{w}_{n}_{h}")
    for n in range(NP):
        for h in OP_HOURS:
            xi[n, h] = M.NewIntVar(0, 500, f"xi_{n}_{h}")     # shortfall in TENTHS of a server

    if fix_roster is not None:                                # recourse: pin the roster
        for w in range(W):
            M.Add(o[w] == fix_roster["o"][w])
            for s in SHIFTS:
                M.Add(y[w, s] == fix_roster["y"][w, s])
                M.Add(f[w, s] == fix_roster["f"][w, s])
                for n in workers[w]["elig"]:
                    M.Add(z[w, n, s] == fix_roster["z"][w, n, s])

    if fix_shifts is not None:                                # pin SHIFT only (nodes free)
        # NOTE: a worker absent from fix_shifts (or mapped to None) is forced OFF.
        for w in range(W):
            fs = fix_shifts.get(w)
            if fs is None:
                M.Add(o[w] == 1)
            else:
                M.Add(y[w, fs] == 1)

    if no_float:                                              # static baseline: no floating
        for w in range(W):
            for s in SHIFTS:
                M.Add(f[w, s] == 0)

    # float rights require actually working that shift (review 44.1 fix)
    for w in range(W):
        for s in SHIFTS:
            M.Add(f[w, s] <= y[w, s])

    for w in range(W):                                        # one shift or off
        M.Add(sum(y[w, s] for s in SHIFTS) + o[w] == 1)
    for w in range(W):                                        # placed every hour on shift
        for h in OP_HOURS:                                    #   (unless gone mid-shift)
            if (w, h) in unavail:
                M.Add(sum(x[w, n, h] for n in workers[w]["elig"]) == 0)
            else:
                M.Add(sum(x[w, n, h] for n in workers[w]["elig"]) == y[w, HOUR_SHIFT[h]])
    for w in range(W):                                        # exactly one base node per shift
        for s in SHIFTS:
            M.Add(sum(z[w, n, s] for n in workers[w]["elig"]) == y[w, s])
    # PLANNED hourly placement.  A shift is a sequence of SLOTS: within one shift a
    # worker may be planned across any station they are ELIGIBLE for, following the
    # hour-by-hour demand -- e.g. a nurse two hours on the ward, then vital-check
    # when the morning rush arrives, then assisting in clinic.  Churn is controlled
    # by the per-hour move cap Mmax and the move cost c_move, not by pinning people
    # to a single station.  Set rp["free_planned_moves"]=False to restore the older
    # behaviour, where only float-granted staff could leave their base node.
    if not rp.get("free_planned_moves", True):
        for w in range(W):
            for h in OP_HOURS:
                s = HOUR_SHIFT[h]
                for n in workers[w]["elig"]:
                    M.Add(x[w, n, h] <= z[w, n, s] + f[w, s])
    anchored = not rp.get("free_planned_moves", True)
    if anchored:
        for s in SHIFTS:                                      # float cap
            M.Add(sum(f[w, s] for w in range(W)) <= rp["F_cap"])
    else:
        # Slot variant: movement is governed by Mmax and c_move alone, so float
        # rights have no operational meaning. Fix them to zero so that neither the
        # cap F nor the float reward affects the plan or its objective (audit C3).
        for w in range(W):
            for s in SHIFTS:
                M.Add(f[w, s] == 0)
    for w in range(W):                                        # count a move, but not across an absence edge
        for h in OP_HOURS:
            same_shift = h - 1 in OP_HOURS and HOUR_SHIFT[h - 1] == HOUR_SHIFT[h]
            avail_both = (w, h) not in unavail and (w, h - 1) not in unavail
            if same_shift and avail_both:
                for n in workers[w]["elig"]:
                    M.Add(m[w, h] >= x[w, n, h] - x[w, n, h - 1])
                    M.Add(m[w, h] >= x[w, n, h - 1] - x[w, n, h])
                if not rp.get("free_planned_moves", True):
                    M.Add(m[w, h] <= f[w, HOUR_SHIFT[h]])
            else:
                M.Add(m[w, h] == 0)
    for h in OP_HOURS:                                        # move budget per hour
        M.Add(sum(m[w, h] for w in range(W)) <= rp["Mmax"])
    for n in range(NP):                                       # physical capacity (bodies)
        elig_w = [w for w in range(W) if n in workers[w]["elig"]]
        for h in OP_HOURS:
            M.Add(sum(x[w, n, h] for w in elig_w) <= rp["cfix"][POOL_NAMES[n]])

    # PRODUCTIVITY-WEIGHTED COVERAGE (review 44.2 / point 5).
    # Effective capacity, not bodies: an assisting nurse contributes q<1, so it
    # takes more than one nurse to replace one doctor.  Everything is in tenths.
    for n in range(NP):
        elig_w = [w for w in range(W) if n in workers[w]["elig"]]
        for h in OP_HOURS:
            need10 = int(np.ceil(10 * c_req[n, h] - 1e-9))
            M.Add(sum(_q10w(workers[w], n) * x[w, n, h] for w in elig_w)
                  + xi[n, h] >= need10)

    # Consulting supervision: assisting NON-doctors (nurses + ward-staff nurses)
    # capped at RATIO per doctor actually present (bodies).
    CONS = PIDX["Consulting"]
    ratio = schema.CONSULT_SUPERVISION_RATIO
    doc_w = [w for w in range(W) if workers[w]["role"] == "Doctor" and CONS in workers[w]["elig"]]
    asst_w = [w for w in range(W)
              if workers[w]["role"] == "Nurse" and CONS in workers[w]["elig"]]
    for h in OP_HOURS:
        M.Add(sum(x[w, CONS, h] for w in asst_w) <= ratio * sum(x[w, CONS, h] for w in doc_w))

    # MINIMUM CONSULTING PRESENCE: some consulting rooms must keep running even
    # while doctors are pulled to Ward rounds -- so Consulting never fully closes;
    # the shortfall in capacity shows up as a growing queue (Phase 3), not a shut
    # department.  Soft: on a genuinely doctor-scarce day this degrades (and the
    # queue waits) rather than forcing the whole day infeasible, which would hide
    # exactly the queue-building behaviour we want to observe.
    # WARD ROUNDS ARE TIME-BOXED.  Ward has its own patient demand all day, but a
    # ward ROUND is a duty confined to its window: outside that window a physician
    # belongs back at Consulting.  Without this the optimiser leaves doctors parked
    # at Ward whenever Consulting happens to be covered (moving costs a little and
    # gains nothing), which produces schedules no clinician would recognise.
    # Outside the round window the number of DOCTORS at Ward is capped; nurses and
    # ward staff continue to cover Ward's ongoing demand.
    WARD = PIDX["Ward"]
    wr_hours_set = set(ward_rounds[0]) if ward_rounds else set()
    max_ward_doc = int(rp.get("max_ward_doctors_offround", 0))
    if doc_w:
        for h in OP_HOURS:
            if h not in wr_hours_set:
                M.Add(sum(x[w, WARD, h] for w in doc_w) <= max_ward_doc)

    min_consult_doc = int(rp.get("min_consult_doctors", 1))
    mc_pen = 0
    mc_slacks = {}
    if min_consult_doc > 0 and doc_w:
        for h in OP_HOURS:
            sl = M.NewIntVar(0, min_consult_doc, f"mc_{h}")
            M.Add(sum(x[w, CONS, h] for w in doc_w) + sl >= min_consult_doc)
            mc_pen += sl
            mc_slacks[h] = sl

    # WARD ROUNDS (review 6): during the morning round window at least `load`
    # DOCTORS should be at the Ward.  Soft (heavily penalised) so a rounds doctor
    # falling absent degrades rounds rather than making the whole day infeasible.
    wr_pen = 0
    wr_slacks = {}
    if ward_rounds:
        wr_hours, wr_load = ward_rounds
        WARD = PIDX["Ward"]
        ward_docs = [w for w in range(W) if workers[w]["role"] == "Doctor" and WARD in workers[w]["elig"]]
        for h in wr_hours:
            if h in OP_HOURS:
                # slack up to the full ward load so a doctor-scarce morning
                # degrades gracefully -- ward rounds go under-met, the queue builds
                # -- rather than making the whole day infeasible.
                sl = M.NewIntVar(0, int(wr_load), f"wr_{h}")
                M.Add(sum(x[w, WARD, h] for w in ward_docs) + sl >= int(wr_load))
                wr_pen += sl
                wr_slacks[h] = sl

    shift_cost = sum(rp["c_shift"][workers[w]["role"]] * y[w, s] for w in range(W) for s in SHIFTS)
    move_cost = sum(m[w, h] for w in range(W) for h in OP_HOURS)
    short_cost = sum(xi[n, h] for n in range(NP) for h in OP_HOURS)   # tenths
    float_grant = (sum(f[w, s] for w in range(W) for s in SHIFTS) if anchored else 0)
    dev_cost = 0
    if anchor is not None:
        # Warm start: hint the committed placement of every present worker.  The
        # committed plan, less the absent worker-hours, is close to feasible for
        # the re-plan, so the hint lets the solver start from (and repair) the
        # static plan instead of searching from scratch.  Hints do not change the
        # model, and the search stays deterministic.
        for w, hrs in anchor.items():
            for h, n0 in hrs.items():
                if (w, h) in unavail or h not in OP_HOURS:
                    continue
                for n in workers[w]["elig"]:
                    if (w, n, h) in x:
                        M.AddHint(x[w, n, h], 1 if n == n0 else 0)
        for w, hrs in anchor.items():
            for h, n0 in hrs.items():
                if (w, h) in unavail or n0 not in workers[w]["elig"] or h not in OP_HOURS:
                    continue
                dev_cost += y[w, HOUR_SHIFT[h]] - x[w, n0, h]
    # Penalty arithmetic (stated exactly): xi is measured in TENTHS of a server,
    # so at the default M_xi=100 one TENTH-server-hour of shortfall costs 1,000 and
    # one WHOLE server-hour costs 10,000.  Ward-round and minimum-Consulting slacks
    # are counted in whole doctor-hours, priced here at 20,000 and 30,000 each.
    # These weights make violating an operational target EXPENSIVE relative to
    # coverage shortfall -- they do NOT guarantee violation occurs only when no
    # feasible alternative exists; enough simultaneous coverage losses can still
    # make paying the slack cheaper.  The targets stay SOFT (Reading A: a genuinely
    # doctor-scarce day degrades and the queue builds rather than the solve failing),
    # and every violation is reported (ward_round_shortfall, min_consult_shortfall)
    # as an operational failure.
    xi_unit = int(10 * rp["M_xi"])                    # cost per tenth-server shortfall
    # Ward-round and minimum-Consulting targets are counted in WHOLE doctor-hours,
    # coverage shortfall in TENTHS of a server, so one whole server-hour of unmet
    # coverage costs 10 * xi_unit.  These multipliers are set from rp so the balance
    # between "keep the round" and "clear the clinic queue" is an explicit modelling
    # choice rather than a buried constant.
    wr_unit = int(rp.get("w_ward_round", 8)) * xi_unit
    mc_unit = int(rp.get("w_min_consult", 12)) * xi_unit
    objective = (100 * shift_cost + int(100 * rp["c_move"]) * move_cost
                 + xi_unit * short_cost + wr_unit * wr_pen
                 + mc_unit * mc_pen - 1 * float_grant
                 + int(round(100 * rp.get("c_dev", 0.1))) * dev_cost)
    true_short = None
    if tiebreak is None:
        M.Minimize(objective)
    else:
        M.Add(objective <= int(round(tiebreak["bound"])))
        tt = tiebreak["true_tenths"]
        parts = []
        for n in range(NP):
            for h in OP_HOURS:
                need = int(round(10 * c_req[n][h]))
                if need <= 0:
                    continue
                cover = sum(tt.get((w, n), 0) * x[w, n, h]
                            for w in range(W) if n in workers[w]["elig"])
                t = M.NewIntVar(0, need, f"true_short_{n}_{h}")
                M.AddMaxEquality(t, [0, need - cover])
                parts.append(t)
        true_short = sum(parts)
        if tiebreak.get("sense", "min") == "max":
            M.Maximize(true_short)
        else:
            M.Minimize(true_short)

    solver = cp_model.CpSolver()
    # reproducible settings (see configure_solver): deterministic parallel search,
    # fixed workers and seed, deterministic time limit.
    configure_solver(solver, rp["time_limit_s"], rp.get("num_workers", 8))
    status = solver.Solve(M)
    out = _extract_day(solver, status, workers, x, y, z, f, o, m, xi, c_req, wr_slacks, mc_slacks)
    out["wall_cap_hit"] = wall_cap_hit(solver, rp["time_limit_s"])
    if tiebreak is not None:
        feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
        out["true_short_tenths"] = solver.ObjectiveValue() if feasible else None
        out["true_short_bound_tenths"] = solver.BestObjectiveBound() if feasible else None
    return out


def _extract_day(solver, status, workers, x, y, z, f, o, m, xi, c_req, wr_slacks=None, mc_slacks=None):
    feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    out = dict(status=solver.StatusName(status), feasible=feasible,
               objective=solver.ObjectiveValue() if feasible else None,
               best_bound=solver.BestObjectiveBound() if feasible else None,
               solve_time=solver.WallTime())
    if not feasible:
        out.update(ward_round_shortfall=None, ward_round_target_met=False,
                   operationally_feasible=False, total_shortfall=None)
        return out
    W = len(workers)
    assign = np.zeros((NP, 24), int)             # bodies at node/hour
    assign_eff = np.zeros((NP, 24))              # effective (productivity-weighted) servers
    shortfall = np.zeros((NP, 24))               # servers short at node/hour (review 30)
    moves, worker_nodes = [], {}
    for w in range(W):
        wn = {}
        for h in OP_HOURS:
            for n in workers[w]["elig"]:
                if solver.Value(x[w, n, h]):
                    assign[n, h] += 1
                    assign_eff[n, h] += _q10w(workers[w], n) / 10.0
                    wn[h] = n
            if solver.Value(m[w, h]):
                moves.append((w, h, workers[w]["role"]))
        if wn:
            worker_nodes[w] = wn
    for n in range(NP):
        for h in OP_HOURS:
            shortfall[n, h] = solver.Value(xi[n, h]) / 10.0
    roster = dict(
        o={w: solver.Value(o[w]) for w in range(W)},
        y={(w, s): solver.Value(y[w, s]) for w in range(W) for s in SHIFTS},
        f={(w, s): solver.Value(f[w, s]) for w in range(W) for s in SHIFTS},
        z={(w, n, s): solver.Value(z[w, n, s])
           for w in range(W) for s in SHIFTS for n in workers[w]["elig"]})
    total_short = float(shortfall.sum())
    wr_short = 0
    if wr_slacks:
        wr_short = int(sum(solver.Value(sl) for sl in wr_slacks.values()))
    mc_short = 0
    if mc_slacks:
        mc_short = int(sum(solver.Value(sl) for sl in mc_slacks.values()))
    out.update(assign=assign, assign_eff=assign_eff, shortfall=shortfall,
               moves=moves, redeployments=len(moves), worker_nodes=worker_nodes,
               total_shortfall=total_short,
               ward_round_shortfall=wr_short,             # doctor-hours short of rounds
               ward_round_target_met=bool(wr_short == 0),
               min_consult_shortfall=mc_short,            # doctor-hours Consulting fell below floor
               min_consult_target_met=bool(mc_short == 0),
               operationally_feasible=bool(feasible and total_short < 1e-6
                                           and wr_short == 0 and mc_short == 0),
               workers_used=sum(1 for w in range(W) for s in SHIFTS if solver.Value(y[w, s])),
               floaters=sum(1 for w in range(W) for s in SHIFTS if solver.Value(f[w, s])),
               roster=roster, c_req=c_req)
    return out


def base_placement(roster_dict, workers):
    """Committed base node (and shift) per WORKING worker, read from z.  This is
    the committed BASE placement.  NOTE: the preferred STATIC policy now freezes the
    committed HOURLY plan (see static_plan_coverage), not just these base nodes; this
    helper remains for the crude base-only baseline and for reporting.  Used in
    BOTH the shortfall domain and the queue domain, so 'static' means one thing."""
    base = {}
    for w in range(len(workers)):
        for s in SHIFTS:
            for n in workers[w]["elig"]:
                if roster_dict["z"].get((w, n, s)) == 1:
                    base[w] = (n, s)
    return base


def static_effective_coverage(roster_dict, workers, unavail=None):
    """Effective servers (q x eta, per worker) held at each node/hour if everyone
    stays at their committed base all shift, minus mid/whole-day absences.
    NOTE: this is the CRUDE static baseline (base station only, no hourly plan).
    Prefer static_plan_coverage, which follows the committed mean-day HOURLY plan
    (including routine ward rounds) but makes no reaction to realised demand."""
    unavail = set(unavail or ())
    cov = np.zeros((NP, 24))
    for w, (n, s) in base_placement(roster_dict, workers).items():
        for h in SHIFT_HOURS[s]:
            if (w, h) not in unavail:
                cov[n, h] += _q10w(workers[w], n) / 10.0
    return cov


def static_plan_coverage(worker_nodes, workers, unavail=None):
    """STATIC baseline (Reading B): freeze the committed mean-day HOURLY plan and
    make NO change in response to realised demand.  worker_nodes[w][h] is the node
    worker w was placed at in hour h by the mean-day solve, so this preserves the
    planned schedule INCLUDING routine ward-round hours -- unlike the base-only
    version, which discards them.  Absent worker-hours are removed.  This is the
    fair 'do nothing adaptive' comparator for the redeployment policy."""
    unavail = set(unavail or ())
    cov = np.zeros((NP, 24))
    for w, plan in worker_nodes.items():
        for h, n in plan.items():
            if (w, h) not in unavail:
                cov[n, h] += _q10w(workers[w], n) / 10.0
    return cov


# ===========================================================================
# MONTHLY MASTER  --  28-day shift pattern with HONEST node coverage
# ===========================================================================
CARRY_DAYS = 6      # a block reaches at most 6 days past its start (3 nights + 3 off)


def build_monthly(workers, reqn, reqtot, mp=None):
    mp = make_monthly_params(**(mp or {}))
    D = mp["horizon"]
    rolling = mp.get("boundary", "closed") == "rolling"
    carry = mp.get("carry_in") if rolling else None
    M = cp_model.CpModel()
    Wn = len(workers)
    elig_w = {n: [w for w in range(Wn) if n in workers[w]["elig"]] for n in range(NP)}

    y, o, q, z = {}, {}, {}, {}
    for w in range(Wn):
        for d in range(D):
            o[w, d] = M.NewBoolVar(f"o_{w}_{d}")
            q[w, d] = M.NewBoolVar(f"q_{w}_{d}")
            # a night block occupies d..d+3 and needs 3 recovery days d+4..d+6.
            # closed boundary: forbid blocks whose recovery falls outside the horizon.
            # rolling boundary: allow them; the overflow carries out to next month.
            if not rolling and d > D - 7:
                M.Add(q[w, d] == 0)
            for s in SHIFTS:
                y[w, d, s] = M.NewBoolVar(f"y_{w}_{d}_{s}")
                # BASE-NODE ASSIGNMENT: which node this worker is based at, this
                # shift.  This is what stops one multi-skilled worker from being
                # counted at several nodes at once (the monthly double-count bug).
                for n in workers[w]["elig"]:
                    z[w, d, n, s] = M.NewBoolVar(f"z_{w}_{d}_{n}_{s}")

    node_slack, body_slack = {}, {}
    for d in range(D):
        for s in SHIFTS:
            body_slack[d, s] = M.NewIntVar(0, 1000, f"bsl_{d}_{s}")   # bodies short
            for n in range(NP):
                node_slack[n, d, s] = M.NewIntVar(0, 10000, f"nsl_{n}_{d}_{s}")  # TENTHS of a server

    # Previous-month status on days -6..-1 (rolling boundary only): constants.
    #   Q(w, d) = 1 if a block started on day d; O(w, d) = 1 if off on day d.
    def Q(w, d):
        if d >= 0:
            return q[w, d] if d < D else 0
        if carry is None:
            return 0
        return int(carry[w]["q"][d + CARRY_DAYS])

    def O(w, d):
        if d >= 0:
            return o[w, d]
        return int(carry[w]["o"][d + CARRY_DAYS])

    first = -CARRY_DAYS if carry is not None else 0     # earliest day with known status
    for w in range(Wn):
        for d in range(D):
            M.Add(sum(y[w, d, s] for s in SHIFTS) + o[w, d] == 1)
            # nights only inside blocks; includes the tail of a block carried in
            M.Add(y[w, d, "N"] == sum(Q(w, d - k) for k in range(4) if d - k >= first))
            # each worked shift => based at exactly one eligible node (no double-count)
            for s in SHIFTS:
                M.Add(sum(z[w, d, n, s] for n in workers[w]["elig"]) == y[w, d, s])
        # recovery days after every block start, including carried-in starts
        for d in range(first, D):
            for k in (4, 5, 6):
                if 0 <= d + k < D:
                    M.Add(o[w, d + k] >= Q(w, d))
        # at most one block start in any 7-day window (windows may cross the start)
        for d in range(first, D):
            terms = [Q(w, d + k) for k in range(7) if d + k < D]
            if any(not isinstance(t, int) for t in terms):
                M.Add(sum(terms) <= 1)
        # at least one day off in every 7 consecutive days (windows may cross the start)
        for d in range(first, D - 6):
            terms = [O(w, d + k) for k in range(7)]
            if any(not isinstance(t, int) for t in terms):
                M.Add(sum(terms) >= 1)
        # rolling: windows that cross the END of the month. Days past the horizon
        # are not decided here, but nights a block carries out are already forced,
        # so they cannot supply the rest day. A day past the horizon counts as a
        # possible rest day unless a block of this month forces it to be a night.
        if rolling:
            for d in range(max(first, D - 6), D):
                inside = [O(w, d + k) for k in range(7) if d + k < D]
                outside = []
                for e in range(D, d + 7):
                    night_forced = sum(q[w, b] for b in range(max(0, e - 3), D) if 0 <= e - b <= 3)
                    outside.append(1 - night_forced)
                M.Add(sum(inside) + sum(outside) >= 1)
        # off-day entitlement: 4 base days + 2 per block STARTED this month.
        # rolling: recovery days of this month's blocks that fall next month are
        # subtracted (taken there); carried-in recovery days that fall in this month
        # are added (granted last month).
        r_out = sum(sum(1 for k in (4, 5, 6) if d + k >= D) * q[w, d] for d in range(D))
        r_in = (sum(sum(1 for k in (4, 5, 6) if 0 <= d + k < D) * Q(w, d)
                    for d in range(-CARRY_DAYS, 0)) if carry is not None else 0)
        M.Add(sum(o[w, d] for d in range(D))
              == 4 + 2 * sum(q[w, d] for d in range(D)) - r_out + r_in)
        M.Add(sum(q[w, d] for d in range(D)) <= mp["max_blocks"])

    CONS = PIDX["Consulting"]
    WARD = PIDX["Ward"]
    ratio = schema.CONSULT_SUPERVISION_RATIO
    _rp = make_roster_params()
    CAP = _rp["cfix"]
    WARD_OFF = _rp["max_ward_doctors_offround"]
    for d in range(D):
        for s in SHIFTS:
            # total bodies on shift (soft) -- a coarse sanity floor
            M.Add(sum(y[w, d, s] for w in range(Wn)) + body_slack[d, s] >= reqtot[s])
            # HONEST, PRODUCTIVITY-WEIGHTED per-node coverage (tenths): each worker
            # counted at ONE node via z, and weighted by q so an assisting nurse
            # is not a whole doctor (matches the daily engine).
            for n in range(NP):
                M.Add(sum(_q10w(workers[w], n) * z[w, d, n, s] for w in elig_w[n])
                      + node_slack[n, d, s] >= int(np.ceil(10 * reqn[n, s])))
            # Consulting supervision at the base-node level (as in the daily engine)
            doc = [w for w in elig_w[CONS] if workers[w]["role"] == "Doctor"]
            asst = [w for w in elig_w[CONS] if workers[w]["role"] == "Nurse"]
            M.Add(sum(z[w, d, CONS, s] for w in asst) <= ratio * sum(z[w, d, CONS, s] for w in doc))
            # PLACEABILITY: the base placement must itself be a valid hourly placement,
            # so the daily plan always has at least one feasible solution.
            #  - every node holds at most cfix workers;
            #  - outside the round window doctors may not stay on the Ward, so in the
            #    afternoon and night no doctor is based there, and in the morning the
            #    Ward-based doctors must also fit into Consulting when rounds end.
            for n in range(NP):
                M.Add(sum(z[w, d, n, s] for w in elig_w[n]) <= CAP[POOL_NAMES[n]])
            ward_doc = [w for w in elig_w[WARD] if workers[w]["role"] == "Doctor"]
            if s == "M":
                M.Add(sum(z[w, d, CONS, s] for w in elig_w[CONS])
                      + sum(z[w, d, WARD, s] for w in ward_doc) <= CAP[POOL_NAMES[CONS]])
            else:
                M.Add(sum(z[w, d, WARD, s] for w in ward_doc) <= WARD_OFF)

    cost = sum(SHIFT_LEN[s] * y[w, d, s] for w in range(Wn) for d in range(D) for s in SHIFTS)
    nslk = sum(node_slack[n, d, s] for n in range(NP) for d in range(D) for s in SHIFTS)
    bslk = sum(body_slack[d, s] for d in range(D) for s in SHIFTS)
    M.Minimize(cost + mp["c_slack"] * (nslk + bslk))

    solver = cp_model.CpSolver()
    configure_solver(solver, mp["time_limit_s"], mp.get("num_workers", 8))
    status = solver.Solve(M)
    out = _extract_monthly(solver, status, workers, y, o, q, node_slack, body_slack, D, z=z)
    out["wall_cap_hit"] = wall_cap_hit(solver, mp["time_limit_s"])
    return out


def _extract_monthly(solver, status, workers, y, o, q, node_slack, body_slack, D, z=None):
    feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    out = dict(status=solver.StatusName(status), feasible=feasible,
               objective=solver.ObjectiveValue() if feasible else None,
               best_bound=solver.BestObjectiveBound() if feasible else None,
               solve_time=solver.WallTime(), horizon=D)
    if feasible and out["objective"] not in (None, 0):
        out["gap"] = abs(out["objective"] - out["best_bound"]) / max(1e-9, abs(out["objective"]))
    if not feasible:
        return out
    Wn = len(workers)
    # spill-over into the next month: last CARRY_DAYS days of block starts and off days
    out["carry_out"] = {w: dict(q=[int(solver.Value(q[w, d])) for d in range(D - CARRY_DAYS, D)],
                                o=[int(solver.Value(o[w, d])) for d in range(D - CARRY_DAYS, D)])
                        for w in range(Wn)}
    pattern, hours, blocks = {}, {}, {}
    for w in range(Wn):
        row, h = "", 0
        for d in range(D):
            if solver.Value(o[w, d]):
                row += "-"
            elif solver.Value(y[w, d, "N"]):
                row += "N"; h += 12
            elif solver.Value(y[w, d, "M"]):
                row += "M"; h += 6
            else:
                row += "A"; h += 6
        pattern[w], hours[w] = row, h
        blocks[w] = sum(solver.Value(q[w, d]) for d in range(D))
    # BOTH slack types reported separately (review: tot_slack was dropped before).
    # node_slack is in TENTHS of an effective server -> convert to servers.
    node_slack_total = sum(solver.Value(node_slack[n, d, s])
                           for n in range(NP) for d in range(D) for s in SHIFTS) / 10.0
    body_slack_total = int(sum(solver.Value(body_slack[d, s])
                               for d in range(D) for s in SHIFTS))
    # base node of every worked shift (the node the master counts the worker at)
    base_node = {}
    for w in (range(Wn) if z is not None else []):
        for d in range(D):
            for s_ in SHIFTS:
                for n in workers[w]["elig"]:
                    if solver.Value(z[w, d, n, s_]):
                        base_node[w, d] = (n, s_)
    out.update(base_node=base_node)
    out.update(pattern=pattern, hours=hours, blocks=blocks,
               node_slack_total=round(node_slack_total, 1), body_slack_total=body_slack_total,
               total_slack=round(node_slack_total + body_slack_total, 1))
    return out


# backward-compatible alias
build_monthly_roster = build_monthly


# ===========================================================================
# BRIDGE  --  run the daily engine underneath a monthly day (the missing link)
# ===========================================================================
def realise_day(monthly, workers, day, c_req, rp=None, unavail=None, ward_rounds=None):
    """Turn the master schedule for `day` into fix_shifts and solve the day for
    real -- so the daily engine actually runs beneath the monthly plan.
    Forwards ward_rounds so the end-to-end path honours the scenario rule."""
    fix = {}
    for w in range(len(workers)):
        sym = monthly["pattern"][w][day]
        fix[w] = None if sym == "-" else sym
    return solve_day(c_req, workers, rp=rp, fix_shifts=fix, unavail=unavail,
                     ward_rounds=ward_rounds)


def ward_rounds_of(scn):
    """(hours, load) for the enforced ward-round constraint, or None."""
    load = scn.get("ward_round_load", 0)
    return (tuple(scn.get("ward_round_hours", ())), int(load)) if load else None


def build_roster(scn, mp=None, rp=None):
    """End-to-end for one scenario: master schedule + one realised day beneath it.
    NOTE: this convenience wrapper verifies only DAY 0; the orchestrator evaluates
    the full set of realised days.  Ward rounds are forwarded to the daily solve."""
    workers = establishment_from_scenario(scn)
    reqn, reqtot = shift_requirements(scn)
    monthly = build_monthly(workers, reqn, reqtot, mp=mp)
    if not monthly["feasible"]:
        return dict(feasible=False, monthly_feasible=False, monthly=monthly)
    import scenario as sc
    c_req = qp.staffing_table(sc.planner_params(scn), W_bar=scn["W_bar"])["c_req"]
    day0 = realise_day(monthly, workers, 0, c_req, rp=rp, ward_rounds=ward_rounds_of(scn))
    return dict(
        # layered feasibility (review 8): monthly-solved != daily-solved != fully-covered
        monthly_feasible=monthly["feasible"],
        daily_feasible=day0["feasible"],
        operationally_feasible=bool(day0.get("operationally_feasible", False)),
        ward_round_target_met=bool(day0.get("ward_round_target_met", True)),
        feasible=bool(monthly["feasible"] and day0["feasible"]),
        checked_days=[0],
        workers=workers, monthly=monthly, day0=day0)


def main():
    import scenario as sc
    scn = sc.make_scenario()
    workers = establishment_from_scenario(scn)
    reqn, reqtot = shift_requirements(scn)
    print(f"Establishment {len(workers)} (from scenario) | horizon {D_DEFAULT} days")

    monthly = build_monthly(workers, reqn, reqtot,
                            mp=make_monthly_params(time_limit_s=60.0))
    print(f"\n[monthly] status {monthly['status']}")
    if not monthly["feasible"]:
        return
    print(f"[monthly] node-slack {monthly['node_slack_total']} | "
          f"body-slack {monthly['body_slack_total']} "
          f"(both reported now -- 0/0 = every shift peak coverable)")
    hrs = np.array([monthly["hours"][w] for w in range(len(workers))])
    print(f"[monthly] hours/worker pinned to {sorted(set(hrs.tolist()))}")

    # the bridge: run the daily engine underneath day 0 (pass ward_rounds so the
    # end-to-end demonstration honours the same rule build_roster uses).
    c_req = qp.staffing_table(sc.planner_params(scn), W_bar=scn["W_bar"])["c_req"]
    day0 = realise_day(monthly, workers, 0, c_req, ward_rounds=ward_rounds_of(scn))
    if not day0.get("feasible"):
        print(f"\n[realise day 0] status {day0['status']} -- day INFEASIBLE; "
              f"nothing further to report for this day.")
        return
    print(f"\n[realise day 0] status {day0['status']} | rostered {day0['workers_used']} "
          f"| shortfall {day0['total_shortfall']:.1f} servers | "
          f"operationally_feasible {day0['operationally_feasible']}")
    CONS = PIDX["Consulting"]
    print(f"[realise day 0] Consulting peak: bodies {int(day0['assign'][CONS].max())}, "
          f"effective {day0['assign_eff'][CONS].max():.1f} servers "
          f"(effective < bodies because assisting nurses count as {schema.prod('Nurse','Consulting')})")

    print("\n--- interpretation ---")
    print("  The 28-day master fixes each worker's shift/day honouring labour rules; node-")
    print("  slack is unmet coverage AT THE PEAK once each worker is pinned to ONE node")
    print("  (so multi-skilled staff are never double-counted). realise_day then runs the")
    print("  daily engine beneath the master to place staff hour-by-hour. 'bodies vs")
    print("  effective' shows the clinical guardrail working: covering a Consulting need")
    print("  takes more assisting nurses than doctors, because each nurse delivers q<1.")


if __name__ == "__main__":
    main()