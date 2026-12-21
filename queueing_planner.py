"""
queueing_planner.py  (v3 - multi-class with priority, functions-only)
===================================================================
PHASE 1 of the Healthcare Scheduling framework: the QUEUEING PLANNER.

Functions-only version: no classes are used. All tunable parameters live
in a plain dict produced by default_params() (override with make_params).

Model content is unchanged from the class-based version:
  * Multi-class flow, each revisit expanded into its own PHASE (acyclic DAG).
  * Long heavy-tailed RETURN loop replaced by an exogenous returner stream
    whose daily volume is fixed by FLOW CONSERVATION.
  * PRIORITY at Consulting (returners high priority); servers sized so the
    LOW-priority class still meets the wait target (anti-starvation).
===================================================================
"""
from __future__ import annotations
import numpy as np

# -------------------------------------------------------------------
# 1.  PHYSICAL NODES (where staff are rostered)
#     Imported from the single source of truth so the planner and the roster
#     can never disagree about node order or service rates.
# -------------------------------------------------------------------
import model_schema as schema
POOL_NAMES = schema.NODES              # ["Records","VitalCheck","Consulting",...,"Ward"]
PIDX = schema.NIDX
NP = schema.NP
MU = dict(schema.MU)

# -------------------------------------------------------------------
# 2.  PHASES  (name, physical node, is_priority_at_consulting)
# -------------------------------------------------------------------
PHASES = [
    ("Records_P",        "Records",    False),
    ("VitalCheck_P",     "VitalCheck", False),
    ("Consult1",         "Consulting", False),   # low priority
    ("Lab_pay",          "Lab",        False),
    ("Pay_lab",          "Payment",    False),
    ("Lab_sample",       "Lab",        False),
    ("LabResults_same",  "LabResults", False),
    ("Consult2_same",    "Consulting", True),    # high priority (same-day returner)
    ("Pharm_pay",        "Pharmacy",   False),
    ("Pay_pharm",        "Payment",    False),
    ("Pharm_collect",    "Pharmacy",   False),
    ("Records_R",        "Records",    False),
    ("VitalCheck_R",     "VitalCheck", False),
    ("LabResults_R",     "LabResults", False),
    ("Consult2_R",       "Consulting", True),    # high priority (cross-day returner)
    ("Ward",             "Ward",       False),
]
PH_NAME = [p[0] for p in PHASES]
PH_NODE = [p[1] for p in PHASES]
PH_PRIO = [p[2] for p in PHASES]
PH = {name: i for i, name in enumerate(PH_NAME)}
NPH = len(PHASES)


# -------------------------------------------------------------------
# 3.  PARAMETERS  (plain dict instead of a class)
# -------------------------------------------------------------------
def default_params() -> dict:
    """Return the baseline parameter dict. Override via make_params(**kw)."""
    return {
        # consult-1 branch (remainder = basic-consult exit)
        "p_lab": 0.30,        # internal lab investigation
        "p_pharm": 0.25,      # straight to pharmacy
        "p_adm1": 0.05,       # direct admission on first consult
        "p_ext": 0.10,        # referred to EXTERNAL lab -> returns later
        # lab branch
        "p_lab_pay": 0.85,    # can afford lab payment
        "p_ready": 0.60,      # results ready SAME day
        # pharmacy branch
        "p_drug_ok": 0.75,    # drug available & affordable
        # consult-2 branch (remainder = exit after basic treatment)
        "p_pharm2": 0.30,
        "p_adm2": 0.15,
        # demand
        "daily_volume": 220.0,  # PRIMARY patients/day
        "peakedness": 1.0,
        # service speed multiplier (1.0 = schema rates); scenario-controlled for LHS
        "mu_scale": 1.0,
        # ---- phase-propagation delay (the fix for same-hour teleporting) ----
        "delay_mode": "convolve",   # "convolve" = sojourn-delayed flow; "none" = legacy
        "slots_per_hour": 4,        # fine grid: 4 -> 15-minute slots
        "pad_hours": 12,            # grid tail so long lags don't destroy late flow
        "wait_lag_h": 1.0 / 6.0,    # MEAN post-service TRANSIT lag between nodes (hours, ~10 min);
                                    # spread across nodes by schema.LAG_WEIGHTS
        "W_bar": 0.5,               # wait-time TARGET that sizes c_req (hours); scenario-controlled
        "lab_turnaround_h": 2.5,    # LAB test turnaround, measured from SAMPLE COLLECTION
                                    # to RESULT AVAILABILITY (~1-4h by test type; the walk,
                                    # payment and sample-taking queues are separate, handled
                                    # by transit lag and the Payment/Lab service times).
                                    # The p_ready fraction gets this same-day dwell; the
                                    # (1-p_ready) multi-day sends the patient home to return.
    }


def make_params(**overrides) -> dict:
    """Baseline params with any keyword overrides applied."""
    pr = default_params()
    unknown = set(overrides) - set(pr)
    if unknown:
        raise KeyError(f"unknown parameter(s): {sorted(unknown)}")
    pr.update(overrides)
    import math
    for k in ("daily_volume", "peakedness", "mu_scale"):
        if not math.isfinite(pr.get(k, 0.0)):
            raise ValueError(f"{k} must be finite")
    if pr["daily_volume"] < 0:
        raise ValueError("daily_volume must be non-negative")
    if pr["peakedness"] <= 0:
        raise ValueError("peakedness must be positive")
    if pr.get("mu_scale", 1.0) <= 0:
        raise ValueError("mu_scale must be positive")
    schema.validate_branch_probs(pr)          # routing totals must stay feasible (review 12)
    return pr


# -------------------------------------------------------------------
# 4.  BUILD THE PHASE TRANSITION GRAPH  (returns edge list)
# -------------------------------------------------------------------
def phase_edges(pr: dict):
    """List of (from_phase, to_phase, probability)."""
    return [
        ("Records_P", "VitalCheck_P", 1.0),
        ("VitalCheck_P", "Consult1", 1.0),
        ("Consult1", "Lab_pay",  pr["p_lab"]),
        ("Consult1", "Pharm_pay", pr["p_pharm"]),
        ("Consult1", "Ward", pr["p_adm1"]),
        ("Lab_pay", "Pay_lab", pr["p_lab_pay"]),
        ("Pay_lab", "Lab_sample", 1.0),
        ("Lab_sample", "LabResults_same", pr["p_ready"]),
        ("LabResults_same", "Consult2_same", 1.0),
        ("Consult2_same", "Pharm_pay", pr["p_pharm2"]),
        ("Consult2_same", "Ward", pr["p_adm2"]),
        ("Pharm_pay", "Pay_pharm", pr["p_drug_ok"]),
        ("Pay_pharm", "Pharm_collect", 1.0),
        ("Records_R", "VitalCheck_R", 1.0),
        ("VitalCheck_R", "LabResults_R", 1.0),
        ("LabResults_R", "Consult2_R", 1.0),
        ("Consult2_R", "Pharm_pay", pr["p_pharm2"]),
        ("Consult2_R", "Ward", pr["p_adm2"]),
    ]


def topo_order(edges):
    """Kahn's algorithm -> phase indices in topological order."""
    indeg = np.zeros(NPH, int)
    adj = {i: [] for i in range(NPH)}
    for a, b, _ in edges:
        adj[PH[a]].append(PH[b])
        indeg[PH[b]] += 1
    order, stack = [], [i for i in range(NPH) if indeg[i] == 0]
    while stack:
        u = stack.pop()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                stack.append(v)
    assert len(order) == NPH, "phase graph must be acyclic"
    return order


# -------------------------------------------------------------------
# 5.  EXTERNAL ARRIVAL STREAMS  (primary + conservation-set returners)
# -------------------------------------------------------------------
def arrival_streams(pr: dict):
    """Return (ext[NPH, 24], V_R): external arrivals into Records_P/Records_R.
    Hour index t = 0 corresponds to 08:00 (the roster-day starts at 08:00).
    Morning 08-14 = t0-5, Afternoon 14-20 = t6-11, Night 20-08 = t12-23."""
    t = np.arange(24)
    pk = pr["peakedness"]
    # LMIC OPD walk-in day: a queue forms before 08:00, so the department opens
    # busy; attendance stays high through the late morning and then declines
    # steadily through the afternoon, low by evening.  This matches the walk-in
    # arrival profile reported in the simulation literature (sharp morning rise
    # to an early peak, followed by a sustained, slowly-declining daytime
    # plateau; e.g. Gunal & Pidd 2006), rather than a single mid-morning spike.
    # Operating hours 08:00-20:00 are t = 0..11.
    base = np.array([1.00, 0.98, 0.94, 0.88,   # 08,09,10,11  busy at open, high plateau
                     0.78, 0.68, 0.58, 0.48,   # 12,13,14,15  afternoon decline
                     0.38, 0.28, 0.18, 0.10])  # 16,17,18,19  evening tail
    # peakedness sharpens (pk>1) or flattens (pk<1) the morning concentration
    shape_P = np.zeros(24)
    shape_P[:12] = base ** pk
    shape_P[12:] = 0.02 * shape_P[:12].max()        # night skeleton (20:00-08:00)
    shape_P /= shape_P.sum()

    shape_R = np.where(t <= 11, 1.0, 0.0)                        # returners drift in by day
    shape_R /= shape_R.sum()

    # FLOW CONSERVATION: returners = external referrals + internal not-ready
    V_P = pr["daily_volume"]
    V_R = V_P * (pr["p_ext"]
                 + pr["p_lab"] * pr["p_lab_pay"] * (1.0 - pr["p_ready"]))

    ext = np.zeros((NPH, 24))
    ext[PH["Records_P"]] = V_P * shape_P
    ext[PH["Records_R"]] = V_R * shape_R
    return ext, V_R


# -------------------------------------------------------------------
# 6.  PROPAGATE EFFECTIVE ARRIVALS  --  WITH PHASE DELAYS
#
# SAME-HOUR propagation (delay_mode="none", the old behaviour) computes
#   lam[j,h] = ext[j,h] + sum_i p_ij * lam[i,h]
# so a patient arriving at Records at 08:15 is counted at VitalCheck, Consulting,
# Lab, Payment, LabResults and Consult2 ALL within 08:00-09:00.  Flow teleports
# through the whole network instantly => downstream peaks land TOO EARLY and TOO
# SHARPLY, and staffing is mis-TIMED.
#
# DELAYED propagation (delay_mode="convolve", the default): a patient does not
# leave phase i the instant they arrive -- they wait, then are served.  So the
# stream leaving i is the stream that entered i, spread forward in time by the
# SOJOURN distribution at that node:
#     dep_i(t) = (lam_i * f_i)(t)          (convolution)
#     lam_j(t) = ext_j(t) + sum_i p_ij * dep_i(t)
# with sojourn f_i = Exponential(mu_i) service + a deterministic queueing lag.
# This is the offered-load / Lag-SIPP construction (Green, Kolesar & Whitt 2007).
# Everything is computed on a FINE grid (default 15-min slots) and aggregated
# back to hourly rates, so the downstream Erlang interface is unchanged.
# -------------------------------------------------------------------
def _fine_grid(pr):
    S = int(pr.get("slots_per_hour", 4))          # 4 -> 15-minute slots
    pad = int(pr.get("pad_hours", 6))             # tail so late flow isn't destroyed
    return S, pad, (24 + pad) * S


def sojourn_kernel(mu, S, wait_lag_h=0.0, dwell_h=0.0, max_h=8.0):
    """Discrete sojourn density over slots: Exp(mu) service shifted by a
    deterministic queueing lag, plus an optional deterministic DWELL (e.g. the
    laboratory results turnaround, during which the patient is waiting for a
    result rather than occupying a server).  Sums to ~1."""
    n = max(1, int(np.ceil(max_h * S)))
    edges = np.arange(n + 1) / S                   # slot boundaries (hours)
    cdf = 1.0 - np.exp(-mu * edges)                # Exponential(mu) service CDF
    k = np.diff(cdf)
    if k.sum() <= 0:
        k = np.ones(1)
    k = k / k.sum()
    shift = int(round((wait_lag_h + dwell_h) * S))  # queueing lag + turnaround dwell
    if shift > 0:
        k = np.concatenate([np.zeros(shift), k])
    return k


def arrival_streams_fine(pr):
    """External arrivals on the fine grid (counts per slot)."""
    S, pad, T = _fine_grid(pr)
    ext_h, V_R = arrival_streams(pr)
    ext = np.zeros((NPH, T))
    for j in range(NPH):
        for h in range(24):
            if ext_h[j, h] > 0:
                ext[j, h * S:(h + 1) * S] = ext_h[j, h] / S
    return ext, V_R


def phase_arrivals(pr: dict):
    """Effective arrivals per phase, per hour.  Delayed propagation by default."""
    d = phase_arrivals_detail(pr)
    return d["lam_hourly"], d["V_R"]


def phase_arrivals_detail(pr: dict):
    edges = phase_edges(pr)
    order = topo_order(edges)
    incoming = {j: [] for j in range(NPH)}
    for a, b, p in edges:
        incoming[PH[b]].append((PH[a], p))

    mode = pr.get("delay_mode", "convolve")

    if mode == "none":                              # legacy same-hour propagation
        ext, V_R = arrival_streams(pr)
        lam = np.zeros((NPH, 24))
        for hh in range(24):
            for j in order:
                v = ext[j, hh]
                for (i, p) in incoming[j]:
                    v += p * lam[i, hh]
                lam[j, hh] = v
        return dict(lam_hourly=lam, lam_fine=None, V_R=V_R, spill_phase_visits=0.0, spill_by_node=np.zeros(NP), spill=0.0, mode=mode)

    # delayed propagation on the fine grid
    S, pad, T = _fine_grid(pr)
    ext, V_R = arrival_streams_fine(pr)
    mu_scale = pr.get("mu_scale", 1.0)
    lag_mean = float(pr.get("wait_lag_h", 1.0 / 6.0))  # MEAN transit lag (hours)
    lag_node = schema.lag_by_node(lag_mean)         # node-specific: mean x node weight
    # Laboratory results turnaround: same-day tests still take hours to come back.
    # This dwell delays the results-ready / return stream (the patient is waiting
    # for a result, not occupying a server), which loads LabResults and the
    # post-lab consultation later in the day.  Applied to the lab-sample phase.
    lab_turnaround_h = float(pr.get("lab_turnaround_h", 2.5))
    kern = {}
    for j in range(NPH):
        # Dwell fires ONLY on the sample-taking phase, not on every phase that maps
        # to the lab node (Lab_pay also maps there).  Keying on the node double-counted
        # the turnaround (~5h instead of ~2.5h on the same-day path).
        dwell = lab_turnaround_h if PH_NAME[j] == "Lab_sample" else 0.0
        kern[j] = sojourn_kernel(MU[PH_NODE[j]] * mu_scale, S,
                                 wait_lag_h=lag_node[PH_NODE[j]], dwell_h=dwell)

    lam = np.zeros((NPH, T))
    for j in order:                                 # predecessors first
        v = ext[j].copy()
        for (i, p) in incoming[j]:
            v += p * np.convolve(lam[i], kern[i])[:T]
        lam[j] = v

    lam_h = np.zeros((NPH, 24))
    for h in range(24):
        lam_h[:, h] = lam[:, h * S:(h + 1) * S].sum(axis=1)

    # ---- END-OF-HORIZON SPILL ------------------------------------------------
    # What this IS: the total PHASE-ARRIVAL MASS scheduled beyond the 24h
    # reporting window -- i.e. downstream visits the delayed propagation pushed
    # past the end of the day.
    # What this is NOT: a count of unique patients still in the system.  `lam` is
    # indexed by PHASE, and one patient generates several phase visits (Records,
    # VitalCheck, Consulting, ...), so this mass double-counts individuals.
    # LIMITATION: the spill is reported for diagnostics only.  It is NOT carried
    # into the next simulated day -- each day is propagated independently from
    # its own external arrivals, so late-day flow is dropped rather than becoming
    # tomorrow's early load.  With the default ~10-min transit lag the spill is
    # small; it grows with the lag and should be quoted when reporting long-lag
    # sensitivity runs.
    spill_phase_visits = float(lam[:, 24 * S:].sum())
    spill_by_node = np.zeros(NP)                 # same mass, grouped by physical node
    for j in range(NPH):
        spill_by_node[PIDX[PH_NODE[j]]] += lam[j, 24 * S:].sum()

    return dict(lam_hourly=lam_h, lam_fine=lam, V_R=V_R,
                spill_phase_visits=spill_phase_visits,
                spill_by_node=spill_by_node,
                spill=spill_phase_visits,        # backward-compatible alias
                mode=mode, slots_per_hour=S)


def loss_to_followup(pr: dict):
    """Explicit ACCESS / EQUITY metric: patients who exit WITHOUT completing care
    because of a financial or supply barrier.  These leavers are already removed
    from downstream flow by the routing probabilities; here we count them so the
    loss is a reported outcome, not a silent branch.

    Two barrier points in this LMIC pathway:
      * lab payment  -- share (1 - p_lab_pay) of lab-referred patients cannot
        afford the lab fee and leave without the test;
      * drug availability / affordability -- share (1 - p_drug_ok) of
        pharmacy-referred patients leave without their medication (drug out of
        stock or unaffordable; in practice referred to an outside pharmacy).

    Returns per-100-patient rates and absolute daily counts, expressed as a
    fraction of PRIMARY daily volume so they read as 'per patient presenting'.
    """
    V = pr["daily_volume"]
    # fraction of all primary patients routed to each barrier
    to_lab = pr["p_lab"]                       # sent to lab after first consult
    # pharmacy load has two streams that both flow through Consult2 -> pharmacy:
    #   same-day returners (lab results ready today) and cross-day returners
    #   (external referrals + not-ready-today, who come back on a later day).
    to_pharm_same = (
        pr["p_pharm"]
        + pr["p_lab"] * pr["p_lab_pay"] * pr["p_ready"] * pr["p_pharm2"]
    )
    to_pharm_return = (
        pr["p_ext"]
        + pr["p_lab"] * pr["p_lab_pay"] * (1.0 - pr["p_ready"])
    ) * pr["p_pharm2"]
    to_pharm = to_pharm_same + to_pharm_return
    lab_lost_frac = to_lab * (1.0 - pr["p_lab_pay"])
    drug_lost_frac = to_pharm * (1.0 - pr["p_drug_ok"])
    total_frac = lab_lost_frac + drug_lost_frac
    return dict(
        lab_unaffordable_pct=100.0 * lab_lost_frac,
        drug_unavailable_pct=100.0 * drug_lost_frac,
        total_loss_pct=100.0 * total_frac,
        lab_unaffordable_count=V * lab_lost_frac,
        drug_unavailable_count=V * drug_lost_frac,
        total_loss_count=V * total_frac,
        daily_volume=V,
    )


def node_arrivals(pr: dict):
    """Aggregate phase arrivals to physical nodes; split Consulting into
    low-priority (Consult1) and high-priority (returner) loads."""
    lam_ph, V_R = phase_arrivals(pr)
    lam_node = np.zeros((NP, 24))
    for ph in range(NPH):
        lam_node[PIDX[PH_NODE[ph]]] += lam_ph[ph]
    lam_hi = np.zeros(24)
    lam_lo = np.zeros(24)
    for ph in range(NPH):
        if PH_NODE[ph] == "Consulting":
            if PH_PRIO[ph]:
                lam_hi += lam_ph[ph]
            else:
                lam_lo += lam_ph[ph]
    return dict(lam_node=lam_node, lam_hi=lam_hi, lam_lo=lam_lo, V_R=V_R)


# -------------------------------------------------------------------
# 7.  ERLANG-C  +  NON-PREEMPTIVE PRIORITY  (eq. 11-17 + Cobham)
# -------------------------------------------------------------------
def erlang_b(a, c):
    b = 1.0
    for k in range(1, c + 1):
        b = (a * b) / (k + a * b)
    return b


def erlang_c(a, c):
    if c <= a:
        return 1.0
    b = erlang_b(a, c)
    return b / (1.0 - (a / c) * (1.0 - b))


def fcfs_wait(lam, mu, c):
    if lam <= 0:
        return 0.0
    a = lam / mu
    if c <= a:
        return np.inf
    return erlang_c(a, c) / (c * mu - lam)


def priority_servers(lam_lo, lam_hi, mu, W_bar=1/6, c_max=80):
    """
    Size servers so the LOW-priority class meets the wait target under a
    non-preemptive priority discipline (Cobham, multiserver form):
        Wq_k = W0 / [(1 - sigma_{k-1})(1 - sigma_k)],  sigma_k = sum_{j<=k} rho_j,
    where the base term is the residual-delay term
        W0 = C(c, a) / (c*mu)          (a = lam_total/mu),
    NOT the FCFS waiting time C(c,a)/(c*mu - lam).  Using the FCFS wait here
    double-counts the aggregate (1 - rho) factor and inflates every class's
    wait; in particular, with lam_hi = 0 the low-priority wait must reduce to
    the plain FCFS wait, which this form satisfies (single-class consistency).
    Returns (c, Wq_hi, Wq_lo).
    """
    lam = lam_lo + lam_hi
    if lam <= 0:
        return 0, 0.0, 0.0
    c = max(1, int(np.floor(lam / mu)) + 1)
    while c <= c_max:
        a = lam / mu
        W0 = erlang_c(a, c) / (c * mu)          # residual-delay base term
        rho_hi, rho_lo = lam_hi / (c * mu), lam_lo / (c * mu)
        s1, s2 = rho_hi, rho_hi + rho_lo
        if s2 < 1:
            Wq_hi = W0 / (1 - s1)
            Wq_lo = W0 / ((1 - s1) * (1 - s2))
            if Wq_lo <= W_bar:
                return c, Wq_hi, Wq_lo
        c += 1
    return c_max, np.inf, np.inf


def required_servers(lam, mu, W_bar=1/6, c_max=80):
    """Plain Erlang-C sizing for non-priority nodes."""
    if lam <= 0:
        return 0
    c = max(1, int(np.floor(lam / mu)) + 1)
    while c <= c_max:
        if fcfs_wait(lam, mu, c) <= W_bar:
            return c
        c += 1
    return c_max


def staffing_table(pr: dict, W_bar=None):
    # Default the target from the parameter dict, so the scenario's W_bar is
    # honoured even when a caller forgets to pass it explicitly.  A caller may
    # still override by passing W_bar=... directly.
    if W_bar is None:
        W_bar = pr.get("W_bar", 1.0 / 6.0)
    if W_bar <= 0:
        raise ValueError("W_bar must be positive")
    na = node_arrivals(pr)
    c_req = np.zeros((NP, 24), int)
    cons_hi = np.zeros(24)
    cons_lo = np.zeros(24)
    for n in range(NP):
        name = POOL_NAMES[n]
        mu = MU[name] * pr.get("mu_scale", 1.0)      # service speed is scenario-controlled (LHS)
        for hh in range(24):
            if name == "Consulting":
                c, whi, wlo = priority_servers(na["lam_lo"][hh],
                                               na["lam_hi"][hh], mu, W_bar)
                c_req[n, hh] = c
                cons_hi[hh], cons_lo[hh] = whi, wlo
            else:
                c_req[n, hh] = required_servers(na["lam_node"][n, hh], mu, W_bar)
    return dict(c_req=c_req, cons_hi=cons_hi, cons_lo=cons_lo, **na)


# -------------------------------------------------------------------
# 8.  DEMO
# -------------------------------------------------------------------
def _tbl(mat, rows, title, fmt="{:5.1f}"):
    print(title)
    print("hour".ljust(15) + "".join(f"{schema.clock(h):>6d}" for h in range(24)))
    for r, name in enumerate(rows):
        print(name.ljust(15) + "".join(fmt.format(mat[r, h]) for h in range(24)))
    print()


def main():
    pr = make_params(daily_volume=220, peakedness=1.0)
    out = staffing_table(pr, W_bar=1/6)

    print(f"Primary patients/day : {pr['daily_volume']:.0f}")
    print(f"Returner patients/day (set by conservation): {out['V_R']:.1f}\n")

    _tbl(out["lam_node"], POOL_NAMES,
         "EFFECTIVE ARRIVAL RATE  lambda[node, hour]  (patients/hour)")
    _tbl(out["c_req"].astype(float), POOL_NAMES,
         "REQUIRED SERVERS  c_req[node, hour]", fmt="{:6.0f}")

    print("Consulting: priority vs ordinary mean wait (minutes) at chosen c_req")
    print("hour".ljust(10) + "".join(f"{schema.clock(h):>6d}" for h in range(0, 12)))
    print("hi(prio) ".ljust(10) + "".join(
        f"{out['cons_hi'][h]*60:>6.1f}" for h in range(0, 12)))
    print("lo(ord)  ".ljust(10) + "".join(
        f"{out['cons_lo'][h]*60:>6.1f}" for h in range(0, 12)))
    print("\n(target = 10.0 min; low-priority held at/under target, "
          "high-priority served much faster.)")

    # peak timing per node + end-of-day spill (delayed propagation diagnostics)
    det = phase_arrivals_detail(pr)
    lamn = out["lam_node"]
    print("\nArrival PEAK hour by node (delayed propagation makes peaks cascade):")
    for n, nm in enumerate(POOL_NAMES):
        if lamn[n].sum() > 1e-6:
            print(f"   {POOL_NAMES[n]:<12} peaks {schema.hour_label(int(lamn[n].argmax()))}")
    print(f"\nend-of-day spill = {det['spill_phase_visits']:.1f} phase-visits "
          "(flow pushed past the 24h window; phase visits, not unique patients)")

    print("\n--- interpretation ---")
    print("  c_req[node,h] is the number of EFFECTIVE servers needed at each node each")
    print("  hour to hold the mean wait at the target, from an Erlang-C / Cobham (M_t/M/c)")
    print("  sizing on the time-varying arrival rate lambda[node,h]. Because patients take")
    print("  time to move between stations, the downstream peaks arrive LATER than Records'")
    print("  -- so staffing must peak later downstream too. This c_req is the demand signal")
    print("  the roster (roster.py) then covers with real, shift- and skill-constrained staff.")


if __name__ == "__main__":
    main()