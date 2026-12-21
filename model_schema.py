"""
model_schema.py  --  THE single source of truth for the OPD network.

WHY THIS FILE EXISTS (plain language)
-------------------------------------
Until now the list of service points ("POOL_NAMES") was written out separately
in queueing_planner.py AND in staff_roles.py.  Nothing forced them to agree.  If
someone edited one and not the other, column 2 might mean "Vital check" in one
file and "Emergency" in the other, and the roster would quietly staff the wrong
place.  That is the kind of silent bug that ruins results.  From now on, every
module imports the structure of the OPD from HERE, so there is exactly one
definition and it cannot drift.

WHAT IT DEFINES
---------------
  NODES        the 8 physical service points, in a fixed order.  The position in
               this list IS the column index used by every demand/coverage matrix.
  DISPLAY      human-facing labels (e.g. "Vital check").
  ROLES        the staff roles.
  ELIGIBILITY  a_{r,n} in {0,1}:  MAY a role serve a node at all?  (a hard gate)
  PRODUCTIVITY q_{r,n} in [0,1]:  HOW MUCH real capacity does one such worker
               deliver there?  A doctor at Consulting delivers 1.0; a nurse only
               ASSISTING at Consulting delivers, say, 0.5.  Eligibility and
               productivity are kept SEPARATE (a_{r,n} vs q_{r,n}) precisely so
               the model never treats one assisting nurse as one whole doctor.
  MU           service rate per node (patients/hour for a fully-productive server).
  MU_RANGE     per-node LHS bounds -- service speed is an assumption AND uncertain,
  PROB_RANGE   branch-probability LHS bounds -- so sensitivity analysis can shake
               the things that are genuinely uncertain, "from the word go".
  supervision  a clinical floor so Consulting cannot be run by nurses alone.

NAMING (per the clinical review)
--------------------------------
  'Triage'    ->  'VitalCheck'   (the vitals station patients reach first).
  'Admission' ->  'Ward'         (the inpatient ward).  Same physical place for
              everyone, but the ACTIVITY differs by role: a DOCTOR at the Ward is
              doing WARD ROUNDS; a NURSE at the Ward is on ward duty.  The roster
              and the ward-round logic read this distinction from role, not node.
"""

# ---------------------------------------------------------------------------
# 1.  The physical network.  Order == column index of every c_req matrix.
# ---------------------------------------------------------------------------
NODES = ["Records", "VitalCheck", "Consulting", "Lab", "LabResults",
         "Payment", "Pharmacy", "Ward"]
NIDX = {n: i for i, n in enumerate(NODES)}      # name -> column index
NP = len(NODES)

DISPLAY = {
    "Records": "Records", "VitalCheck": "Vital check", "Consulting": "Consulting",
    "Lab": "Lab", "LabResults": "Lab results", "Payment": "Payment",
    "Pharmacy": "Pharmacy", "Ward": "Ward",
}


# ---------------------------------------------------------------------------
# time labels.  Model hour index h runs 0..23 with h=0 == 08:00 (the roster day
# starts at 08:00 so a 12h night is contiguous).  Every module should print
# clock times via this ONE helper, so "h=3" never appears unexplained again.
# ---------------------------------------------------------------------------
def hour_label(h):
    """Model hour index -> clock window, e.g. hour_label(3) == '11:00-12:00'."""
    start = (8 + int(h)) % 24
    end = (start + 1) % 24
    return f"{start:02d}:00-{end:02d}:00"


def clock(h):
    """Just the start hour of model index h as an int (8+h wrapped), for headers."""
    return (8 + int(h)) % 24

# ---------------------------------------------------------------------------
# 2.  Service rates (patients/hour for ONE fully-productive server).
#     These are modelling assumptions, so they live in ONE place, and they are
#     uncertain, so MU_RANGE gives LHS bounds for sensitivity analysis.
# ---------------------------------------------------------------------------
MU = {"Records": 12, "VitalCheck": 6, "Consulting": 3, "Lab": 4,
      "LabResults": 5, "Payment": 15, "Pharmacy": 8, "Ward": 2}
# Lab (sample collection/processing) and LabResults (reading/releasing results)
# are deliberately slower than front-desk steps: they are technician-limited and,
# for LabResults, gated by same-day turnaround.  With Consulting (mu=3) these are
# the two service-rate-limited steps, so Lab/LabResults can bind as a secondary
# bottleneck under load -- reflecting the well-known lab-results delay in OPDs.
# MU_RANGE gives PER-NODE +/-25% bounds (nodes vary independently).  It is
# defined for a future per-node service-rate sweep but is NOT currently used by
# the LHS design.  What Phase 4 actually varies is the GLOBAL multiplier below,
# MU_SCALE_RANGE (every service point speeds up / slows down together).
MU_RANGE = {n: (0.75 * MU[n], 1.25 * MU[n]) for n in NODES}     # per-node +/-25% (not yet swept)
MU_SCALE_RANGE = (0.75, 1.25)     # global service-speed multiplier -- the one LHS uses

# ---------------------------------------------------------------------------
# PHASE-PROPAGATION LAG  --  time to move to the NEXT service after finishing
# this one (transit + settling), applied as the departure delay in each phase's
# sojourn kernel.  It is NODE-SPECIFIC, not a single global scalar: patients get
# to the next station faster from Records than from Consulting.
#
#   LAG_WEIGHTS  relative lag per node (mean == 1.0), the node-specific SHAPE.
#   lag_by_node(mean_h) -> {node: mean_h * weight}, the actual hours per node.
#
# The swept quantity is the MEAN lag (hours); the profile spreads it across nodes.
# So "sweep the lag 5-60 min" still reads in minutes, while nodes differ from
# each other.  Default mean is 30 min (see queueing_planner.default_params).
# ---------------------------------------------------------------------------
LAG_WEIGHTS = {
    "Records":    0.6,     # quick front-desk hand-off
    "VitalCheck": 0.8,
    "Consulting": 1.5,     # longest wait/transit to the next step
    "Lab":        1.1,
    "LabResults": 1.1,
    "Payment":    0.7,
    "Pharmacy":   1.0,
    "Ward":       1.2,
}   # sums to 8.0 over 8 nodes => mean weight 1.0
LAG_RANGE = (5 / 60, 60 / 60)   # MEAN phase-propagation lag for LHS: 5-60 minutes (hours)
W_BAR_RANGE = (10 / 60, 45 / 60)  # patient wait-time TARGET for LHS: 10-45 minutes (hours)


def lag_by_node(mean_h):
    """Per-node transit lag (hours) for a given MEAN lag: mean_h x node weight."""
    return {n: mean_h * LAG_WEIGHTS[n] for n in NODES}

# ---------------------------------------------------------------------------
# 3.  Roles.
# ---------------------------------------------------------------------------
ROLES = ["Clerk", "Nurse", "Doctor", "LabTech", "Cashier", "Pharmacist"]

# ---------------------------------------------------------------------------
# 4.  Eligibility a_{r,n} in {0,1}  --  MAY this role serve this node?
#     A hard gate ONLY.  It says nothing about effectiveness (that is q below).
#
#     Reading of the clinical description:
#       Clerk       records only
#       Nurse       vital-check; ASSISTS doctors in consulting; ward duty
#       Doctor      consulting; ward rounds (at the Ward)
#       LabTech     lab and lab-results
#       Cashier     payment (pooled)
#       Pharmacist  pharmacy only
#       Nurse       ONE nursing establishment.  Nurses are deployed across the
#                   ward, vital-check, and assisting in clinic; the roster decides
#                   who is where.  There is no separate ward-nurse role: a nurse
#                   on the ward today may take vitals tomorrow.  (Previously a
#                   distinct WardStaff role; merged because a hospital employs a
#                   nursing pool, not two disjoint cadres.)
#       (was)       ward nurses; assist vital-check AND consulting when the ward
#                   is quiet (they are nurses, dedicated to the ward by default).
# ---------------------------------------------------------------------------
ELIGIBILITY = {
    "Clerk":      ["Records"],
    "Nurse":      ["VitalCheck", "Consulting", "Ward"],
    "Doctor":     ["Consulting", "Ward"],
    "LabTech":    ["Lab", "LabResults"],
    "Cashier":    ["Payment"],
    "Pharmacist": ["Pharmacy"],
}

# ---------------------------------------------------------------------------
# 4b. Per-worker skill split (milestone 3).
#     ELIGIBILITY above is what a role may EVER do.  In reality skills vary
#     between individuals: every nurse checks vitals, but only SOME are trained
#     to assist consulting or to do ward duty.  So each role's nodes split into:
#       CORE_SKILLS        held by EVERY worker of that role;
#       CERTIFIABLE_SKILLS held only by workers who happen to be certified
#                          (make_establishment samples these per worker at a
#                           scenario-controlled certification rate).
#     CORE + CERTIFIABLE == ELIGIBILITY for every role.
# ---------------------------------------------------------------------------
CORE_SKILLS = {
    "Clerk":      ["Records"],
    "Nurse":      ["VitalCheck"],            # every nurse does vitals
    "Doctor":     ["Consulting", "Ward"],    # every doctor: clinic + rounds
    "LabTech":    ["Lab", "LabResults"],
    "Cashier":    ["Payment"],
    "Pharmacist": ["Pharmacy"],
}
CERTIFIABLE_SKILLS = {
    "Clerk":      [],
    "Nurse":      ["Consulting", "Ward"],    # some nurses assist clinic / do ward duty
    "Doctor":     [],
    "LabTech":    [],
    "Cashier":    [],
    "Pharmacist": [],
}

# ---------------------------------------------------------------------------
# 5.  Productivity q_{r,n} in [0,1]  --  HOW MUCH does one such worker deliver?
#     Only listed where a role is eligible.  Default (own primary node) = 1.0.
#     The key clinical point: a nurse ASSISTING at Consulting is not a doctor.
# ---------------------------------------------------------------------------
PRODUCTIVITY = {
    "Clerk":      {"Records": 1.0},
    "Nurse":      {"VitalCheck": 1.0, "Consulting": 0.5, "Ward": 1.0},
    "Doctor":     {"Consulting": 1.0, "Ward": 1.0},
    "LabTech":    {"Lab": 1.0, "LabResults": 1.0},
    "Cashier":    {"Payment": 1.0},
    "Pharmacist": {"Pharmacy": 1.0},
}

# ---------------------------------------------------------------------------
# 6.  Clinical floors so support roles cannot fully replace the primary role.
#     At Consulting, assisting nurses must be SUPERVISED: no more than
#     CONSULT_SUPERVISION_RATIO assisting nurses per doctor actually present.
#     (Combined with q<1 above, this stops "10 nurses = 10 doctors".)
# ---------------------------------------------------------------------------
PRIMARY_ROLE = {"Consulting": "Doctor"}          # node -> its primary clinician
CONSULT_SUPERVISION_RATIO = 2                    # assisting nurses per doctor

# ---------------------------------------------------------------------------
# 7.  Uncertain branch probabilities -> LHS bounds (used by the sweep).
#     Point estimate lives in queueing_planner.default_params(); here we give the
#     interval to sample within, e.g. p_lab in [0.26, 0.34] rather than a point.
# ---------------------------------------------------------------------------
PROB_RANGE = {
    "p_lab":     (0.26, 0.34),      # brackets baseline 0.30
    "p_pharm":   (0.20, 0.35),      # brackets baseline 0.25
    "p_adm1":    (0.03, 0.09),      # brackets baseline 0.05
    "p_ext":     (0.06, 0.14),      # brackets baseline 0.10
    "p_ready":   (0.45, 0.80),      # brackets baseline 0.60
    "p_lab_pay": (0.80, 1.00),      # brackets baseline 0.85
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def eligibility_matrix():
    """a[role_index, node_index] in {0,1}."""
    import numpy as np
    a = np.zeros((len(ROLES), NP), dtype=int)
    for r, role in enumerate(ROLES):
        for node in ELIGIBILITY[role]:
            a[r, NIDX[node]] = 1
    return a


def productivity_matrix():
    """q[role_index, node_index] in [0,1]; 0 where not eligible."""
    import numpy as np
    q = np.zeros((len(ROLES), NP), dtype=float)
    for r, role in enumerate(ROLES):
        for node, val in PRODUCTIVITY[role].items():
            q[r, NIDX[node]] = val
    return q


def prod(role, node):
    """Scalar productivity of one `role` worker at `node` (0 if not eligible)."""
    return PRODUCTIVITY.get(role, {}).get(node, 0.0)


def validate_branch_probs(pr):
    """Point 7/12 of the review: branch probabilities must be individually valid
    AND their splits must not exceed 1."""
    for k, v in pr.items():
        if k.startswith("p_") and not (0.0 <= v <= 1.0):
            raise ValueError(f"probability {k}={v} outside [0,1]")
    first = pr.get("p_lab", 0) + pr.get("p_pharm", 0) + pr.get("p_adm1", 0) + pr.get("p_ext", 0)
    if first > 1.0 + 1e-9:
        raise ValueError(f"first-visit branch probs sum to {first:.3f} > 1")
    revisit = pr.get("p_pharm2", 0) + pr.get("p_adm2", 0)
    if revisit > 1.0 + 1e-9:
        raise ValueError(f"revisit branch probs sum to {revisit:.3f} > 1")
    return True


def validate(strict=True):
    """Full self-check of the schema (review 11).  Returns True or raises."""
    problems = []
    for r in ROLES:
        for dct, name in ((ELIGIBILITY, "ELIGIBILITY"), (CORE_SKILLS, "CORE_SKILLS"),
                          (CERTIFIABLE_SKILLS, "CERTIFIABLE_SKILLS"), (PRODUCTIVITY, "PRODUCTIVITY")):
            if r not in dct:
                problems.append(f"role {r} missing from {name}")
        core, cert = set(CORE_SKILLS.get(r, [])), set(CERTIFIABLE_SKILLS.get(r, []))
        if core & cert:
            problems.append(f"{r}: core and certifiable overlap {core & cert}")
        if core | cert != set(ELIGIBILITY.get(r, [])):
            problems.append(f"{r}: core+certifiable != eligibility")
        for n in ELIGIBILITY.get(r, []):
            if n not in NODES:
                problems.append(f"{r}: eligible at unknown node {n}")
            if PRODUCTIVITY.get(r, {}).get(n) is None:
                problems.append(f"{r}: eligible at {n} but no productivity")
        for n, qv in PRODUCTIVITY.get(r, {}).items():
            if n not in ELIGIBILITY.get(r, []):
                problems.append(f"{r}: productivity at ineligible node {n}")
            if not (0.0 <= qv <= 1.0):
                problems.append(f"{r}: productivity {n}={qv} outside [0,1]")
    for n in NODES:
        if MU.get(n, 0) <= 0:
            problems.append(f"service rate for {n} must be positive")
    for n, (lo, hi) in MU_RANGE.items():
        if not (0 < lo <= hi):
            problems.append(f"MU_RANGE[{n}] invalid: ({lo},{hi})")
    for dname, d in (("DISPLAY", DISPLAY), ("MU", MU), ("MU_RANGE", MU_RANGE)):
        if set(d) != set(NODES):
            problems.append(f"{dname} keys != NODES")
    for k, (lo, hi) in PROB_RANGE.items():
        if not (0.0 <= lo <= hi <= 1.0):
            problems.append(f"PROB_RANGE[{k}] invalid: ({lo},{hi})")
    if problems and strict:
        raise ValueError("schema validation failed:\n  " + "\n  ".join(problems))
    return problems


# Fail fast: a malformed schema raises the moment it is imported, so no
# optimisation ever runs against an inconsistent network (review 3).
validate()


def assert_consistent(other_nodes, where=""):
    """Any module keeping its own node list can call this to prove it matches the
    schema -- the cross-file validation the review asked for."""
    if list(other_nodes) != NODES:
        raise ValueError(f"node order in {where} disagrees with model_schema.NODES")


if __name__ == "__main__":
    a = eligibility_matrix()
    q = productivity_matrix()
    print("nodes:", ", ".join(DISPLAY[n] for n in NODES), "\n")
    print("eligibility a[role, node]  (1 = may serve):")
    print("".ljust(11) + "".join(f"{n[:5]:>7}" for n in NODES))
    for r, role in enumerate(ROLES):
        print(role.ljust(11) + "".join(f"{a[r, i]:>7d}" for i in range(NP)))
    print("\nproductivity q[role, node]  (share of a full server):")
    print("".ljust(11) + "".join(f"{n[:5]:>7}" for n in NODES))
    for r, role in enumerate(ROLES):
        print(role.ljust(11) + "".join(f"{q[r, i]:>7.2f}" for i in range(NP)))