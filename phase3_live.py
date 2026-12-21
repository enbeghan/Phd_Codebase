"""
phase3_live.py  --  Phase 3, second piece (functions-only).

A LIVE, queue-driven redeployment controller and the three-way comparison it
makes possible:

    STATIC   : committed HOURLY plan; scheduled duties (e.g. ward rounds) occur,
               but it does not adapt to realised conditions.
    LIVE     : walks the day hour by hour; at each hour it sees only the CURRENT
               queue backlog (and the known mean arrival rate), then pulls mobile
               staff toward the most congested nodes.  No future knowledge.
    OFFLINE  : demand-informed COVERAGE recourse (whole-day foresight of c_req);
              a strong coverage benchmark, NOT a queue-optimal oracle/ceiling.

All three are scored on the SAME realised arrival sample, in the queue domain:
total queue-hours (patient-hours of backlog) over the day.

Faithfulness notes
  * The day's arrivals are an NHPP realisation: A_{n,h} ~ Poisson(lambda_{n,h}),
    with lambda_{n,h} the planner's effective node arrival rate (routing already
    folded in) for the realised volume, surged in the shock window.
  * Each node is its own queue fed at lambda and served at c*mu (network
    decomposition).  The controller is queue-driven and strictly myopic.
"""
import numpy as np

import queueing_planner as qp
import roster as pr
import scenario as sc
import model_schema as schema
import phase3_orchestrator as orch
from staff_roles import NP, POOL_NAMES, PIDX

MU = np.array([qp.MU[POOL_NAMES[n]] for n in range(NP)], float)
SHIFT_HOURS = pr.SHIFT_HOURS
ALL_HOURS = range(24)
OP_HOURS = pr.OP_HOURS          # operating hours (from the roster engine)


# ----------------------------------------------------------------------------
# realised day : arrival rates and a Poisson sample
# ----------------------------------------------------------------------------
def node_lambda(scn, volume, shock_hours, shock_mult):
    lam = qp.node_arrivals(sc.planner_params(scn, volume))["lam_node"].copy()
    for h in (shock_hours or ()):
        for nm in scn["shock_nodes"]:
            n = schema.NIDX[nm]
            lam[n, h] *= shock_mult
    return lam


def draw_arrivals(lam, rng):
    return rng.poisson(lam)


# ----------------------------------------------------------------------------
# queue recursion : score any staffing schedule on a fixed arrival sample
# ----------------------------------------------------------------------------
def service_capacity(c_eff, rng=None, stochastic=True, mu_scale=1.0):
    """Number of service completions available in one hour.

    Completions delivered by c continuously-busy servers in one hour are
    Poisson(c*mu) under exponential service.  mu is scaled by mu_scale so that
    scenario service-speed perturbations (the LHS mu_scale factor) are reflected
    in the queue evaluation, not just in the sizing.
    """
    mean = c_eff * MU * mu_scale
    if stochastic and rng is not None:
        return rng.poisson(mean).astype(float)
    return np.floor(mean)


def simulate(c_sched, A, rng=None, stochastic=True, mu_scale=1.0):
    """Backlog-carrying queue recursion.  Returns total queue-hours AND the
    node-level detail (queue-hours per node, peak backlog per node and when it
    occurs), so bottlenecks are visible, not just the aggregate (review 3)."""
    Q = np.zeros(NP)
    qh_total = 0.0
    qh_node = np.zeros(NP)                    # queue-hours accumulated per node
    peak_node = np.zeros(NP)                  # worst backlog seen per node
    peak_hour = np.full(NP, -1, int)          # model hour of that worst backlog
    for h in ALL_HOURS:
        cap = service_capacity(c_sched[:, h], rng, stochastic, mu_scale=mu_scale)
        inflow = Q + A[:, h]
        served = np.minimum(inflow, cap)
        Q = inflow - served
        qh_total += Q.sum()
        qh_node += Q
        for n in range(NP):
            if Q[n] > peak_node[n]:
                peak_node[n] = Q[n]; peak_hour[n] = h
    return dict(total=float(qh_total), by_node=qh_node,
                peak_node=peak_node, peak_hour=peak_hour, left=float(Q.sum()))


def simulate_total(c_sched, A):
    """Convenience: just the scalar total queue-hours."""
    return simulate(c_sched, A)["total"]


# ----------------------------------------------------------------------------
# schedules
# ----------------------------------------------------------------------------
def base_nodes(committed, workers):
    """Committed base node per worker (w -> node), read from the roster's z.
    NOTE: for the STATIC/LIVE comparison prefer plan_nodes(), which returns the
    committed mean-day HOURLY placement (including routine ward rounds) so both
    policies start from the same schedule as the shortfall experiment."""
    return {w: n for w, (n, s) in pr.base_placement(committed["roster"], workers).items()}


def plan_nodes(committed):
    """Committed mean-day HOURLY plan: w -> {hour: node}, straight from the
    first-stage solve.  This is the schedule STATIC freezes and the schedule the
    LIVE controller departs from, so 'static' means the same thing in the queue
    experiment as in the shortfall experiment (Reading B)."""
    return committed.get("worker_nodes", {})


def static_schedule(base, fix, unavail=None):
    """DEPRECATED (body count).  Prefer roster.static_effective_coverage, which is
    productivity-weighted and matches the shortfall domain.  Kept for old callers."""
    unavail = unavail or set()
    c = np.zeros((NP, 24))
    for w, n in base.items():
        s = fix[w]
        if s is None:
            continue
        for h in SHIFT_HOURS[s]:
            if (w, h) not in unavail:
                c[n, h] += 1
    return c


def present_at(fix, h, unavail):
    return [w for w, s in fix.items()
            if s is not None and h in SHIFT_HOURS[s] and (w, h) not in unavail]


def assign_hour(present, base, workers, Q, lam_h, Mmax, mu_eff,
                can_float, ratio, wr_hours=None, wr_load=0, min_consult=0,
                h=None, WARD=None, CONS=None, cfix=None, planned_at=None):
    """Queue-driven myopic allocation for one hour, made on EFFECTIVE capacity.

    target[n] = ceil((Q[n] + lambda_{n,h}) / mu_eff[n])   (mu_eff includes mu_scale)
    Capacity at a node is the sum of q_role,node * eta over assigned workers, NOT a
    body count, so the controller's decisions match how the queue is actually served.

    Mandatory duties are RESERVED before adaptive redeployment (Reading A): during a
    ward-round hour, ward_load doctors are held at Ward and min_consult doctors at
    Consulting, and those workers are removed from the movable pool.  Only workers the
    committed roster granted FLOAT status (can_float) may then be redeployed, and the
    Consulting supervision ratio is respected.
    """
    target = np.ceil((Q + lam_h) / mu_eff).astype(int)
    assign = {w: base[w] for w in present}

    # ---- reserve mandatory duties: CONSULTING FIRST, then Ward ----
    # Reading A: some consulting rooms must keep running, so the minimum Consulting
    # doctors are reserved BEFORE Ward doctors.  Under scarcity this protects
    # Consulting (the review's ordering fix): Ward gets whatever doctors remain, and
    # any ward shortfall shows up as a reported operational failure + a growing queue.
    reserved = set()
    in_round = wr_hours is not None and h in wr_hours
    wr_short = 0
    mc_short = 0
    # Minimum Consulting presence applies throughout OPERATING hours (matching
    # roster.py), not only during ward rounds -- Consulting must never fully close
    # while the department is open.  Ward reservation applies only in round hours.
    op_hour = h in OP_HOURS
    # Prefer the workers the COMMITTED PLAN placed at the node this hour.  The plan
    # comes from the CP-SAT mean-day solve, which allocated ward-round and Consulting
    # duties well; re-deriving them greedily here was making the live policy WORSE
    # than simply following the plan (strongly so under heavy ward-round load).
    # Live now inherits the planned duty assignment and adapts only the rest.
    def plan_rank(w, node):
        if planned_at is not None and planned_at(w, h) == node:
            return 0                      # the plan put this worker here -> reserve first
        return 1 if assign[w] == node else 2
    if op_hour and CONS is not None and int(min_consult) > 0:
        cons_docs = [w for w in present if workers[w]["role"] == "Doctor"
                     and CONS in workers[w]["elig"]]
        cons_docs.sort(key=lambda w: plan_rank(w, CONS))
        for w in cons_docs[:int(min_consult)]:
            assign[w] = CONS; reserved.add(w)
        mc_short = max(0, int(min_consult) - len(cons_docs))
    if in_round and WARD is not None:
        ward_docs = [w for w in present if workers[w]["role"] == "Doctor"
                     and WARD in workers[w]["elig"] and w not in reserved]
        ward_docs.sort(key=lambda w: plan_rank(w, WARD))
        for w in ward_docs[:int(wr_load)]:
            assign[w] = WARD; reserved.add(w)
        wr_short = max(0, int(wr_load) - len(ward_docs))

    def eff_counts(a):
        c = np.zeros(NP)
        for w in present:
            c[a[w]] += _eff(workers[w], a[w])
        return c

    def body_counts(a, node):
        return sum(1 for w in present if a[w] == node)

    def supervision_ok_everywhere(a):
        # supervision must hold at Consulting after ANY move (moving a doctor OUT
        # of Consulting can violate it just as moving an assistant IN can).
        docs = sum(1 for w in present if a[w] == CONS and workers[w]["role"] == "Doctor")
        asst = sum(1 for w in present if a[w] == CONS
                   and workers[w]["role"] == "Nurse")
        return asst <= ratio * docs


    # The MANDATORY placement itself must be checked -- it is made before any
    # adaptive move, so it can breach supervision or physical capacity on its own.
    # Assistants in excess of the supervision ratio at Consulting are displaced to
    # their planned/base node; capacity breaches are recorded rather than silently kept.
    if op_hour and CONS is not None:
        while not supervision_ok_everywhere(assign):
            # Only workers the committed roster GRANTED float rights may be moved,
            # even by a repair -- otherwise the live policy silently relocates staff
            # the roster pinned, which is exactly the unfairness the float grant fixes.
            movable = [w for w in present if assign[w] == CONS and w not in reserved
                       and can_float(w)
                       and workers[w]["role"] == "Nurse"]
            if not movable:
                break
            w = movable[0]
            # the repair must not create a capacity breach at the destination
            alt = [n for n in workers[w]["elig"] if n != CONS
                   and (cfix is None or body_counts(assign, n) < int(cfix[n]))]
            if not alt:
                break
            assign[w] = alt[0]
        if cfix is not None:
            for node in (CONS, WARD):
                over = body_counts(assign, node) - int(cfix[node])
                while over > 0:
                    movable = [w for w in present if assign[w] == node and w not in reserved
                               and can_float(w)]
                    if not movable:
                        break
                    w = movable[0]
                    alt = [n for n in workers[w]["elig"] if n != node
                           and body_counts(assign, n) < int(cfix[n])]
                    if not alt:
                        break
                    assign[w] = alt[0]
                    over -= 1

    counts = eff_counts(assign)

    # ---- adaptive redeployment: float-granted, non-reserved workers only ----
    for _ in range(Mmax):
        deficit = [n for n in range(NP) if counts[n] < target[n]]
        if not deficit:
            break
        deficit.sort(key=lambda n: counts[n] - target[n])
        moved = False
        for d in deficit:
            # physical capacity at destination (bodies) must not be exceeded
            if cfix is not None and body_counts(assign, d) >= cfix[d]:
                continue
            cand = [w for w in present
                    if can_float(w) and w not in reserved
                    and d in workers[w]["elig"] and assign[w] != d
                    # source must remain AT OR ABOVE target after this worker leaves
                    and counts[assign[w]] - _eff(workers[w], assign[w]) >= target[assign[w]]]
            for w in cand:
                trial = dict(assign); trial[w] = d
                if supervision_ok_everywhere(trial):
                    counts[assign[w]] -= _eff(workers[w], assign[w])
                    assign[w] = d
                    counts[d] += _eff(workers[w], d)
                    moved = True
                    break
            if moved:
                break
        if not moved:
            break
    # Clinical/physical violations are evaluated on the FINAL allocation -- after
    # mandatory reservation and every adaptive move -- so an allocation that was
    # repaired is not reported as violating.
    sup_violation = int(not supervision_ok_everywhere(assign))
    cap_violation = 0
    if cfix is not None:
        cap_violation = int(sum(body_counts(assign, n) > int(cfix[n]) for n in range(NP)))
    return assign, counts, wr_short, mc_short, sup_violation, cap_violation


def _eff(worker, n):
    """Effective capacity one worker delivers at node n (q_role,node x eta_worker)."""
    return schema.prod(worker["role"], POOL_NAMES[n]) * worker.get("eta", 1.0)


def live_run(base, fix, workers, lam, A, Mmax, unavail=None, rng=None, stochastic=True,
             mu_scale=1.0, float_grant=None, ratio=None, ward_rounds=None,
             cfix=None, min_consult=0, plan=None):
    """Interleave the queue-driven controller with the queue recursion.
    Capacity served is EFFECTIVE servers, not bodies.  The controller decides on
    effective capacity, honours the committed float grant, the supervision ratio,
    mu_scale, physical capacity, and reserves minimum-Consulting THEN ward-round
    duties before redeploying.

    Returns node-level backlog detail, TWO effort metrics, and live operational
    shortfalls (ward-round and minimum-Consulting doctor-hours not met).
    """
    unavail = unavail or set()
    mu_eff = MU * mu_scale
    if ratio is None:
        ratio = schema.CONSULT_SUPERVISION_RATIO
    if float_grant is None:
        def can_float(w): return workers[w].get("mobile", False)
    else:
        def can_float(w): return float_grant.get(w, False)
    WARD = PIDX["Ward"]; CONS = PIDX["Consulting"]
    wr_hours, wr_load = (ward_rounds if ward_rounds else (None, 0))
    Q = np.zeros(NP)
    qh_total = 0.0
    qh_node = np.zeros(NP); peak_node = np.zeros(NP); peak_hour = np.full(NP, -1, int)
    away_hours = 0
    transitions = 0            # total hour-to-hour node changes
    scheduled_transitions = 0  # of which: driven by the committed hourly plan
    wr_short_total = 0
    mc_short_total = 0
    sup_violation_hours = 0     # hours the mandatory placement broke supervision
    cap_violation_hours = 0     # node-hours the mandatory placement exceeded cfix
    prev_assign = {}                                       # worker -> node last hour
    for h in ALL_HOURS:
        present = present_at(fix, h, unavail)
        # Reference placement for this hour: the committed HOURLY plan if available
        # (Reading B -- same schedule STATIC freezes), else the base node.
        def planned(w, hour):
            if plan and w in plan and hour in plan[w]:
                return plan[w][hour]
            return base[w]
        # STATEFUL budget: seed from last hour's placement.  Mmax limits ADAPTIVE
        # transitions per hour; scheduled plan moves and mandatory ward/Consulting
        # reservations happen outside that loop and are counted separately (they do
        # not consume the adaptive budget).
        # Start placement for this hour.  A worker follows the committed HOURLY PLAN
        # whenever the plan CHANGES (a scheduled move, e.g. going to ward rounds or
        # returning from them); otherwise they keep the adaptive placement chosen last
        # hour.  Without this, prev_assign would pin a doctor at Ward even after the
        # plan says to return to Consulting.
        start = {}
        sched_moves_h = 0
        for w in present:
            cur_plan = planned(w, h)
            prev_plan = planned(w, h - 1) if h > 0 else None
            if w not in prev_assign or cur_plan != prev_plan:
                start[w] = cur_plan                  # scheduled move / return
                if w in prev_assign and prev_assign[w] != cur_plan:
                    sched_moves_h += 1
            else:
                start[w] = prev_assign[w]            # retain adaptive placement
        scheduled_transitions += sched_moves_h
        assign, counts, wr_s, mc_s, sup_v, cap_v = assign_hour(present, start, workers, Q, lam[:, h], Mmax,
                                     mu_eff, can_float, ratio,
                                     wr_hours=wr_hours, wr_load=wr_load,
                                     min_consult=min_consult,
                                     h=h, WARD=WARD, CONS=CONS, cfix=cfix,
                                     planned_at=planned)
        wr_short_total += wr_s
        mc_short_total += mc_s
        sup_violation_hours += sup_v
        cap_violation_hours += cap_v
        away_hours += sum(1 for w in present if assign[w] != planned(w, h))
        for w in present:                                  # true hour-to-hour node change
            if w in prev_assign and prev_assign[w] != assign[w]:
                transitions += 1
        prev_assign = assign
        eff = np.zeros(NP)
        for w in present:
            eff[assign[w]] += _eff(workers[w], assign[w])
        cap = service_capacity(eff, rng, stochastic, mu_scale=mu_scale)
        inflow = Q + A[:, h]
        served = np.minimum(inflow, cap)
        Q = inflow - served
        qh_total += Q.sum(); qh_node += Q
        for n in range(NP):
            if Q[n] > peak_node[n]:
                peak_node[n] = Q[n]; peak_hour[n] = h
    detail = dict(total=float(qh_total), by_node=qh_node,
                  peak_node=peak_node, peak_hour=peak_hour, left=float(Q.sum()),
                  ward_round_shortfall=wr_short_total,
                  min_consult_shortfall=mc_short_total,
                  supervision_violation_hours=sup_violation_hours,
                  capacity_violation_hours=cap_violation_hours,
                  scheduled_transitions=scheduled_transitions,
                  operationally_feasible=bool(wr_short_total == 0 and mc_short_total == 0
                                              and sup_violation_hours == 0
                                              and cap_violation_hours == 0))
    return detail, away_hours, transitions


# ----------------------------------------------------------------------------
# three-way comparison over realised days
# ----------------------------------------------------------------------------
def evaluate(scn, mp=None, day_limit_s=5.0, verbose=True):
    workers, month = orch.build_committed_roster(scn, mp=mp)
    if not month["feasible"]:
        return dict(feasible=False, month_status=month["status"])
    pattern = month["pattern"]
    W = len(workers)
    vol, shk = orch.sample_factors(scn)
    rp = pr.default_roster_params()
    rp["time_limit_s"] = day_limit_s
    Mmax = rp["Mmax"]
    mean_req = orch.c_req_for(scn, scn["daily_volume"])

    rows = []
    wr = orch.ward_rounds_of(scn)
    for d in range(scn["n_eval_days"]):
        day_shifts = {w: (pattern[w][d] if pattern[w][d] != "-" else None) for w in range(W)}

        # Independent per-day streams, SHARED with phase3_orchestrator, so the same
        # scenario seed produces the same realised day (shock + absences) in both the
        # coverage-shortfall and the queue experiment.
        streams = orch.day_streams(scn, d)
        shock_on = streams["shock"].random() < scn["shock_prob"]
        shock_hours = ()
        if shock_on:
            h0 = int(streams["shock"].integers(0, 12 - scn["shock_len"] + 1))
            shock_hours = tuple(range(h0, h0 + scn["shock_len"]))
        beta = float(shk[d]) if shock_on else 1.0

        # realised arrivals (shared across the three policies)
        lam = node_lambda(scn, scn["daily_volume"] * vol[d], shock_hours, beta)
        A = draw_arrivals(lam, streams["arrival"])

        # FIRST STAGE: commit the daily roster (z + f) on the mean day
        committed = pr.solve_day(mean_req, workers, rp=rp, fix_shifts=day_shifts, ward_rounds=wr)
        if not committed["feasible"]:
            rows.append(dict(d=d, failed=True, failure_stage="commit",
                             solver_status=committed.get("status"))); continue
        base = base_nodes(committed, workers)

        # realised absences (same streams as the orchestrator)
        whole, mid_who, unavail = orch.realised_absences(scn, day_shifts, streams)

        creq = orch.c_req_for(scn, scn["daily_volume"] * vol[d])
        if shock_on:
            creq = orch.apply_shock(creq, scn, shock_hours[0], beta)

        # OFFLINE = true recourse from the committed roster, full-day foresight
        solO = pr.solve_day(creq, workers, rp=rp, fix_roster=committed["roster"],
                            unavail=unavail, ward_rounds=wr)
        if not solO["feasible"]:
            rows.append(dict(d=d, failed=True, failure_stage="offline",
                             solver_status=solO.get("status"))); continue

        # all three policies scored on EFFECTIVE servers, with mu_scale applied,
        # and sharing COMMON RANDOM NUMBERS (same seed) -- note completions still
        # differ where capacities differ; this reduces comparison variance, it does
        # not make the realisations literally identical.
        srv_seed = int(scn["seed"]) * 1000 + d
        mu_scale = float(scn.get("mu_scale", 1.0))
        # float grant from the committed roster: only workers granted f may move
        # in the live policy, matching the pinned f the offline recourse respects.
        r0 = committed["roster"]
        float_grant = {}
        for w in range(W):
            s = day_shifts[w]
            float_grant[w] = bool(s is not None and r0["f"].get((w, s), 0))
        d_static = simulate(pr.static_plan_coverage(committed["worker_nodes"], workers, unavail), A,
                            rng=np.random.default_rng(srv_seed), mu_scale=mu_scale)
        # OFFLINE here is DEMAND-INFORMED COVERAGE RECOURSE: it optimises coverage of
        # the (foreseen) c_req for the whole day, not queue-hours against realised
        # arrivals.  It is a full-foresight coverage benchmark, NOT a queue-optimal
        # oracle -- so it is a strong reference, not a strict lower bound on backlog.
        d_offline = simulate(solO["assign_eff"], A,
                             rng=np.random.default_rng(srv_seed), mu_scale=mu_scale)
        cfix_arr = np.array([rp["cfix"][POOL_NAMES[n]] for n in range(NP)])
        d_live, away, trans = live_run(base, day_shifts, workers, lam, A, Mmax, unavail,
                                       rng=np.random.default_rng(srv_seed),
                                       mu_scale=mu_scale, float_grant=float_grant,
                                       ward_rounds=wr, cfix=cfix_arr,
                                       min_consult=int(rp.get("min_consult_doctors", 1)),
                                       plan=plan_nodes(committed))

        rows.append(dict(d=d, mult=float(vol[d]), shock=beta,
                         static=d_static["total"], live=d_live["total"], offline=d_offline["total"],
                         away_hours=away, transitions=trans,
                         live_by_node=d_live["by_node"],
                         live_peak_node=d_live["peak_node"], live_peak_hour=d_live["peak_hour"],
                         # live operational targets (SOFT -> can be missed)
                         ward_round_shortfall=d_live.get("ward_round_shortfall", 0),
                         min_consult_shortfall=d_live.get("min_consult_shortfall", 0),
                         supervision_violation_hours=d_live.get("supervision_violation_hours", 0),
                         capacity_violation_hours=d_live.get("capacity_violation_hours", 0),
                         scheduled_transitions=d_live.get("scheduled_transitions", 0),
                         operationally_feasible=d_live.get("operationally_feasible", True),
                         live_left=d_live.get("left", 0.0)))
        if verbose:
            tag = f"surge x{beta:.1f}" if shock_on else "no surge "
            print(f"  day {d:>2} | vol x{vol[d]:.2f} | {tag} | "
                  f"queue-hours  static {d_static['total']:>6.0f}  "
                  f"live {d_live['total']:>6.0f}  offline {d_offline['total']:>6.0f} | "
                  f"away-hrs {away:>3} transitions {trans:>3}")
    return dict(feasible=True, rows=rows, summary=_summary(rows))


def _summary(rows):
    ok = [r for r in rows if not r.get("failed") and not r.get("infeasible")]
    if not ok:
        return dict(n=0)
    S = np.mean([r["static"] for r in ok])
    L = np.mean([r["live"] for r in ok])
    O = np.mean([r["offline"] for r in ok])
    # NOTE: offline is demand-informed COVERAGE recourse, not queue-optimal, so the
    # "share of the static->offline gap" can exceed 100% or be ill-defined when the
    # gap is small.  Report direct PAIRWISE reductions as the primary numbers and
    # keep the capture ratio only as a secondary, caveated figure.
    # OFFLINE is coverage-recourse, NOT queue-optimal, so LIVE can legitimately beat
    # it and this "share of the gap" ratio can exceed 100% or invert.  Report it only
    # when interpretable (offline strictly better than static AND no worse than live);
    # otherwise leave it undefined and rely on the direct pairwise percentages.
    capt = None
    if (S - O) > 1e-9 and L >= O:
        capt = 100.0 * (S - L) / (S - O)
    by_node = np.mean([r["live_by_node"] for r in ok], axis=0)
    worst = int(np.argmax(by_node))
    return dict(n=len(ok), static=float(S), live=float(L), offline=float(O),
                live_vs_static_pct=float(100.0 * (S - L) / S) if S > 0 else 0.0,
                offline_vs_static_pct=float(100.0 * (S - O) / S) if S > 0 else 0.0,
                live_vs_offline_pct=float(100.0 * (L - O) / O) if O > 0 else 0.0,
                days_ward_round_met=int(sum(r.get("ward_round_shortfall", 0) == 0 for r in ok)),
                days_min_consult_met=int(sum(r.get("min_consult_shortfall", 0) == 0 for r in ok)),
                supervision_violation_hours=int(sum(r.get("supervision_violation_hours", 0) for r in ok)),
                capacity_violation_hours=int(sum(r.get("capacity_violation_hours", 0) for r in ok)),
                mean_scheduled_transitions=float(np.mean([r.get("scheduled_transitions", 0) for r in ok])),
                days_operationally_feasible=int(sum(r.get("operationally_feasible", True) for r in ok)),
                coverage_recourse_capture_pct=(float(capt) if capt is not None else None),
                mean_away_hours=float(np.mean([r["away_hours"] for r in ok])),
                mean_transitions=float(np.mean([r["transitions"] for r in ok])),
                live_backlog_by_node=by_node,
                worst_node=POOL_NAMES[worst], worst_node_qh=float(by_node[worst]))


def main():
    import model_schema as schema
    scn = sc.make_scenario(n_eval_days=28)
    print("=== Phase 3 live controller : static vs LIVE (queue-driven) vs offline ===")
    print(f"mean volume {scn['daily_volume']:.0f}/day | surge p={scn['shock_prob']:.0%} "
          f"x{scn['shock_mult_lo']:.1f}-{scn['shock_mult_hi']:.1f} | "
          f"score = queue-hours of backlog\n")
    res = evaluate(scn, mp=dict(max_blocks=2, c_slack=200, time_limit_s=45.0))
    if not res["feasible"]:
        print("monthly roster infeasible:", res["month_status"]); return
    s = res["summary"]
    if s.get("n", 0) == 0:
        print("No realised day produced a usable solution -- nothing to summarise.")
        return
    print("\n=== mean queue-hours across realised days ===")
    print(f"  STATIC  (no redeployment) : {s['static']:>7.0f}")
    print(f"  LIVE    (queue-driven)    : {s['live']:>7.0f}   "
          f"({s['live_vs_static_pct']:.0f}% below static)")
    print(f"  OFFLINE (demand-informed coverage recourse; not queue-optimal) : {s['offline']:>7.0f}")
    print(f"  pairwise: live is {s['live_vs_static_pct']:.0f}% below static; "
          f"offline is {s['offline_vs_static_pct']:.0f}% below static; "
          f"live sits {s['live_vs_offline_pct']:.0f}% above offline")
    print(f"  operational targets met: ward rounds {s['days_ward_round_met']}/{s['n']} | "
          f"min-Consulting {s['days_min_consult_met']}/{s['n']} | "
          f"ward+Consulting+supervision+capacity all met {s['days_operationally_feasible']}/{s['n']}")
    print(f"  effort: {s['mean_away_hours']:.1f} away-from-plan worker-hours/day, "
          f"{s['mean_transitions']:.1f} actual node transitions/day")
    print(f"\n  remaining LIVE backlog by node (queue-hours/day):")
    for n, nm in enumerate(POOL_NAMES):
        v = s["live_backlog_by_node"][n]
        if v > 0.05:
            print(f"     {schema.DISPLAY[nm]:<12} {v:6.1f}")
    print(f"  -> bottleneck: {s['worst_node']} ({s['worst_node_qh']:.1f} queue-hours/day)")

    # ---- plain-language interpretation ----
    print("\n--- interpretation ---")
    print("  'Queue-hours' = patient-hours of backlog summed over the day (lower is better);")
    print("  arrivals are NHPP, service is exponential (Poisson completions per hour).")
    print("  STATIC follows the committed hourly plan (including routine ward rounds) and")
    print("  makes no reaction to the realised day; LIVE lets a myopic controller chase the")
    print("  longest queue each hour; OFFLINE is demand-informed coverage recourse (NOT a")
    print("  queue-optimal ceiling), so LIVE can legitimately beat it on some days.")
    print(f"  LIVE reduces backlog {s['live_vs_static_pct']:.0f}% versus the frozen plan.")
    capture = s.get("coverage_recourse_capture_pct")
    if capture is not None:
        print(f"  Secondary gap-position statistic: {capture:.0f}% of the static->coverage-recourse gap.")
    print("  The residual backlog concentrates at")
    print(f"  {s['worst_node']}, the structural bottleneck; that is where extra capacity or a")
    print("  faster service rate would help most (and matches the c_req peak analysis).")


if __name__ == "__main__":
    main()