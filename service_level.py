"""
service_level.py  --  CLOSING THE LOOP between the roster and the queueing model.

THE GAP THIS FILLS
------------------
The pipeline is one-way:

    NHPP arrivals  ->  queueing model  ->  c_req[n,h]  ->  roster

c_req is the staffing that WOULD hold the mean wait at the target W_bar.  But the
roster does not deliver c_req -- absences, surges and labour rules mean it
delivers c_req minus a shortfall.  Nothing in the pipeline then asks the obvious
question: **what wait did patients actually experience?**

That matters because the wait is a strongly non-linear function of the server
count.  Near the stability edge one server short does not lengthen the queue a
little -- it can make the queue grow without bound.  Reporting "we were 68
effective-server-hours short" therefore says nothing directly about patients.

WHAT THIS MODULE DOES
---------------------
  achieved_service_level(lam, c_delivered, ...)
        push the DELIVERED staffing back through the same Erlang-C machinery and
        return, per station and hour: utilisation, achieved mean wait, whether the
        target was met, and whether the station was saturated (rho >= 1).

  fixed_point_staffing(...)
        iterate  size -> roster -> measure -> re-size  until the achieved service
        level stabilises.  Where a station-hour misses the target, its requirement
        is raised; the iteration is damped to avoid oscillation.  Convergence is
        not guaranteed -- non-convergence is reported, not hidden.

Both are reporting/telemetry layers: they do not change the roster model.  They
change what the pipeline is able to SAY about it.
"""
import numpy as np

import queueing_planner as qp
import model_schema as schema
from staff_roles import NP, POOL_NAMES

OP_HOURS = list(range(12))          # model hours 0..11 == 08:00..19:00


# ----------------------------------------------------------------------------
# core: what wait does a GIVEN staffing actually produce?
# ----------------------------------------------------------------------------
# A station-hour is treated as EFFECTIVELY saturated when its relaxation time
# exceeds this many hours.  The Erlang-C mean is a STEADY-STATE quantity, attained
# only if the system has time to reach equilibrium; relaxation time is ~
# 1/(c*mu - lam).  At rho = 0.99 that is over 3 hours, so within a 12-hour clinic
# the steady state is never reached and quoting its mean (which can exceed 10
# hours) is misleading.  Such station-hours are counted separately rather than
# averaged in -- the honest statement is "this station is overwhelmed", not "the
# mean wait was 696 minutes".
RELAX_LIMIT_H = 2.0


def achieved_wait(lam, mu, c_eff, relax_limit_h=RELAX_LIMIT_H):
    """Mean waiting time delivered by c_eff effective servers facing rate lam.

    Returns (wait_hours, rho, saturated).  Two ways to be saturated:
      * rho >= 1  -- formally unstable, no finite stationary mean;
      * relaxation time > relax_limit_h -- formally stable, but the steady state
        is not reached within an operating day, so its mean is not a meaningful
        description of what patients experience.
    Both return inf with the flag set.
    """
    if lam <= 0:
        return 0.0, 0.0, False
    if c_eff <= 0:
        return float("inf"), float("inf"), True
    a = lam / mu
    rho = a / c_eff
    if rho >= 1.0:
        return float("inf"), float(rho), True
    # formally stable, but does it settle within the day?
    if (c_eff * mu - lam) > 0 and 1.0 / (c_eff * mu - lam) > relax_limit_h:
        return float("inf"), float(rho), True
    # Erlang-C on a fractional server count: interpolate between floor and ceil,
    # because the roster delivers PRODUCTIVITY-WEIGHTED capacity, which need not
    # be an integer.  (erlang_c itself is defined for integer c.)
    lo, hi = int(np.floor(c_eff)), int(np.ceil(c_eff))
    if lo == hi:
        return float(qp.fcfs_wait(lam, mu, lo)), float(rho), False
    # The endpoints must EACH settle within the day, not just the fractional
    # midpoint: a floor server count that is only marginally stable produces an
    # astronomically large steady-state mean, which would then contaminate the
    # interpolation.  Treat such an endpoint as not-settling and fall back to the
    # ceiling, which is the capacity actually available for most of the hour.
    def settles(cc):
        return cc > a and (cc * mu - lam) > 0 and 1.0 / (cc * mu - lam) <= relax_limit_h
    w_hi = qp.fcfs_wait(lam, mu, hi)
    if not settles(lo):
        if not settles(hi):
            return float("inf"), float(rho), True
        return float(w_hi), float(rho), False
    w_lo = qp.fcfs_wait(lam, mu, lo)
    t = c_eff - lo
    return float((1 - t) * w_lo + t * w_hi), float(rho), False


def achieved_service_level(lam, c_delivered, W_bar, mu_scale=1.0, hours=None):
    """Station x hour service level actually delivered.

    lam          : NP x 24 arrival rates (from queueing_planner.node_arrivals)
    c_delivered  : NP x 24 EFFECTIVE servers the roster actually provided
    W_bar        : target mean wait (hours)

    Returns a dict of NP x 24 arrays plus patient-weighted summaries.  Summaries
    are weighted by ARRIVALS, not by station-hours: a station-hour with two
    patients should not count as much as one with forty.
    """
    hours = OP_HOURS if hours is None else hours
    MU = np.array([qp.MU[POOL_NAMES[n]] for n in range(NP)], float) * mu_scale
    W = np.zeros((NP, 24)); RHO = np.zeros((NP, 24))
    SAT = np.zeros((NP, 24), bool); MET = np.zeros((NP, 24), bool)
    for n in range(NP):
        for h in hours:
            w, r, s = achieved_wait(lam[n, h], MU[n], c_delivered[n, h])
            W[n, h], RHO[n, h], SAT[n, h] = w, r, s
            MET[n, h] = (not s) and (w <= W_bar + 1e-12)

    wt = np.array([[lam[n, h] if h in hours else 0.0 for h in range(24)]
                   for n in range(NP)])
    tot = wt.sum()
    finite = np.isfinite(W) & (wt > 0)
    # patient-weighted mean wait over STABLE station-hours only
    mean_w = float((W[finite] * wt[finite]).sum() / wt[finite].sum()) if finite.any() else 0.0
    # share of PATIENTS arriving into a station-hour that met the target
    met_share = float((wt * MET).sum() / tot) if tot > 0 else 0.0
    sat_share = float((wt * SAT).sum() / tot) if tot > 0 else 0.0
    return dict(wait=W, rho=RHO, saturated=SAT, met=MET, weight=wt,
                mean_wait=mean_w, pct_patients_target_met=100.0 * met_share,
                pct_patients_saturated=100.0 * sat_share,
                n_station_hours_saturated=int(SAT[:, hours].sum()),
                worst_node=int(np.argmax([np.nansum(np.where(np.isfinite(W[n, hours]),
                                                             W[n, hours] * wt[n, hours], 0))
                                          for n in range(NP)])))


def report(sl, W_bar, title="ACHIEVED SERVICE LEVEL"):
    """Readable summary of an achieved_service_level result."""
    print(f"\n{title}")
    print(f"  target mean wait          : {W_bar*60:.0f} min")
    print(f"  achieved mean wait        : {sl['mean_wait']*60:.1f} min "
          f"(patient-weighted, stable station-hours)")
    print(f"  patients meeting target   : {sl['pct_patients_target_met']:.1f}%")
    print(f"  patients in overwhelmed hours: {sl['pct_patients_saturated']:.1f}% "
          f"({sl['n_station_hours_saturated']} station-hours saturated or "
          f"not settling within the day)")
    print(f"\n  {'station':<14}{'mean wait':>11}{'target met':>12}{'saturated hrs':>15}")
    for n in range(NP):
        w = sl["wait"][n, OP_HOURS]; wt = sl["weight"][n, OP_HOURS]
        f = np.isfinite(w) & (wt > 0)
        mw = (w[f] * wt[f]).sum() / wt[f].sum() if f.any() else 0.0
        met = 100.0 * (wt * sl["met"][n, OP_HOURS]).sum() / wt.sum() if wt.sum() > 0 else 0.0
        print(f"  {schema.DISPLAY.get(POOL_NAMES[n], POOL_NAMES[n]):<14}"
              f"{mw*60:>10.1f}m{met:>11.0f}%{int(sl['saturated'][n, OP_HOURS].sum()):>15}")


# ----------------------------------------------------------------------------
# the fixed point : size -> roster -> measure -> re-size
# ----------------------------------------------------------------------------
def fixed_point_staffing(lam, solve_for_creq, W_bar, mu_scale=1.0,
                         max_iter=8, damping=0.5, tol=1e-3, verbose=True):
    """Iterate the dimensioning/rostering loop to a fixed point.

    solve_for_creq(c_req) must run the roster against a requirement and return the
    EFFECTIVE staffing it actually delivered (an NP x 24 array).  Everything else
    -- how the roster is solved, which policy is used -- is left to the caller, so
    this works for the static plan, the redeployed plan, or any other policy.

    The update: where a station-hour misses the target, raise its requirement by
    the shortfall implied by the achieved wait, damped to avoid oscillation.

    Returns the history of iterates and a convergence flag.  If the iteration does
    not settle, that is REPORTED -- it is a property of the map, not a failure to
    be hidden.
    """
    MU = np.array([qp.MU[POOL_NAMES[n]] for n in range(NP)], float) * mu_scale
    # start from the classical open-loop requirement
    c_req = np.zeros((NP, 24))
    for n in range(NP):
        for h in OP_HOURS:
            c = qp.required_servers(lam[n, h], MU[n], W_bar=W_bar)
            c_req[n, h] = c
    hist = []
    converged = False
    for k in range(max_iter):
        delivered = solve_for_creq(c_req)
        sl = achieved_service_level(lam, delivered, W_bar, mu_scale=mu_scale)
        hist.append(dict(iter=k, c_req=c_req.copy(), delivered=delivered.copy(),
                         mean_wait=sl["mean_wait"],
                         pct_met=sl["pct_patients_target_met"],
                         pct_sat=sl["pct_patients_saturated"]))
        if verbose:
            print(f"  iter {k}: requirement {c_req[:, OP_HOURS].sum():6.0f} | "
                  f"delivered {delivered[:, OP_HOURS].sum():6.1f} | "
                  f"achieved wait {sl['mean_wait']*60:5.1f} min | "
                  f"target met {sl['pct_patients_target_met']:5.1f}%")
        # update: raise the requirement where the target was missed
        new = c_req.copy()
        for n in range(NP):
            for h in OP_HOURS:
                if lam[n, h] <= 0:
                    continue
                if not sl["met"][n, h]:
                    need = qp.required_servers(lam[n, h], MU[n], W_bar=W_bar)
                    gap = max(0.0, need - delivered[n, h])
                    new[n, h] = c_req[n, h] + damping * gap
        if np.max(np.abs(new - c_req)) < tol:
            converged = True
            break
        c_req = new
    return dict(history=hist, converged=converged, final_c_req=c_req,
                iterations=len(hist))


# ----------------------------------------------------------------------------
def main():
    """Demonstrate the loop on the baseline scenario, for the STATIC plan and the
    REDEPLOYED plan, so the achieved service level can be compared like for like."""
    import scenario as sc
    import roster as pr
    import phase3_orchestrator as orch

    scn = sc.make_scenario()
    W_bar = scn["W_bar"]
    prm = sc.planner_params(scn)
    lam = qp.node_arrivals(prm)["lam_node"]
    mu_scale = float(scn.get("mu_scale", 1.0))

    print("=== Closing the loop: what wait did the roster actually deliver? ===")
    print(f"scenario: {scn['daily_volume']:.0f} patients/day, "
          f"target {W_bar*60:.0f} min, {sum(scn['counts'].values())} staff")

    workers = pr.establishment_from_scenario(scn)
    c_req = qp.staffing_table(prm, W_bar=W_bar)["c_req"]
    wr = orch.ward_rounds_of(scn)
    rp = pr.make_roster_params(); rp["time_limit_s"] = 30.0
    sol = pr.solve_day(c_req, workers, rp=rp, ward_rounds=wr)
    if not sol.get("feasible"):
        print("day not solved"); return

    print(f"\nrequirement  : {c_req[:, OP_HOURS].sum():.0f} effective-server-hours")
    print(f"delivered    : {sol['assign_eff'][:, OP_HOURS].sum():.1f}")
    print(f"shortfall    : {sol['total_shortfall']:.1f}  "
          f"<- what the thesis currently reports")

    sl = achieved_service_level(lam, sol["assign_eff"], W_bar, mu_scale=mu_scale)
    report(sl, W_bar, "ACHIEVED SERVICE LEVEL  <- what patients actually experienced")

    print("\n--- interpretation ---")
    print("  The shortfall figure counts unmet CAPACITY.  The service level counts")
    print("  what that meant for PATIENTS.  They are not proportional: because the")
    print("  waiting time is convex in the server count, a station just below its")
    print("  requirement degrades gently, while one at the stability edge does not")
    print("  degrade at all -- it saturates, and the queue grows without bound.")
    print("  Reporting both is what closes the loop between the queueing model and")
    print("  the roster it produced.")


if __name__ == "__main__":
    main()