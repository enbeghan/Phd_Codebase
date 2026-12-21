"""
phase4_sweep.py  --  Phase 4 (functions-only).

Phase 3 sampled realised DAYS under one set of conditions.  Phase 4 sweeps the
CONDITIONS themselves for the same OPD: a Latin Hypercube over the scenario-level
factors (demand level,
staffing adequacy, absence, returner driver, peakedness, ward-round load, surge
severity), running the full pipeline at each point and recording inputs together
with outputs.

The result is one tidy matrix -- one row per sampled scenario, columns =
factors + response metrics -- written to CSV.  That matrix is the direct input
to the Phase 5 PRCC sensitivity analysis.

Per scenario the committed roster is built once, then a handful of realised days
are played and scored in BOTH domains from a shared pair of solves per day:
  * shortfall domain : static vs redeploy (vs c_req)
  * queue domain     : static (frozen committed plan) vs redeployed (re-planned
                     on the realised day) -- the same policy pair as the
                     shortfall domain, scored in patient backlog
"""
import csv
import os
import numpy as np
from scipy.stats import qmc, spearmanr

import queueing_planner as qp
import model_schema as schema
import scenario as sc
import roster as pr
import phase3_orchestrator as orch
import phase3_queue as q

# ----------------------------------------------------------------------------
# the design : scenario-level factors and their ranges
# ----------------------------------------------------------------------------
FACTORS = {
    "daily_volume":        (80.0, 160.0),   # mean demand level
    "establishment_scale": (0.85, 1.20),    # staffing adequacy (scales all roles)
    "absence_rate":        (0.02, 0.12),    # whole-day absence
    "mid_absence_rate":    (0.00, 0.15),    # mid-shift absence
    "p_ready":             (0.40, 0.80),    # lab same-day ready (drives returners)
    "peakedness":          (0.80, 1.50),    # sharpness of the morning crush
    "ward_round_load":     (0.0, 6.0),      # doctor-equivalents on rounds
    "shock_mult_hi":       (1.6, 3.0),      # surge severity ceiling
    # milestone 3 : per-worker skills + the uncertain rates/probabilities
    "cert_rate":           (0.50, 1.00),    # share of workers holding each certifiable skill
    "trainee_rate":        (0.00, 0.25),    # share of workers who are reduced-productivity trainees
    "mu_scale":            (0.80, 1.20),    # service-speed multiplier (LHS on service rates)
    "p_lab":               (0.26, 0.34),    # lab-referral branch probability (LHS)
    "lab_turnaround_h":    (1.0, 4.0),      # lab turnaround: sample->result availability, 1-4h by test type
}
# centralize the uncertain-rate ranges on the schema (single source, review 14)
FACTORS["p_ready"] = schema.PROB_RANGE["p_ready"]
FACTORS["p_lab"]   = schema.PROB_RANGE["p_lab"]
FACTORS["p_pharm"] = schema.PROB_RANGE["p_pharm"]
FACTORS["p_ext"]   = schema.PROB_RANGE["p_ext"]
FACTORS["p_adm1"]  = schema.PROB_RANGE["p_adm1"]
FACTORS["p_lab_pay"] = schema.PROB_RANGE["p_lab_pay"]
FACTORS["mu_scale"] = schema.MU_SCALE_RANGE   # centralized on the schema (review 7)
FACTORS["wait_lag_h"] = schema.LAG_RANGE   # MEAN transit lag 5-60 min; per-node profile applied by schema.LAG_WEIGHTS
FACTORS["W_bar"] = schema.W_BAR_RANGE   # patient wait-time target, 10-45 min (sizes c_req)

BASE_COUNTS = sc.default_scenario()["counts"]

RESPONSES = ["sh_static", "sh_redeploy", "qh_static", "qh_redeploy",
             "redeploy_gain_pct", "queue_gain_pct", "d_sh", "d_qh",
             "moves", "worst_node_qh",
             "wr_short", "mc_short", "op_feasible", "loss_pct"]


def scenario_from_point(point, n_days, seed):
    scn = sc.make_scenario(n_eval_days=n_days, seed=seed)
    for k, v in point.items():
        if k == "establishment_scale":
            scn["counts"] = {r: max(1, int(round(c * v))) for r, c in BASE_COUNTS.items()}
        elif k == "ward_round_load":
            scn["ward_round_load"] = int(round(v))
        else:
            scn[k] = float(v)
    return sc.validate_scenario(scn)          # re-validate mutated scenario (review 10)


def sample_scenarios(n, seed=0):
    names = list(FACTORS)
    lo = np.array([FACTORS[k][0] for k in names])
    hi = np.array([FACTORS[k][1] for k in names])
    u = qmc.LatinHypercube(d=len(names), seed=seed).random(n)
    return names, lo + u * (hi - lo)


# ----------------------------------------------------------------------------
# one scenario : build roster, play realised days, score both domains
# ----------------------------------------------------------------------------
def evaluate_scenario(scn, mp, day_limit_s):
    workers, month = orch.build_committed_roster(scn, mp=mp)
    if not month["feasible"]:
        return None
    pattern = month["pattern"]
    W = len(workers)
    vol, shk = orch.sample_factors(scn)
    rp = pr.default_roster_params()
    rp["time_limit_s"] = day_limit_s
    Mmax = rp["Mmax"]
    mean_req = orch.c_req_for(scn, scn["daily_volume"])

    acc = {k: [] for k in ["sh_static", "sh_redeploy", "qh_static",
                           "qh_redeploy", "moves", "worst_node_qh",
                           "wr_short", "mc_short", "op_feasible"]}
    wr = orch.ward_rounds_of(scn)
    attempted = failed = 0
    for d in range(scn["n_eval_days"]):
        attempted += 1
        day_shifts = {w: (pattern[w][d] if pattern[w][d] != "-" else None) for w in range(W)}

        # FIRST STAGE: commit the daily roster (z + f) on the mean day
        committed = pr.solve_day(mean_req, workers, rp=rp, fix_shifts=day_shifts, ward_rounds=wr)
        if not committed["feasible"]:
            failed += 1; continue

        # Shared per-day streams (same as Phase 3), so a failed day cannot shift the
        # random realisation of later days and the sweep sees the SAME realised days
        # as the Phase 3 experiments.
        streams = orch.day_streams(scn, d)
        shock_on = streams["shock"].random() < scn["shock_prob"]
        shock_hours = ()
        if shock_on:
            h0 = int(streams["shock"].integers(0, 12 - scn["shock_len"] + 1))
            shock_hours = tuple(range(h0, h0 + scn["shock_len"]))
        beta = float(shk[d]) if shock_on else 1.0
        whole, mid_who, unavail = orch.realised_absences(scn, day_shifts, streams)

        creq = orch.c_req_for(scn, scn["daily_volume"] * vol[d])
        if shock_on:
            creq = orch.apply_shock(creq, scn, shock_hours[0], beta)

        # SECOND STAGE: TRUE RECOURSE -- committed roster fixed, only x,m adapt
        solR = pr.solve_day(creq, workers, rp=rp, fix_roster=committed["roster"],
                            unavail=unavail, ward_rounds=wr)
        if not solR["feasible"]:
            failed += 1; continue

        acc["sh_static"].append(orch._static_shortfall(committed, creq, unavail, workers))
        acc["sh_redeploy"].append(solR["total_shortfall"])

        lam = q.node_lambda(scn, scn["daily_volume"] * vol[d], shock_hours, beta)
        A = q.draw_arrivals(lam, streams["arrival"])
        mu_scale = float(scn.get("mu_scale", 1.0))
        srv_seed = int(scn["seed"]) * 1000 + d          # common random numbers

        # STATIC = the committed HOURLY plan, frozen (degraded only by absence)
        d_static = q.simulate(
            pr.static_plan_coverage(committed["worker_nodes"], workers, unavail), A,
            rng=np.random.default_rng(srv_seed), mu_scale=mu_scale)
        # REDEPLOYED = committed roster fixed, hourly placement re-planned for the day
        d_redep = q.simulate(solR["assign_eff"], A,
                             rng=np.random.default_rng(srv_seed), mu_scale=mu_scale)

        acc["qh_static"].append(d_static["total"])
        acc["qh_redeploy"].append(d_redep["total"])
        acc["worst_node_qh"].append(float(d_redep["by_node"].max()))
        acc["moves"].append(solR.get("redeployments", 0))
        acc["wr_short"].append(solR.get("ward_round_shortfall", 0))
        acc["mc_short"].append(solR.get("min_consult_shortfall", 0))
        acc["op_feasible"].append(1.0 if solR.get("operationally_feasible", True) else 0.0)

    if not acc["sh_static"]:
        return dict(days_attempted=attempted, days_solved=0, days_failed=failed)
    m = {k: float(np.mean(v)) for k, v in acc.items()}
    m["days_attempted"] = attempted
    m["days_solved"] = attempted - failed
    m["days_failed"] = failed
    m["redeploy_gain_pct"] = (100.0 * (m["sh_static"] - m["sh_redeploy"]) / m["sh_static"]
                              if m["sh_static"] > 0 else 0.0)
    m["loss_pct"] = qp.loss_to_followup(sc.planner_params(scn))["total_loss_pct"]  # access outcome
    m["queue_gain_pct"] = (100.0 * (m["qh_static"] - m["qh_redeploy"]) / m["qh_static"]
                           if m["qh_static"] > 0 else 0.0)
    # ABSOLUTE improvements as well as percentages: a percentage gain is sensitive to
    # its denominator (a big % off a tiny backlog is operationally trivial), so the
    # raw queue-hours / effective-server-hours saved are reported alongside.
    m["d_qh"] = m["qh_static"] - m["qh_redeploy"]      # queue-hours saved per day
    m["d_sh"] = m["sh_static"] - m["sh_redeploy"]      # eff-server-hours saved per day
    return m


# ----------------------------------------------------------------------------
# the sweep
# ----------------------------------------------------------------------------
def run_sweep(n_scen=5, n_days=200, seed=0, mp=None, day_limit_s=300.0, out_csv=None, verbose=True):
    mp = mp or dict(max_blocks=2, c_slack=200, time_limit_s=25.0)
    names, X = sample_scenarios(n_scen, seed=seed)
    rows = []
    for i in range(n_scen):
        point = {names[j]: X[i, j] for j in range(len(names))}
        scn = scenario_from_point(point, n_days=n_days, seed=seed + i)
        m = evaluate_scenario(scn, mp, day_limit_s)
        solved = m.get("days_solved", 0) if m else 0
        attempted = (m or {}).get("days_attempted", 0)
        feasible = 1 if solved > 0 else 0
        all_days = 1 if (attempted > 0 and solved == attempted) else 0
        # ALWAYS record the scenario (review 23/24) -- dropping the hard ones
        # biases the sensitivity analysis toward easy, feasible conditions.
        row = {**point,
               # the model rounds ward_round_load to an integer number of doctors;
               # record the value ACTUALLY used, not the raw LHS draw
               "ward_round_load": int(round(point.get("ward_round_load", 0))),
               "feasible": feasible,
               "all_days_solved": all_days,
               "days_attempted": attempted,
               "days_solved": solved,
               "days_failed": (m or {}).get("days_failed", 0),
               "solved_fraction": (solved / attempted) if attempted else 0.0,
               "failure_rate": ((attempted - solved) / attempted) if attempted else 1.0}
        for k in RESPONSES:
            row[k] = (m or {}).get(k, float("nan")) if feasible else float("nan")
        rows.append(row)
        if verbose:
            if feasible:
                print(f"  scenario {i:>2} | vol {point['daily_volume']:5.0f} "
                      f"scale {point['establishment_scale']:.2f} | "
                      f"solved {solved}/{row['days_attempted']} | "
                      f"redeploy gain {m['redeploy_gain_pct']:4.0f}% | queue gain {m['queue_gain_pct']:4.0f}%")
            else:
                print(f"  scenario {i:>2} | vol {point['daily_volume']:5.0f} : "
                      f"no solvable days ({row['days_failed']} failed) -- recorded, not dropped")

        if out_csv:                      # save after EVERY scenario: a crash keeps what is done
            _write_sweep(out_csv, rows)
    return names, rows


def _write_sweep(out_csv, rows):
    cols = (list(FACTORS) + ["feasible", "all_days_solved", "days_attempted",
            "days_solved", "days_failed", "solved_fraction", "failure_rate"] + RESPONSES)
    tmp = out_csv + ".tmp"
    with open(tmp, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, out_csv)


def quick_sensitivity(names, rows, response="queue_gain_pct"):
    """Spearman rank correlation of each factor vs one response (PRCC preview).
    NaN responses (infeasible scenarios) are filtered per-factor (review 14)."""
    usable = [r for r in rows if r.get("feasible") and not np.isnan(r.get(response, np.nan))]
    if len(usable) < 4:
        return []
    y = np.array([r[response] for r in usable])
    out = []
    for k in names:
        x = np.array([r[k] for r in usable])
        rho, p = spearmanr(x, y)
        out.append((k, float(rho), float(p)))
    out.sort(key=lambda t: -abs(t[1]))
    return out


def main():
    import argparse, os
    ap = argparse.ArgumentParser(description="Phase 4 LHS sweep")
    ap.add_argument("--n-scen", type=int, default=200, help="number of LHS scenarios")
    ap.add_argument("--n-days", type=int, default=28, help="realised days per scenario")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "phase4_sweep_results.csv"),
                    help="output CSV (default: next to this script)")
    a = ap.parse_args()
    print("=== Phase 4 : LHS sweep over synthetic OPD scenarios ===")
    print(f"factors ({len(FACTORS)}): {', '.join(FACTORS)}\n")
    names, rows = run_sweep(n_scen=a.n_scen, n_days=a.n_days, seed=a.seed, out_csv=a.out)
    print(f"\ncompleted {len(rows)} scenarios -> {a.out}")
    # preview drivers for BOTH an absolute-congestion response and a value-of-
    # redeployment response (they answer different questions -- review 8/9).
    if len([r for r in rows if r.get("feasible")]) >= 4:
        for resp in ("qh_redeploy", "queue_gain_pct"):
            print(f"\nSpearman preview vs {resp}:")
            for k, rho, p in quick_sensitivity(names, rows, resp):
                print(f"  {k:<22} rho {rho:+.2f}")
    print("\nSweep complete. Feed the CSV to phase5_prcc.py for the full PRCC matrix;")
    print("repeat with another seed or a larger n_scen (e.g. 200) for robustness.")
    print("\n--- interpretation ---")
    print(f"  Each row is one synthetic OPD 'hospital-month': {len(FACTORS)} factors set by Latin")
    print("  Hypercube, evaluated over several realised days. NOTE: queue/shortfall")
    print("  averages are conditional on SOLVED days; feasibility is reported")
    print("  separately (solved_fraction / failure_rate) over ALL scenarios, so")
    print("  Phase 5 can analyse failure and performance without conflating them.")
    print("  Responses fall in three")
    print("  families -- absolute congestion (qh_*/sh_*), the VALUE of flexibility")
    print("  (*_gain_pct), and feasibility (solved_fraction/failure_rate). Infeasible")
    print("  scenarios are RECORDED, not dropped, so the sensitivity analysis is not")
    print("  biased toward easy cases. The Spearman preview above is a quick driver")
    print("  ranking; phase5_prcc.py does the proper partial-rank version.")


if __name__ == "__main__":
    main()
