"""
phase5_prcc.py  --  Phase 5 sensitivity analysis (functions-only).

Partial Rank Correlation Coefficients (PRCC) -- the standard sensitivity measure
for Latin-Hypercube designs (Helton & Davis 2003).  For each input factor it
reports the monotone association with a response AFTER removing the (rank-linear)
influence of every other factor, so correlated or compensating factors don't
masquerade for one another.

Method (per factor i, response y):
  1. rank-transform all factors and the response;
  2. regress rank(x_i) on the other ranked factors  -> residual a;
     regress rank(y)   on the other ranked factors  -> residual b;
  3. PRCC_i = Pearson(a, b);
  4. significance via t = PRCC * sqrt((N-k-1)/(1-PRCC^2)), df = N-k-1.

Reads phase4_sweep_results.csv.  If that sweep is too small (N must comfortably
exceed the factor count k), a synthetic self-test with a known driver runs
instead, so the implementation can be validated before the full sweep exists.
"""
import csv
import numpy as np
from scipy.stats import rankdata, t as tdist

try:
    from phase4_sweep import FACTORS, RESPONSES
    FACTOR_NAMES = list(FACTORS)
except Exception:                       # standalone fallback
    FACTOR_NAMES = ["daily_volume", "establishment_scale", "absence_rate",
                    "mid_absence_rate", "p_ready", "peakedness",
                    "ward_round_load", "shock_mult_hi"]
    RESPONSES = ["sh_static", "sh_redeploy", "qh_static", "qh_redeploy",
                 "redeploy_gain_pct", "queue_gain_pct", "moves"]


# ----------------------------------------------------------------------------
# core PRCC
# ----------------------------------------------------------------------------
def _residual(target_rank, others_rank):
    """Residual of target after least-squares regression on others (+ intercept)."""
    Z = np.column_stack([others_rank, np.ones(len(target_rank))])
    coef, *_ = np.linalg.lstsq(Z, target_rank, rcond=None)
    return target_rank - Z @ coef


def prcc(X, y):
    """PRCC and two-sided p-value for every column of X against y."""
    N, k = X.shape
    Rx = np.column_stack([rankdata(X[:, j]) for j in range(k)])
    Ry = rankdata(y)
    df = N - k - 1
    out = []
    for i in range(k):
        others = np.delete(Rx, i, axis=1)
        a = _residual(Rx[:, i], others)
        b = _residual(Ry, others)
        sa, sb = a.std(), b.std()
        rho = float(np.corrcoef(a, b)[0, 1]) if sa > 1e-12 and sb > 1e-12 else 0.0
        if df > 0 and abs(rho) < 1.0:
            tstat = rho * np.sqrt(df / (1.0 - rho * rho))
            p = float(2.0 * tdist.sf(abs(tstat), df))
        else:
            p = float("nan")
        out.append((rho, p))
    return out, df


# ----------------------------------------------------------------------------
# IO + reporting
# ----------------------------------------------------------------------------
def load_results(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    # Guard against a STALE sweep CSV written by an older factor set: report the
    # mismatch clearly instead of dying on a KeyError deep in the array build.
    if rows:
        missing = [n for n in FACTOR_NAMES if n not in rows[0]]
        if missing:
            raise SystemExit(
                f"Sweep CSV '{path}' is STALE -- it is missing factor column(s): "
                f"{', '.join(missing)}.\n"
                f"It has {len(rows[0])} columns; the current design has "
                f"{len(FACTOR_NAMES)} factors.  Re-run phase4_sweep.py to regenerate it.")
    X = np.array([[float(r[name]) for name in FACTOR_NAMES] for r in rows])
    # responses = the modelled outputs PLUS the operational-outcome columns
    resp_cols = list(RESPONSES) + ["failure_rate", "solved_fraction"]

    # A scenario that solved only SOME of its days contributes performance figures
    # averaged over an unrepresentative (easier) subset of days.  Including those
    # biases the sensitivity analysis, so PERFORMANCE responses are conditioned on
    # scenarios where every day solved.  FEASIBILITY responses (and the
    # deterministic loss_pct) legitimately use all scenarios -- excluding the hard
    # ones there would defeat the purpose of measuring failure.
    complete = np.array([str(r.get("all_days_solved", "0")).strip() in ("1", "1.0", "True")
                         for r in rows])
    ALL_SCENARIO_RESPONSES = {"failure_rate", "solved_fraction", "loss_pct"}

    Y = {}
    for resp in resp_cols:
        if rows and resp in rows[0]:
            vals = np.array([float(r[resp]) if r[resp] not in ("", "nan") else np.nan
                             for r in rows])
            if resp not in ALL_SCENARIO_RESPONSES:
                vals = vals.copy()
                vals[~complete] = np.nan          # drop partially-solved scenarios
            Y[resp] = vals
    n_complete = int(complete.sum())
    print(f"[phase5] {len(rows)} scenarios; {n_complete} fully solved. "
          f"Performance responses use N={n_complete} (complete scenarios only); "
          f"failure_rate / solved_fraction / loss_pct use N={len(rows)}.")
    return X, Y



def _pfmt(p):
    """Publication formatting: never print a p-value as 0.000."""
    if np.isnan(p):
        return "     n/a"
    return "  <0.001" if p < 0.001 else f"{p:>8.3f}"

def _stars(p):
    """Publication convention: *** p<0.001, ** p<0.01, * p<0.05, dagger p<0.10."""
    if np.isnan(p): return "   "
    if p < 0.001: return "***"
    if p < 0.01:  return "** "
    if p < 0.05:  return "*  "
    if p < 0.10:  return "\u2020  "      # dagger = trend only, NOT significant
    return "   "


def bh_fdr(pvals, alpha=0.05):
    """Benjamini-Hochberg FDR correction.  With ~19 factors x ~10 responses we run
    roughly 190 tests, so uncorrected p-values overstate significance.  Returns the
    adjusted (q) values in the original order."""
    p = np.asarray(pvals, float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    idx = np.where(ok)[0]
    if idx.size == 0:
        return q
    order = idx[np.argsort(p[idx])]
    m = order.size
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        val = p[i] * m / (rank + 1)
        prev = min(prev, val)
        q[i] = min(prev, 1.0)
    return q


def report(X, Y, responses=("qh_static", "qh_redeploy", "queue_gain_pct",
                            "sh_static", "sh_redeploy", "redeploy_gain_pct",
                            "moves", "worst_node_qh", "loss_pct",
                            "failure_rate", "solved_fraction")):
    """PRCC for a spread of responses so the sensitivity story distinguishes:
    what drives ABSOLUTE congestion (qh_*), the VALUE of redeployment (*_gain_pct),
    operational EFFORT (away_hours, transitions), BOTTLENECK severity
    (live_worst_node_qh), and SOLVER NON-COMPLETION (failure_rate -- note this
    measures the OPTIMISER failing to finish, NOT hospital operational failure;
    operational failure is ward_round_shortfall / min_consult_shortfall /
    supervision+capacity violations, reported separately)."""
    for resp in responses:
        if resp not in Y:
            continue
        y = Y[resp]
        mask = ~np.isnan(y)                       # drop infeasible/NaN scenarios (per response)
        Xr, yr = X[mask], y[mask]
        n_use = Xr.shape[0]
        if n_use < X.shape[1] + 2:                # PRCC needs N comfortably > k
            print(f"\nPRCC vs {resp}: only {n_use} usable rows (< k+2) -- skipped")
            continue
        res, df = prcc(Xr, yr)
        # Benjamini-Hochberg across the k factors of THIS response, so significance
        # survives the multiple-testing burden of a 19-factor design.
        qvals = bh_fdr([p for _, p in res])
        ranked = sorted(zip(FACTOR_NAMES, res, qvals), key=lambda t: -abs(t[1][0]))
        print(f"\nPRCC vs {resp}   (N={n_use}, df={df})")
        print(f"  {'factor':<22}{'PRCC':>8}  sig   {'p-value':>8}  {'q (BH-FDR)':>10}")
        for name, (rho, p), q in ranked:
            print(f"  {name:<22}{rho:>+8.3f}  {_stars(q)}  {_pfmt(p)}  {_pfmt(q)}")


# ----------------------------------------------------------------------------
# synthetic self-test (validates the estimator before the full sweep exists)
# ----------------------------------------------------------------------------
def self_test(n=120, seed=1):
    rng = np.random.default_rng(seed)
    k = len(FACTOR_NAMES)
    X = rng.uniform(0, 1, size=(n, k))
    # known truth: factor 0 strong +, factor 3 moderate -, factor 6 weak +, rest noise
    y = (2.5 * X[:, 0] - 1.4 * X[:, 3] + 0.6 * X[:, 6]
         + 0.3 * rng.standard_normal(n))
    print(f"=== PRCC self-test (synthetic, N={n}) ===")
    print("planted: +strong factor0, -moderate factor3, +weak factor6, rest null")
    res, df = prcc(X, y)
    ranked = sorted(zip(FACTOR_NAMES, res), key=lambda t: -abs(t[1][0]))
    print(f"  {'factor (index)':<22}{'PRCC':>8}  sig   {'p-value':>8}")
    for name, (rho, p) in ranked:
        idx = FACTOR_NAMES.index(name)
        print(f"  {name:<18}({idx}){rho:>+8.3f}  {_stars(p)}  {_pfmt(p)}")


def main():
    # Look for the sweep CSV next to THIS script first (so it works wherever the
    # project lives), then fall back to the outputs directory.  Accepts an explicit
    # path as argv[1].
    import os, sys
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = ([sys.argv[1]] if len(sys.argv) > 1 else []) + [
        os.path.join(here, "phase4_sweep_results.csv"),
        os.path.join(os.getcwd(), "phase4_sweep_results.csv"),
        "/mnt/user-data/outputs/phase4_sweep_results.csv",
    ]
    path = next((p for p in candidates if os.path.exists(p)), candidates[-1])
    print(f"[phase5] reading sweep: {path}")
    try:
        X, Y = load_results(path)
    except FileNotFoundError:
        X = None
    k = len(FACTOR_NAMES)
    if X is not None and X.shape[0] >= k + 5:
        print(f"=== Phase 5 PRCC on {path} ===")
        report(X, Y)
        print("\n--- how to read this ---")
        print("  PRCC in [-1,1] ranks each factor's MONOTONE influence on a response after")
        print("  partialling out all other factors (so correlations between inputs don't")
        print("  confound it). Sign = direction; |PRCC| = strength; stars = significance.")
        print("  Compare responses, not just factors: drivers of ABSOLUTE congestion (qh_*)")
        print("  differ from drivers of the VALUE of redeployment (*_gain_pct) and of")
        print("  FAILURE (failure_rate). A factor can raise backlog yet also raise the gain")
        print("  from flexibility -- both are worth reporting, and they answer different")
        print("  questions for the thesis.")
    else:
        have = 0 if X is None else X.shape[0]
        print(f"Sweep has N={have} rows for k={k} factors -- too few for PRCC "
              f"(need N comfortably > k; aim for 100-200).")
        print("Running the synthetic self-test to validate the estimator instead.\n")
        self_test()
        print("\nWhen the full sweep CSV is ready, this script auto-switches to it.")


if __name__ == "__main__":
    main()
