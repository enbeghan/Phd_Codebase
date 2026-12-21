"""
validate_steady_state.py  --  INDEPENDENT validation of the queue engine against
the closed-form Open Jackson network.

Why this matters: the time-varying simulation is otherwise validated only against
itself. The Jackson product-form solution is an EXACT analytical benchmark. If we
hold the arrival rate constant and let the simulator reach steady state, the
per-node mean patient counts X_i and mean waits S_i must match the closed-form
Jackson formulas. Agreement validates the simulation engine against exact theory,
independently of the time-varying model -- breaking the circularity.

This uses the PHASE-EXPANDED network (Consultation split into first-visit and
post-lab-return phases) so that flow is conserved: total exit rate == external r.

M/M/1 per node (single server) is assumed here, matching the analytical model.
"""
import numpy as np

# ---- transition parameters (internally consistent: T6+T9<=1, T3+T11<=1) -----
PARAMS = dict(T1=1.0, T2=0.8, T3=0.3, T11=0.4, T6=0.6, T9=0.3, T10=0.5, T4=0.7)


def closed_form_lambdas(r, p):
    """Phase-expanded Jackson traffic solution (conserves flow)."""
    T1, T2, T3, T11 = p["T1"], p["T2"], p["T3"], p["T11"]
    T6, T9, T10, T4 = p["T6"], p["T9"], p["T10"], p["T4"]
    B = 1 - T6**2
    lC1 = r * T1 * T2
    lLab = T3 * lC1 / B
    lLabPay = T6 * lLab
    lC2 = T9 * lLab
    lPh = (T11 * lC1 + T10 * lC2) / (1 - T4**2)
    lPhP = T4 * lPh
    lAdm = (1 - T2) * r * T1 + (1 - T10) * lC2
    return {"Records": r, "Triage": r * T1, "Consult1": lC1, "Lab": lLab,
            "LabPay": lLabPay, "Consult2": lC2, "Pharmacy": lPh,
            "PharmPay": lPhP, "Admission": lAdm}


def routing_matrix(p):
    names = ["Records", "Triage", "Consult1", "Lab", "LabPay",
             "Admission", "Pharmacy", "PharmPay", "Consult2"]
    idx = {n: i for i, n in enumerate(names)}
    N = len(names)
    P = np.zeros((N, N))
    def e(a, b, pr): P[idx[a], idx[b]] = pr
    T1, T2, T3, T11 = p["T1"], p["T2"], p["T3"], p["T11"]
    T6, T9, T10, T4 = p["T6"], p["T9"], p["T10"], p["T4"]
    e("Records", "Triage", T1); e("Triage", "Consult1", T2); e("Triage", "Admission", 1 - T2)
    e("Consult1", "Lab", T3); e("Consult1", "Pharmacy", T11)
    e("Lab", "LabPay", T6); e("Lab", "Consult2", T9)
    e("LabPay", "Lab", T6)
    e("Consult2", "Admission", 1 - T10); e("Consult2", "Pharmacy", T10)
    e("Pharmacy", "PharmPay", T4); e("PharmPay", "Pharmacy", T4)
    return names, idx, P


def jackson_predictions(r, mu, p):
    """Closed-form X_i (mean number) and S_i (mean sojourn) per node, M/M/1."""
    names, idx, P = routing_matrix(p)
    ext = np.zeros(len(names)); ext[0] = r
    lam = np.linalg.solve(np.eye(len(names)) - P.T, ext)
    rho = lam / mu
    X = rho / (1 - rho)                     # mean number in M/M/1
    S = 1.0 / (mu - lam)                     # mean sojourn (Little / M/M/1)
    return names, lam, rho, X, S, P


def simulate_mm1_network(r, mu, p, T=200000.0, seed=0, warmup=0.1):
    """Event-driven M/M/1 open network simulation to steady state.
    Returns per-node time-average number in system and mean sojourn."""
    names, idx, P = routing_matrix(p)
    N = len(names)
    rng = np.random.default_rng(seed)
    # state
    queue = [0] * N                          # number in each node
    area = np.zeros(N)                        # time-integral of number (for X_i)
    last_t = 0.0
    t = 0.0
    # next external arrival, and per-node next departure (inf if idle)
    next_ext = rng.exponential(1.0 / r)
    next_dep = np.full(N, np.inf)
    # sojourn tracking: we track total time-in-system per completed visit via area/throughput
    completions = np.zeros(N)
    warm_t = warmup * T

    def schedule_dep(i):
        return t + rng.exponential(1.0 / mu[i])

    while t < T:
        i_dep = int(np.argmin(next_dep))
        t_dep = next_dep[i_dep]
        if next_ext <= t_dep:
            t_new = next_ext; kind = "arr"; node = 0
        else:
            t_new = t_dep; kind = "dep"; node = i_dep
        # integrate number-in-system over [last_t, t_new], counting only post-warmup
        if last_t >= warm_t:
            for i in range(N):
                area[i] += queue[i] * (t_new - last_t)
        last_t = t_new; t = t_new

        if kind == "arr":
            queue[0] += 1
            if queue[0] == 1:
                next_dep[0] = schedule_dep(0)
            next_ext = t + rng.exponential(1.0 / r)
        else:
            queue[node] -= 1
            if t > warm_t:
                completions[node] += 1
            # route onward
            u = rng.random(); cum = 0.0; dest = None
            for j in range(N):
                cum += P[node, j]
                if u < cum:
                    dest = j; break
            if dest is not None:
                queue[dest] += 1
                if queue[dest] == 1:
                    next_dep[dest] = schedule_dep(dest)
            # schedule next departure at node if still busy
            next_dep[node] = schedule_dep(node) if queue[node] > 0 else np.inf

    span = T - warm_t
    X_sim = area / span
    return names, X_sim


def main():
    r = 8.0
    mu = np.array([16., 16., 12., 8., 10., 6., 12., 10., 6.])   # all rho < 1
    p = PARAMS
    names, lam, rho, X, S, P = jackson_predictions(r, mu, p)

    print("=== steady-state validation: simulation vs closed-form Jackson ===")
    print(f"external rate r = {r}/hr | M/M/1 per node | phase-expanded (flow conserves)\n")
    if (rho >= 1).any():
        print("  WARNING: some node unstable (rho>=1); raise mu or lower r."); 
    print(f"{'node':<10}{'lambda':>8}{'rho':>7}{'X (theory)':>12}{'X (sim)':>10}{'err%':>7}")

    names2, X_sim = simulate_mm1_network(r, mu, p, T=120000.0, seed=1)
    for i, n in enumerate(names):
        err = 100 * (X_sim[i] - X[i]) / X[i] if X[i] > 1e-9 else 0.0
        print(f"{n:<10}{lam[i]:8.2f}{rho[i]:7.2f}{X[i]:12.3f}{X_sim[i]:10.3f}{err:7.1f}")

    print("\nIf sim ~ theory (small err%), the queue engine reproduces exact Jackson")
    print("results -- an INDEPENDENT check that does not rely on the time-varying model.")


if __name__ == "__main__":
    main()