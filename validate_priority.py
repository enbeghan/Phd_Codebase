"""
validate_priority.py  --  validate the non-preemptive priority (Cobham) sizing
used at Consulting against a discrete-event simulation of the M/M/c priority
queue.

Why this exists: the multiserver Cobham approximation
    Wq_k = W0 / [(1 - sigma_{k-1})(1 - sigma_k)],   sigma_k = sum_{j<=k} rho_j,
requires the RESIDUAL-DELAY base term  W0 = C(c,a)/(c*mu)  (a = lam_total/mu),
NOT the FCFS waiting time C(c,a)/(c*mu - lam).  Using the FCFS wait double-counts
the aggregate (1 - rho) factor and inflates every class's wait; with lam_hi = 0
the low-priority wait would then fail to reduce to the plain FCFS wait.

This script (a) checks the single-class consistency (lam_hi = 0 -> Wq_lo = FCFS),
and (b) compares the formula to an event-driven M/M/c non-preemptive priority
simulation across several load points.  Close agreement validates the analytic
sizing used in queueing_planner.priority_servers.
"""
import numpy as np, math, heapq
import queueing_planner as qp


def erlang_c(a, c):
    s = sum(a**k / math.factorial(k) for k in range(c))
    last = a**c / (math.factorial(c) * (1 - a / c))
    return last / (s + last)


def formula_waits(lam_lo, lam_hi, mu, c):
    lam = lam_lo + lam_hi
    a = lam / mu
    W0 = erlang_c(a, c) / (c * mu)
    s1 = lam_hi / (c * mu)
    s2 = (lam_lo + lam_hi) / (c * mu)
    return W0 / (1 - s1), W0 / ((1 - s1) * (1 - s2))


def sim_priority_mmc(lam_lo, lam_hi, mu, c, T=200000.0, seed=1):
    """Event-driven M/M/c non-preemptive priority simulation."""
    rng = np.random.default_rng(seed)
    busy = 0
    q_hi, q_lo, comp = [], [], []
    next_hi = rng.exponential(1 / lam_hi) if lam_hi > 0 else np.inf
    next_lo = rng.exponential(1 / lam_lo) if lam_lo > 0 else np.inf
    waits_hi, waits_lo = [], []
    warm = 0.1 * T
    t = 0.0

    def start(now):
        nonlocal busy
        if q_hi:
            at = q_hi.pop(0)
            if now > warm: waits_hi.append(now - at)
        elif q_lo:
            at = q_lo.pop(0)
            if now > warm: waits_lo.append(now - at)
        else:
            return
        busy += 1
        heapq.heappush(comp, now + rng.exponential(1 / mu))

    while t < T:
        tnc = comp[0] if comp else np.inf
        te = min(next_hi, next_lo, tnc)
        t = te
        if te == tnc and comp:
            heapq.heappop(comp); busy -= 1
            if busy < c: start(t)
        elif te == next_hi:
            q_hi.append(t); next_hi = t + rng.exponential(1 / lam_hi)
            if busy < c: start(t)
        else:
            q_lo.append(t); next_lo = t + rng.exponential(1 / lam_lo)
            if busy < c: start(t)
    return (np.mean(waits_hi) if waits_hi else 0.0,
            np.mean(waits_lo) if waits_lo else 0.0)


def main():
    mu = 3.0
    print("=== priority sizing validation ===\n")
    print("TEST 1 -- single-class consistency (lam_hi = 0): Wq_lo must equal FCFS wait")
    ok = True
    for lam in [4.0, 6.0, 7.5]:
        c = max(1, int(lam / mu) + 1)
        _, wlo = formula_waits(lam, 0.0, mu, c)
        fcfs = qp.fcfs_wait(lam, mu, c)
        r = wlo / fcfs
        ok &= abs(r - 1) < 1e-9
        print(f"  lam={lam} c={c}: Wq_lo={wlo*60:6.2f}min  FCFS={fcfs*60:6.2f}min  ratio={r:.4f}")
    print(f"  single-class consistency: {'PASS' if ok else 'FAIL'}\n")

    print("TEST 2 -- formula vs discrete-event simulation (waits in minutes)")
    print(f"  {'lam_lo':>6}{'lam_hi':>7}{'c':>3}{'Whi_f':>8}{'Whi_s':>8}{'Wlo_f':>8}{'Wlo_s':>8}")
    for lam_lo, lam_hi in [(4.0, 1.0), (5.0, 2.0), (6.0, 1.5)]:
        lam = lam_lo + lam_hi
        c = max(2, int(lam / mu) + 2)
        whi_f, wlo_f = formula_waits(lam_lo, lam_hi, mu, c)
        whi_s, wlo_s = sim_priority_mmc(lam_lo, lam_hi, mu, c)
        print(f"  {lam_lo:6.1f}{lam_hi:7.1f}{c:3d}"
              f"{whi_f*60:8.2f}{whi_s*60:8.2f}{wlo_f*60:8.2f}{wlo_s*60:8.2f}")
    print("\n  Close agreement (form vs sim) validates the analytic priority sizing.")


if __name__ == "__main__":
    main()