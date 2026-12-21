"""
staff_roles.py  --  roles, eligibility a_{r,n}, and productivity q_{r,n}.

This file no longer DEFINES the node list or the eligibility itself -- that now
lives in ONE place, model_schema.py, and this module simply re-exports it under
the names the rest of the codebase already uses (POOL_NAMES, PIDX, NP,
ROLE_ELIGIBILITY, skill_matrix).  Because everything is imported from the schema,
staff_roles and queueing_planner can no longer disagree about what column 2 means.

New in this version: productivity_matrix()/prod(), so the roster can weight an
assisting nurse below a doctor instead of counting them as equal bodies.
"""
import numpy as np
import model_schema as schema

# ---- re-exports (backward-compatible names) --------------------------------
POOL_NAMES = schema.NODES                 # canonical node order (now VitalCheck, Ward)
PIDX = schema.NIDX                        # name -> column index
NP = schema.NP
ROLES = schema.ROLES
ROLE_ELIGIBILITY = schema.ELIGIBILITY     # a_{r,n} as role -> [nodes]


def skill_matrix() -> np.ndarray:
    """a[role, node] in {0,1}: may a worker of that role serve that node?"""
    return schema.eligibility_matrix()


def productivity_matrix() -> np.ndarray:
    """q[role, node] in [0,1]: capacity one such worker delivers there."""
    return schema.productivity_matrix()


def prod(role, node) -> float:
    """Scalar productivity of one `role` worker at `node`."""
    return schema.prod(role, node)


if __name__ == "__main__":
    a = skill_matrix()
    print("Eligibility a[role, node] (1 = eligible)\n")
    print("".ljust(12) + "".join(f"{schema.DISPLAY[p][:4]:>6}" for p in POOL_NAMES))
    for r, role in enumerate(ROLES):
        print(role.ljust(12) + "".join(f"{a[r, n]:>6d}" for n in range(NP)))

    # q = productivity_matrix()
    # print("\nProductivity q[role, node] (effective-server contribution)\n")
    # print("".ljust(12) + "".join(f"{schema.DISPLAY[p][:4]:>6}" for p in POOL_NAMES))
    # for r, role in enumerate(ROLES):
    #     print(role.ljust(12) + "".join(f"{q[r, n]:>6.2f}" for n in range(NP)))