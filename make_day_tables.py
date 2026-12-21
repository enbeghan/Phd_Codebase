"""
make_day_tables.py -- LaTeX tables of one illustrative day (static vs re-planned).

    python make_day_tables.py [day] [out_folder] [schedules.json]

Reads the schedules file (default week1_schedules.json) and writes, for the chosen day,
    <out>/day_cover.tex      required vs provided effective servers by station-hour
    <out>/day_morning.tex    worker-by-hour schedule, morning shift (static | re-plan)
    <out>/day_afternoon.tex  ... afternoon shift
    <out>/day_night.tex      ... night shift (static and re-plan rows)
    <out>/day_rules.tex      clinical rules and limits, hour by hour
"""
import json, sys, os
import numpy as np

DAY = sys.argv[1] if len(sys.argv) > 1 else "3"
OUT = sys.argv[2] if len(sys.argv) > 2 else "thesis_tables"
SRC = sys.argv[3] if len(sys.argv) > 3 else "week1_schedules.json"
os.makedirs(OUT, exist_ok=True)
D = json.load(open(SRC))
d = D["days"][DAY]
NODES = D["nodes"]
W = D["workers"]
CODE = {"Records": "Rec", "VitalCheck": "Vit", "Consulting": "Con", "Lab": "Lab",
        "LabResults": "LbR", "Payment": "Pay", "Pharmacy": "Phm", "Ward": "Wrd"}
LONG = {"Records": "Records", "VitalCheck": "Vital check", "Consulting": "Consulting",
        "Lab": "Laboratory", "LabResults": "Lab results", "Payment": "Payment",
        "Pharmacy": "Pharmacy", "Ward": "Ward"}
ROLE = {"Clerk": "Clerk", "Nurse": "Nurse", "Doctor": "Doctor", "LabTech": "Lab tech.",
        "Cashier": "Cashier", "Pharmacist": "Pharm."}
ROLE_ORDER = ["Doctor", "Nurse", "LabTech", "Pharmacist", "Clerk", "Cashier"]
un = set(map(tuple, d["unavail"]))
surge = set(d["surge_hours"])
rounds = set(D["ward_rounds"])
CONS, WARD = NODES.index("Consulting"), NODES.index("Ward")


def clock(h):
    return f"{(8 + h) % 24:02d}"


def head(h):
    lab = clock(h)
    if h in surge:
        lab += r"$^{s}$"
    if h in rounds:
        lab += r"$^{r}$"
    return lab


def cell(w, h, plan, other=None):
    if (w, h) in un:
        return r"\ab"
    code = CODE[NODES[plan[str(w)][str(h)]]]
    if other is not None and other[str(w)][str(h)] != plan[str(w)][str(h)]:
        return r"\ch{" + code + "}"
    return code


def wlabel(w):
    return f"W{w:02d}"


def workers_on(shift):
    ws = [int(w) for w, s in d["shifts"].items() if s == shift]
    return sorted(ws, key=lambda w: (ROLE_ORDER.index(W[w]["role"]), w))


def base(w):
    return CODE[NODES[d["base"][str(w)][0]]]


def shift_table(shift, fname, caption, label):
    hrs = D["shift_hours"][shift]
    ws = workers_on(shift)
    C, R = d["committed"], d["redeploy"]
    L = []
    L.append(r"\begin{table}[!htbp]")
    L.append(r"\centering\scriptsize")
    L.append(r"\setlength{\tabcolsep}{2.6pt}")
    L.append(r"\caption{" + caption + r"}\label{" + label + "}")
    L.append(r"\begin{tabular}{@{}lll" + "c" * len(hrs) + "@{\\hspace{8pt}}" + "c" * len(hrs) + "@{}}")
    L.append(r"\toprule")
    L.append(r" & & & \multicolumn{%d}{c}{Static (committed plan as worked)} & \multicolumn{%d}{c}{Re-planned}\\" % (len(hrs), len(hrs)))
    L.append(r"\cmidrule(lr){4-%d}\cmidrule(l){%d-%d}" % (3 + len(hrs), 4 + len(hrs), 3 + 2 * len(hrs)))
    L.append("Worker & Role & Base & " + " & ".join(head(h) for h in hrs) + " & " + " & ".join(head(h) for h in hrs) + r"\\")
    L.append(r"\midrule")
    prev = None
    for w in ws:
        role = W[w]["role"]
        if prev is not None and role != prev:
            L.append(r"\addlinespace[2pt]")
        prev = role
        row = [wlabel(w), ROLE[role], base(w)]
        row += [cell(w, h, C) for h in hrs]
        row += [cell(w, h, R, C) for h in hrs]
        L.append(" & ".join(row) + r"\\")
    L.append(r"\bottomrule")
    L.append(r"\end{tabular}")
    L.append(r"\end{table}")
    open(os.path.join(OUT, fname), "w").write("\n".join(L) + "\n")


def night_table(fname, caption, label):
    hrs = D["shift_hours"]["N"]
    ws = workers_on("N")
    C, R = d["committed"], d["redeploy"]
    L = [r"\begin{table}[!htbp]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3pt}",
         r"\caption{" + caption + r"}\label{" + label + "}",
         r"\begin{tabular}{@{}llll" + "c" * len(hrs) + "@{}}", r"\toprule",
         "Worker & Role & Base & Plan & " + " & ".join(head(h) for h in hrs) + r"\\", r"\midrule"]
    prev = None
    for w in ws:
        role = W[w]["role"]
        if prev is not None:
            L.append(r"\addlinespace[2pt]")
        prev = role
        L.append(" & ".join([wlabel(w), ROLE[role], base(w), "Static"] + [cell(w, h, C) for h in hrs]) + r"\\")
        L.append(" & ".join(["", "", "", "Re-plan"] + [cell(w, h, R, C) for h in hrs]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, fname), "w").write("\n".join(L) + "\n")


def cover_table(fname, caption, label):
    cr = np.array(d["creq_real"]); cs = np.array(d["cov_static"]); cd = np.array(d["cov_redeploy"])
    hrs = list(range(12))
    night = list(range(12, 24))

    def fmt(v, req):
        s = f"{v:.1f}".rstrip("0").rstrip(".") if abs(v - round(v)) < 1e-9 else f"{v:.1f}"
        return r"\sh{" + s + "}" if v < req - 1e-9 else s

    L = [r"\begin{table}[!htbp]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{3.2pt}",
         r"\caption{" + caption + r"}\label{" + label + "}",
         r"\begin{tabular}{@{}ll" + "c" * len(hrs) + "@{\\hspace{8pt}}cc@{}}", r"\toprule",
         r" & & \multicolumn{%d}{c}{Opening hours} & \multicolumn{2}{c}{Unmet}\\" % len(hrs),
         r"\cmidrule(lr){3-%d}\cmidrule(l){%d-%d}" % (2 + len(hrs), 3 + len(hrs), 4 + len(hrs)),
         "Station & & " + " & ".join(head(h) for h in hrs) + r" & 08--20 & 20--08\\", r"\midrule"]
    for n, name in enumerate(NODES):
        us_d = sum(max(0, cr[n, h] - cs[n, h]) for h in hrs); ur_d = sum(max(0, cr[n, h] - cd[n, h]) for h in hrs)
        us_n = sum(max(0, cr[n, h] - cs[n, h]) for h in night); ur_n = sum(max(0, cr[n, h] - cd[n, h]) for h in night)
        L.append(LONG[name] + " & Required & " + " & ".join(f"{cr[n, h]:g}" for h in hrs) + r" & & \\")
        L.append(" & Static & " + " & ".join(fmt(cs[n, h], cr[n, h]) for h in hrs) + f" & {us_d:g} & {us_n:g}" + r"\\")
        L.append(" & Re-plan & " + " & ".join(fmt(cd[n, h], cr[n, h]) for h in hrs) + f" & {ur_d:g} & {ur_n:g}" + r"\\")
        if n < len(NODES) - 1:
            L.append(r"\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, fname), "w").write("\n".join(L) + "\n")


def counts(plan, h):
    docC = sum(1 for w, hr in plan.items() if W[int(w)]["role"] == "Doctor" and hr.get(str(h)) == CONS and (int(w), h) not in un)
    nurC = sum(1 for w, hr in plan.items() if W[int(w)]["role"] == "Nurse" and hr.get(str(h)) == CONS and (int(w), h) not in un)
    docW = sum(1 for w, hr in plan.items() if W[int(w)]["role"] == "Doctor" and hr.get(str(h)) == WARD and (int(w), h) not in un)
    bodies = [sum(1 for w, hr in plan.items() if hr.get(str(h)) == n and (int(w), h) not in un) for n in range(len(NODES))]
    return docC, nurC, docW, bodies


def moves_of(plan, h):
    """Within-shift station changes into hour h (absence edges excluded)."""
    m = 0
    for w, hr in plan.items():
        w = int(w); s = d["shifts"][str(w)]
        hs = D["shift_hours"][s]
        if h in hs and h - 1 in hs and (w, h) not in un and (w, h - 1) not in un:
            if hr[str(h)] != hr[str(h - 1)]:
                m += 1
    return m


def rules_table(fname, caption, label):
    hrs = list(range(12))
    C, R = d["committed"], d["redeploy"]
    rows = {k: [] for k in ("docC", "nurC", "cap", "docW", "tgt", "mov", "con", "vit", "wrd")}
    for h in hrs:
        cs, cr_ = counts(C, h), counts(R, h)
        rows["docC"].append((cs[0], cr_[0], 1, "min"))
        rows["nurC"].append((cs[1], cr_[1], (2 * cs[0], 2 * cr_[0]), "maxpair"))
        rows["docW"].append((cs[2], cr_[2], 4 if h in rounds else 0, "tgt" if h in rounds else "max"))
        rows["mov"].append((moves_of(C, h), moves_of(R, h), 15, "max"))
        rows["con"].append((cs[3][CONS], cr_[3][CONS], 24, "max"))
        rows["vit"].append((cs[3][NODES.index("VitalCheck")], cr_[3][NODES.index("VitalCheck")], 12, "max"))
        rows["wrd"].append((cs[3][WARD], cr_[3][WARD], 8, "max"))

    def pair(a, b, lim, kind):
        def bad(v, L):
            if kind == "min":
                return v < L
            if kind == "tgt":
                return v < L
            return v > L
        if kind == "maxpair":
            la, lb = lim
            sa = r"\sh{%d}" % a if a > la else str(a)
            sb = r"\sh{%d}" % b if b > lb else str(b)
        else:
            sa = r"\sh{%d}" % a if bad(a, lim) else str(a)
            sb = r"\sh{%d}" % b if bad(b, lim) else str(b)
        return sa + "/" + sb

    spec = [("docC", r"Doctors at Consulting", r"$\ge D^{\min}=1$"),
            ("nurC", r"Assisting nurses at Consulting", r"$\le\gamma\times$ doctors, $\gamma=2$"),
            ("docW", r"Doctors on the Ward", r"$R^{\mathrm{wr}}=4$ in the round, else $0$"),
            ("con", r"Workers at Consulting", r"$\le\cfix_{\cons}=24$"),
            ("vit", r"Workers at Vital check", r"$\le 12$"),
            ("wrd", r"Workers on the Ward", r"$\le 8$"),
            ("mov", r"Moves into the hour", r"$\le\Mmax=15$")]
    L = [r"\begin{table}[!htbp]", r"\centering\scriptsize", r"\setlength{\tabcolsep}{2.4pt}",
         r"\caption{" + caption + r"}\label{" + label + "}",
         r"\begin{tabular}{@{}>{\raggedright\arraybackslash}p{2.4cm}>{\raggedright\arraybackslash}p{2.2cm}" + "c" * len(hrs) + "@{}}", r"\toprule",
         "Quantity & Rule & " + " & ".join(head(h) for h in hrs) + r"\\", r"\midrule"]
    for key, name, rule in spec:
        L.append(name + " & " + rule + " & " + " & ".join(pair(*t) for t in rows[key]) + r"\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(OUT, fname), "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    cover_table("day_cover.tex",
                r"Thursday: required and provided effective servers by station and opening hour, for the static plan and the re-plan. Red: provided below required. The last two columns give the unmet requirement in effective server-hours over the opening hours and over the night. $^{s}$: surge hour; $^{r}$: ward-round hour.",
                "tab:res-day-cover")
    shift_table("M", "day_morning.tex",
                r"Thursday, morning shift (08:00 to 14:00): station of every worker on duty, hour by hour. Base: the node at which the master roster counts the worker. Highlighted: a worker-hour at a different station than in the committed plan. abs: absent. Codes: Rec Records, Vit Vital check, Con Consulting, Lab Laboratory, LbR Lab results, Pay Payment, Phm Pharmacy, Wrd Ward; $^{r}$: ward-round hour; $^{s}$: surge hour.",
                "tab:res-day-morning")
    shift_table("A", "day_afternoon.tex",
                r"Thursday, afternoon shift (14:00 to 20:00): station of every worker on duty, hour by hour, with the same conventions as \cref{tab:res-day-morning}. The surge falls in the last three hours of the shift.",
                "tab:res-day-afternoon")
    night_table("day_night.tex",
                r"Thursday, night shift (20:00 to 08:00): station of every worker on duty, hour by hour, in the static plan and the re-plan, with the same conventions as \cref{tab:res-day-morning}.",
                "tab:res-day-night")
    rules_table("day_rules.tex",
                r"Thursday: clinical rules and limits of the station plan in each opening hour, as static/re-plan. Red: the rule is broken or the target missed. The static plan is the committed plan with the absent worker-hours removed.",
                "tab:res-day-rules")
    print("tables written to", OUT)
