"""
schedule_redeploy.py  --  the REDEPLOYED schedule for one week.

    python schedule_redeploy.py        # week 1  (days 0-6)
    python schedule_redeploy.py 3      # week 3  (days 14-20)

WHAT "REDEPLOYED" MEANS HERE
---------------------------
The same people, on the same committed shifts, with the same float rights -- but
the HOURLY station placement is re-optimised for the day as it actually turns out
(its realised volume, its surge, its absences).  Nobody is added, nobody's shift
changes; only where they stand, hour by hour.

Compared with schedule_static.py this isolates exactly one thing: the value of
re-planning against the realised day rather than working the published plan.  The
same seed and day produce the identical realised day in both reports, so the two
files are directly comparable line for line.

OUTPUT (plain text)
    redeploy_weekN.txt
        scenario / LHS parameters used
        staffing levels per day (incl. moves made)
        staff roster grid, worker x day
        per day: required vs provided effective servers, and the hourly placement
"""
import sys
import schedule_common as C


def main():
    week = (int(sys.argv[1]) - 1) if len(sys.argv) > 1 else 0
    ctx = C.build_master()
    days = C.week_days(ctx, week)

    recs, per_day = [], []
    for i, d in enumerate(days):
        print(f"  day {d} ...")
        committed, day_shifts = C.committed_plan(ctx, d)
        if committed is None:
            per_day.append(None); continue
        real = C.realised_day(ctx, d, day_shifts)
        # SECOND STAGE: committed roster (shifts, base, float) FIXED; only the
        # hourly placement x and the moves m may adapt to the realised day.
        solR = C.redeployed_plan(ctx, d, committed, real)
        if not solR.get("feasible"):
            per_day.append(None); continue
        placement = solR["worker_nodes"]
        recs.append((d, i, day_shifts, real["unavail"], placement,
                     solR.get("redeployments", 0)))
        per_day.append(dict(d=d, i=i, real=real, prov=solR["assign_eff"],
                            placement=placement, day_shifts=day_shifts, sol=solR))

    path = f"redeploy_week{week + 1}.txt"
    with open(path, "w") as f:
        f.write("=" * 78 + "\n")
        f.write(f"REDEPLOYED SCHEDULE -- WEEK {week + 1}\n")
        f.write("Same staff, same shifts, same float rights as the static plan; only the\n")
        f.write("hourly station placement is re-optimised for the realised day.\n")
        f.write("=" * 78 + "\n\n")
        C.write_parameters(f, ctx, week, days)
        C.legend(f)
        C.staffing_summary(f, ctx, recs, "REDEPLOYED")
        C.roster_grid(f, ctx, recs, "REDEPLOYED (re-optimised on the realised day)")

        f.write("\n" + "=" * 78 + "\nDAY BY DAY\n" + "=" * 78 + "\n\n")
        grand = 0.0
        for rec in per_day:
            if rec is None:
                continue
            C.day_header(f, rec["d"], rec["i"], rec["real"], "REDEPLOYED")
            short = C.block_provision(f, rec["real"]["creq"], rec["prov"],
                                      "redeployed (realised day)")
            grand += sum(short)
            s = rec["sol"]
            f.write(f"  moves made: {s.get('redeployments', 0)}   |   "
                    f"ward rounds: "
                    f"{'met' if s.get('ward_round_target_met') else 'SHORT ' + str(s.get('ward_round_shortfall'))}"
                    f"   |   min-Consulting: "
                    f"{'met' if s.get('min_consult_target_met') else 'SHORT'}\n\n")
            C.block_placement(f, ctx["workers"], rec["day_shifts"],
                              rec["real"]["unavail"], rec["placement"],
                              "REDEPLOYED hourly placement")
        f.write("=" * 78 + "\n")
        f.write(f"WEEK TOTAL unmet coverage (redeployed): {grand:.1f} "
                f"effective-server-hours\n")
        f.write("Compare with the same line in static_week"
                f"{week + 1}.txt to read off the gain.\n")
        f.write("=" * 78 + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
