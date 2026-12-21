"""
schedule_static.py  --  the STATIC schedule for one week.

    python schedule_static.py          # week 1  (days 0-6)
    python schedule_static.py 3        # week 3  (days 14-20)

WHAT "STATIC" MEANS HERE
------------------------
The committed hourly plan, solved once against the PLANNING MEAN day, and then
worked unchanged every day.  Routine duties (ward rounds) happen because they are
in the plan, but nothing is re-optimised when the real day turns out busier,
quieter, or short-staffed: absences simply remove worker-hours from the plan.

It therefore answers: "here is the roster we published a month ago -- how does it
fare against the days it actually meets?"  It is the baseline that
schedule_redeploy.py is compared against.

OUTPUT (plain text)
    static_weekN.txt
        scenario / LHS parameters used
        staffing levels per day
        staff roster grid, worker x day
        per day: required vs provided effective servers, and the hourly placement
"""
import sys
import roster as pr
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
        # STATIC provision: the committed hourly plan, degraded only by absence
        prov = pr.static_plan_coverage(committed["worker_nodes"], ctx["workers"],
                                       real["unavail"])
        placement = committed["worker_nodes"]
        recs.append((d, i, day_shifts, real["unavail"], placement, 0))
        per_day.append(dict(d=d, i=i, real=real, prov=prov,
                            placement=placement, day_shifts=day_shifts))

    path = f"static_week{week + 1}.txt"
    with open(path, "w") as f:
        f.write("=" * 78 + "\n")
        f.write(f"STATIC SCHEDULE -- WEEK {week + 1}\n")
        f.write("The committed hourly plan, built on the planning mean day and worked\n")
        f.write("unchanged; it does not react to the realised day.\n")
        f.write("=" * 78 + "\n\n")
        C.write_parameters(f, ctx, week, days)
        C.legend(f)
        C.staffing_summary(f, ctx, recs, "STATIC")
        C.roster_grid(f, ctx, recs, "STATIC (committed plan)")

        f.write("\n" + "=" * 78 + "\nDAY BY DAY\n" + "=" * 78 + "\n\n")
        grand = 0.0
        for rec in per_day:
            if rec is None:
                continue
            C.day_header(f, rec["d"], rec["i"], rec["real"], "STATIC")
            short = C.block_provision(f, rec["real"]["creq"], rec["prov"],
                                      "static (committed plan)")
            grand += sum(short)
            C.block_placement(f, ctx["workers"], rec["day_shifts"],
                              rec["real"]["unavail"], rec["placement"],
                              "STATIC hourly placement")
        f.write("=" * 78 + "\n")
        f.write(f"WEEK TOTAL unmet coverage (static): {grand:.1f} effective-server-hours\n")
        f.write("=" * 78 + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
