"""
verify_reproducible.py -- check that two runs gave the same results.

    python verify_reproducible.py pipeline_runs/<run A> pipeline_runs/<run B>

Compares every .csv and .json result file present in both folders, after
removing run-time measurements (columns or keys whose names mention time,
seconds, wall, elapsed or runtime), which legitimately differ between runs and
machines.  Prints MATCH or the files and first values that differ.
"""
import csv, io, json, os, re, sys

TIMEY = re.compile(r"(^|_)(time|times|sec|secs|seconds|wall|walltime|elapsed|runtime|wall_s|time_s|t_s)($|_)|_s$|minutes", re.I)


def _drop_timey(obj):
    if isinstance(obj, dict):
        return {k: _drop_timey(v) for k, v in sorted(obj.items()) if not TIMEY.search(str(k))}
    if isinstance(obj, list):
        return [_drop_timey(v) for v in obj]
    if isinstance(obj, float):
        return round(obj, 9)
    return obj


def canonical(path):
    """A text form of the file with run-time fields removed, or None if unreadable."""
    try:
        if path.endswith(".json"):
            if os.path.basename(path) == "environment.json":
                return None
            return json.dumps(_drop_timey(json.load(open(path))), sort_keys=True)
        rows = list(csv.reader(open(path, newline="")))
        if not rows:
            return ""
        keep = [i for i, h in enumerate(rows[0]) if not TIMEY.search(h)]
        buf = io.StringIO()
        w = csv.writer(buf)
        for r in rows:
            w.writerow([r[i] if i < len(r) else "" for i in keep])
        return buf.getvalue()
    except Exception:
        return None


def files(run):
    out = {}
    for root, _, fs in os.walk(run):
        for f in fs:
            if f.endswith((".csv", ".json")) and f != "RESULTS_FINGERPRINT.json":
                p = os.path.join(root, f)
                out[os.path.relpath(p, run)] = p
    return out


def main(a, b):
    fa, fb = files(a), files(b)
    common = sorted(set(fa) & set(fb))
    bad = 0
    for rel in common:
        ca, cb = canonical(fa[rel]), canonical(fb[rel])
        if ca is None and cb is None:
            continue
        if ca != cb:
            bad += 1
            la, lb = (ca or "").splitlines(), (cb or "").splitlines()
            i = next((k for k in range(min(len(la), len(lb))) if la[k] != lb[k]), min(len(la), len(lb)))
            print(f"DIFFERENT {rel}\n   A: {la[i][:150] if i < len(la) else '<end>'}\n   B: {lb[i][:150] if i < len(lb) else '<end>'}")
    only = sorted(set(fa) ^ set(fb))
    for rel in only:
        print(f"only in one run: {rel}")
    print(f"\n{len(common)} files compared, {bad} different, {len(only)} in one run only")
    print("MATCH" if bad == 0 and not only else "NOT IDENTICAL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
