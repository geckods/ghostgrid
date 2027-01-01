#!/usr/bin/env python3
"""What a dataset is at a release: its size, its own checks and a checksum; and the version written into its manifest.

    python3 scripts/dataset_state.py                 # the tables as they stand, with their checksums
    python3 scripts/dataset_state.py --stamp 0.1.0   # write version and commit into every manifest.json
    python3 scripts/dataset_state.py --body 0.1.0 --notes notes.md > body.md

A version is a git tag and nothing here invents one. What `--stamp` writes is `version` (the release the
folder ships in) and `commit` (the commit that last wrote this dataset's tables), so a folder on disk says
which release it is. Run it once per release, before the commit that carries the release, and commit the
manifests with it. `race_export.py` and `street_export.py` keep both fields when they write a manifest again.

The checksum is the sha256 of the folder's tables, in name order, which is what this gives in the folder:

    LC_ALL=C cat $(LC_ALL=C ls *.csv.xz) | sha256sum
"""
import argparse
import csv
import hashlib
import json
import lzma
import subprocess
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"


def folders():
    return sorted(p for p in DATASET.iterdir() if p.is_dir() and (p / "manifest.json").exists())


def manifest(d):
    return json.loads((d / "manifest.json").read_text())


def score(d):
    return json.loads((d / "score.json").read_text())


def headline(s):
    """The numbers worth quoting: `merged` where a table merges two methods, the file itself where there is one."""
    if "J" in s:
        return s
    for k in ("merged", "map"):
        if isinstance(s.get(k), dict) and "J" in s[k]:
            return s[k]
    return {}


def shares(d):
    """Rows, and measured, inferred and gap as shares of them, counted from the tables themselves.

    The manifest rounds each car's shares to four places, and weighted back up that is not always the same
    number the rows give (Austria's inferred is 4.05 % of the rows either way, and 4.1 % when written out).
    """
    rows, seen = 0, {"measured": 0, "inferred": 0, "gap": 0}
    for f in sorted(d.glob("*.csv.xz")):
        if f.name == "start.csv.xz":
            continue
        with lzma.open(f, "rt", newline="") as fh:
            r = csv.DictReader(fh)
            col = "basis" if "basis" in (r.fieldnames or []) else "lateral_basis"
            for row in r:
                rows += 1
                if row[col] in seen:
                    seen[row[col]] += 1
    return rows, {b: n / rows if rows else 0.0 for b, n in seen.items()}


def checksum(d):
    h = hashlib.sha256()
    for f in sorted(d.glob("*.csv.xz")):
        h.update(f.read_bytes())
    return h.hexdigest()


def state(d):
    m, s = manifest(d), score(d)
    head, (rows, sh) = headline(s), shares(d)
    all_ = head.get("all") or {}
    return dict(folder=d.name, cars=len(m["cars"]), samples=rows,
                measured=sh["measured"], inferred=sh["inferred"], gap=sh["gap"], J=head.get("J"),
                checks=all_.get("checks"), median_m=all_.get("median_m"), within_half_m=all_.get("within_half_m"),
                version=m.get("version"), commit=m.get("commit"), sha256=checksum(d))


def table(states):
    """The results table as the README has it, counted from the rows; the shares are rounded and may add up to 99.9 %."""
    pct = lambda v: "" if v is None else "%s %%" % Decimal(round(100 * v, 3)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)  # noqa: E731
    num = lambda v: "" if v is None else ("%d" % v if v < 1000 else "{:,}".format(v))  # noqa: E731
    out = ["| dataset | cars | samples | measured | inferred | gap | score J | checks by other cars | median difference | within 0.5 m |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in states:
        out.append("| `%s` | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            r["folder"], r["cars"], num(r["samples"]), pct(r["measured"]), pct(r["inferred"]), pct(r["gap"]),
            "" if r["J"] is None else "%.3f" % r["J"], num(r["checks"]),
            "" if r["median_m"] is None else "%.2f m" % r["median_m"], pct(r["within_half_m"])))
    return "\n".join(out)


def checksums(states):
    return "\n".join("%s  %s" % (r["sha256"], r["folder"]) for r in states)


def stamp(version):
    for d in folders():
        m = manifest(d)
        c = subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--format=%h", "--", "dataset/%s" % d.name],
                           capture_output=True, text=True).stdout.strip()
        if not c:
            raise SystemExit("no commit writes dataset/%s yet" % d.name)
        m["version"], m["commit"] = version, c
        (d / "manifest.json").write_text(json.dumps(m, indent=1))
        print("%s: version %s, commit %s" % (d.name, version, c))


def body(version, states, notes=""):
    out = ["# The tables at v%s" % version, ""]
    if notes.strip():
        out += [notes.strip(), ""]
    out += [table(states), "",
            "**Checksums** — sha256 of each folder's tables in name order. In the folder, "
            "`LC_ALL=C cat $(LC_ALL=C ls *.csv.xz) | sha256sum` gives the same, and the zip and tarball GitHub "
            "makes from this tag hold the same files.", "", "```", checksums(states), "```"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stamp", metavar="VERSION", help="write this version into every manifest.json")
    ap.add_argument("--body", metavar="VERSION", help="print release notes for this version")
    ap.add_argument("--notes", metavar="FILE", help="prose to put above the table in --body")
    a = ap.parse_args()
    if a.stamp:
        stamp(a.stamp)
    states = [state(d) for d in folders()]
    if a.body:
        print(body(a.body, states, Path(a.notes).read_text() if a.notes else ""), end="")
        return
    print(table(states))
    print()
    for r in states:
        print("version %(version)s  commit %(commit)s  %(folder)s" % r if r["version"] else "not stamped: %s" % r["folder"])
    print()
    print(checksums(states))


if __name__ == "__main__":
    main()
