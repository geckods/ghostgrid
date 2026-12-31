"""Acceptance test: lap times read off the exported timeline vs OpenF1 ``lap_duration``.

Tolerance, fixed before the first run: per driver, median absolute error <= 0.5 %
and maximum absolute error <= 2 % over every lap that can be compared.

The PASS/FAIL verdict uses one timing line for track and pit lane. The diagnostics
printed after it were added *after* seeing the first result; they explain the errors
and never change the verdict.
"""
import contextlib
import io
import json

import numpy as np

from . import fetch
from .pipeline import load_timeline, load_track
from .session import Session, epoch, output_dir
from .timeline import clean_samples, crossing_time, resample, unwrap

MEDIAN_TOL = 0.5  # percent
MAX_TOL = 2.0     # percent
PIT_OFFSET = -8.0  # m; further right of the line than this means pit lane


def lap_rows(session, name_number, length, t, dist, offset=None, pit_shift=None):
    """Compare each official lap of one car. Returns ``(rows, skipped)``.

    With ``pit_shift`` (diagnostic only), a car in the pit lane is timed that many
    metres *before* the track's line.
    """
    def boundary(k):
        main = crossing_time(t, dist, k * length)
        if pit_shift is None:
            return main
        pit = crossing_time(t, dist, k * length - pit_shift)
        if pit is not None and np.interp(pit, t, np.nan_to_num(offset)) < PIT_OFFSET:
            return pit
        return main

    rows, skipped = [], {}
    for lap, info in sorted(session.laps.get(name_number, {}).items()):
        reason = None
        if lap == 1:
            reason = "lap 1 (standing start, not line to line)"
        elif not info["lap_duration"]:
            reason = "no official lap_duration"
        else:
            a, b = boundary(lap - 1), boundary(lap)
            if a is None or b is None:
                reason = "line crossing falls in a gap"
        if reason:
            skipped.setdefault(reason, []).append(lap)
            continue
        official = info["lap_duration"]
        rows.append(dict(lap=lap, official=official, recon=b - a, err=b - a - official,
                         a=a, b=b,
                         start_offset=a - session.lap_start(name_number, lap),
                         pit=bool(info["is_pit_out_lap"]
                                  or session.laps[name_number].get(lap + 1, {}).get("is_pit_out_lap"))))
    return rows, skipped


def run_verify(key):
    """Print the report and keep a copy in ``verify.txt``."""
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        passed = _verify(key)
    print(buffer.getvalue(), end="")
    (output_dir(key) / "verify.txt").write_text(buffer.getvalue())
    return passed


def _verify(key):
    session = Session(key)
    length = load_track(key).length
    print(f"Tolerance: median |error| <= {MEDIAN_TOL}% and max |error| <= {MAX_TOL}% per driver\n")
    print(f"{'car':>4} {'no':>3} {'laps':>9} {'med s':>6} {'med %':>6} {'max s':>6} {'max %':>6} "
          f"{'worst':>5}  result")
    every, table, skips = [], {}, {}
    for drv in session.drivers:
        number, name = drv["driver_number"], drv["name_acronym"]
        t, dist, _ = load_timeline(key, name)
        rows, skipped = lap_rows(session, number, length, t, dist)
        for reason, laps in skipped.items():
            skips.setdefault(reason, []).extend(f"{name} {k}" for k in laps)
        total = len(session.laps.get(number, {}))
        if not rows:
            print(f"{name:>4} {number:3d} {0:4d}/{total:<4d} {'-':>6} {'-':>6} {'-':>6} {'-':>6}"
                  f" {'-':>5}  NO DATA")
            table[name] = dict(compared=0, total=total, passed=False)
            continue
        err = np.array([abs(r["err"]) for r in rows])
        pct = np.array([abs(r["err"]) / r["official"] * 100 for r in rows])
        passed = bool(np.median(pct) <= MEDIAN_TOL and pct.max() <= MAX_TOL)
        print(f"{name:>4} {number:3d} {len(rows):4d}/{total:<4d} {np.median(err):6.3f} "
              f"{np.median(pct):6.3f} {err.max():6.3f} {pct.max():6.3f} "
              f"{rows[int(pct.argmax())]['lap']:5d}  {'PASS' if passed else 'FAIL'}")
        table[name] = dict(compared=len(rows), total=total, median_s=float(np.median(err)),
                           median_pct=float(np.median(pct)), max_s=float(err.max()),
                           max_pct=float(pct.max()), passed=passed)
        every += [dict(r, car=name) for r in rows]

    err = np.array([abs(r["err"]) for r in every])
    pct = np.array([abs(r["err"]) / r["official"] * 100 for r in every])
    signed = np.array([r["err"] for r in every])
    offs = np.array([r["start_offset"] for r in every])
    total = sum(len(v) for v in session.laps.values())
    n_pass = sum(v["passed"] for v in table.values())
    print(f"\nAll: {len(every)} of {total} official laps compared; median {np.median(err):.3f} s "
          f"({np.median(pct):.3f} %), p95 {np.percentile(err, 95):.3f} s, max {err.max():.3f} s "
          f"({pct.max():.3f} %), mean signed {signed.mean():+.4f} s")
    pit = np.array([r["pit"] for r in every])
    for label, sel in (("pit in/out laps", pit), ("other laps", ~pit)):
        if sel.any():
            print(f"  {label:15s} n={sel.sum():4d} median {np.median(err[sel]):.3f} s "
                  f"max {err[sel].max():.3f} s")
    print(f"Crossing time minus official date_start: median {np.median(offs):+.3f} s, "
          f"p95 |dev| {np.percentile(np.abs(offs - np.median(offs)), 95):.3f} s")
    print("Not compared:")
    for reason, items in skips.items():
        tail = "" if len(items) > 8 else f" ({', '.join(items)})"
        print(f"  {len(items):4d}  {reason}{tail}")
    print(f"\nRESULT: {n_pass}/{len(table)} drivers PASS -> "
          f"{'PASS' if n_pass == len(table) else 'FAIL'}")
    diagnostics = run_diagnostics(session, load_track(key), every)
    (output_dir(key) / "verify.json").write_text(json.dumps(
        dict(tolerance=dict(median_pct=MEDIAN_TOL, max_pct=MAX_TOL), passed=n_pass == len(table),
             drivers=table, diagnostics=diagnostics), indent=1))
    return n_pass == len(table)


def _summary(rows):
    err = np.array([abs(r["err"]) for r in rows])
    return (f"n={len(err):4d} median {np.median(err):.3f} s  p95 {np.percentile(err, 95):.3f} s  "
            f"max {err.max():.3f} s")


def vsc_windows(session):
    windows, start = [], None
    for msg in fetch.load(session.key, "race_control"):
        at = epoch(msg["date"]) - session.t0
        if msg["message"] == "VSC DEPLOYED":
            start = at
        elif msg["message"] == "VSC ENDING" and start is not None:
            windows.append((start, at + 15.0))  # green returns a few seconds later
            start = None
    return windows


def run_diagnostics(session, track, strict_rows):
    """Explain the errors. Nothing here feeds the PASS/FAIL verdict."""
    out = {}
    L = track.length
    data = {d["name_acronym"]: (d["driver_number"], load_timeline(session.key, d["name_acronym"]))
            for d in session.drivers}
    print("\n--- Diagnostics (added after the first result; verdict above is unchanged) ---")

    # A. Where does OpenF1 put the lap boundary for a car in the pit lane?
    found = []
    for number, (t, dist, _) in data.values():
        for lap, info in session.laps.get(number, {}).items():
            at = session.lap_start(number, lap)
            if lap > 1 and info["is_pit_out_lap"] and not np.isnan(np.interp(at, t, dist)):
                found.append((L - np.interp(at, t, dist)) % L)
    shift = float(np.median(found))
    print(f"A. Pit-lane lap boundary: median {shift:.1f} m before the track line "
          f"(n={len(found)} pit-out laps, 5-95% {np.percentile(found, 5):.0f}-"
          f"{np.percentile(found, 95):.0f} m; estimated from the laps it is then applied to)")
    rows, passing = [], 0
    for name, (number, (t, dist, off)) in data.items():
        mine, _ = lap_rows(session, number, L, t, dist, offset=off, pit_shift=shift)
        rows += [dict(r, car=name) for r in mine]
        pct = np.array([abs(r["err"]) / r["official"] * 100 for r in mine])
        passing += bool(len(pct) and np.median(pct) <= MEDIAN_TOL and pct.max() <= MAX_TOL)
    print(f"   one line (verdict):  {_summary(strict_rows)}")
    print(f"   with pit boundary:   {_summary(rows)}  -> {passing}/{len(data)} drivers within tolerance")
    out["pit_boundary"] = dict(shift_m=shift, drivers_within=passing)

    errs = {(r["car"], r["lap"]): r["err"] for r in strict_rows}
    both = []
    for name, (number, _) in data.items():
        for lap, info in session.laps.get(number, {}).items():
            if info["is_pit_out_lap"] and (name, lap) in errs and (name, lap - 1) in errs:
                both.append(abs(errs[name, lap] + errs[name, lap - 1]))
    print(f"   in-lap + out-lap added together (one line): n={len(both)} median "
          f"{np.median(both):.3f} s, max {max(both):.3f} s")
    out["pit_boundary"].update(pairs=len(both), pair_median_s=float(np.median(both)),
                               pair_max_s=float(max(both)))

    # B. Virtual safety car periods.
    windows = vsc_windows(session)
    inside = [r for r in rows if any(lo <= x <= hi for lo, hi in windows for x in (r["a"], r["b"]))]
    ids = {id(r) for r in inside}
    outside = [r for r in rows if id(r) not in ids]
    print("B. With pit boundary, split by VSC "
          f"({', '.join(f'{a:.0f}-{b:.0f}s' for a, b in windows)}):")
    if inside:
        print(f"   boundary under VSC:  {_summary(inside)}")
    print(f"   all other laps:      {_summary(outside)}")
    green = [r for r in outside if not r["pit"]]
    within = sum(all(abs(r["err"]) / r["official"] * 100 <= MAX_TOL for r in green if r["car"] == n)
                 for n in {r["car"] for r in green})
    print(f"   ... minus pit laps:  {_summary(green)}  -> {within}/{len({r['car'] for r in green})} "
          f"drivers inside max tolerance")
    out["non_pit_non_vsc"] = dict(n=len(green), max_s=float(max(abs(r["err"]) for r in green)),
                                  drivers_within_max=within)
    worst = sorted(outside, key=lambda r: -abs(r["err"]))[:5]
    print("   worst non-VSC laps:  " + ", ".join(f"{r['car']} {r['lap']} {r['err']:+.2f}s{' (pit)' if r['pit'] else ''}"
                                               for r in worst))

    # C. Sector times test two more places on the lap.
    marks = {1: [], 2: []}
    clean = []
    for r in outside:
        number, (t, dist, _) = data[r["car"]]
        info = session.laps[number][r["lap"]]
        parts = [info[f"duration_sector_{i}"] for i in (1, 2, 3)]
        if r["pit"] or None in parts:
            continue
        start = session.lap_start(number, r["lap"])
        for i, at in ((1, start + parts[0]), (2, start + parts[0] + parts[1])):
            value = np.interp(at, t, dist) - (r["lap"] - 1) * L
            if not np.isnan(value):
                marks[i].append(value)
        clean.append((r, parts))
    s1, s2 = (float(np.median(marks[i])) for i in (1, 2))
    errors = {1: [], 2: [], 3: []}
    for r, parts in clean:
        _, (t, dist, _) = data[r["car"]]
        base = (r["lap"] - 1) * L
        x, y = crossing_time(t, dist, base + s1), crossing_time(t, dist, base + s2)
        if x is None or y is None:
            continue
        for i, value in enumerate((x - r["a"], y - x, r["b"] - y), 1):
            errors[i].append(abs(value - parts[i - 1]))
    print(f"C. Sector times, non-pit non-VSC laps (boundaries fitted at {s1:.0f} m and {s2:.0f} m):")
    for i, e in errors.items():
        print(f"   sector {i}: n={len(e)} median {np.median(e):.3f} s  p95 {np.percentile(e, 95):.3f} s"
              f"  max {max(e):.3f} s")
    out["sectors"] = {i: dict(n=len(e), median_s=float(np.median(e)), max_s=float(max(e)))
                      for i, e in errors.items()}

    # D. Accuracy between samples: hide every 5th raw sample and predict it.
    miss = []
    for number, _ in data.values():
        t, xyz = session.location(number)
        t, xyz, _ = clean_samples(t, xyz, 0.0, session.nominal_end(number))
        s, _ = track.project(xyz[:, :2])
        cum = unwrap(s, L)
        hide = np.zeros(len(t), bool)
        hide[2::5] = True
        pred, _ = resample(t[~hide], cum[~hide], cum[~hide], t[hide])
        moving = np.abs(np.gradient(cum, t))[hide] > 10
        miss.append(np.abs(pred - cum[hide])[moving & ~np.isnan(pred)])
    miss = np.concatenate(miss)
    print(f"D. Hold-out (every 5th sample hidden, moving cars, n={len(miss)}): along-track error "
          f"median {np.median(miss):.2f} m, p95 {np.percentile(miss, 95):.2f} m, max {miss.max():.1f} m")
    out["holdout"] = dict(n=len(miss), median_m=float(np.median(miss)),
                          p95_m=float(np.percentile(miss, 95)), max_m=float(miss.max()))
    return out
