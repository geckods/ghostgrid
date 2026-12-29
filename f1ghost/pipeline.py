"""The ``centerline`` and ``timeline`` stages."""
import csv
import json

import numpy as np

from . import fetch
from .centerline import Track, fit_centerline
from .session import Session, output_dir
from .timeline import (RATE, backward_events, clean_samples, find_holes, resample,
                       retirement_time, unwrap, worst_reversal)

MAX_SPEED = 110.0  # m/s; faster apparent motion between samples is reported


def _race_samples(session, number):
    t, xyz = session.location(number)
    return clean_samples(t, xyz, 0.0, session.nominal_end(number))


def _moving(xyz):
    step = np.hypot(*np.diff(xyz[:, :2], axis=0).T)
    return np.r_[False, step > 1.0]


def _covered(t, start, duration):
    """The position feed can end long before the race does (Monaco 2026: lap 44 of 78)."""
    return start is not None and np.sum((t >= start) & (t < start + duration)) > 2 * duration


def _seed_lap(session, samples):
    """Samples of the fastest ordinary lap: only used to put the cloud in order."""
    best = min((lap["lap_duration"], n, k) for n, laps in session.laps.items()
               for k, lap in laps.items()
               if k > 1 and lap["lap_duration"] and not lap["is_pit_out_lap"]
               and _covered(samples[n][0], session.lap_start(n, k), lap["lap_duration"]))
    duration, number, lap = best
    start = session.lap_start(number, lap)
    t, xyz, _ = samples[number]
    sel = (t >= start) & (t < start + duration)
    return xyz[sel, :2], dict(driver_number=number, lap_number=lap, lap_duration=duration)


def _line_position(session, samples, track):
    """One constant for the whole race: where OpenF1 starts its laps on our line."""
    found = []
    for number, (t, xyz, _) in samples.items():
        s, _ = track.project(xyz[:, :2])
        cum = unwrap(s, track.length)
        for lap in session.laps.get(number, {}):
            at = session.lap_start(number, lap)
            if lap > 1 and at is not None and t[0] < at < t[-1]:
                found.append(np.interp(at, t, cum) % track.length)
    found = np.array(found)
    L = track.length
    ref = np.angle(np.mean(np.exp(2j * np.pi * found / L))) / (2 * np.pi) * L
    dev = (found - ref + L / 2) % L - L / 2
    s0 = (ref + np.median(dev)) % L
    spread = np.abs(dev - np.median(dev))
    return s0, dict(lap_starts_used=len(found), median_abs_spread_m=float(np.median(spread)),
                    p95_spread_m=float(np.percentile(spread, 95)))


def _speed_scale_check(session, samples, track):
    """Lap length integrated from speed telemetry, to compare with our length."""
    winner = min((r for r in session.results.values() if r["position"]),
                 key=lambda r: r["position"])["driver_number"]
    rows = fetch.get(f"car_data?session_key={session.key}&driver_number={winner}")
    from .session import epoch
    t = np.array([epoch(r["date"]) for r in rows]) - session.t0
    v = np.array([r["speed"] for r in rows], float) / 3.6
    dist = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(t))]
    laps = []
    for k, lap in session.laps[winner].items():
        if k == 1 or not lap["lap_duration"] or lap["is_pit_out_lap"]:
            continue
        if session.laps[winner].get(k + 1, {}).get("is_pit_out_lap"):
            continue
        a = session.lap_start(winner, k)
        laps.append(np.diff(np.interp([a, a + lap["lap_duration"]], t, dist))[0])
    med = float(np.median(laps))
    return dict(driver_number=winner, laps=len(laps), speed_integrated_lap_m=med,
                centreline_length_m=track.length, ratio=track.length / med)


def run_centerline(key):
    session = Session(key)
    samples = {d["driver_number"]: _race_samples(session, d["driver_number"])
               for d in session.drivers}
    cloud = np.vstack([xyz[_moving(xyz), :2] for _, xyz, _ in samples.values()])
    seed, seed_info = _seed_lap(session, samples)
    track, stats = fit_centerline(cloud, seed)
    s0, line_info = _line_position(session, samples, track)
    track = track.rotated_to(s0)
    stats.update(seed_lap=seed_info, start_line=line_info,
                 scale_check=_speed_scale_check(session, samples, track))
    out = output_dir(key)
    (out / "centerline.json").write_text(json.dumps(
        dict(session_key=key, units="metres in the OpenF1 x/y frame", stats=stats,
             xy=np.round(track.xy, 3).tolist())))
    print(json.dumps(stats, indent=2))
    print("wrote", out / "centerline.json")


def load_track(key):
    data = json.loads((output_dir(key) / "centerline.json").read_text())
    return Track(data["xy"])


def _build_car(session, number, track):
    t, xyz, dropped = _race_samples(session, number)
    nominal = session.nominal_end(number)
    end_reason, end = "finished", nominal
    if session.retired(number):
        laps = session.laps.get(number, {})
        after = session.lap_start(number, max(laps)) if laps else 0.0
        stop = retirement_time(t, xyz[:, :2], after)
        end_reason, end = "retired", stop if stop is not None else float(t[-1])
        dropped["after_retirement"] = int((t > end).sum())
        xyz, t = xyz[t <= end], t[t <= end]
    s, d = track.project(xyz[:, :2])
    cum = unwrap(s, track.length)
    speed = np.abs(np.diff(cum)) / np.diff(t)
    grid = np.arange(0, int(end * RATE) + 1) / RATE
    g_cum, g_d = resample(t, cum, d, grid)

    gaps = []
    if t[0] > 1.0:
        gaps.append(dict(start_s=0.0, end_s=float(t[0]), reason="no_data_at_start"))
    gaps += [dict(start_s=a, end_s=b, reason="sampling_hole") for a, b in find_holes(t)]
    if end_reason == "finished" and end - t[-1] > 1.0:
        gaps.append(dict(start_s=float(t[-1]), end_s=end, reason="data_ends_early"))
    if end_reason == "retired":
        gaps.append(dict(start_s=end, end_s=None, reason="retired"))

    events, worst = backward_events(g_cum)
    i = worst_reversal(g_cum)
    where = dict(t_s=float(grid[i]), s_m=float(g_cum[i] % track.length), offset_m=float(g_d[i]))
    report = dict(raw_in_window=len(t), dropped=dropped, end_reason=end_reason, end_s=end,
                  holes=sum(g["reason"] == "sampling_hole" for g in gaps),
                  backward_events=events, max_backward_m=worst, worst_reversal_at=where,
                  implausible_speed_steps=int((speed > MAX_SPEED).sum()),
                  max_abs_offset_m=float(np.max(np.abs(d))))
    return grid, g_cum, g_d, gaps, report


def run_timeline(key):
    session = Session(key)
    track = load_track(key)
    out = output_dir(key)
    (out / "timeline").mkdir(exist_ok=True)
    all_gaps, reports = {}, {}
    print(f"{'car':>6} {'samples':>7} {'holes':>5} {'back>5m':>7} {'maxback':>7} "
          f"{'fast':>4} {'maxoff':>6}  end")
    for drv in session.drivers:
        number, name = drv["driver_number"], drv["name_acronym"]
        grid, cum, d, gaps, rep = _build_car(session, number, track)
        all_gaps[name], reports[name] = gaps, rep
        with open(out / "timeline" / f"{name}.csv", "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["t_s", "lap", "s_m", "offset_m", "dist_m", "status"])
            for t, c, off in zip(grid, cum, d):
                if np.isnan(c):
                    writer.writerow([f"{t:.1f}", "", "", "", "", "gap"])
                else:
                    lap = max(1, int(c // track.length) + 1)
                    writer.writerow([f"{t:.1f}", lap, f"{c % track.length:.2f}",
                                     f"{off:.2f}", f"{c:.2f}", "ok"])
        print(f"{name:>6} {rep['raw_in_window']:7d} {rep['holes']:5d} {rep['backward_events']:7d} "
              f"{rep['max_backward_m']:7.1f} {rep['implausible_speed_steps']:4d} "
              f"{rep['max_abs_offset_m']:6.1f}  {rep['end_reason']} @ {rep['end_s']:.1f}s")
    big = {n: r for n, r in reports.items() if r["backward_events"]}
    print("largest reversal per car (t, s, offset):", "; ".join(
        f"{n} {r['max_backward_m']:.0f}m t={w['t_s']:.0f} s={w['s_m']:.0f} d={w['offset_m']:.0f}"
        for n, r in big.items() for w in [r["worst_reversal_at"]] if r["max_backward_m"] > 15))
    for key_ in ("zero_rows", "zero_rows_outside_window", "outside_window", "duplicate_time"):
        print(f"dropped {key_}: {sum(r['dropped'][key_] for r in reports.values())}")
    (out / "gaps.json").write_text(json.dumps(all_gaps, indent=1))
    (out / "timeline_report.json").write_text(json.dumps(reports, indent=1))
    print("wrote", out / "timeline")


def load_timeline(key, name):
    """``(t, dist, offset)`` arrays; gap rows are NaN."""
    path = output_dir(key) / "timeline" / f"{name}.csv"
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    t = np.array([float(r["t_s"]) for r in rows])
    dist = np.array([float(r["dist_m"] or "nan") for r in rows])
    off = np.array([float(r["offset_m"] or "nan") for r in rows])
    return t, dist, off
