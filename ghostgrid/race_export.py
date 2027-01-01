"""One table per car for the whole race, 10 samples a second, each with its basis, plus a manifest and a report per regime.

Nothing is made up: a sample is ``measured`` (a placed picture within 0.13 s), ``inferred`` (between two such pictures at
most 1 s apart) or ``gap`` (empty, with the reason).
"""
import csv
import json
from multiprocessing import Pool

import numpy as np

from . import pitlane, race
from . import race_score as score
from . import race_solve as rs
from .onboard_merge import CAMERA_LEFT
from .session import output_dir

RATE = 10
BOX = (1.0, 2.0)           # s before and after standing still in the pit lane that are left empty: the crew hides the lines
BRIDGE = 1.0
WHOLE = 0.95 + .24         # m: half the car's width and the line's: the car centre when the whole car is outside
SIGMA = (0.17, 1.5)        # m, factor: sigma = hypot(floor, factor x smoother sd); set from the car-sees-car differences
VSC = ((1772.3, 1942.3), (3821.3, 3865.3))
FIELDS = ("t_s", "lap", "s_m", "dist_m", "route", "lateral_offset_m", "lateral_basis", "source", "sigma_m", "to_left_line_m", "to_right_line_m",
          "heading_rad", "speed_mps", "regime", "nearest_car", "nearest_along_m", "gap_reason")
REGIMES = ("start", "pit", "box", "side_by_side", "close_behind", "over_line", "off_track", "vsc", "stopped", "lone", "traffic")


def solve_route(args):
    """Smoothed pit-lane track of one visit, in main-track coordinates."""
    key, code, path = args
    c = rs.load(path.parent.name, code, *(lambda z: (z["t"][0], z["t"][-1]))(np.load(path)))
    pick = rs.chain(c)
    if not len(pick):
        return None
    pick = pick[rs.runs(c["t"][c["which"][pick]])]
    if not len(pick):
        return None
    t, m, sd, w = rs.smooth(c, pick)
    lmap, main = pitlane.load(key), race.race_map(key)
    s = m[:, 0] + c["s"][c["which"][pick]]
    p = np.vstack([lmap.track.point_at(np.array([a]), np.array([b])) for a, b in zip(s, m[:, 1])])
    ms, md = main.track.project(p)
    return dict(t=t, s=ms, d=md, route_d=m[:, 1], yaw=m[:, 2], sd=sd[:, 1], w=w, left=lmap.at(1, s, 0) - m[:, 1], right=m[:, 1] - lmap.at(-1, s, 0), v=c["v"][c["which"][pick]])


def neighbours(key, tr):
    """Per car on the 10 Hz grid: along-track gap to the nearest car and its name, from the feed."""
    lmap = race.race_map(key)
    L, feeds = lmap.track.length, {c: race.Feed(key, c, lmap) for c in race.CARS}
    t = np.arange(0, max(f.end for f in feeds.values()), 1 / RATE)
    s = np.array([np.where(t < feeds[c].end - 1, feeds[c].at(t)[0], np.nan) for c in race.CARS])
    out = {}
    for i, c in enumerate(race.CARS):
        g = (s - s[i] + L / 2) % L - L / 2
        g[i] = np.nan
        a = np.where(np.isnan(g), 1e9, np.abs(g))
        k = a.argmin(0)
        out[c] = (np.where(a.min(0) < 1e8, g[k, np.arange(len(t))], np.nan), np.array(race.CARS)[k])
    return t, out, feeds


def table(key, code, tr, pits, grid, near, feed, lmap):
    """All rows of one car as columns."""
    t = grid[grid <= feed.end]
    n, L = len(t), lmap.track.length
    fs, fv = feed.at(t)
    ok = (tr["w"] >= score.SEEN) & (tr["sd"] < score.MAX_SD)
    P = np.column_stack([tr["t"][ok], tr["s"][ok], tr["d"][ok], tr["yaw"][ok], tr["sd"][ok]])
    route = np.full(n, "track", object)
    basis, reason = np.full(n, "gap", object), np.full(n, "", object)
    val = np.full((n, 6), np.nan)                      # s, d (camera), yaw, sd, left, right

    def fill(A, sel, extra=None):
        if len(A) < 2:
            return
        j = np.searchsorted(A[:, 0], t[sel])
        a, b = np.clip(j - 1, 0, len(A) - 1), np.clip(j, 0, len(A) - 1)
        da, db = np.abs(t[sel] - A[a, 0]), np.abs(A[b, 0] - t[sel])
        gap = A[b, 0] - A[a, 0]
        inside = (j > 0) & (j < len(A))
        u = np.where(gap > 0, (t[sel] - A[a, 0]) / np.maximum(gap, 1e-9), 0)
        got = A[a, 1:] * (1 - u)[:, None] + A[b, 1:] * u[:, None]
        close = np.minimum(np.where(j > 0, da, 9), np.where(j < len(A), db, 9)) <= .13
        near_ = np.where(da <= db, a, b)
        meas = close & (inside & (gap <= .5) | ~inside | (gap > .5))
        got[meas & ~(inside & (gap <= .5))] = A[near_, 1:][meas & ~(inside & (gap <= .5))]
        inf = ~meas & inside & (gap <= BRIDGE)
        k = np.flatnonzero(sel)
        for q, name in ((meas, "measured"), (inf, "inferred")):
            basis[k[q]] = name
            val[k[q], :got.shape[1]] = got[q]
        val[k[inf], 3] = np.hypot(val[k[inf], 3], .35 * gap[inf])

    fill(P, np.ones(n, bool))
    main = basis != "gap"
    val[main, 4] = lmap.at(1, val[main, 0], 0) - val[main, 1]
    val[main, 5] = val[main, 1] - lmap.at(-1, val[main, 0], 0)
    lap = np.maximum(1, (fs // L).astype(int) + 1)
    for (a, b), p in pits:
        sel = (t >= a) & (t <= b)
        route[sel], basis[sel] = "pit", "gap"
        val[sel] = np.nan
        if p is not None:
            g = (p["w"] >= score.SEEN) & (p["sd"] < score.MAX_SD)
            ps = np.unwrap(p["s"][g], period=L)
            ps += np.round((np.interp(p["t"][g][:1], t, fs) - ps[:1]) / L) * L if g.any() else 0
            fill(np.column_stack([p["t"][g], ps, p["d"][g], p["yaw"][g], p["sd"][g], p["left"][g], p["right"][g]]), sel)
    boxed = np.zeros(n, bool)
    still = t[(route == "pit") & (fv < 2)]
    if len(still):
        j = np.searchsorted(still, t)
        boxed = (route == "pit") & ((still[np.clip(j, 0, len(still) - 1)] - t < BOX[0]) & (j < len(still)) | (t - still[np.clip(j - 1, 0, len(still) - 1)] < BOX[1]) & (j > 0))
        basis[boxed], val[boxed] = "gap", np.nan
    # why there is nothing
    has = np.zeros(len(tr["all_t"]) + 1, bool)
    has[:-1] = ~tr["lost"]
    j = np.clip(np.searchsorted(tr["all_t"], t), 0, len(tr["all_t"]) - 1)
    none = basis == "gap"
    reason[none] = np.where(np.abs(tr["all_t"][j] - t)[none] > .2, "not_processed", np.where(has[j][none], "guess_not_consistent_or_uncertain", "no_lines_found"))
    if "all_away" in tr:
        reason[none & (reason == "no_lines_found") & tr["all_away"][j]] = "other_camera_view"
    reason[boxed] = "in_box_lines_hidden"
    source = np.where(basis == "gap", "", np.where(route == "pit", "own_front_pit_map", "own_front")).astype(object)
    if "rear" in tr and len(tr["t"]):
        back = tr["rear"][np.clip(np.searchsorted(tr["t"], t), 0, len(tr["t"]) - 1)]
        source[back & (source == "own_front")] = "own_rear"
    d = val[:, 1] - CAMERA_LEFT * np.cos(np.nan_to_num(val[:, 2]))
    left, right = val[:, 4] + CAMERA_LEFT, val[:, 5] - CAMERA_LEFT
    return dict(t=t, lap=lap, s=np.where(basis == "gap", fs, val[:, 0]), feed_s=fs, v=fv, route=route, basis=basis, source=source, reason=reason, d=d, yaw=val[:, 2],
                sigma=np.where(basis == "gap", np.nan, np.hypot(SIGMA[0], SIGMA[1] * val[:, 3])), left=left, right=right,
                gap=near[0][:n], other=near[1][:n])


def fill_from_others(key, tabs, tr, folder=None):
    """Gaps on the track that a placed car behind looks into. Returns the agreement of such sightings with cars that place themselves."""
    from . import race_other
    lmap = race.race_map(key)
    seen = race_other.place(key, tr, folder)
    quality = race_other.calibrate(key, tr, seen)
    for c, rows in seen.items():
        q = race_other.smooth(rows)
        if c not in tabs or not len(q):
            continue
        r = tabs[c]
        j = np.clip(np.searchsorted(q[:, 0], r["t"]), 0, len(q) - 1)
        i = np.maximum(j - 1, 0)
        j = np.where(np.abs(q[i, 0] - r["t"]) < np.abs(q[j, 0] - r["t"]), i, j)
        k = np.flatnonzero((np.abs(q[j, 0] - r["t"]) <= .06) & (r["basis"] == "gap") & (r["route"] == "track"))
        s, d = q[j[k], 1] + r["v"][k] * (r["t"][k] - q[j[k], 0]), q[j[k], 2]
        r["s"][k], r["d"][k], r["sigma"][k] = s, d - CAMERA_LEFT, q[j[k], 3]
        r["left"][k], r["right"][k] = lmap.at(1, s, 0) - d + CAMERA_LEFT, d - CAMERA_LEFT - lmap.at(-1, s, 0)
        r["basis"][k], r["source"][k], r["reason"][k] = "measured", "other_camera", ""
    return quality


def label(tabs):
    """Regime of every sample, the most special one that applies."""
    index = {c: r for c, r in tabs.items()}
    for c, r in tabs.items():
        n = len(r["t"])
        g = np.full(n, "lone", object)
        g[np.abs(r["gap"]) < 60] = "traffic"
        g[(r["gap"] > 0) & (r["gap"] < 15)] = "close_behind"
        for a, b in VSC:
            g[(r["t"] >= a) & (r["t"] <= b)] = "vsc"
        side = np.full(n, np.nan)
        for o in np.unique(r["other"]):
            if o in index:
                k = np.flatnonzero((r["other"] == o) & (np.arange(n) < len(index[o]["t"])))
                side[k] = r["d"][k] - index[o]["d"][k]
        r["side"] = side
        g[(np.abs(r["gap"]) < 5.5)] = "side_by_side"
        out = np.fmin(r["left"], r["right"])
        g[(out < -.2) & (r["route"] == "track")] = "over_line"       # car centre more than 0.2 m outside a line: wheels on the kerb
        g[(out < -WHOLE) & (r["route"] == "track")] = "off_track"     # no part of the car touches the line
        g[r["v"] < 4] = "stopped"
        g[r["t"] < 12] = "start"
        g[r["route"] == "pit"] = "pit"
        g[(r["route"] == "pit") & (r["v"] < 4)] = "box"
        r["regime"] = g
    return tabs


def write(key, tabs, folder="positions"):
    out = output_dir(key) / folder
    out.mkdir(exist_ok=True)
    f = lambda v, p: "" if not np.isfinite(v) else f"{v:.{p}f}"  # noqa: E731
    L = race.race_map(key).track.length
    manifest, kinds = {}, ("own_front", "own_rear", "own_front_pit_map", "other_camera")
    for c, r in tabs.items():
        with (out / f"{c}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            for k in range(len(r["t"])):
                w.writerow((f"{r['t'][k]:.1f}", r["lap"][k], f"{r['s'][k] % L:.2f}", f"{r['s'][k]:.2f}", r["route"][k], f(r["d"][k], 2), r["basis"][k], r["source"][k], f(r["sigma"][k], 2),
                            f(r["left"][k], 2), f(r["right"][k], 2), f(r["yaw"][k], 4), f"{r['v'][k]:.1f}", r["regime"][k], r["other"][k], f(r["gap"][k], 1), r["reason"][k]))
        laps = {}
        for lap in range(1, int(r["lap"].max()) + 1):
            q = r["lap"] == lap
            if q.any():
                laps[lap] = {b: round(float(np.mean(r["basis"][q] == b)), 3) for b in ("measured", "inferred", "gap")} | {"processed": round(float(np.mean(r["reason"][q] != "not_processed")), 3)}
        manifest[c] = dict(samples=len(r["t"]), sources={k: round(float(np.mean(r["source"] == k)), 4) for k in kinds}, **{b: round(float(np.mean(r["basis"] == b)), 4) for b in ("measured", "inferred", "gap")},
                           not_processed=round(float(np.mean(r["reason"] == "not_processed")), 4), median_sigma_m=round(float(np.nanmedian(r["sigma"])), 3) if np.isfinite(r["sigma"]).any() else None, laps=laps)
    old = out / "manifest.json"
    keep = {k: v for k, v in (json.loads(old.read_text()).items() if old.exists() else []) if k in ("version", "commit")}  # written by scripts/dataset_state.py --stamp
    (out / "manifest.json").write_text(json.dumps(dict(keep, session=key, rate_hz=RATE, bridge_s=BRIDGE, basis=dict(measured="placed picture within 0.13 s", inferred="between two placed pictures at most 1 s apart", gap="no value; see gap_reason", synthetic="never used in these files"), cars=manifest), indent=1))
    return manifest


def assemble(key, tag="m1", pit="pit", start=-1e9, stop=1e9, workers=8, tr=None, others=None):
    tr = tr or score.tracks(tag, start, stop, workers)
    lmap = race.race_map(key)
    grid, near, feeds = neighbours(key, tr)
    path = race.RACE / pit / "visits.json"
    visits = json.loads(path.read_text()) if path.exists() else []
    jobs = [(key, c, race.RACE / pit / f"{c}_{int(a):05d}.npz") for c, a, b, _ in visits]
    with Pool(workers) as pool:
        done = pool.map(solve_route, [j for j in jobs if j[2].exists()])
    got = {(j[1], j[2].stem): r for j, r in zip([j for j in jobs if j[2].exists()], done)}
    pits = {c: [] for c in race.CARS}
    for c, a, b, _ in visits:
        pits[c].append(((a + 2.5, b - 2.5), got.get((c, f"{c}_{int(a):05d}"))))
    tabs = {c: table(key, c, tr[c], pits[c], grid[grid <= stop], near[c], feeds[c], lmap) for c in tr}
    if others is not None:
        print("sightings by other cars against own tracks:", fill_from_others(key, tabs, tr, others), flush=True)
    return label(tabs), tr


def regimes(tabs, checks, log=print):
    """Coverage and car-sees-car agreement per regime. ``checks`` from ``race_score.compare``."""
    out = {}
    for g in REGIMES:
        m = np.concatenate([(r["basis"][r["regime"] == g] == "measured") for r in tabs.values()])
        i = np.concatenate([(r["basis"][r["regime"] == g] == "inferred") for r in tabs.values()])
        p = np.concatenate([(r["reason"][r["regime"] == g] != "not_processed") for r in tabs.values()])
        e = np.array([q[5] for q in checks if q[0] in tabs and (k := int(round(q[2] * RATE))) < len(tabs[q[0]]["t"]) and tabs[q[0]]["regime"][k] == g])
        out[g] = dict(car_seconds=round(float(p.sum() / RATE), 1), measured=round(float(m[p].mean()), 3) if p.any() else None, inferred=round(float(i[p].mean()), 3) if p.any() else None,
                      checks=len(e), median_abs_m=round(float(np.median(np.abs(e))), 3) if len(e) else None, within_half_m=round(float(np.mean(np.abs(e) < .5)), 3) if len(e) else None,
                      over_1_5_m=round(float(np.mean(np.abs(e) > 1.5)), 3) if len(e) else None)
        log(g, out[g])
    return out
