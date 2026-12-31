#!/usr/bin/env python3
"""Files for the 3-D page of lap 1: scene.py <session> <tables> <out> (circuit model: "scene" in sessions/<name>.json). Then: web/film.mjs, or open web/index.html through a small web server.
scene.py <session> <tables> <out> moments [id ...]: the cars of this race's moments in data/moments.json, each in a folder <out>_<id> (then scripts/ac_film.py)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from f1ghost import ac_files, kn5, scene  # noqa: E402
from f1ghost.circuits import Circuit  # noqa: E402

name, tables, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
only = sys.argv[4:]                                       # track, car, cars: only these parts
out.mkdir(parents=True, exist_ok=True)
c = Circuit(name)
SF = scene.AC / "cars" / "ks_ferrari_sf15t"
WHEELS = ("LF", "RF", "LR", "RR")


def car_key(m, mat):
    """Which moving part a mesh belongs to."""
    n = m["name"]
    if not m["render"] or n.startswith("CINTURE_OFF") or mat["name"] in ("EXT_SponsorHD", "Brake_Disk_Glow") or "DAMAGE" in n.upper():
        return None
    for w in WHEELS:
        if f"_{w}" in n and any(k in n for k in ("Tyre", "Rim", "Disc", "Disk", "Hub")):
            if "Hub" in n:
                return "body"
            return f"{'blur' if 'Blurred' in n else 'rim' if 'Rim' in n else 'tyre'}_{w}"
    return "body"


f = c.facts["scene"]
T = scene.AC / "tracks" / f["track"]
files, spline, cams = f["files"], T / f.get("spline", ""), T / f.get("cameras", "")
if f["placed_by"] == "transform":                          # the model fits the feed's frame everywhere: one shift, turn and scale (scripts/ac_align.py)
    from f1ghost.pipeline import load_track
    from f1ghost.session import output_dir
    track = load_track(c.key)
    q = json.loads((output_dir(c.key) / "ac_transform.json").read_text())
    k, R, off = q["scale"], np.array(q["rotation"]), np.array(q["translation"])
    place = lambda s, d: k * track.point_at(np.asarray(s) % track.length, d) @ R.T + off  # noqa: E731
    lap = track.length
models = [kn5.load(T / f) for f in files] if files and (not only or {"track", "cars", "game", "moments"} & set(only)) else []


def track_file():
    scene.pack(models, out, "track", lambda m, mat: "t" if m["render"] and mat["name"].upper() != "PHYSICS" and not m["name"].startswith("AC_") or "POBJECT" in m["name"] else None, cell=150.0)


if not only or "car" in only:
    scene.pack([kn5.load(SF / "Ferrari_SF15T.kn5")], out, "car", car_key)
    scene.pack([kn5.load(SF / "Ferrari_SF15T_LOD_B.kn5")], out, "car_far", car_key)
back = cars_by = None
if not only or {"cars", "track", "game", "moments"} & set(only):
    if f["placed_by"] == "own":                            # the game has no such circuit: ours is built from the map itself
        from f1ghost import own_track
        from f1ghost.street_map import Road
        road = Road.load(c.work / "road.npz")
        lap, place = road.length, own_track.Own(road)
        height, ground = place.height, place
        ease = scene.Eased(road, place, line=3.0)
        print("cars drawn along a smooth line of the lap; off the map by %.2f m (median), most %.2f" % (np.median(ease.moved), ease.moved.max()), flush=True)
        cars_by, back = ease, ease.smooth
        if "game" in only:
            from f1ghost import ac_film
            edge = own_track.limits(place, tables, c.codes, np.load(c.work.parent / "street" / "walls.npz"),
                                    drove=[(m["car"], *m["t_s"]) for m in json.loads((Path(__file__).resolve().parents[1] / "data" / "moments.json").read_text())["moments"] if m["race"] == name])
            print("walls measured: left %.0f %%, right %.0f %% of the lap" % (100 * edge[3].mean(), 100 * edge[4].mean()), flush=True)
            z = np.load(c.work.parent / "surface" / "surface.npz")
            from f1ghost import street_unfold
            whole = street_unfold.load(c.work)
            image = z["image"] if whole is None else whole.rows(z["image"], float(z["cell"]))
            scene.surface(image, float(z["cell"]), float(z["half"]), road, edge[:3], place, height, ground, out)
            own_track.build(c, place, edge, out, ac_film.GAME / "content/tracks" / (f["track"] + "_measured"), (scene.AC / "tracks/monaco_2020/monaco_2020.kn5", "tree06a.dds"))
            sys.exit()
    else:
        line = ac_files.read_spline(spline)[1]
        if f["placed_by"] == "walls":                          # the model is metres off in places: between its own walls as between the measured ones
            from f1ghost.street_map import Road
            road, w = Road.load(c.work / "road.npz"), np.load(next(p for p in (tables / "walls.npz", c.work.parent / "street" / "walls.npz") if p.exists()))
            lap = road.length
            walls = (w["s"], w["left"], w["right"])
            place, _ = scene.onto(road, walls, line, models)
            for k in models:
                for m in k["mesh"]:
                    m["pos"] = place.bend(m["pos"])
        of = np.arange(0, lap, 2.0)
        at = place(of, 0 * of)
        near = scene.cKDTree(line[:, [0, 2]]).query(at)[1]
        height = lambda s, lap=lap: np.interp(np.asarray(s) % lap, of, line[near, 1], period=lap)  # noqa: E731
        ground = scene.Ground(models, at)
        top = c.work.parent / "surface" / "surface.npz"         # the real road from above (scripts/surface.py): lines and kerbs where they were seen
        if top.exists():
            from f1ghost.street_map import Road
            z, road, on, high = np.load(top), Road.load(c.work / "road.npz"), place, height
            if f["placed_by"] == "transform":                  # these tables are in the feed's frame, the surface in the map's
                from f1ghost import street_tie
                tie, w = dict(np.load(c.work.parent / "street" / "tie.npz")), np.load(c.work.parent / "street" / "walls.npz")
                on = lambda s, d, place=place: place(*street_tie.apply(tie, np.minimum(s, road.length - 1e-6), np.asarray(d, float)))  # noqa: E731
                high = lambda s, height=height: height(street_tie.apply(tie, np.minimum(s, road.length - 1e-6), 0 * np.asarray(s, float))[0])  # noqa: E731
                walls = (w["s"], np.where(np.isfinite(w["left"]), w["left"], float(z["half"])), np.where(np.isfinite(w["right"]), w["right"], -float(z["half"])))
            image = z["image"]
            if f["placed_by"] == "transform":                  # where the map is bent the road picture is bent, too: the model's own road stays there
                r = np.abs(np.gradient(tie["along"], tie["grid"])) + np.abs(np.gradient(tie["side"], tie["grid"]))
                bad = scene.maximum_filter1d((~tie["used"] & (r > .2)).astype(float), 7, mode="wrap")
                image[np.interp(np.arange(len(image)) * float(z["cell"]), tie["grid"], bad) > .5] = 0
                ease = scene.Eased(road, on)                   # one smooth way from the map to the game's road: for the surface and for the cars
                print("map laid on the game's road: off the point-by-point tie by %.2f m (median), 95 %% %.2f, most %.2f" % (np.median(ease.moved), np.percentile(ease.moved, 95), ease.moved.max()), flush=True)
                on = lambda s, d: ease(*ease.smooth(s, d))  # noqa: E731
            level = scene.surface(image, float(z["cell"]), float(z["half"]), road, walls, on, high, ground, out)
            ground = scene.Laid(level, ground)
            scene.under(models, level)
            if f["placed_by"] == "transform":
                back = lambda s, d, h=None: ease.smooth(*street_tie.undo(tie, s, d, h))  # noqa: E731
                place, height, lap = ease, high, road.length
        if getattr(place, "beyond", None):
            place.beyond.clear()
        if not only or "track" in only:
            track_file()
        if "game" in only:                                     # the same circuit for the game itself (scripts/ac_film.py)
            from f1ghost import ac_film
            ac_film.track(T, files, models, out, ac_film.GAME / "content/tracks" / (f["track"] + "_measured"))
    if only[:1] == ["moments"]:
        teams = json.loads((Path(__file__).resolve().parents[1] / "web" / "teams.json").read_text())
        for m in json.loads((Path(__file__).resolve().parents[1] / "data" / "moments.json").read_text())["moments"]:
            if m["race"] != name or only[1:] and m["id"] not in only[1:]:
                continue
            print("==", m["id"], flush=True)
            (a, b), to = m["t_s"], out.with_name(f"{name}_{m['id']}")
            to.mkdir(exist_ok=True)
            if a < 0:                                      # the start has its own way of standing still
                C = scene.cars(tables, c.codes, cars_by or place, ground, lap=lap, height=height, lights=c.lights_t, to_line=back)
            else:
                C = scene.moment(tables, c.codes, cars_by or place, ground, a - 2, b + 2, lap, height, to_line=back)
            scene.save_cars(to / "cars", C, -4.0 if a < 0 else a - 2, teams, name=name, lap=lap, tv=[], first=0)
            (to / "cuts.json").write_text(json.dumps([[a, "real", m["car"]]]))
        sys.exit()
    C = scene.cars(tables, c.codes, cars_by or place, ground, lap=lap, height=height, lights=c.lights_t, to_line=back)
    if getattr(place, "beyond", None):                     # nothing is moved for it: the model is an older year's street, our place may be wrong too
        print("body against a wall of the model at %.1f %% of the moments drawn" % (100 * np.average([x for x, _ in place.beyond], weights=[n for _, n in place.beyond])), flush=True)
    teams = json.loads((Path(__file__).resolve().parents[1] / "web" / "teams.json").read_text())
    # the game counts a camera's stretch from its own start of the lap
    first = float(np.argmin(np.hypot(*(line[:, [0, 2]] - at[0]).T))) / len(line)
    scene.save_cars(out / "cars", C, -4.0, teams, name=name, lap=lap, tv=scene.tv(cams), first=first,
                    line=np.round(np.column_stack([at[:, 0], height(np.arange(0, lap, 2.0)), at[:, 1]]), 2).tolist())
