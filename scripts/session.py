#!/usr/bin/env python3
"""A new race for the picture map.
  session.py check <name>                              what is there, what is missing and how to get it (reads only; exit status 1 if something needed is missing)
  session.py new <name> <session key> <video folder>   writes a first sessions/<name>.json from the timing feed; what it could not know stays null
  session.py lights <name>                             finds the start lights in every car's video (a race with a standing start)
  session.py laps <name>                               looks at the map's laps (after lights) and replaces those filmed by another camera"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ghostgrid import circuits, fetch  # noqa: E402

FEED = ("sessions", "drivers", "laps", "session_result", "pit", "race_control")
MARK = {True: "ok     ", False: "MISSING", None: "note   "}


def cached(request):
    return (fetch.DATA_ROOT / "cache" / f"{request}.json").exists()


def seconds(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "format=duration:stream=r_frame_rate", "-of", "json", str(path)], capture_output=True, text=True)
    try:
        q = json.loads(r.stdout)
        a, b = map(int, q["streams"][0]["r_frame_rate"].split("/"))
        return float(q["format"]["duration"]), a / b
    except (ValueError, KeyError, IndexError):
        return None, None                                   # still being written, or not a video


def feed(key, name="position"):
    """(share of the race, last time) with a usable position of the cars; for choosing ``rough_place``."""
    from ghostgrid.session import Session
    s, last = Session(key), []
    for d in s.drivers:
        if cached(f"location?session_key={key}&driver_number={d['driver_number']}"):
            t, x = s.location(d["driver_number"])
            k = np.abs(x).sum(1) > 1
            last.append(t[k].max() if k.any() else 0)
    return float(np.median(last)) if last else None


def check(name):
    p, bad = circuits.SESSIONS / f"{name}.json", 0

    def say(ok, what, how=""):
        nonlocal bad
        bad += ok is False
        print(MARK[ok], what + (f"  ->  {how}" if ok is not True and how else ""))
    if not p.exists():
        say(False, f"session file {p}", "session.py new <name> <session key> <video folder>")
        return bad
    f = json.loads(p.read_text())
    empty = [k for k in ("session_key", "video", "cars", "rough_place", "spans_s", "map", "lights") if f.get(k) in (None, [], {})] + [f"{a}.{b}" for a, b in (("map", "main"), ("map", "laps"), ("lights", "file"), ("lights", "t_s")) if not isinstance(f.get(a), dict) or f[a].get(b) in (None, [], "")]
    say(not empty, "session file complete" if not empty else f"session file: empty {', '.join(empty)}", "fill in")
    key, cars = f.get("session_key"), f.get("cars") or []
    none = [e for e in FEED if not cached(f"{e}?session_key={key}")]
    say(not none, f"timing feed of session {key}" + (f": not fetched {', '.join(none)}" if none else ""), f"scripts/run.py fetch --session {key}")
    if not none:
        num = {d["name_acronym"]: d["driver_number"] for d in fetch.load(key, "drivers")}
        want = "car_data" if f.get("rough_place") == "speed" else "location"
        lack = [c for c in cars if c not in num or not cached(f"{want}?session_key={key}&driver_number={num[c]}")]
        say(not lack, f"{want} feed (rough place: {f.get('rough_place')})" + (f": not there for {', '.join(lack)}" if lack else ""), f"scripts/run.py fetch --session {key}")
        last, end = feed(key), max((b for _, b in f.get("spans_s") or [[0, 0]]))
        if last is not None:
            if f.get("rough_place") == "position":
                say(last > end - 300, f"position feed reaches t = {last:.0f} s of {end}", 'use "rough_place": "speed"')
            else:
                say(None, f"position feed reaches t = {last:.0f} s of {end}; not used")
    say((fetch.DATA_ROOT / "out" / str(key) / "centerline.json").exists(), "centre line of the feed", f"scripts/run.py centerline --session {key}")
    if f.get("rough_place") == "position":
        say((fetch.DATA_ROOT / "out" / str(key) / "timeline").is_dir(), "timeline of the feed", f"scripts/run.py timeline --session {key}")
    folder, short = circuits.data(f["video"]), []
    lost = [c for c in cars if not (folder / f"{c}.mp4").exists()]
    say(not lost, f"videos in {folder}" + (f": none for {', '.join(lost)}" if lost else f": {len(cars)} cars"))
    lights = circuits.data(f["lights"]["file"]) if (f.get("lights") or {}).get("file") else None
    out = json.loads(lights.read_text()) if lights and lights.exists() else {}
    dark = [c for c in cars if c not in out]
    say(not dark, "start lights: frame of every video at which they go out" + (f": not known for {', '.join(dark)}" if dark else ""), f"scripts/session.py lights {name}; look at the pictures of any car that differs from the others")
    with ThreadPoolExecutor(8) as pool:
        length = dict(zip(cars, pool.map(lambda c: seconds(folder / f"{c}.mp4"), cars)))
    for c in cars:
        if c in lost:
            continue
        d, rate = length[c]
        if d is None or abs(rate - f.get("frames_per_s", 50)) > .01:
            short.append(f"{c} ({'cannot be read' if d is None else f'{rate:.2f} pictures/s'})")
        elif c in out and f.get("spans_s") and d < 60:
            short.append(f"{c} (only {d:.0f} s)")
    say(not short, "videos readable, right number of pictures a second" + (f": not {', '.join(short)}" if short else ""), "download again, or correct frames_per_s")
    work = fetch.DATA_ROOT / "multi" / name / "map3d"
    for file, what, how in (("points.npz", "picture map", f"scripts/street.py map {name}   (graphics card, about an hour)"), ("road.npz", "road and walls of the map", "made with the map"), ("cloud.npz", "points of the walls", "made with the map")):
        say((work / file).exists(), what, how)
    for part in ("tunnel", "pit"):
        if part in f:
            say((work / part / "points.npz").exists(), f"own map of the {part}", f"scripts/street.py {part} {name}   (graphics card)")
        else:
            say(None, f"no own map of the {part} asked for; cars there are gaps if the main map does not hold")
    known = f.get("lenses")
    say(None if not known else True, f"lens of the main camera differs for {len(known or {})} cars, the others the usual one", "a car whose places scatter: fit its lens from the stored matches")
    net = circuits.data(f["sightings"]) if f.get("sightings") else work.parent / "net"
    say(net.exists() and (net.is_file() or any(net.iterdir())), f"cars seen by cars (the independent check), {net}", "without it there is no error figure and no clock correction")
    say(True if (work / "clock.json").exists() else None, "clocks of the videos", f"scripts/street_bank.py {name} learns them")
    if f.get("paint_tables"):
        say(circuits.data(f["paint_tables"]).is_dir(), "tables of the paint method (optional second source)", "drop paint_tables from the session file")
    else:
        say(None, "paint method: not used here (needs white lines all round and the game's line map)")
    if f.get("scene"):
        from ghostgrid import scene
        say(True if (scene.AC / "tracks" / f["scene"]["track"]).exists() else None, f"circuit model {f['scene']['track']} (only for the 3-D film)")
    return bad


def new(name, key, video):
    p = circuits.SESSIONS / f"{name}.json"
    if p.exists():
        sys.exit(f"{p} is already there")
    for e in ("sessions", "drivers", "laps", "session_result", "race_control", "pit"):
        fetch.load(key, e)
    from ghostgrid.session import Session
    from ghostgrid.street_regimes import from_feed
    s, info = Session(key), fetch.session_info(key)
    cars, race = [d["name_acronym"] for d in s.drivers], info.get("session_type") == "Race"
    end = max(s.nominal_end(d["driver_number"]) for d in s.drivers) + 60
    event = from_feed(key) if race else {}
    a, spans = 0, []
    for x, y in event.get("stopped_race", []):
        spans.append([a, round(x + 5)])
        a = round(y)
    spans.append([a, round(end)])
    last, need = feed(key), f"multi/{name}/lights.json"
    speed = last is not None and last < end - 300
    facts = dict(title=f"{info.get('country_name')} {info.get('year')}, {info.get('session_name')}", session_key=key, video=str(video), frames_per_s=50, lights=dict(file=need, t_s=0.0, search_s=[495, 510]) if race else None, cars=cars,
                 rough_place="speed" if speed or last is None else "position", spans_s=spans, lenses={}, map=dict(main=None, laps=choose(s) if race else None, lens="known"), events=dict(start=[[-10, 30]] if race else [], **event))
    if facts["map"]["laps"]:
        facts["map"]["main"] = facts["map"]["laps"][0]
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(facts, indent=1) + "\n")
    print(p, "written. Read from the feed: cars, spans, events, five steady laps for the map. Then: session.py lights, session.py laps.")


def choose(s, count=5, each=1):
    """Laps for the map: near their driver's usual time, no pit stop, five different drivers spread over the race. ``each``: so many proposals for each fifth."""
    names, out, laps = {d["driver_number"]: d["name_acronym"] for d in s.drivers}, [], []
    for n, k in s.laps.items():
        d = {i: q["lap_duration"] for i, q in k.items() if q.get("lap_duration") and not q.get("is_pit_out_lap") and i > 1}
        if len(d) > 10:
            m = np.median(list(d.values()))
            laps += [(abs(v / m - 1), i, names[n]) for i, v in d.items() if v < 1.02 * m]
    top = max((i for _, i, _ in laps), default=0)
    for w in range(count):
        part = sorted(x for x in laps if top * w / count < x[1] <= top * (w + 1) / count and (each > 1 or x[2] not in [o[:3] for o in out]))
        out += [[f"{c}{i}" for _, i, c in part[:each]]] if each > 1 else [f"{part[0][2]}{part[0][1]}"] if part else []
    return out or None


def camera(c, name, views, n=12):
    """Share of a lap's pictures (n looks) from the forward camera above the driver. Any other camera spoils the map."""
    from ghostgrid import view
    code, (a, b) = name[:3], c.lap(name[:3], int(name[3:]))
    t = [float(c.frame(code, a + (i + .5) / n * (b - a))) / c.fps for i in range(n)]
    return float(np.mean([views.kind(view.thumb(c.video / f"{code}.mp4", x)[0])[0] == "front" for x in t]))


def laps(name):
    """Looks at the laps of the session file; one that shows another camera is replaced by the nearest good one from the same fifth of the race."""
    from ghostgrid import view
    from ghostgrid.session import Session
    p, c, views = circuits.SESSIONS / f"{name}.json", circuits.Circuit(name), view.default()
    f, own, good = json.loads(p.read_text()), list(c.laps), []
    pools = choose(Session(c.key), each=12)
    with ThreadPoolExecutor(4) as pool:
        share = dict(zip(own, pool.map(lambda n: camera(c, n, views), own)))
        for w, n in enumerate(own):
            print(f"{n}: {share[n]:.0%} of the pictures from the camera above the driver")
            if share[n] < .75:                                # in deep shadow the recogniser misses a few good ones
                spare = [x for x in (pools[w] if w < len(pools) else []) if x[:3] not in [o[:3] for o in own + good]]
                n = next((x for x, v in zip(spare, pool.map(lambda x: camera(c, x, views), spare)) if v >= .75), None)
                print(f"   -> {n}" if n else "   no replacement found: choose one by hand")
            good += [n] if n else []
    f["map"]["laps"], f["map"]["main"] = good, good[0]
    if good != own:
        p.write_text(json.dumps(f, indent=1) + "\n")
        print(p, "changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("check", "new", "lights", "laps"))
    p.add_argument("name")
    p.add_argument("key", nargs="?", type=int)
    p.add_argument("video", nargs="?")
    a = p.parse_args()
    if a.what == "check":
        sys.exit(1 if check(a.name) else 0)
    if a.what == "new":
        if a.key is None or a.video is None:
            p.error("new needs the session key and the video folder")
        new(a.name, a.key, a.video)
    elif a.what == "laps":
        laps(a.name)
    else:
        from ghostgrid import start_lights
        start_lights.run(circuits.Circuit(a.name))
