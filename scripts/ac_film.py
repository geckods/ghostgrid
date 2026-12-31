#!/usr/bin/env python3
"""Films in Assetto Corsa from our tables (after scripts/scene.py has placed the cars in the circuit's model).
ac_film.py <scene> liveries | template | film <out.mp4> [from to] | real <CAR> <out.mp4> [from to] | above <CAR> <out.mp4> [from to] | stills <folder> t:view:CAR ...   (<scene>: a race, or race_id of data/moments.json; --cuts <file>: another cut list than the scene's; --drawn: on the drawn road, for films without anything of the videos; --log: also what the game says about the cars' places)"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ghostgrid import ac_film, local, scene  # noqa: E402

DATA, AC, APP = local.path("data"), local.path("game"), Path(__file__).resolve().parents[1] / "ac_app"
GAME, HERE = ac_film.GAME, ac_film.GAME / "apps/lua/f1film"
DOCS = AC / "run/prefix_c/pfx/drive_c/users/steamuser/Documents/Assetto Corsa"
SHM = Path("/dev/shm/f1film")
AS_STEAM = ["sudo", "-n", "-u", local.get("steam_user")] if local.get("steam_user") else []
TRACKS = dict(austria=dict(track="ks_red_bull_ring", layout="layout_gp", lat=47.22, long=14.76, date=1782651600), monaco=dict(track="monaco_2020_measured", layout="", walls=True, lat=43.73, long=7.42, date=1780837200),
              azerbaijan=dict(track="baku_measured", layout="", walls=True, lat=40.37, long=49.84, date=1790420400, zone=(14400, 14400, 0), own=True))
if "--drawn" in sys.argv:                                 # the road as a drawing, without picture elements of the videos (scripts/draw_road.py)
    for T in TRACKS.values():
        T.update(track=T["track"].replace("_measured", "_drawn"), other=T["track"].endswith("_measured"))
SUN = 32                                                  # degrees of the game's clock, 16 an hour: 15:00, the start of the races


def settings(name, replay=None, sun=SUN):
    """The game's own ini files in our prefix."""
    T = TRACKS[name]
    zone = T.get("zone", (7200, 3600, 3600))

    def put(file, change):
        p = DOCS / "cfg" / file
        t = p.read_text(errors="replace").replace("\r\n", "\n")
        for sec, kv in change.items():
            if f"[{sec}]\n" not in t:
                t += f"\n[{sec}]\n"
            a = t.index(f"[{sec}]\n") + len(sec) + 3
            m = re.search(r"^\[", t[a:], re.M)
            b = a + m.start() if m else len(t)
            body = t[a:b]
            for k, v in kv.items():
                line = f"{k}={v}"
                body = re.sub(rf"^{re.escape(k)}=.*$", lambda _: line, body, flags=re.M) if re.search(rf"^{re.escape(k)}=", body, re.M) else line + "\n" + body
            t = t[:a] + body + t[b:]
        subprocess.run(AS_STEAM + ["tee", str(p)], input=t.encode(), stdout=subprocess.DEVNULL, check=True)
    put("race.ini", dict(RACE=dict(MODEL="ks_ferrari_sf15t", SKIN="00_default", TRACK=T["track"], CONFIG_TRACK=T["layout"], CARS=1), CAR_0=dict(SKIN="00_default", DRIVER_NAME="F1", MODEL="-"),
                         REPLAY=dict(ACTIVE=int(bool(replay)), FILENAME=replay or ""), TEMPERATURE=dict(AMBIENT=26, ROAD=38), WEATHER=dict(NAME="4_mid_clear"),
                         LIGHTING=dict(SUN_ANGLE=round(sun, 1), TIME_MULT=0, __CM_DATE=T["date"], __CM_WEATHER_TYPE=16, __TRACK_GEOTAG_LAT=T["lat"], __TRACK_GEOTAG_LONG=T["long"], __TRACK_TIMEZONE_OFFSET=zone[0], __TRACK_TIMEZONE_BASE_OFFSET=zone[1], __TRACK_TIMEZONE_DTS=zone[2])))
    put("video.ini", dict(VIDEO=dict(FULLSCREEN=0, WIDTH=1920, HEIGHT=1080, VSYNC=0, AASAMPLES=4, ANISOTROPIC=16, SHADOW_MAP_SIZE=4096), POST_PROCESS=dict(FILTER="default", DOF=0, HEAT_SHIMMER=0), EFFECTS=dict(MOTION_BLUR=0, SMOKE=0, RENDER_SMOKE_IN_MIRROR=0)))
    put("assists.ini", dict(ASSISTS=dict(IDEAL_LINE=0)))
    put("replay.ini", dict(AUTOSAVE=dict(MIN_TIME_SECONDS=3)))
    for f in ("particles_fx", "skidmarks_fx"):            # the game would invent smoke, sparks and rubber for cars it does not drive
        p = DOCS / "cfg/extension" / f"{f}.ini"
        subprocess.run(AS_STEAM + ["tee", str(p)], input=b"[BASIC]\nENABLED=0\n", stdout=subprocess.DEVNULL, check=True)
    put("extension/weather_fx.ini", dict(BASIC=dict(CONTROLLER="base", IMPLEMENTATION="base")))


def play(job, limit):
    """Runs the game with a job; yields the numbers of finished pictures in order."""
    HERE.mkdir(parents=True, exist_ok=True)
    for f in ("manifest.ini", "f1film.lua"):
        shutil.copy(APP / f, HERE / f)
    shutil.copy(APP / "run.sh", AC / "run.sh")              # the Steam user does not see into our repository
    (AC / "run.env").write_text(f"W='{AC}'\nS='{local.get('steam')}'\nPROTON='{local.get('proton')}'\nSCREEN='{local.get('display')}'\n")
    ac_film.halo(HERE / "halo.kn5")
    shutil.rmtree(SHM, ignore_errors=True)
    SHM.mkdir()
    SHM.chmod(0o777)
    (HERE / "state.txt").unlink(missing_ok=True)
    HERE.chmod(0o777)
    (HERE / "job.json").write_text(json.dumps(job))
    subprocess.run(AS_STEAM + [str(AC / "run.sh"), "stop"])
    run = subprocess.Popen(AS_STEAM + [str(AC / "run.sh")], stdin=subprocess.DEVNULL, start_new_session=True)
    state = lambda: (HERE / "state.txt").read_text() if (HERE / "state.txt").exists() else ""  # noqa: E731
    last, k = time.time(), 1
    try:
        while True:
            if job["mode"] == "film" and k <= len(job["shots"]) and (SHM / f"{k:06d}.bmp").exists():
                yield k
                k, last = k + 1, time.time()
            elif "no camera" in state() or time.time() - last > limit:
                raise RuntimeError(f"the game stopped at picture {k}: {state() or 'never started'}")
            elif (job["mode"] == "record" and "done" in state()) or (job["mode"] == "film" and k > len(job["shots"]) and "done" in state()):
                break
            else:
                time.sleep(.01)
        try:
            run.wait(20)
        except subprocess.TimeoutExpired:
            pass
    finally:
        subprocess.run(AS_STEAM + [str(AC / "run.sh"), "stop"])


def ready(args):
    """One finished picture: the game's, blended with the one without the unknown cars, with the words on it."""
    v, fade, files = args
    a = [Image.open(f).convert("RGB") for f in files]
    same = len(a) > 1 and max(q[1] for q in ImageChops.difference(*(x.crop((0, 0, 1880, 1080)).reduce(4) for x in a)).getextrema()) < 25      # hiding the unknown cars changed nothing
    im = a[0] if len(a) == 1 else Image.blend(a[1], a[0], 1 - .6 * fade)
    for f in files:
        os.unlink(f)
    im.paste(im.crop((1890, 1040, 1905, 1080)), (1905, 1040))      # a mark of the game's own in the corner of its window
    return W.draw(im, v, v["car"]).tobytes(), len(a) > 1, same


def main():
    global W
    log = "--log" in sys.argv
    A, cuts = [a for a in sys.argv[1:] if a not in ("--log", "--drawn")], None
    if "--cuts" in A:
        k = A.index("--cuts")
        cuts, A = json.loads(Path(A[k + 1]).read_text()), A[:k] + A[k + 2:]
    name, what, rest = A[0], A[1], A[2:]
    if what == "template":
        settings(name)
        for _ in play(dict(mode="record"), 90):
            pass
        time.sleep(3)
        p = max((DOCS / "replay/temp").glob("*.acreplay"), key=lambda q: q.stat().st_mtime)
        shutil.copy(p, AC / "template" / f"{name}.acreplay")
        return print("template", p.name)
    s, where = ac_film.Scene(DATA / "scene" / name), name.split("_")[0]        # monaco, or one of its moments: monaco_2_str_crash
    T = TRACKS[where]
    sun = SUN + 16 * (3 / 60 + s.t[0] / 3600) if where != name else SUN             # the light of that minute: the races began at 15:03
    if what == "liveries":
        return ac_film.liveries(GAME / "content/cars/ks_ferrari_sf15t", s.info["teams"], s.codes)
    ac_film.write_replay(DOCS / "replay" / f"{name}.acreplay", s, AC / "template" / f"{'monaco' if T.get('own') else where}.acreplay", {c: f"f1_{c}" for c in s.codes}, sun=sun, track=T["track"] if T.get("own") or T.get("other") else None, things=not T.get("own"))
    settings(where, f"{name}.acreplay", sun)
    data = GAME / "content/tracks" / T["track"] / T["layout"] / "data"
    cams = ac_film.Cameras(s, cuts, sets={f.stem: scene.tv(f) for f in sorted(data.glob("cameras*.ini"))})
    if what == "stills":
        out, views = Path(rest[0]), []
        out.mkdir(parents=True, exist_ok=True)
        for q in rest[1:]:
            t, kind, who = (q.split(":") + ["film", s.codes[0]])[:3] if ":" in q else (q, "film", s.codes[0])
            views.append(cams.film(float(t)) if kind == "film" else cams.view(kind, s.codes.index(who), float(t)))
    else:
        who = rest.pop(0) if what in ("real", "above") else None
        out = Path(rest[0])
        a, b = (float(v) for v in rest[1:3]) if len(rest) > 2 else (0, 80) if who else (s.t[0], max(s.info["end"]) + 3)
        T = a + np.arange(round((b - a) * ac_film.FPS)) / ac_film.FPS
        views = [cams.view(what, s.codes.index(who), t) if who else cams.film(t) for t in T]
    W = ac_film.Words(s, plain=what in ("real", "above"), walls=TRACKS[where].get("walls", False))
    shots, parts, fades = [], [], []
    wrong = s.impossible(views[0]["car"]) if what == "real" else np.zeros(s.known.shape)
    for v in views:
        i, q = s.row(v["t"]), W.seen(v)
        row = [i, *(round(float(x), 5) for x in (*v["at"], *v["look"], v["fov"]))]
        roll = [round(v["roll"], 5), v.get("hide", [])] if v.get("roll") or v.get("hide") else []
        lost = [int(c) for c in np.flatnonzero((s.known[:, i] == 0) | (wrong[:, i] > 0)) if not (c == v["car"] and v["kind"] in ("onboard", "real")) and (np.linalg.norm(s.F[c, i, :3] - v["at"]) < 12 or q[c, 2] > -8 and abs(q[c, 0] - 960) < 960 + 6000 / max(q[c, 2], 1))]
        shots.append(row + [[], *roll] if roll else row)
        parts.append([len(shots)])
        fade = min(1.0, max(s.depth[c, i] for c in lost) / .25) if lost else 0                   # it fades within a quarter of a second
        gone = max((wrong[c, i] for c in lost), default=0)
        v["gone"] = {c for c in lost if wrong[c, i] > .5}
        fades.append(fade * (1 - gone) + gone / .6)
        if lost:                                          # a car whose place is not known is drawn see-through: half of a picture with it, half of one without
            shots.append(row + [lost, *roll])
            parts[-1].append(len(shots))
    print(f"{len(views)} pictures, {len(shots)} shots", flush=True)
    done, t0 = play(dict(mode="film", out="Z:/dev/shm/f1film/", shots=shots, wait=int(os.environ.get("WAIT", 12 if what == "stills" else 2)), log=log, halo=True), 60), time.time()

    def finished():
        for v, p, fade in zip(views, parts, fades):
            for _ in p:
                k = next(done)
            if k % 500 < len(p):
                print(k, "shots,", round(k / (time.time() - t0), 1), "a second", flush=True)
            yield v, fade, [SHM / f"{j:06d}.bmp" for j in p]
        for _ in done:
            pass
    if what != "stills":
        ff = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1920x1080", "-r", str(ac_film.FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "19",
                               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    with Pool(4) as pool:
        count = np.zeros(2, int)
        for i, (raw, two, same) in enumerate(pool.imap(ready, finished())):
            count += two, same
            if what == "stills":
                Image.frombytes("RGB", (1920, 1080), raw).save(out / f"{rest[1 + i].replace(':', '_')}.jpg", quality=93)
            else:
                ff.stdin.write(raw)
    if what != "stills":
        ff.stdin.close()
        ff.wait()
    if count[0]:
        print(f"{count[0]} pictures with cars of unknown place, {count[1]} in which leaving them out changed nothing" + (" - ARE THEY HIDDEN AT ALL?" if count[1] > .5 * count[0] else ""))
    if log:
        L = [np.array(r.split(), float) for r in (SHM / "places.txt").read_text().splitlines()]
        e = np.array([np.linalg.norm(r[1:].reshape(-1, 3) - s.F[:, int(r[0]), :3], axis=1) for r in L])
        print(f"where the game had the cars against our places, {e.size} car-pictures: median {np.median(e) * 1000:.1f} mm, worst {e.max() * 1000:.1f} mm")
    print("DONE", out, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
