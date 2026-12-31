#!/usr/bin/env python3
"""What each film was made from: film_list.py <folder> <code commit> public|comparison  ->  films.json and films.md in that folder. A film listed there and unchanged keeps its entry.
Table versions are the commits that last changed dataset/<race>_2026_race_pointmap before the code commit; the tables themselves are named by a checksum."""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
folder, code, kind = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, check=True).stdout  # noqa: E731
code = git("rev-parse", code).decode().strip()
moments = json.loads((ROOT / "data" / "moments.json").read_text())["moments"]
CIRCUIT = dict(austria="Red Bull Ring of the game", monaco="monaco_2020 (made by a community author), walls moved to the measured ones", azerbaijan="built from our measurements and OpenStreetMap")
ROAD = dict(public=dict(austria="the game's own", monaco="measured, drawn", azerbaijan="measured, drawn"), comparison=dict(austria="the game's own", monaco="measured, from the onboard pictures", azerbaijan="measured, from the onboard pictures"))[kind]
data = {}
for race in CIRCUIT:
    d = f"dataset/{race}_2026_race_pointmap"
    commit = git("log", "-1", "--format=%H", code, "--", d).decode().strip()
    tree = git("rev-parse", f"{code}:{d}").decode().strip()
    data[race] = dict(tables=d, tables_commit=commit, tables_tree=tree)
since, old, out = float(git("log", "-1", "--format=%ct", code)), [], []
before = {q["film"]: q for q in json.loads((folder / "films.json").read_text())} if (folder / "films.json").exists() else {}
for p in sorted(folder.glob("*.mp4")):
    mark = hashlib.sha256(p.read_bytes()).hexdigest()
    if before.get(p.name, {}).get("sha256") == mark:     # listed already and the same file: made with the code named there
        out.append(before[p.name])
        continue
    if p.stat().st_mtime < since:                        # made before this code: not from it
        old.append(p.name)
        continue
    race = next((r for r in CIRCUIT if f"_{r}" in p.stem), None)
    if race is None:
        out.append(dict(film=p.name, races=list(CIRCUIT), what='cut from the other films in this folder'))
    else:
        m = moments[int(p.stem.split("_")[1]) - 1] if p.stem.startswith("moment_") else None
        out.append(dict(film=p.name, race=race, **(dict(car=m["car"], t_s=m["t_s"], what=m["what"]) if m else dict(what="lap 1" + ", from the circuit's own trackside cameras" * p.stem.endswith("_trackside") + ", on the cameras of the official broadcast" * p.stem.endswith("_broadcast"))), **data[race], circuit=CIRCUIT[race], road=ROAD[race]))
    length = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)], capture_output=True, text=True).stdout.strip()
    broadcast = kind == "comparison" and p.name.split("_")[0] in ("moment", "side")
    out[-1].update(code_commit=code, broadcast_pictures=broadcast or kind == "comparison" and race in ("monaco", "azerbaijan") and "in the road surface", seconds=round(float(length), 1),
                   made=time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)), sha256=mark)
(folder / "films.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
rows = [f"| {q['film']} | {q.get('what', '')} | {q.get('tables', 'see the single films')} | {q.get('tables_commit', '')[:7]} | {q['code_commit'][:7]} | {dict([(True, 'yes'), (False, 'no')]).get(q['broadcast_pictures'], q['broadcast_pictures'])} | {q['seconds']} |" for q in out]
(folder / "films.md").write_text("| film | what | tables | tables from commit | filmed with commit | broadcast pictures | s |\n|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n" + (f"\nOlder than this code, so not made from it: {', '.join(old)}\n" if old else ""))
print(len(out), "films,", len(old), "older ones left out")
