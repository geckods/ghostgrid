# The Assetto Corsa side: what it would take to show these cars as ghosts

This is a reading of the installed files plus one offline geometry fit. **The game was never
launched, no mod was written, and nothing under the Steam directories was changed.**

Paths below are relative to `/mnt/data/SteamLibrary/steamapps/common/assettocorsa/` (`AC/`).

## Short answer

**The shipped Custom Shaders Patch (CSP) SDK documents calls that write an AI car's position**,
not only read it. I have not seen any of them work. For 22 ghosts I would *not* start there:
I would draw visual-only car models and move those (mechanism A).

## What is installed

| Item | Version | Evidence |
|---|---|---|
| Custom Shaders Patch | 0.3.1, build 4302 | `AC/extension/installed.log` (header), `AC/extension/config/data_manifest.ini` `[VERSION]`, version resource of `AC/dwrite.dll` (0.3.1.0) |
| Content Manager | 0.8.2895.40668 | version resource of `AC/Content Manager/Content Manager.exe` |
| `AC/Manifest.json` | `"version": "0.8.2594.39678"` | a different number; I did not establish what it describes |

**CSP's Lua scripting layer is present:**

- `AC/extension/internal/lua-sdk/`: type definitions and docs for each script type (`ac_apps`,
  `ac_new_modes`, `ac_tools`, `ac_track_script`, ...)
- `AC/extension/internal/lua-apps/`, `AC/extension/lua/{new-modes,tools,cars,...}/`
- `AC/apps/lua/`: `csp-traffic-tool`, `PureConfig`, `PurePlanner`, `PurePP`
- `AC/extension/` also holds `config/`, `config-ext/`, `weather*/`, `textures/`, `vao-patches*/`

**Python apps** (`AC/apps/python/`): `Chat`, `gMeter`, `system` (`system/acsys.py` defines the
readable car channels, e.g. `WorldPosition`, `NormalizedSplinePosition`). A string search of
`acs.exe` found `getCarState`, `getCarsCount` and `getDriverName`, and no car-position setter
(`setPosition` also appears; I believe it positions UI controls). A string search is weak
evidence, but I found nothing suggesting Python can move a car.

## Can a mod set an AI car's position every frame?

### What the SDK says

In `AC/extension/internal/lua-sdk/ac_track_script/lib.lua` (the same functions are declared for
apps, new modes, tools and online scripts):

| Line | Function | Documented note |
|---|---|---|
| 14582 | `physics.setAICarPosition(carIndex, pos, dir)` | "Changes position of an AI car." |
| 14187 | `physics.setCarPosition(carIndex, pos, dir)` | "Car will be aligned on track surface", invalidates lap |
| 14192 | `physics.setCarVelocity(carIndex, velocity)` | invalidates lap |
| 14357 | `physics.disableCarCollisions(carIndex, disable, applyToRemote)` | |
| 14564 | `physics.setAINoInput(carIndex, active, stall)` | |

### The permission gate

`physics.*` is restricted. `ac_apps/lib.lua` (the `physics` namespace comment) says most of it
works only if the track opts in, with `[_SCRIPTING_PHYSICS]` and `[SURFACE_0] WAV_PITCH=extended-0`
in `surfaces.ini`; `physics.allowed()` reports whether a script has access. The Red Bull Ring GP
`surfaces.ini` and its CSP loaded config contain neither.

A second route appears in `AC/extension/lua/new-modes/revenant/manifest.ini` line 12:
`ALLOW_PHYSICS_ALTERATIONS=1 ; allows teleports and physics API to Lua apps`.

### Shipped precedent

- `new-modes/revenant/mode.lua`: a ghost-car mode. It calls `physics.setCarPosition(GHOST, ...)`
  in its update path (around line 859) to hold a hidden AI car above the player, and
  `physics.disableCarCollisions(GHOST, true)`.
- `new-modes/driver-interview/mode.lua`: `physics.setAICarPosition(i, pos, dir)` once, at load.
- `new-modes/drift-challenge/mode.lua`: `physics.setCarPosition`.

The last two manifests do not declare `ALLOW_PHYSICS_ALTERATIONS`, so how they get access is
something I could not determine from the files.

None of these moves a *visible* car along a path every frame.

### Not usable: CSP's built-in replay ghost

`ac.setReplayBasedGhost(target, source, timeOffset, collisions)` (`ac_new_modes/lib.lua`) makes
one car repeat what **another car in the same session** did. It takes no external positions.

### Mechanism A (try first): visual-only ghost models

A CSP Lua app that loads one car model per driver as a scene node and moves it each frame:

- `ac.findNodes('carsRoot:yes')`: the doc comment recommends this root for custom dynamic
  objects, wrapped in a bounding sphere (`ac_apps/lib.lua` around line 10778)
- `:createBoundingSphereNode(name, radius)`, then `:loadKN5(file)` (line 10126)
- per frame `:setPosition(pos)` (line 10233) and `:setOrientation(look, up)` (line 10242)

Why first: it uses no physics API, no AI slots and no grid limit, and cannot collide. Cost: no
spinning wheels, sound, shadows or minimap entry without extra work; a car's KN5 may include
damage and blur meshes that need hiding.

### Mechanism B: real AI cars driven by a New Mode

A mode with `ALLOW_PHYSICS_ALTERATIONS=1` which, each physics frame, calls `setAICarPosition`
and `setCarVelocity`, with `setAINoInput` and `disableCarCollisions`. It gives real car objects
(wheels, sound, leaderboard names). Risks: per-frame teleporting may jitter or fight the
suspension and AI; 22 AI cars plus the player needs 23 pit boxes (the track's `ui_track.json`
lists 24); frame cost is unknown.

## Geometry: does the OpenF1 frame fit the game track?

Yes, closely. `python3 scripts/ac_align.py` fits the reconstructed line to
`AC/content/tracks/ks_red_bull_ring/layout_gp/ai/fast_lane.ai` (the `.ai` binary layout used is
the community-documented one). Output of that run:

| Quantity | Value |
|---|---|
| Spline length / ours | 4285.3 m / 4290.1 m |
| Scale (AC m per reconstructed m) | 1.00145 |
| Rotation, mirroring | -1.33 deg, mirrored (in the x/z plane) |
| Line-to-spline distance | median 1.06 m, p95 3.08 m, max 4.23 m |
| Our s = 0 | 0.4 m from spline point 48 of 2811 |
| Pit-lane positions vs `pit_lane.ai` (not used in the fit) | median 0.59 m, p95 1.56 m (n = 1458) |

## What the export would need to look like

Not implemented. `ac_transform.json` (written by the script above) and the timeline CSVs hold
everything needed. Proposed format, one file per car plus a small index:

```
index:  driver number, acronym, team, colour, car model to draw, file name
rows:   t_s, x, y, z, dir_x, dir_y, dir_z, speed_mps, lap, valid
```

- `x, z`: `scale * R * [x_of, y_of] + translation`, where `[x_of, y_of]` is
  `Track.point_at(s, offset)`. AC world metres.
- `y`: **do not take it from OpenF1** (different datum, not fitted). Raycast the track surface in
  game (`physics.raycastTrack` is documented as available even without physics access) or
  interpolate the spline's y.
- `dir`: from successive positions; keep the last heading when stationary.
- `valid = 0` rows are data gaps: hide the ghost, do not coast it.
- `t_s`: seconds from the lap 1 start. 10 Hz with linear interpolation in the app; at 80 m/s that
  is 8 m between rows, so check corners for cutting and export at a higher rate if needed.
- Size: the timelines cover 22 cars over about 88 minutes at 10 Hz (roughly 1 million rows), so
  stream or chunk rather than parsing everything in one frame.

### What the data can and cannot give the game

- **No racing lines.** OpenF1 positions on track sit on a single line (see README). All ghosts
  follow the same path, side-by-side moments are lost, and close cars will overlap visually.
  `python3 scripts/run.py lateral` now writes a *synthetic* offset for cars alongside each other,
  kept inside this track's own asphalt edges. See [LATERAL.md](LATERAL.md); export its
  `offset_basis` column too, so the app can show what is guessed.
- The pit lane does carry a real offset.
- Timing is good to about 0.05 s per lap at the median, but not at pit boundaries or under VSC
  (see README).
- Installed formula cars include `ks_ferrari_sf70h`, `ks_ferrari_sf15t`, `lotus_exos_125` and
  `tatuusfa1`. I saw no 2026 F1 models.

## Not verified

Nothing below has been run in the game.

- That any `physics.set*Position` call works on a visible AI car every frame, or how it looks.
- That `ALLOW_PHYSICS_ALTERATIONS=1` in a new custom mode actually grants access.
- That `loadKN5` + `setPosition` renders a car model correctly from an app, and what 22 cost.
- That a CSP Lua app can be installed and enabled in this Proton setup.
- That the fitted transform matches the visible asphalt (it was fitted to the AI spline).
- Online-play or server-side position injection: not investigated.
- Writing a replay file from external data: not investigated.
