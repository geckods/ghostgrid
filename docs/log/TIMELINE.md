# ghostgrid: replay a real Grand Prix as a position timeline

Takes a finished race from [OpenF1](https://openf1.org), reconstructs where every car was on the
track, checks the result against the official lap times, and draws it.

**Current status: the acceptance test FAILS (0 of 22 drivers), mainly on pit laps.** Ordinary
laps reproduce to a median 0.05 s. Details below. The Assetto Corsa side is scoped, not built:
[AC_SIDE.md](AC_SIDE.md). OpenF1 has **no sideways position**; a labelled synthetic model that puts
battling cars side by side is described in [LATERAL.md](LATERAL.md). For **Norris on lap 1** the sideways
position is now **measured** from onboard video, to about ±0.3 m: [ONBOARD.md](ONBOARD.md).
Other cars' videos and public track data were tested as extra sources: [LATERAL_MULTI.md](LATERAL_MULTI.md).
**All 22 cars, whole race**, from their onboard videos: [RACE_POSITIONS.md](RACE_POSITIONS.md).
The tables are in [dataset/austria_2026_race_lines](../../dataset/austria_2026_race_lines) (`xz -d NOR.csv.xz`; 10 samples a second, every sample marked
measured, inferred or gap).

**Any circuit** (so far Monaco, Austria and Azerbaijan): cars are located in a 3-D picture map of walls, signs, houses and paint. Tables: [dataset/monaco_2026_race_pointmap](../../dataset/monaco_2026_race_pointmap),
[dataset/austria_2026_race_pointmap](../../dataset/austria_2026_race_pointmap) (better than `austria_2026_race_lines`: map and paint merged). `start.csv.xz` holds the seconds before t = 0, `score.json` the checks.
Cars whose camera looks back are placed too, in a map of their own ("The camera that looks back" in [RACE_POSITIONS.md](RACE_POSITIONS.md), with the commands).
Everything that belongs to one race is in `sessions/<name>.json`. A new race:

```sh
python3 scripts/session.py new <name> <session key> <folder with <CAR>.mp4>   # first session file, from the timing feed
python3 scripts/session.py lights <name>                                      # when the start lights go out in every video
python3 scripts/session.py laps <name>                                        # looks at the laps chosen for the map: all from the same camera?
python3 scripts/session.py check <name>                                       # what is missing, and the command that makes it
python3 scripts/street.py map|track|grid|watch <name>                         # needs a graphics card and venv_gpu; hours
python3 scripts/street.py again <name>                                        # graphics card: a second look at pictures not recognised between recognised ones
python3 scripts/street_bank.py <name>                                         # tables, checks, score
python3 scripts/street.py seen <name> --dataset dataset/<name>_2026_race_pointmap    # graphics card: cars without a place, looked for in the pictures of the car behind; then street_bank.py again
python3 scripts/street.py pairs <name> --dataset dataset/<name>_2026_race_pointmap   # graphics card: distances between cars the tables have in one place, seen by the car behind; then street_bank.py again
python3 scripts/surface.py <name>                                             # the road from above, 5 cm cells: lines and kerbs as an independent check, and for the film
```

If the lap of the new map comes out longer than the feed's, or all cars jump at the same places, the map is broken into pieces (Azerbaijan was): `python3 -c "from ghostgrid import circuits, street_unfold; street_unfold.run(circuits.Circuit('<name>'))"` lays the pieces along the feed's line, the joints become gaps.

**Single moments of a race**, real video and Assetto Corsa side by side ([data/moments.json](../../data/moments.json): car, seconds, what, why, source; add a line to add a film):

```sh
python3 scripts/street.py moments <name>                                      # graphics card: distances between cars, from all cars' pictures around the moments; then street_bank.py again
python3 scripts/street_spin.py <name>                      # cars in a spin, an escape road or with a camera that looks back, followed through their own pictures (`spins` in sessions/<name>.json); then export again
python3 scripts/scene.py <name> dataset/<name>_2026_race_pointmap <scenes>/<name> moments
python3 scripts/scene.py azerbaijan dataset/azerbaijan_2026_race_pointmap <scenes>/azerbaijan game   # once: a circuit the game does not have, built from the measured road
scripts/ac_films.sh moment:<name>_<id> ...                                    # two to three minutes a film
```

Films of lap 1 in Assetto Corsa itself: `scripts/scene.py` places the cars, `scripts/ac_film.py` writes them as a replay and films it (`scripts/ac_films.sh` for all). Without the game: `web/film.mjs` (three.js). Method, checks and what is not solved: [RACE_POSITIONS.md](RACE_POSITIONS.md).

## Run it

Needs Python 3.10+, numpy, scipy, matplotlib and `ffmpeg` (tested: Python 3.10.12, numpy 1.21.5,
scipy 1.8.0, matplotlib 3.5.1). No API key.

```sh
export GHOSTGRID_DATA=/path/to/data             # default: work/ in the repository; ~300 MB
python3 scripts/run.py all                    # fetch centerline timeline verify render
python3 scripts/ac_align.py                   # optional, needs Assetto Corsa installed
python3 scripts/lateral_evidence.py           # tests behind LATERAL.md; downloads small public files
python3 scripts/run.py lateral                # synthetic sideways model (after the two above)
python3 scripts/run.py battle                 # close-up video of lap 11
python3 scripts/onboard.py all                # measured sideways position from onboard video
python3 -m unittest discover -s tests -v      # offline tests
```

`all` exits with status 1 while `verify` fails; every stage still runs. Single stages:
`python3 scripts/run.py verify`. Another race: `--session <session_key>` (only 11315 has been
run; the VSC shading in the race trace and the animated lap are chosen for it).

Fetching is one request at a time, 2.1 s apart, cached on disk under the request's name and never
repeated.

## Outputs (under `$GHOSTGRID_DATA`, nothing large in the repo)

| Path | Contents |
|---|---|
| `cache/` | raw API responses |
| `out/11315/centerline.json` | fitted line and fit statistics |
| `out/11315/timeline/<ACR>.csv` | 10 Hz: `t_s, lap, s_m, offset_m, dist_m, status` |
| `out/11315/gaps.json` | every gap per car, with its reason |
| `out/11315/timeline_report.json` | per-car cleaning, reversals, speed glitches |
| `out/11315/verify.json`, `verify.txt` | test results (`verify.txt` is saved console output) |
| `out/11315/render/race.png`, `lap19.mp4` | track map + race trace; one lap, real time |
| `out/11315/lateral/<ACR>.csv`, `episodes.json` | **synthetic** sideways offsets, each row labelled with its basis |
| `out/11315/render/lap11_lateral_SYNTHETIC.mp4` | close-up of the VER/HAM battle |
| `out/11315/ac_transform.json` | OpenF1 frame to AC world transform |

`t_s` counts from the start of lap 1. `s_m` is distance from the timing line, `offset_m` is
positive to the left of travel, `dist_m` is total distance (negative on the grid).

## The race used

**2026 Austrian Grand Prix, Spielberg, session_key 11315.** Chosen because it was dry (no rainfall
in any weather sample), had no red flag or full safety car, the track does not cross itself, and
Assetto Corsa ships the circuit. It **did** have two virtual safety car (VSC) periods; my first
screening searched for the wrong message text and missed them.

All 22 drivers have 33,341 location records each, from the previous day to after the flag. In the
race windows there are no zero rows; 54,276 zero rows and 237,303 other rows fell outside them
and were dropped (totals over all cars).

## How it works

1. **Centreline.** One fast lap (ANT, lap 59) only puts points in order. The line is then moved
   to the per-5 m median of all cars' moving samples, five times, and lightly smoothed.
2. **Timeline.** Each sample is projected to `(s, offset)`. Interpolation is **along cumulative
   track distance** (monotone cubic), not in x/y. Holes longer than 1 s are left empty.
3. **Start line.** (The onboard video suggests this is about 215 m past the painted line; see
   [ONBOARD.md](ONBOARD.md).) One constant for the whole race: the circular median of where cars were at
   OpenF1's `date_start` (1320 lap starts).
4. **Verify.** A lap time is the difference between two line crossings in the exported CSV.

## Fit quality

| Measure | Value |
|---|---|
| Samples in / used / rejected (> 8 m, mostly pit lane) | 382,000 / 376,830 / 5,170 |
| Residual RMS / median / p95 | 0.132 m / 0.037 m / 0.200 m |
| Fewest samples in any 5 m bin | 210 |
| Line length | 4290.2 m |
| Closest approach of two different parts of the lap | 104 m, so projection is unambiguous |
| `date_start` spread around the start line | median 17 m, p95 71 m |

**About the OpenF1 frame.** x/y/z behave as decimetres: with that factor, the line is 1.0004 times
the lap length integrated from RUS's speed telemetry (car 63, 66 laps) and 1.00145 from
Kunos's Red Bull Ring AI spline after fitting. Against that spline the frame is rotated by
-1.33 deg and mirrored relative to AC's x/z plane. I did not check it against a real map.

**The positions are snapped to a line.** A 0.037 m median residual across 22 cars cannot be real
driving. On track, `offset_m` carries essentially no information; only the pit lane (about 16 m
to the right on the straight) is distinct. Do not use this data for overtaking lines.

## Acceptance test

Tolerance, written into `ghostgrid/verify.py` before the first run: **per driver, median error
≤ 0.5 % and maximum ≤ 2 %.**

**Result: 0 of 22 drivers pass. FAIL.** 1289 of 1342 official laps compared; median 0.055 s
(0.076 %), p95 12.2 s, max 19.5 s.

```
 car  no      laps  med s  med %  max s  max % worst  result
 NOR   1   68/71    0.057  0.078 12.747 16.518    47  FAIL
 VER   3   70/71    0.047  0.066 12.554 16.382    18  FAIL
 BOR   5   67/70    0.068  0.092 13.438 17.197    17  FAIL
 HAD   6   70/71    0.060  0.083 12.871 16.728    18  FAIL
 GAS  10   65/70    0.048  0.066  8.394 10.672    38  FAIL
 PER  11    3/5     0.068  0.091  8.550 10.076     4  FAIL
 ANT  12   67/71    0.055  0.077 12.827 16.751    51  FAIL
 ALO  14   67/68    0.075  0.099 19.520 24.335    49  FAIL
 LEC  16   70/71    0.070  0.098 14.097 17.762    59  FAIL
 STR  18   41/46    0.045  0.060 13.999 14.137    24  FAIL
 ALB  23   66/69    0.042  0.057 12.468 15.977    37  FAIL
 HUL  27   67/70    0.057  0.077 13.520 17.498    45  FAIL
 LAW  30   67/70    0.045  0.062 13.536 17.200    19  FAIL
 OCO  31   66/69    0.069  0.091 16.628 20.978    33  FAIL
 LIN  41   69/70    0.058  0.080 12.852 16.486    46  FAIL
 COL  43   67/70    0.069  0.094  8.417 10.630    20  FAIL
 HAM  44   70/71    0.053  0.074 12.683 16.243    12  FAIL
 SAI  55   21/24    0.048  0.065 12.583 15.964    14  FAIL
 RUS  63   70/71    0.053  0.073 12.494 16.323    43  FAIL
 BOT  77    1/3     7.554  8.608  7.554  8.608     2  FAIL
 PIA  81   70/71    0.055  0.076 12.916 16.439    19  FAIL
 BEA  87   67/70    0.047  0.063 13.437 16.955    45  FAIL
```

Not compared (53): 22 first laps (standing start), 27 with a line crossing inside a gap, 4 with no
official `lap_duration`.

### Why it fails

These diagnostics were added **after** seeing the result and do not change the verdict.

**Pit lane (the large errors).** 82 pit in/out laps have a median error of 12.6 s. OpenF1 starts
an out-lap with the car about 161 m *before* the line's extension across the pit lane
(39 pit-out laps, 5-95 %: 154-206 m), so time moves between the in-lap and the out-lap. Added
together, the two laps agree to a median 0.056 s (max 1.37 s).

Timing pit-lane passes at that second point (one constant, estimated from the same laps it is
applied to, so not an independent test):

| Population | Median | p95 | Max | Drivers within tolerance |
|---|---|---|---|---|
| One line (the verdict) | 0.055 s | 12.23 s | 19.52 s | 0 / 22 |
| With pit-lane point | 0.055 s | 0.83 s | 5.58 s | 13 / 22 |

It is still not solved: the five worst remaining non-VSC laps, up to 5.6 s, are all pit laps.

**VSC (the medium errors).** With the pit-lane point, the 72 laps with a boundary under VSC have
a median error of 1.10 s (max 4.63 s), against 0.049 s for all other laps. For example, at NOR's
official lap 25 start the location data has the car about 140 m short of the line. The two OpenF1
feeds disagree there and I do not know which is wrong.

**Non-pit, non-VSC laps** (1148 of the 1289 compared) are the cleanest population: median
0.046 s, p95 0.165 s, max 1.22 s, and all 22 drivers are inside the 2 % maximum on these laps.
That is a subset chosen after the fact, not a pass.

### What a lap-time test does not show

It checks one point per lap. Two further checks, also printed by `verify`:

- **Sector times** (non-pit, non-VSC, 1122 laps; the two sector boundaries are fitted from the
  data): median errors 0.093 / 0.092 / 0.072 s, maximum 1.89 s.
- **Hold-out** (hide every 5th raw sample, predict it): along-track error median 1.37 m,
  p95 8.6 m, max 38.8 m. This is the more realistic figure for where a car is at an instant.

## Gaps and oddities

- **Sampling holes:** 45 per full-distance car, up to 1.4 s, apparently common to all cars.
- **Retirements** (BOT, PER, SAI, STR): the timeline stops once the car stays within 20 m for
  30 s after its last lap start. Nothing is extrapolated.
- **Backwards movement** (reversals over 5 m are counted per car): most cars have up to three, largest
  44 m (OCO), from samples whose position and timestamp are out of order. SAI shows 153 m: the
  car creeps backwards just before retiring. None are corrected.
- **Speed glitches:** up to 893 sample steps per car imply over 110 m/s, because timestamps
  jitter (spacing from 0.02 s). Positions are usable; instantaneous speed from them is not.

## Code

`ghostgrid/`: `fetch`, `session`, `centerline`, `timeline`, `pipeline`, `verify`, `render`,
`transform`, `ac_files`, `lateral`, `battle`, `line_map`, `onboard*`. Tests cover the transform fit, projection, centreline outlier rejection, distance
interpolation, gap handling and the start/finish wrap. They do not cover `fetch`, `render` or the
verify report.

## Not done

- A passing acceptance test.
- An exporter to Assetto Corsa and any in-game component (documented only).
- Runs on any race other than session 11315.
