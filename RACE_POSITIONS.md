# Sideways position of every car, whole race

Austria 2026, session 11315. Extends `ONBOARD.md` (method) and `LATERAL_MULTI.md` (other cars' cameras).
**Measured**: read from pictures or files. **Inferred**: computed from measured numbers plus a named assumption.
**Synthetic**: from a model.

## STATE (read this first when resuming)

- **Banked:** 22 start-light times; 22 camera calibrations (`multi/cameras.json`, `cameras_race.json`); corrected line map
  (`data/line_fix.npz`); pit-lane route (`out/11315/pit_map.npz`) and its visits (`multi/race/pit/`).
- **Running (detached):** candidate poses of all cars, whole race, 12.5 pictures/s, in race order, into `multi/race/m1/`.
  Log `/tmp/chain.log`; finished when `multi/race/m1/DONE` exists. Pictures of cars ahead: `multi/race/sightings/`, log `/tmp/sight.log`.
  To restart either: `python3 scripts/race.py track` or `sightings`. Finished stretches are skipped.
- **Next:** `python3 scripts/race.py export` writes the dataset from whatever is finished. Then regimes, track-limit test, sigma, hill climb.

## Facts that differ from the brief (measured)

- The race is **71 laps**, not about 90: 1,318 car-laps for 22 cars.
- **There was no crash.** BOT, PER and STR drove back and retired in the pits (laps 3, 5, 46). SAI parked beside the wall on the
  main straight (lap 24). There were two virtual safety cars and no full safety car.
- The disagreement called "T4" is at **Turn 3** (s 1125-1155 m). I mislabelled it.
- The fit is now in C (`fast.c`): identical answers (differences below 1e-10), 0.4 ms instead of 33 ms.

## The judge: cars seeing cars, automatically

`sightings.py` finds the car ahead by its two rear tyres and compares that with where the car's own video puts it. No painted line
is used to read it. J = share of car-time placed x share of checks within 0.5 m sideways.

## Q1: which of the two runs at Turn 3 is right?

**The published run.** The judge is VER's car, seen at once by NOR's camera and by PIA's, which was well placed beside the left line.

| t (s) | published run | native run |
|---|---|---|
| 22.1 | +0.02 m | +0.84 m |
| 22.3 | -0.33 m | +1.02 m |
| 22.5 | -0.26 m | +0.54 m |

Sideways difference between VER as seen by NOR and by PIA (measured, tyres read by hand). The published run is inside its claimed
0.32-0.38 m. The native run is not. My new whole-race solver is also off here, by about 1.0 to 1.4 m.

**Cause (measured):** the picture does not have one clear answer there. Holding the sideways position fixed at any value over a 3 m
range, the fit stays almost equally good, because camera roll and the place along the track make up for it. VER hides the near part
of the left line, which would decide it. Tiny differences in video compression then pick the winner.

**It is general.** On lap 1, **12.1 %** of all pictures (2,499 of 20,657, 22 cars) have a rival answer more than 0.5 m away that scores
within 15 % of the best. Most are at T1 (s 200-400), T3 (1100-1200) and T10 (3700-3800).

**What I changed:** roll, pitch, heading and place along the track are now carried from picture to picture, so a single picture no
longer decides. Sigma is set from the car-sees-car checks.

## Q2: why clean laps failed at T1 and T9

Three causes, tested separately on lap 32 of six cars:

1. **The timing feed is 0.25 s late** (measured: best fit in 12 car-laps, 0.1-0.3 s each). At T9 that is 15 m, but the search allowed 4 m.
   Searching along the track raised good fits from 60 to 86 % at T1 and from 48 to 74 % at T9.
2. **At T9 the game's pit-entry line does not follow the 2026 paint** (s 3480-3566). Leaving it out raised good fits there from
   0-57 % to 100 % (48 pictures).
3. **At the apexes the paint is close and hidden** by the car's own nose and wheels. This is the part that remains.

With the lag removed, no error tied to a place on the track is left: offsets learned on some cars do not help the others (measured).

Rejected: a lower brightness limit for paint (more pictures placed, not more accurate).

## Q3: calibration

**Is the 2 % shrink a calibration error, or are the cars narrower?** Neither has to be true. The width was read through the distance to the
tyre's contact with the road, and 2 % is an error of only 1.5-2 px in that row at 8-10 m (inferred). The hand readings were good to +-5 px.

**Can the mount be solved without the map? Yes**, from cars ahead: their size gives the distance, the row where the tyres meet the road
gives height and pitch.

| 17 cars | cars ahead minus map |
|---|---|
| pitch | +0.0003 rad on average, spread 0.0017, correlation 0.97 |
| height | -0.021 m on average, spread 0.039 m |

Assumed: cars 1.90 m wide, tyre edge seen 0.34 m nearer than the axle. Without the 0.34 m the height difference is -0.069 m.
The heights of single cars do not correlate (-0.14), so this confirms the average height, not each car's own.

**Is holding `f` and `k1` fixed defensible? Yes, but not for the reason I gave.** The painted lines cannot tell the focal length at all:
860 to 1050 px fit equally well, because pitch makes up for it (measured, three cars). Cars ahead can: size against the timing gap gives
**933 +- 22 px** (2,398 pictures), against the 926 used.

| if this were wrong | sideways position moves by (median / 90 %) |
|---|---|
| focal length +-22 px | 0.01 / 0.05 m |
| `k1` 0 instead of 0.0043 | 0.01 / 0.06 m |
| height -0.02 m | 0.04 / 0.15 m |
| pitch +0.0017 rad | 0.01 / 0.03 m |
| roll +0.003 rad | 0.01 / 0.06 m |

Measured on 341 pictures of six cars. The mounts do not move measurably during the race: heights of the same car in up to four parts
of the race mostly agree within 0.01-0.02 m.

## Q3b: BETTY - no-go now

- The paper promises camera pictures and RTK positions: "GNSS serves as a robust ground-truth due to RTK, which grants
  centimeter-level precision" ([arXiv 2505.07266](https://arxiv.org/abs/2505.07266)). It said this of the labels for other cars.
- The [project page](https://pitt-mit-iac.github.io/betty-dataset)'s "Data" and "Code" buttons both lead to
  "Coming Soon - BETTY Dataset". The repository holds only the website. I found **no data licence**.
- A search summary mentions a 6-run subset; I could not confirm it, and the one demo file host did not answer.
- Even with access it is a different car, camera and track. It could test the method, not calibrate these cameras.
- **To change this:** ask the authors for data and licence.

## Hill climb log

J on lap 1, all 22 cars, same pictures of cars ahead. The standard error of J is about 0.02.

| pass | what changed | placed | within 0.5 m | J |
|---|---|---|---|---|
| 1 | feed lag, pit-entry line, first smoother | 0.866 | 0.649 | 0.562 |
| 2 | judge cleaned (billboards, unclear identities) | 0.879 | 0.708 | 0.623 |
| 3 | tighter link along the track, longer breaks, less trust in single pictures | 0.891 | 0.788 | 0.702 |
| 4 | line map corrected from 17 cars' pictures | 0.893 | 0.794 | 0.709 |

Pass 2 was measured on a variant with a lower brightness limit, so its step is not exact.
Tried without gain: lower brightness limit, extra starting points along the track, other roll and slip settings.
