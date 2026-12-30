# Sideways position of every car, whole race

Austria 2026, session 11315. Extends `ONBOARD.md` (method) and `LATERAL_MULTI.md` (other cars' cameras).
**Measured**: read from pictures or files. **Inferred**: computed from measured numbers plus a named assumption.
**Synthetic**: from a model.

## STATE (read this first when resuming)

Written Dec 29, 16:30 local.

- **Banked:** whole race, all 22 cars, first look (`m1`), in `dataset/austria_2026_race/`. J = 0.578 (tyre judge).
- **Finished:** second look at every picture (`multi/race/r1/`, 1,014 of 1,014 stretches, 0 failed, 15:51).
- **Running (detached):** rear-facing cameras, second round with corrected angles (`multi/race/rear/`, log `/tmp/final_rear.log`). Marker when
  done: `multi/race/ALL_DONE`.
- **Then, by itself:** `/mnt/data/f1-ghost-pack/work/after.sh` exports `r1`, looks at the gaps through other cars' cameras
  (`multi/race/net10/`), exports again. Logs `/tmp/export_r1.log`, `/tmp/others.log`, `/tmp/export_r1_others.log`; marker `multi/race/AFTER_DONE`.
- **Monaco, own position:** being built from a 3-D map of walls, signs and houses (`street_map.py`, `street.py`, `visual.py`), work files in
  `/tmp/mc/map/`. Matching between cars works on the whole lap; the map itself is not finished. See "Monaco: walls instead of paint".
- **To restart:** `python3 scripts/race.py refine --workers 13`, `... rear --workers 5`, then `after.sh`. Finished stretches are skipped.
  Prefix `OMP_NUM_THREADS=1`; without it the workers slow each other down badly.
- **Next pass:** check the logs for FAILED; compare J with `m1` using the same judge; read the agreement of `other_camera`; set sigma; replace
  the dataset in the repo; track-limit test; then decide whether another pass can still move J.
- **Monaco QA:** first result below.

## Facts that differ from the brief (measured)

- The race is **71 laps**, not about 90: 1,318 car-laps for 22 cars.
- **There was no crash.** BOT, PER and STR drove back and retired in the pits (laps 3, 5, 46). SAI parked beside the wall on the
  main straight (lap 24). There were two virtual safety cars and no full safety car.
- The disagreement called "T4" is at **Turn 3** (s 1125-1155 m). I mislabelled it.
- The fit is now in C (`fast.c`): identical answers (differences below 1e-10), 0.4 ms instead of 33 ms.

## The judge: cars seeing cars, automatically

`sightings.py` finds the car ahead by its two rear tyres and compares that with where the car's own video puts it. No painted line
is used to read it. J = share of car-time placed x share of checks within 0.5 m sideways.

**Second judge** (`netcars.py`): a general vehicle detector (Faster R-CNN trained on COCO, not on this race) finds the cars, and the width of
its box gives the distance. It makes twice as many checks (5,491 against 2,649) and also works where the tyre finder does not (Monaco).
Its boxes are wider than the car. With 1.90 m every car was read 1.5 m too near. **2.10 m** removes that: along-track median -0.17 m,
sideways within 0.5 m 0.680 -> 0.694 (4,320 checks, t < 1,690 s). The standing grid agrees: slots of one side are 16 m apart (assumed from
the sporting regulations), and read / true is 0.985 in Austria, 0.974 in Monaco.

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
   0-57 % to 100 % (34 pictures between s 3490 and 3560).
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
| 5 | second look, trial on lap 1 (`refine`) | | | 0.730 |

From here on: the **whole race**, not lap 1, so the numbers are not comparable with those above.

| pass | what changed | judge | placed | within 0.5 m | J |
|---|---|---|---|---|---|
| 6 | first look, whole race (`m1`), with part of the rear pictures | tyres, 2,730 checks (some of them in the pit lane) | 0.816 | 0.726 | 0.592 |
| 7 | the same; pit lane no longer judged, helmet and box left empty | tyres, 2,649 checks | 0.800 | 0.723 | 0.578 |
| 7 | the same | new detector, 1.90 m, 5,491 checks | 0.800 | 0.681 | 0.545 |

The poses in passes 6 and 7 are the same files. Pass 7 is probably lower because it is stricter and because the rear pictures were being
redone while it was exported (inferred; I did not separate the two).
Smaller steps measured on part of the race: cost for being outside the lines (J 0.6549 -> 0.6585, t < 2,200 s; time wrongly outside
290 -> 119 s); rear pictures (placed 0.865 -> 0.894, t < 797 s); second look with the glare fix (placed 0.69 -> 0.79 RUS,
0.77 -> 0.89 HUL, 0.80 -> 0.90 RUS later on).

**Stopping decision: not taken yet.** The second look is still running.

## Edge cases in Austria (measured, `m1`)

"Checks" are cars seen by other cars. Car-seconds count every car separately.

| regime | car-seconds | placed | checks | median | within 0.5 m |
|---|---|---|---|---|---|
| start (first 12 s) | 264 | 0.82 | 312 | 0.41 m | 0.57 |
| side by side (< 5.5 m along) | 1,734 | 0.78 | 452 | 0.47 m | 0.51 |
| close behind (< 15 m) | 2,022 | 0.77 | 887 | 0.32 m | 0.64 |
| traffic (< 60 m) | 32,062 | 0.79 | 3,606 | 0.27 m | 0.72 |
| lone | 53,201 | 0.82 | 0 | | |
| wheels over a line | 4,884 | 0.95 | 165 | 0.25 m | 0.75 |
| whole car outside | 420 | 0.90 | 5 | 7.9 m | 0 |
| virtual safety car | 3,783 | 0.85 | 64 | 0.21 m | 0.78 |
| pit lane, moving | 1,342 | 0.75 | 0 | | |
| at the box | 164 | 0 (left empty) | 0 | | |
| stopped or very slow | 106 | 0.50 | 0 | | |

New detector at 1.90 m. The tyre judge gives better numbers from fewer checks (side by side: 142 checks, 0.37 m, 0.68).

- **Wheel-to-wheel contact cannot be established.** Side by side, two positions of the same car differ by 0.37 to 0.47 m (median) and only
  51 to 68 % agree within 0.5 m. Contact needs centimetres.
- **"Whole car outside" is not to be trusted in `m1`:** the few checks there say the car was somewhere else. After Turn 3, glare made the
  right line look like the left one, and the car was put 7 m outside. The second look has the fix.
- **Spins and crashes: none found.** Every slow moment of all 22 cars is a pit stop, a retirement or a 2 s pause in the feed
  (RUS t 87, OCO t 128). So the pipeline is **untested** on a spin in Austria; for real crashes see Monaco.
- **Pit lane:** has its own map and a third line (the working lane). At the box the crew hides the lines and the answer jumped by about
  2 m, so 1 s before to 2 s after standing still is left empty. **No independent check exists in the pit lane.**
- **Safety car:** only virtual ones in Austria.
- **Retirements:** BOT, PER and STR in the pits. SAI stood beside the wall from about t 1740.

## Which camera views the method has been checked against

| view | state |
|---|---|
| forward, above the driver (standard) | **checked**: all 22 cars in Austria, own calibration for each car |
| rear-facing | **checked** in Austria: 33 checks by following cars, median 0.33 m, 70 % within 0.5 m |
| helmet (visor) | recognised, then **left empty**: it moves with the head, so it has no fixed calibration |
| nose, side, hand-held, graphics, team logo of a retired car | refused. **No positions attempted** |
| trackside and helicopter broadcast pictures | **not checked**, not supported |
| Monaco, forward | recognised, and cars ahead are measured; own position **not** possible yet (see below) |

The recogniser, tested on cars it had not learned from: forward 308 of 308, rear 144 of 145, helmet 45 of 80 (most of the others were called
rear before I added a stricter limit; 10 stayed unknown). On 96 random moments of the season compilation, all 59 it called forward were
forward. It refused 37, about 12 of which were forward views with overlays or smoke: they are lost, not wrong.

## Monaco: does it carry over? (first QA result)

Race, session 11299. Examined: t 0-60 (start), 200-260 (racing), 5100-5160 (safety car), 7870-7930 (standing restart),
8045-8085 (Turn 8 collision), and the crashes of STR (4575-4595) and LEC (5240-5260).
The first five are 61,600 pictures at 10 Hz. 47,720 of them are forward views; in 11,497 a car ahead was measured.

**Own sideways position: 0 samples.** This is the main result. The game's Monaco track has no continuous edge lines and mostly only one painted
line is visible, so the two-line fit has no map to hold on to. I did not force it.

| what | Monaco | Austria, same test |
|---|---|---|
| distance to the car two slots ahead on the grid, read / true | 0.974 (16 cars, spread 0.06) | 0.985 (16, spread 0.16) |
| sideways: A sees B and C, B sees C, do the three agree? | median 0.37 m, 57 % within 0.5 m (28, from 7 groups of cars) | 0.59 m, 43 % (165, 29 groups) |
| along the track against the feed | -0.34 m at t 0-60; -1.66 m at t 200-260 | -0.69 m at t 0-30 |

The three-car test uses no line map and no car heading, so it is coarser than the Austria judge. 28 cases from 7 groups are few.

**Carried over unchanged:** start-light timing (20 of 22 read directly), focal length and camera angles (grid distance), camera-view
recogniser, the general car detector. **Did not carry over:** the line map, the old tyre finder (cars in only 5 % of pictures), and the position
feed, which **stops at t 391 s**, so after lap 5 a car's place is only its integrated speed.

| edge case | state in Monaco |
|---|---|
| start | cars ahead measured, about 44 % of pictures |
| two crashes (STR t 4588, LEC t 5255, into the same barrier) | speed drops to 0 within about 2 s; the camera stays usable up to the barrier. The time is found, **the position is not** |
| Turn 8 collision (COL and SAI, t 8065) | visible in the video; a car measured in 23 % of all pictures of the window. **Contact not measured** |
| safety car, red flag, standing restart | restart seen (standing at t 7874); no positions |
| retired cars | the video becomes a team logo; correctly refused |

**What failure looks like:** for the own position, a gap. For cars seen ahead, a **wrong name**: without a live feed the detector knows that
*a* car is there, not which one. So the three windows after t 391 give no sideways result, and t 200-260 gave none either (no moment with
three cars that all saw each other). The sideways numbers above come from the first lap only. The feed times were shifted by -0.45 s,
the best fit in t 200-260; the start window does not need the shift (+0.04 to +0.29 m whatever it is).

At rest on the grid, the distance from the row where the tyres meet the road reads about 10 % too short in **both** races, so the camera
angle at standstill differs from the one at speed. The width does not have this problem.

**Next step for Monaco:** learn a paint map from the videos themselves. Not started.

## DECISIONS (taken without asking; all reversible)

| choice | reason |
|---|---|
| decode most videos on the graphics card | four times cheaper; poses differ by 0.019 m (median), far below their own spread |
| box leaves an empty second before and two after | the answer there was wrong by metres |
| helmet views left empty | no fixed mount, so any number would be a guess |
| a position from another car's camera is marked `other_camera` | it is a measurement of a different kind; users can drop it |
| torch in its own environment (`venv_gpu`) | the rest of the package needs no graphics card |
| detector width 2.10 m | removes a bias seen in three separate tests |
| dataset committed compressed (`.csv.xz`) | usable from the repo alone; replaced only when a better one is complete |
| Monaco own positions not attempted | no paint map; filling in would be inventing |
| the time of STR's and LEC's impact read from the speed channel and the pictures | no position feed then |
