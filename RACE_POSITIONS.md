# Sideways position of every car, whole race

Austria 2026, session 11315. Extends `ONBOARD.md` (method) and `LATERAL_MULTI.md` (other cars' cameras).
**Measured**: read from pictures or files. **Inferred**: computed from measured numbers plus a named assumption.
**Synthetic**: from a model.

## STATE (read this first when resuming)

Written Dec 29, 19:50 local. Monaco was at t 2,900 of 8,800 then, no failures.

- **Banked, Austria (paint method):** second look `r1` in `dataset/austria_2026_race/` (hill climb, pass 8).
- **Running (detached). All can be started again with `setsid nohup`; finished stretches are skipped:**
  1. `work/night2.sh`: Monaco, all pictures (`multi/monaco/pose/`, log `/tmp/pose_monaco.log`), then Austria (`multi/austria/pose/`, log
     `/tmp/pose_austria.log`). About 40 pictures a second. Marker `multi/NIGHT_DONE`.
  2. `work/bank2.sh`: cars ahead in ten more windows (`NET_MORE`), a second go at stretches made before the side-pod and visor lenses were known
     (`REDONE`), the cameras that look back (`pose_rear/`), then `scripts/street_bank.py monaco` and a commit. Marker `multi/monaco/BANKED`, log `/tmp/bank2.log`.
  3. `work/pit.sh`: Monaco's pit lane against its own map (`multi/monaco/pose_pit/`, log `/tmp/pose_pit.log`).
  4. `/tmp/mc/rear.py` (log `/tmp/mc/rear3.log`): the map for the cameras that look back, in `/tmp/mc/rear2/`. When it is right, copy `points.npz` to
     `multi/monaco/map3d/rear/`: `bank2.sh` waits for that file.
- **Finished:** Monaco tunnel for the whole race (`pose_tunnel/`), Austria's map, Monaco's pit-lane map.
- **Next:** check the rear map (height spread, walls against the front map); measure how far the side-pod, visor and rear cameras sit from the car's
  middle (`street_export.switches`, result into `map3d/offsets.json`; without it these cameras give no sideways place);
  `scripts/street_bank.py austria`, compare with the paint method, choose or merge.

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

Second look finished (1,014 of 1,014 stretches, 0 failed). Same pictures, same judges:

| pass | what | tyres | general detector, 2.10 m |
|---|---|---|---|
| 7 | first look `m1` | J 0.587 = 0.819 x 0.717 (2,724 checks) | J 0.571 = 0.819 x 0.697 (5,551) |
| 8 | second look `r1` | J 0.595 = 0.850 x 0.700 (3,334) | J 0.582 = 0.850 x 0.685 (6,629) |

**Stopping decision for the paint method: stop.** A complete second look at every picture moved J by +0.007 to +0.011, less than its standard error
on lap 1 (0.02). It places more pictures, not better ones. The picture map (next section) replaces it as the thing to improve.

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
| Monaco, forward | **checked** with the picture map (see below) |

The recogniser, tested on cars it had not learned from: forward 308 of 308, rear 144 of 145, helmet 45 of 80 (most of the others were called
rear before I added a stricter limit; 10 stayed unknown). On 96 random moments of the season compilation, all 59 it called forward were
forward. It refused 37, about 12 of which were forward views with overlays or smoke: they are lost, not wrong.

## Monaco: walls instead of paint

### "Can't Monaco use the walls as references instead of painted lines? Why do we have to limit ourselves to painted lines?"

**Yes, it can, and it now does. Paint was a choice, not a necessity.** I used it because Austria came with a finished map of its white lines (the
game's track), and a known line on a flat road is the cheapest reference there is. Monaco has no such map, so the method found nothing to hold on
to. The camera does not care whether a known point is paint, a barrier, an advert or a balcony. What it needs is a **3-D map** of those points,
and no file had one, so I built it from the race videos.

How it works:
1. One lap each of five cars, a picture every 2.5 to 5 m. A network marks distinct points and finds the same ones in other pictures.
2. All camera places and all points are solved together, with distances from the speed channel. Result: 3,522 pictures, 392,498 points, 1.2 px error.
3. Every other picture of every car is recognised in this map. That gives the full camera position. No painted line is needed.

A plain wall would not be enough by itself: a smooth barrier fixes the distance to it, but not the place along it. The adverts, joints and houses do that.

| check | result |
|---|---|
| **cars seeing cars** (detector that knows neither map nor race), t 0-60 and 200-260 | **6,272 checks, 93 pairs: median 0.21 m, 78 % within 0.5 m** |
| the same, car straight ahead at 6-22 m, where the detector itself is best | 2,034 checks: median 0.13 m, 92 % within 0.5 m |
| cars against walls: a car's middle cannot be nearer than about 0.95 m | 0.1 % of 82,000 samples are under 0.9 m |
| camera height over the road, never told to the solver to be equal | 1.03 to 1.06 m for 20 cars |
| focal length, solved for five cars separately | 716.7 to 720.0 px |
| Austria, same method: lap length | 4,326.8 m; official 4,326 m |

The Austrian paint method reaches 0.28 m and 69 % with the same detector, so Monaco is now at least as good as Austria. The wall check is
not fully independent: walls and cars come from the same map. It would still show a wrong position.

**Correction this brought:** the paint method used a focal length of 926 px. The solved one is 1,017 px on the same scale. The detector width of
2.10 m, which I had fitted, was a true 1.90 m car seen with the wrong focal length.

### What is solved and what is not

Share of samples, t 0-300 s, all 22 cars:

| stretch | measured | inferred | gap |
|---|---|---|---|
| everything but the tunnel | 85 % | 5 % | 10 % |
| tunnel (s 1,450-1,950) | 39 % | 17 % | 44 % |

- **Solved:** all of the lap outside the tunnel. 96 to 100 % of forward pictures are recognised, 87 to 90 % on the last 300 m (t 0-60, 200-260 and three later windows).
- **Partly solved:** the tunnel, s 1,520-1,770. It is dark and blurred, and long parallel lines fooled the free solution. It now has its own map from
  ten cars, with contrast evened out and the solution started from the direction of the road. Only 35 independent checks so far: median 0.43 m,
  54 % within 0.5 m. Treat it as about twice as uncertain; `sigma_m` says so.
- **Not solved:** the first 50 m of the tunnel (camera not yet used to the dark) and s 1,800-1,900 (blinded by the exit). Recorded as gaps.
- **Not solved:** pictures from other cameras, see below. Reason given in each row.
- **Not processed:** t 5,520-7,870, the red flag. Nobody was racing.
- `s_m` runs 3-4 % long through the tunnel compared with the speed channel. The camera height there (1.05 m) supports the map, not the speed, but this is
  **not established**. It does not affect the sideways number.

`lateral_offset_m` is measured from the path of HAM's lap 31, because Monaco has no surveyed centre line. `to_left_wall_m` and `to_right_wall_m` are the
distances from the car's middle to the walls, known for about 70 % of the lap on each side.

### "Should we be using some line of slam pipeline as another simultaneous data source and merge it with our existing code?"

**The map half of SLAM: yes, and that is what the above is. The live half (visual odometry): no.**

- **What it adds:** the paint method cannot say anything where no known paint is visible. A map of everything in view can. That was the whole gap in Monaco.
- **Why not ordinary SLAM:** it follows one camera from picture to picture and drifts. One camera cannot see scale. Driving straight on, it slips
  away: my step-by-step and global reconstructions both collapsed for this reason. We are also better off than SLAM assumes: 22 cars drive the
  same road about 78 times, the speed is known, and nothing has to run live. So: solve the map once, then recognise each picture on its own. No
  drift, and one bad picture cannot spoil the next.
- **Where odometry could still help:** bridging gaps, such as 130 m at the tunnel exit. With no sensor for turning and with blurred pictures, I do not expect it
  to beat an honest gap. Not tested.
- **Cost (measured, Austria's map):** no SLAM package was needed. Pictures and matching 17 min on the graphics card, solving 14 min on the processor. Then 40 to 55
  pictures a second, so 3 to 5 h per race.
- **Merging:** the picture map is a second, separate source. For Austria it is running now and will be compared with the paint positions before
  anything is merged.

### Monaco edge cases

**Turn 8 collision, COL and SAI (every video frame, 50 a second).** Car bodies taken as 5.3 x 1.9 m rectangles, tail 1.0 m behind the rear axle (assumed).

| t (s) | gap between the bodies | what happens |
|---|---|---|
| 8058.0 | +3.3 m | COL 8.6 m behind, 0.7 m to the left of SAI |
| 8058.9 | -0.16 m | COL cuts behind SAI to the inside. The video shows **no** contact here: this is error |
| 8059.7 | +0.98 m | side by side, COL inside |
| 8060.4 | +0.02 m | the gap closes in the corner |
| 8060.7 | -0.38 m | largest overlap. The headings begin to swing apart: 22 degrees, then 56 at 8061.0 and 82 at 8061.2 |
| 8063-8064 | +1.2 to 1.9 m | SAI stands across the track, then COL drives past |

The video shows COL's front left wheel against SAI's right rear at 8060.4-8060.7. So: **that they touched, and when, is found to about 0.2 s. Which parts touched, and how hard,
is not.** Bodies cannot overlap, so the -0.38 and -0.16 m are direct readings of the error between two cars. Contact needs centimetres; this method has 0.2 to 0.4 m.

**Crashes of STR and LEC (same barrier).** Followed at every frame down to 66 and 59 km/h at s 2,988 and 2,991, both turning in with the wall 1.6 m to the right of the
car's middle line. The last 0.2 to 0.5 s before the stop, and everything after it, are not recognised: gaps.

**Shares and agreement by situation, t 0-600 s** (the whole race follows when it is processed):

| situation | car-seconds | measured | inferred | checks | median | within 0.5 m |
|---|---|---|---|---|---|---|
| start (first 30 s) | 660 | 85 % | 6 % | 3,974 | 0.20 m | 78 % |
| close behind another car (under 15 m) | 862 | 87 % | 6 % | 951 | 0.21 m | 80 % |
| side by side (under 5.3 m along the track) | 225 | 69 % | 5 % | 290 | 0.38 m | 57 % |
| pit lane | 162 | 0 | 0 | 0 | | |

The pit lane is not in the map. Side by side is the weakest situation for the checking detector too, because the other car is cut off by the edge of the picture.

### Cameras, for this method

| view | state |
|---|---|
| forward, above the driver | **checked**, 20 cars |
| rear-facing | not placed. A long share for some cars (GAS most of t 200-3,500; also SAI, HAD, COL, ANT, ALB). Needs its own map |
| side pod, looking forward (HUL) | **works in a trial, not in the table yet**: 72 and 100 % of pictures placed in two spells of 80 s |
| visor (OCO, RUS, ALB) | **works in a trial, not in the table yet**: 89 to 100 % placed in five spells of 80 s |
| facing the driver | no road in view; cannot work |

Trial of the other forward-looking cameras (outside the tunnel, each with the best of seven focal lengths and two lens settings):

| camera | focal length | height over the road | spread of the height |
|---|---|---|---|
| HUL side pod | 520 px | 0.43-0.45 m | 0.04-0.08 m |
| OCO, RUS, ALB visor | 850 px | 0.60-0.65 m | 0.06-0.09 m |

The map gives the place of the *camera*, so a turning head does not spoil it (OCO's looks 10 degrees to the side; the height stays steady). This corrects my
earlier decision that a helmet view can never give a position. The sideways accuracy of these two is **not checked** yet, and the distance
of each camera from the car's middle must be measured first.

In samples 60 s apart, 84 % of race pictures are the forward view, 1 % were called rear and 15 % unknown. Looking at 42 of the unknown ones, most are
rear-facing: the recogniser learned Austria's rear pictures and is too strict here.

## Monaco: first QA with the paint method (kept for the record; own position now solved, see above)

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



## DECISIONS (taken without asking; all reversible)

| choice | reason |
|---|---|
| decode most videos on the graphics card | four times cheaper; poses differ by 0.019 m (median), far below their own spread |
| box leaves an empty second before and two after | the answer there was wrong by metres |
| helmet views left empty (paint method) | no fixed mount, so any number would be a guess. The picture map does not need one, see Monaco |
| a position from another car's camera is marked `other_camera` | it is a measurement of a different kind; users can drop it |
| torch in its own environment (`venv_gpu`) | the rest of the package needs no graphics card |
| detector width 2.10 m | removes a bias seen in three separate tests |
| dataset committed compressed (`.csv.xz`) | usable from the repo alone; replaced only when a better one is complete |
| Monaco solved with a 3-D picture map instead of a paint map | works with walls, signs and houses; checked independently |
| the `others` step for Austria stopped at about 370 of 573 parts | the card was needed for Monaco, which gains far more |
| two map pictures per picture instead of three, five pictures a second | 1 to 9 points fewer placed in 100, same accuracy, twice as fast |
| the tunnel's exit not pinned to the first map | the first map is weakest there |
| network weights downloaded (SuperPoint, LightGlue; SegFormer tried and rejected) | a wall/road labelling network was unusable on these pictures |
| Monaco t 5,520-7,870 not processed | red flag, cars parked |
| the time of STR's and LEC's impact read from the speed channel and the pictures | no position feed then |
