# Sideways position of every car, whole race

Austria 2026, session 11315. Extends `ONBOARD.md` (method) and `LATERAL_MULTI.md` (other cars' cameras).
**Measured**: read from pictures or files. **Inferred**: computed from measured numbers plus a named assumption.
**Synthetic**: from a model.

## STATE (read this first when resuming)

Written Dec 31. Last work on the data: **pass 17, the camera that looks back as a source of its own** ("The camera that looks back" below). Pass 18 prepared the repository for publication and filmed the demo set ("Release preparation" below); pass 19 added one film ("Lap 1 through the trackside cameras"). **Pass 20 corrected Austria's tables (a frozen speed reading; "Turn 6 of lap 1") and filmed lap 1 on the broadcast's own cameras ("Lap 1 on the broadcast's cameras")**. **Pass 21 made Monaco's and Azerbaijan's tables again with the same correction** ("Repeated speed readings in Monaco and Azerbaijan") and filmed the Austrian moments 06 to 10 and the private lap films of Austria again.

- **Result:** measured share Azerbaijan 41.9 -> 45.3 %, Monaco 60.9 -> 63.9 %, Austria 90.0 -> 91.2 %; J 0.4592 -> 0.4831 (0.4844 after pass 21), 0.6818 -> 0.7100 (the same after pass 21), 0.6899 -> 0.7010 (0.7020 after pass 20); accuracy unchanged.
- **Open from pass 21:** the films of Monaco and Azerbaijan (lap 1, moments 01 to 05 and 11 to 15, both sets) and the reel are still from the tables before the correction; to film them again, run `scripts/scene.py` for the race (`cars`, and `moments`) first, its scenes are still the old ones; most visible in lap 1 of Azerbaijan (at samples with a place BEA up to 44 m and OCO up to 17 m). ANT in lap 1 of Monaco, 15 to 38 s, and COL in Azerbaijan, 1692 to 1704 s, probably got worse. A flat-out speed that is repeated and then *rises* still counts as a reading (see there).
- **Open from pass 17:** cars in each other in Monaco, 8.0 -> 38.7 s, mostly followers a metre too close in slow corners. The backward picture shows the follower: its distance would settle this.
- **Open, seen while checking film 07 (older than this pass):** at 757 to 760 s in Austria HAM is 5 to 8 m too far back beside VER, about 0.08 s; the real picture has HAM ahead on the left at 757 s, the game picture shows HAM almost a second later. Both are forward cameras; cause not looked for yet.
- **A bug that cost two hours, do not repeat:** `zip(pictures, range(n))` takes one picture more than it gives; everything after the first block of a stretch was one step late.

- **To look at:** two sets, filmed in pass 18 from the tables of pass 17; all Austrian films of both sets again in passes 20 and 21 from the corrected ones, Monaco's and Azerbaijan's not. [FILMS.md](FILMS.md) names the tables' commit and the code's commit for every film.
  - *Comparison, private:* `<films>/`: fifteen moments and two whole laps beside the real video, lap 1 of Austria and Monaco. They hold broadcast pictures. Files ending in `_before` or `_threejs` are older.
  - *Public:* `<films>/public/`: the same fifteen moments from high behind the car with the driver's view inset, lap 1 of all three races, lap 1 of Austria once more from the trackside cameras (pass 19) and on the broadcast's cameras (pass 20), a short reel. No broadcast picture; Monaco and Baku on the drawn road.
- **Banked:** `dataset/monaco_2026_race_pointmap/` (J 0.7100, placed 89.4 %), `dataset/austria_2026_race_pointmap/` (J 0.7020, placed 95.6 %), `dataset/azerbaijan_2026_race_pointmap/` (J 0.4844, placed 69.4 %), whole race, 22 cars each. `dataset/austria_2026_race_lines/` is the older paint method alone.
- **New in the tables:** places with camera `own_motion`, basis `inferred`: a car followed through its own pictures from one known place to the next (`ghostgrid/street_spin.py`; list per race: `spins` in `sessions/<race>.json`).
- **Not processed:** the three qualifying sessions and Sao Paulo's race (videos complete, no map made; each circuit needs roughly a night of the graphics card).
- **If work goes on, in this order:** (0) what is found when watching the films; (1) the same following for STR and LEC in Monaco (02, 03) and BOT in Baku (15): only the entries in the session files are missing; (2) the distance of the car behind, read in the backward picture; (3) Azerbaijan's three fast stretches and the 30 joints with a denser map from ten laps; (4) the kink in Monaco's map at 1229 to 1252 m; (5) the short freezes of the recordings; (6) Sao Paulo and the qualifying sessions.
- **Do not repeat:** the rear-camera map as built for Monaco (1.27 m error); the backward camera in a drawing, or flat on the road, as the whole method (a fifth of the pictures, or none); learning the clocks again in Azerbaijan and Austria; denser map points from the solved cameras (their distances were 25 % off); giving a sighting to a car without a place just because it fits better than the placed car next to it (5 % more places, but wrong ones rise from 14.0 to 15.1 % in Austria); trusting the uncertainty that a followed way calculates for itself (HAM: 1.6 m stated, 6.6 m wrong) without a line, tyre or lamp in between; distances of a car right beside the camera from its outline (about 2 m off; take the tyres).

## Lap 1 on the broadcast's cameras (pass 20, Dec 31)

Public film `<films>/public/lap1_austria_broadcast.mp4`, 90 s, 50 pictures a second: the 15 shots of the international feed's first lap, from the same places, with the same direction, zoom and cuts. It starts with the feed's picture at 503.56 s of the recording, 4 s before t = 0, so both can run side by side. A private film with both pictures is `<films>/side_by_side_austria_broadcast.mp4`.

**How a real camera was found.** For every shot one place, and for every picture yaw, pitch, roll and zoom, solved together from: background points followed from picture to picture; points of the game's circuit recognised in the feed's picture and in our render of the same moment, repeated with better renders; cars named by hand and their sizes. Then the result was rendered and compared, four to six rounds. Shot 13 stands on a cable: it flies about 150 m forward and sinks 9 m; its place is a curve. Shots 2 and 14 are one camera, 3 and 15 another. Result: `web/broadcast_austria.json`, a view every 0.04 s; view `broadcast` in `ghostgrid/ac_film.py`; `scripts/demo_films.sh broadcast:austria`. The solving scripts are not in the repository (they are work files, beside the data).

**How near it is**, on 90 pictures not used for solving (in 54 of them enough points were recognised): distance between a point of the circuit in the feed and in our picture, of 1920 px width. Median of the pictures of a shot:

| shot | from t, s | where | px |
|---|---|---|---|
| 1 | -4.0 | grid, main straight | not measurable by points; car sizes within 18 %, cars 20 px (median, used for solving) |
| 2 | 1.8 | start, from turn 1 | 13 |
| 3 | 8.7 | exit of turn 1 | 15 to 84 |
| 4 | 12.7 | turn 2 | 15 |
| 5 | 18.9 | down to turn 3 | 13 |
| 6 | 23.3 | turn 3 | not measurable by points; the painted line at three hand-picked places 1, 1 and 141 px (used for solving), cars 41 px (median) |
| 7 | 26.6 | after turn 3 | 23 |
| 8 | 33.5 | turns 4 and 5 | 9 |
| 9 | 42.6 | turn 6 | 15 |
| 10 | 48.8 | turn 7 | 25 to 35 |
| 11 | 54.6 | turn 8 | not measurable by points; barrier ends 3 to 41 px (used for solving), cars about 90 px (median) |
| 12 | 60.6 | turn 9 | 17 |
| 13 | 67.9 | turn 10, camera on a cable | 22 |
| 14 | 76.8 | main straight, turn 1 | 9 |
| 15 | 82.0 | exit of turn 1 | 11 to 67 |

**The check it gives.** 842 sightings of cars, matched between feed and render: our cars pass 0.04 s after the real ones (median; quarter points 0.00 and 0.12 s) and 0.07 to 0.3 m beside them, by shot. This is not independent: the same cars helped to place the cameras, so read it as "nothing contradicts". All 14 cuts fall on the feed's own picture (compared picture by picture; in the first version of the film the first cut came one picture late). In the last 2 s ANT and LEC (their second lap by then) are 0.2 to 0.3 s late: 12 to 18 m at their speed there; LEC comes into the picture after the pan 0.3 s after the real one.

**Faults**
- In the blur of the fast pans (11.5 to 12.2 s, 18 to 18.6 s, 32 to 33.6 s, 52.5 to 54.6 s, 84 to 85.3 s) nothing of the circuit can be recognised. There the aim follows the cars of our tables, so these moments prove nothing about the cars' places.
- The feed's first 0.4 s of the first shot were not solved; the camera stands still there.
- Where the game has a wire fence, barrier or tyre wall right in front of the lens, that piece is left out (shots 2, 4, 12, 14, 15; names in the file). It is then missing in the whole shot, also further away.
- The game's circuit is older: kerbs, painted run-off, bridges and boards differ, and so do trees and light.
- The game draws no bent lines; the lenses bend them by 1 to 6 % (the cable camera about 11 %). The zoom is the best compromise, up to about 30 px off at the edge.
- Cars are a 2015 model in team colours. No blur, no crowd noise, no tower, no names. A small box shows the lap and our clock where the feed shows its lap.

## Repeated speed readings in Monaco and Azerbaijan (pass 21, Dec 31)

The defect of Austria's turn 6 (below), same rule (`frozen` in `ghostgrid/street_steady.py`, unchanged), clocks as banked before.

**Is the rule right there?** Where pictures cover a stretch that is left out, the repeated speed is off by 2.5 m/s (median) in Monaco and 7.1 in Azerbaijan; a straight line between the readings before and after is off by 1.4 and 3.9. 655 stretches of 532 s in Monaco, 762 of 669 s in Azerbaijan. (Counted from the first of the repeated readings to the next new one; the 308 and 420 s given in pass 20 were counted otherwise.)

| | Monaco before | now | Azerbaijan before | now |
|---|---|---|---|---|
| J | 0.7100 | 0.7100 | 0.4831 | 0.4844 |
| placed | 89.4 % | 89.4 % | 69.4 % | 69.4 % |
| checks within half a metre | 79.4 % | 79.4 % | 69.6 % | 69.8 % |
| cars in each other | 38.7 s | 39.9 s | 24.6 s | 16.3 s |
| car-time moved by more than 0.5 / 1 / 2 / 5 m | | 863 / 293 / 64 / 4 s | | 5263 / 2743 / 1153 / 244 s |
| own pictures where a car moved more than 2 m | 3.24 m away | 1.72 m (273, 71 % nearer) | 4.36 m away | 3.60 m (2610, 60 % nearer) |

- **Azerbaijan gains, Monaco hardly changes.** Most of Azerbaijan's large errors sat on the straight from 3000 to 3600 m, where pictures are rare and the speed has to carry the car. LEC (4580 to 4596 s) and BEA (4691 to 4707 s, and lap 1, 78 to 95 s) were 24 to 56 m away from their own pictures at the next corner, now mostly under 3 m. In between both versions have a leap (samples marked `gap`), the new one at about 330 km/h for 2 s where the channel says 220 to 270.
- **Probably worse: ANT, Monaco, lap 1, 15 to 38 s.** Moved back by up to 14.5 m. ANT's backward camera contradicts itself (17 to 18 s: 23 m behind the old path, from 20 s on: 2 m); the new path follows the first. At 20 to 27 s it is now 3 to 12 m too far back. Only 2 of these 23 s have a place at all (17.2 to 19.1 s), the rest is `gap`; ANT still leads HAM, by 36 m instead of 49 m at 18 s.
- **Mixed: COL, Azerbaijan, 1692 to 1704 s:** 13 m off its own pictures at 1700 s (was 1), 30 m at 1703 s (was 46).
- **Tried, not taken: a flat-out speed that is repeated and then rises.** The rule keeps every repeated speed above 69 m/s at full throttle, since a car at the end of a straight does keep its speed until it brakes. That holds where the speed then falls, in Austria and Azerbaijan; where it rises, the line is nearer in 70 to 74 % (83 stretches with pictures). Leaving those out too moves 2 s in Monaco, 368 s in Azerbaijan (J 0.4837) and 53 s in Austria by more than half a metre: no gain in the score, and Austria's tables and films would have to be made again.
- **A trap:** the work folder `multi/monaco/street` held tables of an abandoned trial, not the banked ones. Compare with `dataset/`, not with the work folder.

## Turn 6 of lap 1: LEC did not pass (pass 20)

The film showed LEC ahead of HAM. The real feed and LEC's own camera show LEC going round the outside at 46 to 48 s and falling in behind by 48.6 s. **The tables were wrong**, by up to 9.8 m (47.8 to 49.8 s), not the film.

- **Cause:** the speed channel repeats its last value when the telemetry drops out: 186 km/h for 2 s while LEC braked to 141, then 141 for 3 s. The smoothing trusted it and pushed the car up to 16 m away from its own pictures, which had it 11 m behind.
- **Correction:** `frozen` in `ghostgrid/street_steady.py`: a value that stays the same for more than 0.6 s and then jumps by 2 m/s counts as silence. A short silence gets a larger error, a long one 1 m a step.
- **Now:** LEC 5 to 9 m behind from 45.5 to 49.5 s, then 11 to 20 m.
- **Whole race:** J 0.7010 -> 0.7020, placed 95.6 % as before, within half a metre 73.3 -> 73.4 %, cars in each other 17.2 -> 15.7 s. Where a car moved more than 2 m its pictures are now 2.2 m away instead of 4.8 m (1137 pictures, 79 % nearer).
- In lap 1, OCO, RUS, LEC and STR moved most.

## Lap 1 through the trackside cameras (pass 19, Dec 31)

One more public film: `<films>/public/lap1_austria_trackside.mp4`, 91.5 s, cut like the international feed. Tables unchanged.

- **How:** 19 shots from 14 camera places of the game's circuit (its sets "Tv 2" and "Tv 3"; `scene.tv` already read such files, the lap films use "Tv 1"). `web/feed_austria.json` says from when, which camera, and which places in the order it holds. The view `feed` in `ghostgrid/ac_film.py` turns and zooms like an operator; the cars it holds are chosen at the cut. `scripts/demo_films.sh feed:austria` makes the film.
- **Measured:** the game had the cars within 1.7 mm of our places (median 0.5 mm, 116468 car-pictures). The followed car is never outside the picture and never behind the timing tower (before the limits were tightened: 2.0 s behind it). 9.7 cars in the picture on average, 1 at least, 22 at most.
- **Faults:** an advertising bridge hides the leader for 0.4 s at 33.2 s; grey boards in the foreground at 43 to 47 s; the fastest pan, at about 57 s, moves 1.9 picture widths per second; cars are hard to see in the shade of the main straight. Five cars are see-through on the grid. The camera places are the game's, not the broadcaster's. No sound.

## Release preparation (pass 18, Dec 31)

The repository was made ready to be read by others. Nothing was published: no remote, no tag.

**Changed**
- **Places of this machine are out of the code.** `ghostgrid/local.py` asks the environment, then `local.json` (ignored by git; `local.example.json` shows it), then a default inside the repository. That covers data, films, the game, the account and the screen it runs on. Videos in the session files are relative to the data folder.
- **Documents:** a front page for readers, a guide to the tables (`dataset/README.md`), the working logs in `docs/log/`. The old front page is `docs/log/TIMELINE.md`. No other file needs `docs/log/` or `dataset/`: the tests also pass without both (three that need local data are skipped then).
- **`.gitignore`** covers videos, pictures, the game's files, network weights and everything local.
- **Films that may be shown:** `scripts/demo_films.sh`. In Monaco and Baku the road in the films was a mosaic of the onboard pictures, so even a film without the video beside it held broadcast pictures. `ghostgrid/drawn_road.py` draws it afresh: plain asphalt, and lines and kerbs in flat colours where they were seen. No picture element is copied (a test checks it). In Austria the game's own road is used.
- `scripts/film_list.py` writes for each film which tables (commit) and which code it was made from.

**Checked:** every version of every text file in the history (567, tables left out) searched for keys, passwords, tokens, addresses of streams and internal hosts: none. No picture, video or game file was ever committed. Old versions do contain folder names of the machine the work was done on.

**Films:** 19 public ones and 19 for comparison. In all of them the game had every car within 3.1 mm of the tables. Looked at by eye: four pictures of each moment, twelve to sixteen of the lap films. What the public films cannot show: BOT's impact in film 15 and the last metre of STR's and LEC's crashes (02, 03); the place is not measured there and the car is drawn see-through. HAM is still 5 to 8 m too far back at the start of film 07.

**Size:** 72 MB of files, nearly all tables; the history packs to 626 MB, because every version of the compressed tables is in it.

**Not decided here:** the licence; whether the tables are published; whether the public history is this one or starts afresh.

**To know before choosing a licence:** OpenF1, whose positions, speeds and lap times are in the tables, is under CC BY-NC-SA 4.0 (non-commercial, share alike). The places across the road are read from F1 TV pictures, and `LATERAL.md` quotes the terms of that service, which forbid data mining. SuperPoint's weights are for non-commercial research.

**To know before publishing films:** they show cars and scenery of Assetto Corsa and, in Monaco, a circuit by a community author, both with adverts of real companies on the walls. Baku's town needs the credit to OpenStreetMap, which the films carry.

## The camera that looks back, as a source of its own

The question: can the camera that looks back become a free source, so that coverage and quality both rise?

**Yes. Coverage went up in all three races, accuracy stayed as it was, and the score rose because of the coverage.** A backward picture now gets its place from a picture map of its own, without any place from another camera of the same car at that moment.

| | Azerbaijan | Monaco | Austria |
|---|---|---|---|
| J | 0.4592 -> **0.4831** | 0.6818 -> **0.7100** | 0.6899 -> **0.7010** |
| measured | 41.9 -> **45.3 %** | 60.9 -> **63.9 %** | 90.0 -> **91.2 %** |
| inferred | 23.6 -> 24.1 % | 4.6 -> 4.4 % | 4.1 -> 4.1 % |
| gap | 34.5 -> **30.6 %** | 34.6 -> **31.7 %** (23.6 of it: cars parked during the red flag) | 6.0 -> **4.7 %** |
| checks | 4,137 -> 4,329 | 12,779 -> 13,864 | 22,132 -> 22,553 |
| their median error | 0.276 -> 0.277 m | 0.205 -> 0.210 m | 0.253 -> 0.253 m |
| farther off than 1 m | 13.0 -> 13.2 % | 7.6 -> 7.3 % | 10.8 -> 10.7 % |

The cars that gain most, measured share of the whole race: Azerbaijan PIA 23.9 -> 42.2 %, RUS 37.6 -> 46.9, OCO 40.2 -> 48.8, LAW 40.4 -> 47.7; Monaco GAS 28.9 -> 47.1, SAI 42.9 -> 54.6, HAD 45.9 -> 55.7; Austria LEC 83.9 -> 92.7, RUS 87.5 -> 93.4.

J = share of car-time placed x share of checks within half a metre. "Before" = the tables as they were at the start of this pass. The checks are cars seen by the car behind.

**Why it is not more.** The backward stretches are 6,200 s of car-time in Azerbaijan, 7,200 s in Monaco and 3,200 s in Austria: 3 to 5 % of each race. About 94 % of their pictures are placed. In Baku a fifth
of the lap lies in the 30 joints of the forward map, where no camera gets a place; that is most of what is still missing there, and the backward camera cannot repair it.

### How good are the new places?

| test | Azerbaijan | Monaco | Austria |
|---|---|---|---|
| pictures placed | 94 % (COL: 2 % of 35 s, unknown why) | 83 to 95 % (ANT, with the field close behind hiding the walls: 40 to 81 %) | 93 % |
| sideways, against cars that follow, median | 0.41 m (187 sightings, only ten encounters: says little) | **0.27 m** (1,217) | **0.35 m** (691) |
| the same if one simply assumed the usual line | 0.41 m | 0.35 m | 0.48 m |
| the same at 6 to 22 m, straight ahead | 0.26 m | **0.23 m**, 86 % within half a metre | **0.30 m**, 79 % |
| scatter about the usual line, backward / forward cameras | 0.36 / 0.38 m | 0.36 / 0.27 m | 0.39 / 0.44 m |
| along the road, against cars that follow, middle / scatter | +0.2 / 2.0 m | -0.1 / 1.2 m | -0.1 / 2.1 m |

(Judged on pictures 0.4 s apart. The tables use pictures 0.2 s apart, solved the same way: with 0.4 s a quarter of the samples only count as inferred.) In the tables: `camera` = `rear`, 0.3 m added to the stated error. Points of the forward map drawn into backward pictures lie on the walls and barriers they belong to (looked at in four pictures).

### How it works

1. **A first few places.** The backward picture is compared with a *drawing* of road and walls as that camera would see them, made from forward laps (`street_walls.py`, `street_drawn.py`). With a second look (`street_album.py`) it places a fifth of the pictures in Baku and about half in Monaco; in Austria none, there are no walls.
2. **A picture map of backward laps** (`street_backmap.py`, `scripts/backmap.py`), started from the rough place of the timing data, the forward cameras' height and tilt, and held by the places of step 1. The lens is solved with it: 1,088 to 1,104 px for most cars, 887 px for Alpine in Monaco, 973 to 992 px for PIA and HAM in Austria.
3. **Every backward picture placed in it** (`scripts/backplace.py` on the card, `scripts/album_poses.py` on the processor): usually 600 to 900 points agree.
4. **The map laid on the forward map** (`street_settle.py`, `scripts/settle.py`). Inside, the backward map is good to a decimetre or two; as a whole it lay up to 2.5 m beside the forward one, differently from place to place. The correction at a place is the middle of what *the other cars'* backward places differ from the forward cars' usual line there. Sideways error in Monaco 0.43 -> 0.27 m, in Austria 0.42 -> 0.35 m, by sightings that had no part in it.
5. `scripts/rear_poses.py`, `scripts/street_bank.py`.

**What to know about step 4.** It uses the assumption that cars drive the same line on average whichever way their camera looks. A car's own places never enter its own correction, so what it did differently from the others is measured. What *all* backward cars did differently from the forward cars at one place would be lost.

### What did not work

- **Laying the picture flat on the road seen from above:** Baku's asphalt shows nothing to hold on to (likeness 0.08).
- **The drawing's places as reference for step 4:** they made the sightings worse (0.33 -> 0.41 to 0.50 m); its walls are approximations, off by some decimetres for a whole wall.
- **The walls of both maps against each other** (the first attempt's way): clear on both sides at 16 % of Baku's lap only, and left and right then disagree by 0.9 m.
- **Along the road, the timing feed or the turning-in at corners as reference:** they agree with the drawn places only weakly (correlation 0.2 and 0.0 to 0.5). So Baku and Monaco use the drawn places along the road, and Austria one constant (1.4 m, learned from the cars following LEC; the others' error went from 1.55 to 0.15 m).
- **Learning the videos' clocks again** with the new places: worse than the existing clocks in Azerbaijan (J 0.4794 against 0.4836, before the denser pictures) and Austria (0.6997 against 0.7015), so those stay. In Monaco GAS had no clock of its own before; there the new ones are better (0.7100 against 0.7046).

### What to distrust

- **Along the road the new places are less sure than sideways:** up to 0.8 m off for a whole car (ALB +0.8, SAI +0.7, GAS -0.6 m, by the cars behind), more for single pictures.
- **Cars in each other, Monaco: 8.0 -> 38.7 s** (Austria 14.5 -> 17.2, Azerbaijan 23.5 -> 24.6). This got worse and is not solved. Mostly it is one car close behind another in slow corners, drawn about a metre too close: HUL behind ALB and LIN (12 s), RUS behind NOR (6 s), cars behind GAS and SAI (6 s). HUL's side-pod camera seems to put HUL 0.8 m too far ahead (42 sightings, too few to change its number). The column `conflict` marks all of them. Leaving the backward places out of the clocks did not help.
- **LAW at 700 s in Baku:** the car behind saw LAW 3 to 4 m farther right than its own picture says; at 702.4 s the two agree to 0.25 m. ALB was just leaving a corner, where 5 degrees of heading are 3 m at that distance, but which of the two is wrong is not proven.
- **Not used yet:** the backward picture shows the car behind. Its distance would settle exactly these conflicts.

### Commands

```
python scripts/backmap.py <name> backmap <laps> <drawn folders>          # graphics card: the map
GHOSTGRID_EVERY=10 python scripts/backplace.py <name> backmap <back> <drawn folders,comma> <car:from:to> ...      # graphics card
python scripts/album_poses.py <name> <drawn folders,comma> <back> <poses>
python scripts/settle.py <name> <poses> <settled> <drawn folders ...>
python scripts/rear_poses.py <name> <settled> && python scripts/street_bank.py <name> '[[-5,99999]]'           # without the brackets the clocks are learned again
```

<!-- moments -->
## Fifteen moments, filmed in both worlds

The five most important moments of each race, wherever in the race they are, as films with the real video and the drawn one side by side. Left the real onboard video, right Assetto Corsa from the same place on the car at the same moment. The list is in `data/moments.json`; to disagree with a pick, change a line there and run the three commands at the end of this section.

"Known" = share of the filmed time in which the place of the filmed car, and of the cars within 80 m, comes from pictures. The rest is drawn see-through; if it is the filmed car itself, a red line in the film says so. Times are seconds after the session's start (`t_s` in the tables).

### The list

Files: `<films>/moment_<no>_<race>_<name>.mp4`

| no. | film | seen from | time t | UTC | what happened | why it was picked | from | known: own / others |
|---|---|---|---|---|---|---|---|---|
| 01 | monaco, ver_start | VER | -3 to 20 | 13:03:08 | VER, second on the grid, does not get away; the whole field goes past | takes the fastest rival out of the race on the first metres; first retirement | Wikipedia, formula1.com | 95 / 91 % |
| 02 | monaco, str_crash | STR | 4570 to 4596 | 14:19:21 | STR crashes into the wall at the last corner | safety car; everybody stops again | race control 14:19:45, Wikipedia | 64 / 100 % |
| 03 | monaco, lec_crash | LEC | 5236 to 5262 | 14:30:27 | LEC, third, crashes at the same corner as the race goes green | red flag for the broken road surface; Ferrari loses a podium | race control 14:30:49, Wikipedia | 74 / 86 % |
| 04 | monaco, restart | RUS | 8005 to 8029 | 15:16:36 | standing restart: RUS gets past GAS and HAD on the way to the first corner | decides the order for the last seven laps | race control 15:14:26, Wikipedia | 100 / 99 % |
| 05 | monaco, sai_collisions | SAI | 8046 to 8070 | 15:17:17 | SAI hit twice around the hairpin and Portier: HUL, then COL | SAI out; ten seconds for HUL | race control 15:21:30 (17:17:33), Wikipedia | 91 / 81 % |
| 06 | austria, ant_off | ANT | -3 to 31 | 13:03:17 | start; ANT runs off the road at turn 1 and again at turn 3 | championship leader falls back; two incidents noted | race control 13:06:16, 13:06:47, Wikipedia | 91 / 96 % |
| 07 | austria, ver_ham_gravel | VER | 752 to 790 | 13:15:52 | VER and HAM side by side from turn 3; VER is pushed to the gravel at turn 6 | fight for second; investigated | race control 13:20:50 (15:16:15), Wikipedia | 100 / 100 % |
| 08 | austria, ver_takes_second | VER | 1556 to 1598 | 13:29:16 | VER dives past HAM at turn 3, HAM comes back, VER passes for good | decides second place | Wikipedia, Pit Debrief | 100 / 98 % |
| 09 | austria, sai_stops | SAI | 1722 to 1754 | 13:32:02 | SAI's car dies and stops on the start-finish straight | virtual safety car; ANT had just stopped and loses two places | race control 13:32:26, 13:32:52, Wikipedia | 100 / 93 % |
| 10 | austria, pia_lec_contact | HAM | 2694 to 2728 | 13:48:14 | PIA attacks LEC into turn 3, they touch; HAM, filming, passes LEC too | Ferrari's podium hopes end; LEC stops at once | Pit Debrief, Wikipedia | 100 / 98 % |
| 11 | azerbaijan, alb_crash | OCO | 3204 to 3228 | 11:57:15 | ALB hits the barrier; seen from OCO, the next car behind (ALB's own camera looked back) | first safety car; RUS loses a lead of eleven seconds | race control 11:57:46, Wikipedia | 58 / 42 % |
| 12 | azerbaijan, col_gas_nor | NOR | 4044 to 4066 | 12:11:15 | restart: COL locks up, hits GAS, who hits NOR; all three out | biggest crash of the race; second safety car, penalty for COL | race control 12:18:38 (16:11:31), Wikipedia | 100 / 95 % |
| 13 | azerbaijan, law_spin | LAW | 4050 to 4078 | 12:11:21 | same restart, further back: LAW is hit by the team mate LIN and spins | spin; investigated | race control 12:22:28 (16:11:33), Wikipedia, PlanetF1 | 94 / 98 % |
| 14 | azerbaijan, pia_lockup | PIA | 4608 to 4640 | 12:20:39 | PIA, third, locks up at turn 1 defending from HAD and ends in the escape road | from third to fifteenth | race control 12:21:01, Wikipedia, PlanetF1 | 83 / 87 % |
| 15 | azerbaijan, bot_crash | BOT | 5798 to 5824 | 12:40:29 | BOT goes straight into the barrier at turn 15 on the last lap | yellow flags that shrink RUS's lead to 0.196 s at the line | race control 12:40:52, Wikipedia, PlanetF1 | 60 / - % |

Sources: race control's messages (OpenF1), [Monaco, Wikipedia](https://en.wikipedia.org/wiki/2026_Monaco_Grand_Prix), [Monaco, formula1.com](https://www.formula1.com/en/latest/article/antonelli-secures-brilliant-victory-in-chaotic-monaco-grand-prix-amid-multiple-shock-retirements.27e644586K83z0NZd6efsz), [Austria, Wikipedia](https://en.wikipedia.org/wiki/2026_Austrian_Grand_Prix), [Austria, Pit Debrief](https://www.pitdebrief.com/post/f1-2026-austrian-gp-race-report/), [Azerbaijan, Wikipedia](https://en.wikipedia.org/wiki/2026_Azerbaijan_Grand_Prix), [Azerbaijan, PlanetF1](https://www.planetf1.com/news/azerbaijan-grand-prix-2026-race-report). What happened and why comes from there; the second it happened was found in the videos and the tables.

Looked at and left out:
- Austria, finish: ANT 0.375 s behind VER, no contact and no change of place
- Austria, ALB hits a bollard at turn 3 (lap 52, short virtual safety car): no consequence for the order
- Azerbaijan, finish: RUS 0.196 s ahead of VER. VER's camera showed the driver's face and RUS's looked ahead, so neither video shows the other car
- Azerbaijan, NOR's lock-up at turn 1 (lap 30): the same kind of moment as PIA's, with less at stake
- Monaco, STR and LEC are the same corner: both kept, one brought the safety car and the other the red flag

### Faults found by watching the fifteen films, one by one

Every one had a cause that could be found. Every affected film was made again and compared with the real video at 6 to 14 moments each.

**The common cause of 05, 08, 10, 11, 12, 13 and 14: a car's own camera places it only where the picture map knows the view.** The map was made from cars driving forward along the road. A car that spins, drives into an escape road, or whose camera looks back sees what the map does not know, so its place was a bridge made from speed alone. New is `ghostgrid/street_spin.py`: such a car is followed through its own pictures, 50 a second. Points on the ground and on walls are found again from picture to picture, and one solution for the whole stretch says how the car moved and turned. It starts and ends at places the map does know. These places say `inferred`, camera `own_motion`.

| report | what was behind it | what was done | before -> after |
|---|---|---|---|
| **12 and 13**: after the spin the cars are not followed any more | As above. LAW, NOR, COL and GAS had no place from the first contact on | All four followed through their own pictures. Where NOR stands was corrected by 4.3 m by the tyres of GAS in NOR's picture | Cars inside each other: film 12 8.1 -> 1.3 car-seconds, film 13 14.7 -> 1.3. What is left is mostly the real contact (NOR and GAS 0.9 m, LAW and LIN 0.5 m deep). Guessed share of cars near the filmed one: 10 -> 5 % and 17 -> 3 %. LAW turns the full 360 degrees; not told where the spin ends, the way was 1.4 to 1.6 m and at most 1 degree off after 9 to 12 s |
| **14**: PIA's loop in the run-off area is missing | As above; the 9 s in the escape road were a straight bridge | Followed in the same way: 45 m into the escape road, round, and back | Not told of the way back, it arrives 2 m and 2 degrees off. Cars inside each other 0.7 -> 0 car-seconds; guessed 20 -> 14 % |
| **05**, the spin: only half of it is drawn | As above | SAI turns right round (180 degrees by 8062 s), rolls backwards, stands at 8066 s, and creeps off again. COL's pictures of SAI's wheels fix the place | Not told of COL's pictures, it was 2.4 to 3.6 m and 2 degrees from them. The film is 2 s longer, as SAI's place is now known until 8070 s |
| **05**, the hairpin: SAI goes through the car in front | A fault in our map of Monaco. At 1229 to 1252 m its line turns 0.6 rad too far and back again. Cars came out squeezed together and turned by up to 38 degrees there (ALO 57). LIN really stays 7 to 8 m ahead of SAI | Those 23 m count as "place not known" for every car on every lap, and are bridged by speed; their length is right to 0.5 m | SAI and LIN inside each other 0.8 s -> 0; whole film 7.1 -> 1.3 car-seconds. **Not solved:** OCO and ALO still overlap by up to 1.1 m for 1.2 s at 8052 s, both bridged in that stretch. Price: Monaco's J 0.6877 -> 0.6818, placed 87.4 -> 85.7 % |
| **11**: ALB crashes on the left instead of the right | ALB's camera looked back, and OCO's pictures lost the car in the shade. The place was a bridge along the usual line, which runs on the left there | ALB followed through the pictures looking back, held by OCO's view of the three rear lamps | ALB brakes at 3222.5 s, slides left, turns, and hits the **right-hand** wall at about 3225.5 s; stands 9.5 m right of our line, within about 1 m. The speed channel alone gives the same place along the road within 2 m. **Not solved:** between 3216.5 and 3222 s ALB stays see-through (joints of the map) |
| **Austria, turn 3**: all cars jerk | Not the places but the line they are drawn along. The timing feed's line of the circuit is a chain of straight pieces; at every corner of it the sideways direction jumps, by up to 6.4 degrees. A car 5 m beside the line jumps by half a metre, every 2 m of road | The line and its sideways direction change gradually now (`scene.Rounded`); the line itself moves by 0.03 m at most | Jerk along the road (90 % of the time below): turn 3 11,306 -> 1,520 m/s³, turn 4 13,942 -> 1,514; jolts in turning 867 -> 55 and 620 -> 65 degrees/s². What is left is braking. Measured in the finished film 10, turn 3: the picture's sideways motion was uneven by 0.41 px from picture to picture (worst tenth 2.36), now 0.09 (0.31). All five Austrian films had it, all five are new |
| **10**: LEC goes through the orange car (the orange car is PIA) | LEC's camera looked back from 2699 to 2714 s, exactly during the fight. The place was a bridge | LEC followed through the pictures looking back, held by LEC's tyres in 13 of HAM's pictures and by the white lines beside the road | LEC through PIA 3.4 s, up to 2.0 m deep -> 0.9 s, 0.6 m, at 2702 s, where the two really touch. LEC and HAM 3.1 s, 2.0 m -> 0. Guessed share 14 -> 1 %. LEC's way lies within 0.1 to 1.1 m of the tyres and lines from 2701.4 s on, and 1.6 to 2.1 m off at three of the 20 readings (2700.0, 2700.6, 2706.0) |
| **08**: HAM goes through VER | The same: HAM's camera looked back from 1562 to 1576 s, exactly while VER dives past | HAM followed in the same way, held by VER's wheels in HAM's pictures (1562.9 to 1563.3 s) and by the white lines (1570.4 to 1574.4 s) | HAM through VER 2.2 s, up to 2.0 m deep -> 0.1 s, 0.4 m. At the dive the two are 4 to 5 m apart sideways. Neither car's picture shows the other between 1564.4 and 1566.4 s, and with the new places neither should |

**White lines without a lens and without a map** (`ghostgrid/street_lines.py`). The slope of a line beside the car depends only on how far away it is sideways and how high the camera is. Both lines, and the known width of the road, give the place across the road; the height of the camera must come out right (it did: 0.97 to 1.12 m). This caught a mistake of mine: the first version of HAM's way was up to 6.6 m wrong sideways between 1570 and 1574 s while its own calculation said 1.6 m. LEC's way, told nothing of the lines, agreed with them within 0.6 m between 2705.2 and 2708.4 s, and was 1.3 m off at 2709.2 s; it is told of them now. HAM is within 0.4 m of the lines from 1571 s on (1.1 m at 1570.4) and within 0.6 m of VER's wheels.

**What this cannot do**
- A followed way is only as good as its two ends. Its own uncertainty is a calculation and was too small in HAM's case; where no line, tyre or lamp confirms the place, expect 1 to 3 m.
- It was made for the cars in these reports, not for the whole race: each needs its beginning and end written into `sessions/<race>.json` (`spins`). BOT's crash (15), STR's and LEC's in Monaco (02, 03) were not in the reports and are as before.
- Baku's own line in the corner where ALB crashes is up to 6 m off OpenStreetMap's, so the shape of the road there differs from the real one. The cars stand right in relation to each other and to the walls.
- COL's resting place (12) is known to about 3 m along the road.

Found on the way and corrected: PIA's new loop led through a wall of our Baku, which was only drawn there because nobody had been measured in the escape road (`own_track.limits` now keeps clear of followed cars, too).

### What was wrong with the first Baku films

The first films were hardly watchable: inaccurate, wrong cars, odd collisions, jerky movements. All four were real, and they were faults in the data, not in the drawing.

| what was seen | what was behind it | what was done | before -> after |
|---|---|---|---|
| **jerky movements** | The picture map of Baku consists of pieces joined with sideways steps of up to 6 m. Every car made the same jump at the same spot, and the lap came out 6,136 m long | The pieces are laid along the timing feed's own smooth line (`ghostgrid/street_unfold.py`). The 30 joints, 19 % of the lap, count as "place not known" | in the Baku scenes: braking and accelerating up to 341 -> 22-34 m/s²; sideways 478 -> 22-59 m/s²; turning 882 -> under 95 degrees/s; lap 5,947 m (feed 5,955, official 6,003) |
| **jerky**, second cause | The videos' clocks were allowed to step, by up to 0.24 s | A clock may only drift | 131 steps -> 0. Price: 1.60 instead of 1.57 m on distances held back for the test |
| **inaccurate, wrong cars** | A car that no picture places was carried on with the last error it had. ALB was some 70 m from where it was, so a different car was in the picture | The feed's error repeats at the same place every lap; it is learned from the other laps and taken off. Distances between cars were read from all cars' pictures around the fifteen moments | place of a car hidden on purpose for 60 s: Baku 4.7 -> 2.2 m, Monaco 10.9 -> 2.2 m, Austria 3.6 -> 2.6 m (median) |
| **weird collisions** | (1) GAS's clock jumped just before the pile-up, because a rule pushed apart cars that really did touch. (2) The two directions of one street share a barrier, and each had its own: OCO drove through a wall | (1) The rule leaves out cars that are turned or about to retire. (2) One shared barrier | cars inside each other at the restart 12-13 -> 8.1 car-seconds in film 12. 1.5 of these with both places known, mostly LAW and LIN, who did touch. In the rest one car is a spun one whose place nobody measured (see-through). GAS against NOR: +13, +3, 0 m at 4058, 4059, 4060 s, as in the video |
| **inconsistencies** | Cars changed between solid and see-through many times a second; walls and houses were a stand-in | Short changes are bridged for the eye (up to 0.3 s) and faded. The circuit is now built from the measured road | |

Found while checking the new films, and corrected in the tables of all three races:
- **Monaco:** no picture shows ANT on the grid, and the scene had this car standing inside HAD's. A car like that now stands in its grid slot (order from the feed, 8 m a slot).
- **Austria:** LEC, HAD, HUL, LIN and BOR were 12 to 18 m too far ahead in the first second after t = 0, because the painted-line tables carry the raw feed's place along the road. This was there in all earlier versions. Cars inside each other in film 06: 4.3 -> 0.4 car-seconds.
- **A standing car does not slide 12 m sideways.** After the spin false picture matches did that to LAW, and the film drove the car through a wall. A place is now dropped if the car would have moved further sideways than it drove: 240 of 2.7 million places in the three races.
- **Escape roads and spins.** The path along the road took every metre driven as a metre ahead. PIA drove some 60 m into the escape road and back; the table spread that over the braking before it and the way after it, so that PIA was up to 35 m too far back at turn 1 and up to 28 m too far ahead after it, with HAD, LEC, PER and LAW passing at the wrong moment. The pictures had been right all along. Now the distance driven does not count while a car drives at least 25 m more than it gets ahead. That happens five times in the three races: PIA, LAW, COL, NOR's lock-up at 3162 s and BOT at 5734 s, all in Baku, none in Monaco or Austria. Checked against what HAD's and PIA's own videos show: HAD 14, 2 and 4 m behind PIA at 4619, 4621, 4623 s (by eye about 12, 0, 5), LAW 16, 32, 47 m ahead at 4632 to 4634 s (by eye about 12, 35, 50).
- **Side by side, and only one of the two got a place (film 10).** A sighting near a placed car counted as that car. HAM's camera saw PIA and LEC beside each other, both sightings went to PIA, and LEC stayed 11 to 15 m too far ahead: in the film the two had swapped order. Now one picture gives a car one sighting; the other goes to the car without a place. Tested on cars whose place is known: 4 to 7 % more places found, error the same or a little smaller (Monaco 0.90 -> 0.88 m along the road in the median, Austria 1.47 -> 1.43, Baku 1.49 -> 1.45). Distances that fit the placed car badly, where a car without a place could be the one seen, are no longer used.
- **A dead car's feed drives on (film 09).** SAI's car lost its power at 1736 s; the feed then sends 52 m/s for the rest of the race and the film drove the car past the pits and onto the grass. The speeds up to the standstill (1744 s) are now read from the pictures. Check with the start line and grid boxes in the picture: 99,285 m against 99,283 m seen at 1741 s, standing at 99,318 m against 99,317 m. Sideways the place there is measured from the painted lines; along the road it is this roll-out from 1740 s on.
- **A recording that hangs (film 07).** VER's video froze at 767 s and ran 0.2 s late until it skipped ahead at 779 s; the gap to HAM was 8 m wrong for those 12 s. The lag is taken off (`video_hangs` in `sessions/austria.json`).
- **After a spin a false match does not count (film 05).** SAI spun at Portier, and two later pictures put the car somewhere else. Places after a spin count again only once the car drives 15 m/s: 4 stretches in the three races.
- **BOR started from the pit lane in Monaco** (16 m/s all through the formation lap and the start); the lap-1 film had the car standing and then leaping.
- **Drawing only:** a mechanic of the game stood on Baku's start line (the pit boxes were on the road; moved), guessed walls crossed the way of PIA and LAW (they now keep 4 m off a measured place of the filmed car), and the steering wheel swung in a car that hardly moved.
- **See-through cars were not see-through.** The films were meant to show a car of unknown place half transparent from the start, and this document said so. In fact the game switched such cars on again before each picture, so in all Assetto Corsa films up to Dec 30, 20:50, guessed cars looked as solid as measured ones. Part of the *wrong cars* and *weird collisions* in the first Baku films was that. Corrected in `ac_app/f1film.lua`, all fifteen films and the four lap-1 films made again; `scripts/ac_film.py` now counts the pictures in which leaving a car out changes nothing, and says so.
- **Cars inside the filmed car:** where one of the two places is unknown and the bodies would overlap by more than 0.3 m, the other car is left out for that moment instead of being drawn inside the cockpit (mostly under 2 s a film; 3.4 s in film 05, 3.3 s in film 12). The tables are not touched by this.
- **Name tags** stood above houses for cars in other streets. In Monaco and Baku a tag now appears only if the straight line to the car runs over the road.

**The price in the score.** Azerbaijan's J falls from 0.5186 to **0.4583**: places in the joints were counted before although they were wrong, and are gaps now (placed 75.2 -> 65.5 %). What is left is slightly better: within half a metre 69.0 -> 70.0 %, straight ahead 86.2 -> 88.2 %. Monaco 0.6877 (was 0.6870) and Austria 0.6910 (was 0.6908) are practically the same.

### Baku's circuit

The game has no Baku. The road is laid from our own map (`ghostgrid/own_track.py`); the houses and trees are © OpenStreetMap contributors (ODbL), and OpenStreetMap's road runs 2.1 m from ours in the median (95 % within 6.1 m). **Only 23 % of the left and 31 % of the right walls are measured;** the rest continue between the measured ones. Houses have invented facades.

### What to distrust when watching

- **After a crash or a spin the crashed car's place is known only where it was followed through its own pictures** (films 05, 11, 12, 13, 14; `inferred`, not `measured`; expect 1 to 3 m). In films 02, 03 and 15 it is not: the car is see-through then, the red line appears if it is the filmed car, and other cars may drive through it.
- **Film 05 at the hairpin (8050 to 8053 s):** 23 m of Monaco's map are wrong there and count as unknown. OCO and ALO overlap for about a second.
- **LEC in film 10, HAM in film 08:** followed through pictures that look back. Sideways good to some decimetres where white lines or tyres were read, 1 to 2 m elsewhere. Whether the cars touch cannot be told from that.
- **BOT's crash (15):** the way there is measured, the hit is not; the game's car stops beside the barrier instead of in it.
- **ALB's crash (11):** the hit is there now, on the right. In the 6 s before braking (3216.5 to 3222 s) ALB's place is a bridge and the car see-through.
- **How far ahead another car is:** in Baku about 1.5 m of scatter along the road on the straight, 2.2 m in the median where a car was not seen for a minute.
- **Film 07 at 5 to 8 s:** HAM is drawn some 4 m too close ahead of VER (6 m instead of about 10). Both places are measured; the clocks of the two videos differ by about 0.05 s there, and at 75 m/s that is 4 m. Found while checking, not solved.
- **Not measured at all:** steering, gears, hands and helmets, the look of houses and walls in Baku, tyre colours, damage, smoke, flags. The cars are the game's 2015 Ferrari in team colours.
- **Short freezes in the recordings.** Most videos hang for 7 to 20 pictures now and then (seen in LAW, SAI, PIA, VER, ALB). Where the picture shakes the lag cannot be measured cleanly, so it is not corrected. It may be part of the scatter along the road: 0.1 s is 8 m at full speed.

### Commands

```
python3 scripts/street.py moments <race>                                       # all cars' pictures around the moments
python3 scripts/street_spin.py <race> [CAR ...]                                # cars followed through a spin or looking back (`spins` in sessions/<race>.json); then export again
python3 scripts/scene.py <race> dataset/<race>_2026_race_pointmap <out> moments       # scenes
python3 scripts/scene.py azerbaijan dataset/azerbaijan_2026_race_pointmap <out> game  # Baku's circuit for the game
scripts/ac_films.sh moment:azerbaijan_1_alb_crash ...                          # films, 2 to 3 minutes each
```
<!-- /moments -->

## See it: lap 1 as a film

**The films are drawn by Assetto Corsa itself since Dec 30 (pass 9).** Before, a three.js page drew them from the same game files; those versions are kept as `*_threejs.mp4`.

| file in `<films>/` | what |
|---|---|
| `side_by_side_monaco_HAM.mp4`, `side_by_side_austria_NOR.mp4` | left the real onboard video, right the game from the same place on the car, same moment |
| `lap1_austria.mp4`, `lap1_monaco.mp4` | lap 1, all 22 cars, trackside, chase, front, helicopter and onboard views |

### How the places get into the game

tables -> `scripts/scene.py` (places in the circuit model's world, as before) -> `ghostgrid/ac_film.py` writes a **replay file** (`.acreplay`) -> the game plays it, `ac_app/f1film.lua` films it.

- **The game moves nothing.** There is no physics and no driver: a replay is a list of places. One picture of the film (50 a second) is one row of the replay, so the game does not interpolate either.
- **Checked against the game's own word:** for every picture filmed the app writes down where the game has all 22 cars. Distance to our places:

| film | car-pictures | median | worst |
|---|---|---|---|
| Monaco beside HAM's video | 164,934 | 0.5 mm | 3.2 mm |
| Austria beside NOR's video | 90,310 | 0.5 mm | 2.5 mm |
| Austria, lap 1 | 114,136 | 0.5 mm | 2.4 mm |
| Monaco, lap 1 | 238,590 | 0.5 mm | 4.2 mm |

  This says that the game shows what the tables say, not that the tables are right to a millimetre: for that see the scores further down.
- **The views are computed from the drawn cars' places** (same rules as in the old films). None is set by hand.
- **No clicks:** `ac_app/run.sh` starts `acs.exe` directly, about 10 s to the first picture. It runs from a separate copy of the game with its own settings folder, optionally as another account and on another display (`local.json`). The installed game and its settings are not written to.
- **Commands:** `scripts/ac_film.py <scene> stills <folder> 50:real:NOR 9` for single pictures, `scripts/ac_films.sh side:monaco:HAM lap:austria` for films.

What it took, for whoever goes on:
- The format was read off replays the game had written: header, one row of the circuit's moving things, then per car 276 bytes + 4 per wing and row (place, three angles, four hubs, four wheels with their turn, speed, revs, steering, gear).
- The replay keeps running while a picture is drawn, which put the car 0.6 m ahead of its camera. A row is therefore declared 20 s long: it now moves by less than a thousandth of a row.
- **Smoke, sparks and skid marks are off.** The game made tyre smoke for cars it does not drive, and at filming speed it piled up into fog (first version of the Monaco film). Nothing of the kind is in our data.
- **Two faults seen in the first AC film of Monaco:**
  1. The steering wheel turned left in right-hand bends and the other way round. The front wheels turned the correct way, the steering wheel and hands the other. The game counts the two in opposite directions, which I had not checked. Six replays of cars driven by hand (Mazda, Porsche, four of a Ferrari) show it: correlation -0.99 or stronger between steering field and front wheels, 10.6 degrees of steering wheel per degree of wheel on the Ferrari. Ours had +12. Now -10.6, and a factor of 1.25 "for show" is gone. The other fields we fill (turning of the wheels, their places, gears, throttle) were compared with the same Ferrari's: same signs. A test guards the steering. Places of cars were never affected.
  2. HAM's wheels smoked all the time: the game's smoke, not in our data. It was drawn even though the slip we write is zero; why was not established. It is switched off in the game's settings (next point up). Checked on the new films: 53 moments of the Monaco film (every 1.5 s) and 25 of the Austrian one, no smoke in any; in the bends the driver's arms cross to the same side as in the video.
- **See-through cars:** the game cannot draw them, so such a moment is filmed twice, with and without the cars whose place is not known, and the two are mixed.

What is measured in it and what is not:
- **Measured:** where every car is. The film uses the tables as they are, smoothed for the eye: median change 0.03 to 0.13 m sideways.
- **See-through car = place not known** at that moment; it is drawn where the speed channel has it. In Monaco ANT has only a rear-facing camera in lap 1: solid where HAM behind has ANT in view, see-through elsewhere.
- **Not real:** the car is the game's 2015 Ferrari with a halo added, in team colours. Steering, gears and the driver's hands are for show: the steering wheel is turned as far as the bend the car drove asks for (wheelbase 3.5 m, no slip), it was not read from the video; weather and light are the game's (15:00, clear).
- **The road in Monaco is the measured one**: laid flat from the cars' own pictures, with its lines and kerbs (Pass 12), as a part of the game's circuit. Dark patches are the model's own road, where nothing was seen; pale patches (e.g. Portier, 41 s) are overexposed video on the road, not smoke. **In Austria the game's own road is shown** (the three.js films had the measured one there, too). Its painted lines are what the paint method measured against. Checked against the road seen from above: 3,600 m of line, 0.21 m (left) and 0.14 m (right) apart in the median, no lean to one side (-0.08 and -0.06 m), but 0.4 to 0.7 m on some stretches of 200 m. So a wheel shown just on or just off a line there may in truth be the other.
- **Monaco's circuit model is an amateur's and 4 to 10 m off in places.** Its walls were moved (circuit `monaco_2020_measured` in the separate copy) to the measured ones; where a wall is not measured (30 % of the lap) it can still be some decimetres off.
- **Two faults found by looking:** VER had no lap 1 in Monaco (lap count off by four; VER is now known 88 % of it), and cars used to stop 4 s after their own lap, which spoiled the order at the end.

Circuit and car models belong to the game, and the videos to F1 TV, so films and models are not in the repository, only the code.

## One pipeline, facts in files

What belongs to one race is now in `sessions/<name>.json`; the code of the picture map names no circuit (a test checks that).

| was in the code | now |
|---|---|
| `circuits.py`: `if name == "monaco" ... elif "austria"` (key, videos, lights, cars, spans, lenses, map laps) | session file |
| `monaco.py`: place from the speed channel, "because it is Monaco" | `rough_place.py`: `speed` or `position`, a kind of **data**, chosen in the session file. Monaco needs `speed` because its position feed ends at t = 391 s |
| `street_regimes.py`: safety car, red flag, restart times and the race clock typed in | read from race control's messages; the session file may replace them with times read from the videos. The feed alone comes within 10 s of what I had typed |
| `street.py`: laps and metres of the tunnel map; `street_patch.py`: the nine pit stops | session file (`tunnel`, `pit`); a race without them skips the stage |
| `street_bank.py`: one path for Monaco, another for Austria | one path. Tables of the paint method are an optional second source (`paint_tables`) |
| `scene.py`: names of the circuit models; `render.py`: two hard-coded VSC windows | session file; race control |

- **Primary path:** the picture map. **The paint method** needs white lines all round and the game's line map, so it stays what it is: a method for session 11315. **Assetto Corsa's line map** is an optional reference.
- **The method's own numbers** (matching, smoothing, detector constants, camera height) stay beside the code that uses them and are the same for every circuit.
- `scripts/session.py check <name>` prints what is there, what is missing and which command makes it. `session.py new <name> <key> <videos>` writes a first session file from the feed
  (cars, spans, safety cars, five steady laps for the map). `session.py lights <name>` finds the start lights.
- **Limits:** the lights finder is a help, not a certainty. In Monaco it was sure of 10 of 22 cars and right to one picture on those. In Austria it said that it does not know. A race that starts
  behind the safety car, and any qualifying, has no start lights: the clock then has to be set by hand.

**First use on a new circuit: Azerbaijan.** Set up with the `session.py` commands. From the feed came cars, spans, both safety cars and five laps for the map. By hand: looking once at when the lights go
out (538 s into the videos, 39 s later than in the other two races) and the four cars known to have the longer lens. **Two maps were thrown away:**
- In both, SAI's lap was metres out of place (camera height spread 1.8 m) and only about 60 % of the first pictures were recognised, against nearly 100 % in Austria.
- My first guess was wrong. The solver had chosen lenses of 690 to 705 px instead of 718, so I solved again with the lenses held. That changed almost nothing (lap 6,135 -> 6,124 m).
- The cause: **that lap was filmed by the visor camera.** The tool had said "look at those laps first", and I had not looked. Now `session.py laps` looks by itself and replaces such laps; the third map is being solved.
- The lap stays longer than the feed's line (5,955 m) because that line cuts the 90 degree corners by up to 9 m. On the straights both agree to 0.1 %. Whether the rest is right is **not established** (official: 6,003 m).
- New sessions still hold the known lenses (`"lens": "known"`): it costs nothing and removes one freedom.

**The numbers before and after** (same input files, old code against new code):

| | before | after |
|---|---|---|
| Austria, t 0-200 and 1,600-1,700: J map / paint / merged | 0.6355 / 0.5567 / 0.6431 | 0.6355 / 0.5567 / 0.6431 |
| Austria, all 22 tables | | not one row differs |
| Monaco, whole race: J, placed, checks, median, within 0.5 m | 0.677, 0.858, 12,422, 0.204 m, 78.9 % | the same |
| Monaco, sideways value of 1,567,946 samples | | 336 differ (0.02 %) |

The 336 come from one correction: the pit lane's clock had been typed in 0.1 s off; it is now computed. So a sample or two beside each pit stop changed.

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

Picture map, whole races (J by the same definition throughout):

| pass | what changed | Monaco | Austria | Azerbaijan |
|---|---|---|---|---|
| 10-11 | clocks, height check beside the road | 0.6781 | 0.669 | 0.411 (trial) |
| 12 | steady path along the road, tie of the frames, cars seen by the car behind, distances between cars | 0.6856 | 0.6897 | |
| 13 | clocks from the speed channel first | no change | no change | 0.446 -> 0.514 (t 0-1,500) |
| 14 | second look | **0.6870** | **0.6908** | 0.537 -> 0.590 (t 0-200); whole race 0.5155 |
| 14 | cars seen by the car behind, distances, for Azerbaijan too | | | **0.5186** |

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

### Pass 9: the picture map in Austria, and both methods together

First three stretches (t 0-200 and 1,600-1,700, all cars; the start is the hardest part). One judge, one set of constants, so these numbers can be compared with
each other but **not** with the rows above.

| | placed | within 0.5 m | median | J |
|---|---|---|---|---|
| paint method (`r1`) | 0.962 | 0.573 | 0.403 m | 0.551 |
| picture map | 0.944 | 0.661 | 0.298 m | 0.624 |
| **both, merged** | **0.987** | 0.640 | 0.311 m | **0.631** |
| merged, car straight ahead at 6-22 m | | 0.810 | 0.201 m | |

The paint method's own earlier check gave it 66 % on these stretches, not 57 %. Part of the difference is that its places are carried into the map's frame here, which costs it
some accuracy. So the paint row is a lower limit, and the gain of the merge over paint (+0.08) an upper one. Merged agrees slightly less than the map alone because it also
contains the moments that only paint could place, and those are the hard ones.


- **Two methods, one answer.** One reads only paint, the other recognises everything in view. On 50,544 shared moments they differ by **0.136 m** (median), 87 % by less than
  0.5 m, after the shape of the map's reference line was removed (one number for every 5 m of the lap, learned from the same moments).
- **Where they differ by more than 0.6 m, the map is nearer** to what the cars behind saw: 0.54 m against 0.97 m (only 54 and 55 checks).
- So the merged table takes the mean where they agree, the map where they do not, and whichever exists otherwise. `source` says which; `difference_m` gives the difference.
- **A fault of mine on the way:** the first comparison gave the map 1.35 m. My reader took the wrong column of the detector's file as the time. The tests now use the real file layout.
- The detector's sideways scale was 0.905, fitted on few Monaco cars. Both circuits, each split in halves, ask for 0.94 to 0.99; now 0.965 for both.

### Pass 10: clocks of the videos, and Monaco complete

**Clocks.** The videos of one race start up to 0.35 s apart. The start lights tie them together, but a car that looked a little ahead of or behind its place, in proportion to its speed, gave away
up to 0.07 s more (LIN +0.066 s, STR +0.059, BOR -0.059, ALB -0.054). These are learned from cars seeing cars and accepted only if both halves of the race agree and the half they were not learned from gets
better. Along-track scatter in Monaco 1.67 -> 1.40 m on the other half.

| | placed | within 0.5 m | median | J |
|---|---|---|---|---|
| Austria, t 0-200 and 1,600-1,700, merged, without clocks | 0.987 | 0.640 | 0.311 m | 0.631 |
| the same with clocks | 0.986 | 0.646 | 0.309 m | 0.637 |
| the same with more moments to tie the map to the lines (up to t 700) | 0.986 | 0.652 | 0.308 m | **0.643** |
| Austria, t 0-3,000, merged | 0.916 | 0.670 | 0.292 m | 0.613 |
| the same, visor and side-pod pictures used too | 0.952 | 0.669 | 0.293 m | **0.637** |
| **Monaco, whole race** (without the red flag) | 0.859 | 0.789 | 0.204 m | **0.678** |

The visor and side-pod row is a gain from making the code generic: where those cameras sit on the car had been measured in Monaco and kept in Monaco's folder. It belongs to the car, so it is now
shared (`data/cameras.json`). 3.6 % more of the race is placed at the same accuracy. Map against paint, t 0-3,000: 433,118 shared moments, 0.118 m, 90 % within 0.5 m.

The two circuits' J cannot be compared: other cars, other stretches, other checks.

### Pass 11: cars that go through each other

In turn 1 of Austria's first lap ANT was drawn see-through and passed through another car. That cannot have happened, so it can be used as a signal.

**The observation was right, and the idea found three faults that no other check had shown.** Every place in the film comes from the tables; nothing was moved by hand or read off a picture. So the fault was in the data.

**What happened at Turn 1.** ANT ran wide, up to 12.3 m left of the middle of the road, on the paved run-off. The videos show it and all pictures from 6 to 13 s were recognised (47 to 142 points).
Then a check threw them away: "the camera must be 1.03 m above the road, give or take 0.20 m". Our road surface is only known on the road. Beside it the check used the same slope carried on, and the run-off is not
there: the camera seemed 0.2 to 0.5 m too high. That left a gap of 1.6 s, which the film bridged in a line straight through HAM. After it the paint method alone had locked on a wrong line (4 m instead of 10 m)
and was believed. **So every excursion off the road was being deleted, in every race.**

**Fixes, all in the pipeline:**

| fault | fix | effect |
|---|---|---|
| height check on the run-off | more tolerance the further a car is from the line (+0.08 m per metre beyond 4 m) | ANT measured all through Turn 1, 8.0 to 11.3 s; one single false picture still rejected |
| the paint method believed where nothing confirmed it | alone, it must fit the map's path before and after; where both agree the map counts three times | Austria J 0.631 -> 0.653 on the same checks |
| **the videos' clocks wander** | a slowly changing correction for each car, see below | far fewer cars in each other |

**Two cars in one place, counted.** Bodies are 5.3 x 1.9 m; more than 0.3 m into each other counts. It needs no camera and works at every moment (`ghostgrid/overlap.py`, in every `score.json`).

| | in each other before | after | longest case |
|---|---|---|---|
| Monaco, whole race | 87.5 s (17.2 % of the time side by side), 89 cases | **26.7 s (6.3 %)**, 58 cases | 10.8 s -> 1.3 s |
| Austria, whole race | paint method 151.5 s (20.6 %), 214 cases | **48.6 s (6.8 %)**, 94 cases | 5 s -> 3.4 s |

What is left is marked: column `conflict` names the other car. One of the two places is wrong there and the table does not know which.

**Why cars were in each other: the clocks.** Most overlaps were cars in line, not side by side, and the gap shrank with speed: 8 m at 28 m/s, 0.5 m at 54 m/s. That is a time error. All files have the same number of
pictures at an even rate (read from their index), so the files are fine; the delay between car and file changes during the race. It wanders by 0.03 to 0.04 s (typical), up to 0.2 s, i.e. 2 to 10 m at speed.
Until now each car had one constant. `ghostgrid/street_clock.py` now lets it move slowly and weighs five witnesses: cars seeing cars, the feed's speed channel, the feed's positions, official lap times, and the
idea itself: **cars in line cannot be nearer than a car's length.**

| scatter along the road, on sightings the fit had not seen | constant clock | wandering clock |
|---|---|---|
| Monaco (10,964 sightings) | 1.60 m | **1.23 m** |
| Austria (5,839) | 2.34 m | **2.00 m** |

The two feeds are independent and tell the same story (correlation 0.5 over a minute), so the wander is real. The overlap numbers fell from 17.3 % to 6.4 % in Monaco **before** the solid-car rule was used in the fit,
so that drop is an independent confirmation. The rule itself adds little on top (held-out scatter with 200 s left out: 1.59 -> 1.56 m). Other settings (ten tried) change the result by less than 0.05 m: this is as far as it goes with these witnesses.

**A ruler for the places along the road: the starting grid.** Slots are 8 m apart by the rules. The cars standing there, measured by the map alone:

| | cars | spacing found | scatter | median |
|---|---|---|---|---|
| Monaco | 19 | 7.96 m | 0.50 m | 0.29 m |
| Austria | 17 | 8.01 m | 1.51 m | 0.68 m |

This is the first absolute check along the road. For it the seconds before t = 0 were processed (`street.py grid`, file `start.csv.xz`). It also showed that **Austria's lights went out 2.3 s before t = 0**, so its table and
its film had been missing the first 30 m of the race.

**What the film does with the tables, in one line:** places are smoothed (median change 0.03 to 0.09 m sideways), gaps are bridged with the speed channel and drawn see-through; nothing else. One exception was found and removed: in
Monaco a car near a wall of the circuit model was pushed 1 m clear of it. Without it a body touches a wall of the model in 2 % of the moments.

### Pass 12: the start, and the distance to the inside kerb

Seen in the films: the first 3 seconds were off and then the car snapped into place; and HAM did not come as close to the inside kerb as in the video.

Two different causes. **The start was a fault in the data. The kerb was not: there the data was right and the scenery wrong.** Both are fixed, and the check of the second one found a third fault, in Austria.

**The start.** Until now nothing had measured where HAM stood on the grid. The first pictures after t = 0 were bad (-50, -61, -64, -36 m), so the table began with the speed channel's guess, about 27 m too far
back, and the first good picture pulled the car forward. That was the snap. Now the seconds before the start are measured as well: HAM stood at **-41.7 m**. The path along the road is now one curve
through pictures and speed channel together (`ghostgrid/street_steady.py`), and nobody moves before the lights go out: -41.7, -41.3 (0.5 s), -39.3 (1.0 s) ...

**The kerb.** To settle it I built a picture of the real road from above (`ghostgrid/surface.py`, `scripts/surface.py`): 16 race laps, every picture laid flat on the road by the pose it was recognised with, in cells
of 5 cm. It shows white lines, kerbs, grid boxes, even tyre marks. HAM's lap 1 from the table, drawn on it, is `<films>/hamilton_lap1_on_the_real_road_monaco.png`:
**at Ste Devote his right wheels run over the red and white kerb, as in the video.** What was wrong is the circuit model from the game, an amateur's copy of the 2020 street. Between the walls it is
0.54 m wider than the real road (median; 10 % of the places more than 1.7 m), so a car at the right distance from the middle looked too far from the edge.

What was done, without moving any car:
- the model's walls are put where the measured walls are (moved by 0.37 m median, up to 1.4 m);
- the real road surface, lines and kerbs included, lies on top of the model's.

**The road picture is also a new, independent check.** If two cars' places disagreed, their lines would not coincide:

| 16 laps of 11 to 12 cars each | sideways, one lap against the middle of all (per 20 m) | 95 % |
|---|---|---|
| Monaco | **0.011 m** (median) | 0.07 m |
| Austria | 0.046 m | 0.21 m |

No car has a bias of its own (largest 3 mm in Monaco, HAM 0 mm). Limits of this check: it uses only well recognised pictures, averages about 20 m, and cannot see an error that all cars share.

**An error that all cars share, found with it: Austria.** The merge carries the map's places into the paint method's frame with one correction for every 5 m of the lap. At 3,560 to 3,600 m and 2,080 to
2,120 m that correction had been learned from 1 to 150 shared moments instead of about 1,500, most of them wrong readings. **Every car swung 2 to 5 m sideways and back there, on every lap.** The judge compares cars with
each other, so it could not see it. Now such places are carried over from the good ones on either side (held-out error 0.06 m median, 0.25 m at 90 %). Sideways jumps of more than 0.2 m between samples: 3.1 % before, **1.5 %** now, nearly all of them in the two bent stretches named next.
The map itself is bent at 2,075-2,125 m and 2,260-2,350 m (few features); places there are weaker, and `sigma_m` says so (+0.5 m).
The white lines the tables imply lie on the painted lines of the road picture to 0.04 m (left) and -0.17 m (right) in the median, two thirds within 0.4 m.

**A wrong sentence in the Austria tables, corrected:** `lateral_offset_m` was described as "left of the middle between the white lines". It is left of the feed's own line of the lap, which is up to 6 m from the middle.
For the place between the lines use `to_left_line_m` and `to_right_line_m`; these were right.

**Cars without a camera of their own, seen by the car behind** (`ghostgrid/street_seen.py`, basis `inferred`, camera `other_car`). In Monaco's lap 1 ANT has only a rear-facing camera, but HAM has ANT in view. Tested on cars whose
place is known, each taken away in turn (1,009 s, Monaco): **0.17 m sideways (median), 91 % within 0.5 m, never more than 3 m; along the road 0.8 m (95 %: 3.6 m)**. In Austria 0.21 m, 84 %, and along the road 1.4 m, there with 25 % beyond 3 m. These places never count in the judge's accuracy, only in the share placed.
It adds 1,396 s of car-time in Monaco (GAS 718, SAI 346, ALB 125, ANT 90) and 367 s in Austria.

**Distances between cars, seen by the car behind** (`ghostgrid/street_pairs.py`). Your idea once more: where the tables have two cars in one place, look at the pair. A picture tells the distance to a car 10 m ahead to a few decimetres,
while the two cars' own places, each on its own clock, differ by a metre or more. Both cars are now moved a little along the road, never sideways, until the distances fit. Tried on distances it had not seen (every other 4 s left out):
Austria 1.44 -> **1.25 m**, Monaco 1.03 -> **0.90 m**; with gaps of only 1 s, 0.95 and 0.72 m. The detector had looked at 40 s of every 500; it now also looks at every moment where two cars were in one place (`street.py pairs`).

**The judge has a bias of its own, now stated beside the score.** A car that is turned shows its flank, and what is seen of it shifts sideways by about half a metre times the sine of the angle, the same on both circuits. Without that
(`turned_cars_corrected` in `score.json`) more checks fit; J keeps the old definition so that all rows of the log stay comparable.

| | J | placed | within 0.5 m | in each other |
|---|---|---|---|---|
| Monaco before this pass | 0.6781 | 0.859 | 0.789 | 28.3 s |
| Monaco now | **0.6856** | 0.872 | 0.786 | **10.0 s** |
| Austria before this pass | 0.669 | 0.940 | 0.711 | 48.6 s |
| Austria now | **0.6897** | 0.944 | 0.731 | **17.6 s** |

At first the steadier path along the road alone cost Monaco 0.004 of J while it halved the time cars spend in each other. I kept it: the judge hardly notices errors along the road, and solid cars are a fact.

### Pass 13: the drawn car slightly ahead at the Nouvelle Chicane

Seen in the films: after the tunnel the drawn car leaves the chicane while the real one is still in it.

**The observation was right. The table was not at fault this time; the scenery was.** Checked in this order:

| what could be wrong | measured | verdict |
|---|---|---|
| HAM's place in the table against his own pictures, 53 to 60 s | within 0.2 m, most within 0.06 m | right |
| the clock of the two halves of the film | the real half used one constant; the learned clock moves by 0.087 s in this lap | wrong, but it made the drawn car **late**, not early |
| the game's copy of the circuit | its chicane lies **8 to 9 m too early** along the lap | **the cause**: about 0.4 s at 20 m/s |

The amateur model is up to 40 m off along the lap, by a different amount everywhere. I had matched it to our map by position, smoothed over some 50 m. That is right on average and wrong at a single bend. Now the two are matched
**bend by bend** (`scene.along`: curvature and direction must agree, the scale may only change slowly). No car was moved: the change is where the walls and houses stand.

| check | before | after |
|---|---|---|
| chicane: bend of the model from where it belongs | 8 to 9 m | 0 to 1 m |
| misfit of direction there | 0.22 rad | 0.06 rad |
| width between the walls, model against measured: agrees best when shifted by (not used in the matching) | -9 m | 0 m |
| moments where a drawn car touches a wall of the model (not used either) | 4.9 % | **1.6 %** |

Looked at side by side: chicane (52 to 58 s) and twelve places round the lap; the barriers, kerbs and bends come at the same time in both halves. Left over: a few metres at the hairpin and Portier, where the model's shape differs from the real road,
and the tunnel, where the model's inside is another one. The film's real half now follows the wandering clock picture by picture (Austria's NOR: up to 0.11 s).

**What it led to: Azerbaijan's clocks were wrong.** Checking clocks against the speed channel in all three races showed one that contradicted it. The start of each video had been tied to the start lights, and what was
left was learned from cars seeing cars. In Monaco and Austria less than 0.1 s was left, and that works. In Azerbaijan up to 0.3 s was left (I had looked for the lights once, not in every video), up to 20 m at speed. So a car seen
ahead was taken for its neighbour, and the clocks settled on that wrong answer, in agreement with themselves.

| Azerbaijan, t 0 to 1,500 | clocks from sightings alone | speed channel first, then sightings |
|---|---|---|
| agreement with the speed channel (correlation) | 0.07 | the starting point |
| J | 0.446 | **0.514** |
| placed / within 0.5 m | 0.692 / 0.645 | 0.691 / **0.744** |
| cars in each other | 212 s (46 %) | **15.4 s (6.9 %)** |
| scatter along the road, sightings not used | 1.60 m | 1.42 m |

Every new session now begins with the clocks from the speed channel (`street_check.first_clocks`; two halves of the race agree to some 0.03 s for most cars). Monaco's and Austria's learned clocks agree with it and stay as they are.

### Pass 14: a second look at pictures not recognised

Azerbaijan's gaps are not spread evenly: 60 to 94 % of the time at 1,000-1,500 m, 1,900-2,600 m and 3,000-3,350 m, about 20 % elsewhere. The map is sound there (camera heights of its five laps agree to 0.03 m), but along
fast stretches between plain walls a picture shares only 15 to 20 points with the two map pictures it is compared with, and 25 are asked for. The place just before and after is known, so nobody has to search:
`street.py again` compares each such picture with **nine** map pictures around it. About 40 % of them are recognised then.

| Azerbaijan, t 0 to 200, same clocks | placed | within 0.5 m | J |
|---|---|---|---|
| first look only | 0.723 | 0.743 | 0.537 |
| **with the second look** | **0.823** | 0.717 | **0.590** |

The new places are poorer: they scatter about twice as much against their neighbours (0.32 m against 0.14 m, median). They are still pictures recognised at the right height (1.035 m), so they are `measured`, but their points count half,
which gives them less weight and a larger `sigma_m`. Asking for 28 points instead of 25 lost more places than errors (J 0.578).

Whole races with it:

| | J before | J now | placed | within 0.5 m | in each other |
|---|---|---|---|---|---|
| Monaco | 0.6856 | **0.6870** | 0.874 | 0.786 | 10.1 s |
| Austria | 0.6897 | **0.6908** | 0.944 | 0.732 | **15.4 s** |
| Azerbaijan | (trial 0.411) | **0.5186** | 0.752 | 0.690 | 26.5 s |

**A side effect at the start, found in the film and corrected.** With better pictures from 1.3 s on, a doubtful one at 0.7 s dropped out, and HAM had no place from the lights to 1.2 s: more than the 1 s a table may bridge. The grid place is measured, though,
and nobody moves in the first 0.25 s after the lights. Tables now use that (`inferred`). 19 of 22 Monaco cars have a place from the lights on, STR from 1.2 s; ANT and BOR show no usable picture there.

Tried without gain: evening out the contrast before matching; more map points computed from the solved cameras (distances 25 % off).

<!-- az -->
### Azerbaijan, whole race: the circuit the code had never seen

`dataset/azerbaijan_2026_race_pointmap/`, 22 cars, t 0 to 5,989 s. Made from `sessions/azerbaijan.json` with the same code; no line of code names the circuit. **It is the weakest of the three races**, and its tables say so sample by sample.

**Numbers changed on Dec 30 (pass 11), see "Fifteen moments":** the map turned out to be broken into pieces; the places in the 30 joints (19 % of the lap) are gaps now.

| | Azerbaijan now | Azerbaijan before | Monaco | Austria |
|---|---|---|---|---|
| J | **0.4584** | 0.5186 | 0.6869 | 0.6910 |
| placed | 0.655 | 0.752 | 0.874 | 0.944 |
| within 0.5 m (checks) | 0.700 (4,145) | 0.690 (5,059) | 0.786 (13,105) | 0.732 (22,109) |
| straight ahead, 6 to 22 m: median, within 0.5 m | 0.20 m, 0.882 | 0.20 m, 0.862 | 0.14 m, 0.924 | 0.17 m, 0.867 |
| cars in each other | 23.4 s (6.9 %) | 26.5 s (7.4 % of the time side by side) | 9.1 s (2.1 %) | 14.0 s (2.2 %) |
| starting grid: cars, spacing (rule: 8 m), scatter | 15, 8.06 m, 1.9 m | 15, 7.95 m, 2.1 m | 19, 7.97 m, 0.5 m | 17, 8.01 m, 1.5 m |

By situation (tables before this pass; the shares of gaps are now about ten points higher):

| situation | car-seconds | measured | inferred | gap | checks | median | within 0.5 m |
|---|---|---|---|---|---|---|---|
| start (first 30 s) | 660 | 52 % | 28 % | 20 % | 1,637 | 0.27 m | 70 % |
| safety car | 20,875 | 52 % | 25 % | 23 % | 202 | 0.44 m | 54 % |
| pit lane | 684 | 5 % | 5 % | 90 % | 0 |  |  |
| standing on the track | 10 | 45 % | 16 % | 38 % | 0 |  |  |
| side by side (under 5.3 m along) | 1,192 | 34 % | 18 % | 48 % | 542 | 0.25 m | 71 % |
| close behind (under 15 m) | 3,650 | 57 % | 23 % | 20 % | 954 | 0.25 m | 74 % |
| alone (nobody within 60 m) | 40,229 | 48 % | 29 % | 23 % | 0 |  |  |
| other traffic | 46,063 | 48 % | 26 % | 26 % | 1,724 | 0.31 m | 66 % |

Why samples have no place: another camera (graphics, not recognised as a kind) 35 %, forward picture not recognised 34 %, recognised, but out of line with its neighbours 26 %, camera looking back 5 %. Seen by the car behind: 622 s.
Looked at: for long stretches the only picture is from a camera that looks **back** (PIA 500-3,000 s, OCO 4,800-5,989, LAW 650-1,600, LEC 350-1,000, HAD 5,100-5,750, HUL 2,600-3,050, VER 2,900-3,200, ALB 3,050-3,300)
or from a low camera in the **nose** (SAI 850-1,550). Neither is used: the first gave 1.27 m of error in Monaco, the second has not been tried. That is some 7,600 s of car-time, and the names "not recognised as a kind" and "looking back" above both contain it.

**Not solved here:** the pit lane has no map of its own (Monaco's needed nine stops picked by hand), so stops are gaps. The lap's length is not confirmed against an outside source. Few checks exist under the safety car.
What would help most: a denser map of the three fast stretches, from ten laps instead of five.

<!-- /az -->

### Situations, whole races, final tables

**Monaco:**

| situation | car-seconds | measured | inferred | gap | checks | median | within 0.5 m |
|---|---|---|---|---|---|---|---|
| start (first 30 s) | 660 | 90 % | 3 % | 7 % | 4,397 | 0.16 m | 84 % |
| standing restart | 560 | 90 % | 5 % | 4 % | 886 | 0.22 m | 78 % |
| safety car | 13,641 | 84 % | 6 % | 10 % | 663 | 0.32 m | 64 % |
| pit lane | 1,453 | 73 % | 7 % | 19 % | 0 |  |  |
| standing on the track | 492 | 91 % | 8 % | 0 % | 0 |  |  |
| side by side (under 5.3 m along) | 1,581 | 54 % | 6 % | 40 % | 625 | 0.31 m | 65 % |
| close behind (under 15 m) | 6,853 | 84 % | 7 % | 9 % | 2,466 | 0.19 m | 78 % |
| alone (nobody within 60 m) | 46,988 | 85 % | 6 % | 10 % | 0 |  |  |
| other traffic | 46,886 | 76 % | 8 % | 16 % | 4,055 | 0.25 m | 78 % |


**Austria:**

| situation | car-seconds | measured | inferred | gap | checks | median | within 0.5 m |
|---|---|---|---|---|---|---|---|
| start (first 30 s) | 660 | 96 % | 3 % | 1 % | 6,665 | 0.26 m | 72 % |
| virtual safety car | 4,063 | 90 % | 2 % | 7 % | 81 | 0.21 m | 73 % |
| pit lane | 899 | 0 % | 0 % | 100 % | 0 |  |  |
| standing on the track | 4 | 13 % | 0 % | 87 % | 0 |  |  |
| side by side (under 5.3 m along) | 1,106 | 84 % | 5 % | 12 % | 1,113 | 0.34 m | 63 % |
| close behind (under 15 m) | 2,165 | 91 % | 4 % | 5 % | 3,213 | 0.27 m | 70 % |
| alone (nobody within 60 m) | 57,542 | 90 % | 4 % | 6 % | 0 |  |  |
| other traffic | 33,541 | 89 % | 4 % | 7 % | 11,003 | 0.24 m | 76 % |

Austria's pit lane is another route with places of its own (`route = pit`, from the paint method: 65 % measured, 6 % inferred, 29 % gap); it is not scored, so this table shows it as gap.
Wheel-to-wheel **contact** stays out of reach: side by side the two cars'
places agree to 0.3 to 0.35 m (median), and contact needs centimetres. Earlier, smaller tables of the same kind further down are from earlier passes.

### Stopping decision

| whole race | J at the start of the night's last two passes | after the clocks, smoother and pairs | after the second look | last step |
|---|---|---|---|---|
| Monaco | 0.6781 | 0.6856 | 0.6870 | **+0.0014** |
| Austria | 0.669 | 0.6897 | 0.6908 | **+0.0011** |

**Stop for Monaco and Austria.** A complete further look at every picture that was not recognised moved J by 0.001. That is less than what the judge can resolve (standard error on a whole race 0.022 in Monaco and 0.014 in Austria, from drawing its 100 s blocks again).
What is left has reasons this method cannot remove:
- *Not placed* (Monaco 13 %, Austria 6 %): 69 % and 78 % of that is another camera (graphics, looking back, helmet).
- *Checks beyond 0.5 m* (21 %, 27 %): straight ahead at 6 to 22 m, where the judge itself is good, only 8 % and 13 % are. The rest is cars seen from the side, cut off or far away, where the judge is the weaker of the two.
- *A lap's own repeatability* sideways is 1 cm (Monaco) and 5 cm (Austria), see Pass 12.

**Stop for tonight for Azerbaijan** at 0.5186, for another reason: it would still gain (25 % is not placed), but the next step, a denser map and all fast stretches again, takes hours and does not fit before 06:30.

Work on the score stopped on Dec 30: two races no longer move, and nothing that would move the third fits into the time left. It does not mean that Azerbaijan is as good as it can get.

Better for the first two would need something new: the original videos at higher quality, or a trained detector of car outlines as the judge.

## Which camera views the method has been checked against

| view | state |
|---|---|
| forward, above the driver (standard) | **checked**: all 22 cars in Austria, own calibration for each car |
| rear-facing | **checked** in Austria: 33 checks by following cars, median 0.33 m, 70 % within 0.5 m |
| helmet (visor) | recognised, then **left empty**: it moves with the head, so it has no fixed calibration |
| nose, side, hand-held, graphics, team logo of a retired car | refused. **No positions attempted** |
| trackside and helicopter broadcast pictures | **not checked**, not supported |
| Monaco: forward, visor, side pod, rear | see "Cameras, for this method" below |

The recogniser, tested on cars it had not learned from: forward 308 of 308, rear 144 of 145, helmet 45 of 80 (most of the others were called
rear before I added a stricter limit; 10 stayed unknown). On 96 random moments of the season compilation, all 59 it called forward were
forward. It refused 37, about 12 of which were forward views with overlays or smoke: they are lost, not wrong.
**In Azerbaijan it did worse:** it called 87 % of the pictures looking back "unknown" instead of "rear". No place comes from that, only the reason in the table is less exact.

## Monaco: walls instead of paint

### Can Monaco use its walls instead of painted lines?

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
- **Not solved:** pictures from cameras that look back or at the driver, see below. Reason given in each row.
- **The whole race, all cars** (t 0-5,515 and 7,870 to the end): 85.9 % of car-time placed. **12,426 checks, 131 pairs: median 0.204 m, 78.9 % within 0.5 m, 8 % over 1 m**; straight ahead at 6-22 m
  0.135 m, 93.3 %. Tunnel: 120 checks, 0.38 m, 58 %. Quality does not fall off with time: 0.19 to 0.28 m after the restart, against 0.17 m at the start.
- **What is missing**, in shares of racing time (red flag left out): another camera's picture 8.9 %, not consistent with its neighbours 2.1 %, not recognised 2.0 %, known to look back 1.1 %.
  Measured 80.3 %, inferred 5.6 %. So nearly two thirds of the gaps are moments in which the video does not show the road ahead; no better method would fill them.
  Worst cars: GAS 40 % measured (54 % other pictures), SAI 60 %, HAD 64 %, ANT 65 %. Twelve cars have 85 to 91 %.
- **Not processed:** t 5,520-7,870, the red flag. Nobody was racing.
- `s_m` runs 3-4 % long through the tunnel compared with the speed channel. The camera height there (1.05 m) supports the map, not the speed, but this is
  **not established**. It does not affect the sideways number.

`lateral_offset_m` is measured from the path of HAM's lap 31, because Monaco has no surveyed centre line. `to_left_wall_m` and `to_right_wall_m` are the
distances from the car's middle to the walls, known for about 70 % of the lap on each side.

### Would a SLAM pipeline help as another source?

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
- **Merging:** done for Austria, and it pays: see "Pass 9" above.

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

**Shares and agreement by situation, whole race:**

| situation | car-seconds | measured | inferred | gap | checks | median | within 0.5 m |
|---|---|---|---|---|---|---|---|
| start (first 30 s) | 660 | 88 % | 4 % | 9 % | 4,135 | 0.16 m | 84 % |
| standing restart (35 s) | 558 | 90 % | 5 % | 5 % | 830 | 0.20 m | 80 % |
| safety car | 13,641 | 84 % | 6 % | 11 % | 618 | 0.31 m | 67 % |
| side by side (under 5.3 m along the track) | 2,468 | 56 % | 4 % | 40 % | 735 | **0.28 m** | **68 %** |
| close behind another car (under 15 m) | 5,852 | 81 % | 7 % | 12 % | 2,330 | 0.17 m | 80 % |
| pit lane | 1,453 | 73 % | 8 % | 20 % | 0 | | |
| standing on the track | 495 | 91 % | 0 | 9 % | 0 | | |
| alone (nobody within 60 m) | 48,949 | 83 % | 6 % | 11 % | 0 | | |

**Wheel to wheel contact therefore stays out of reach:** contact needs centimetres, side by side has 0.28 m (median). The safety car row rests on 8 pairs of cars only. Times: race control and,
for the restart, the videos. The label of every sample is in the table's last column (`situation`).

**Pit lane:** it has its own map. 60 to 100 % of the pictures are placed at every stop but one (ANT, t 5,351-5,372, shows the driver), and the camera
height varies by 0.003 to 0.03 m within a stop. No other car's camera checks the sideways place there, so its accuracy is **not established**.

Side by side is the weakest situation for the checking detector too, because the other car is cut off by the edge of the picture.

### Cameras, for this method

"Checked" means: following cars saw this car, and I compared that with the place its own pictures gave. Whole tables, t 0-4,400 s, tunnel left out.

| view | lens at 1280 x 720 | state |
|---|---|---|
| forward, above the driver | 718 px; five or six cars 731 to 737 px; GAS in Monaco 640 px | **checked**: 7,051 sightings, scatter 0.18 m |
| visor (OCO, RUS, ALB, LEC) | 850 px | **checked** on OCO and ALB: 203 sightings, scatter 0.20 m, 78 % within 0.5 m. In the table, `camera` = visor |
| side pod, looking forward (HUL) | 520 px | **weakly checked**: 46 sightings, scatter 0.32 m, 63 %. In the table with 0.3 m added to its error |
| rear-facing | solved per car: 887 px (Alpine in Monaco), 973 to 1,104 px (others) | **checked**, second attempt: Monaco 0.27 m (1,217 sightings), Austria 0.35 m (691); see "The camera that looks back". In the table, `camera` = rear, 0.3 m added to its error |
| facing the driver, graphics, logo | | no road in view; cannot work |

**The rear camera, first attempt (replaced; kept because it shows what goes wrong).** It got its own map from six laps. About 90 % of GAS's pictures and 50 to 75 % of other cars' are recognised in it, which looks like success. But
following cars put those cars **1.27 m** (median) away from where the rear pictures did, only 23 % were within 0.5 m, and there was a shift of 2 m along the
track (151 sightings). Recognised is not the same as placed. A camera that looks back along its own path cannot tell a longer lens from a narrower street, and the
car's own wing hides the near road. So these samples stayed gaps until the second attempt.

**A car's lens must be its own.** Two teams' cars and some others use a slightly longer lens. With the common value their camera height scattered by 0.08-0.14 m in
Austria (others: 0.04 m). With 737 px it scatters by 0.02-0.04 m, and up to 40 % more points are recognised. In Monaco the same change moves the sideways place by only 0.05 m.

The visor camera gives the place of the *camera*, so a turning head does not spoil it. This corrects my earlier decision that a helmet view can never give a position.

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

- **Pass 20, the broadcast's cameras.** The camera follows the feed even where our tables disagree with it; no car was moved. Only the blurred pans are aimed at our cars. The clocks were not shifted by the 0.04 s found. No timing tower and no names, so that nothing covers what is compared. The solving scripts stay outside the repository.
- **Pass 20, tables.** Only Austria was made again with the corrected speed channel; the clocks were not learned again. The two public lap films of Austria were replaced; the earlier ones are kept beside the data (`work/before20`).

| choice | reason |
|---|---|
| trackside film: two of the game's camera sets mixed, chosen from test pictures | neither set alone has a good view everywhere; one camera of "Tv 2" stands inside the ground |
| trackside film: no names above the cars, but the timing tower and the speed box stay | the international feed shows none above the cars |
| `scripts/film_list.py` keeps the entry of a film that is listed and unchanged | a film added later must not relabel the others with its own code commit |
| a car in a spin, in an escape road or with a camera that looks back is placed by its own pictures' motion, and marked `inferred` / `own_motion`, not `measured` | the motion is measured, the place rests on both ends of the stretch; a list per race (`spins` in the session file), not automatic |
| tyres, rear lamps and white lines read in single pictures may hold such a way in place | they are measurements in the pictures like any other; which ones is written in the session files. No car is moved by eye |
| Monaco 1229 to 1252 m counts as "place not known" on every lap (`map_joints`) | the map's line has a kink there that turns cars by up to 57 degrees; costs 1.7 % of the places |
| places carried over from the feed's frame are smoothed where the tie is weak (Austria, about 2270 to 2375 m) | the tie swung by 6 m there without anything measured behind it; elsewhere unchanged |
| film 05 ends at 8070 s | SAI's place is now known until then |
| VER's recording between 767.3 and 779.1 s is taken as 0.2 s late (Austria) | it freezes and later skips ten pictures; measured on the video itself |
| SAI's speeds from 1736 to 1744 s (Austria) come from the pictures, not from the feed | the feed holds 52 m/s for an hour after the car died; written down in `sessions/austria.json` (`speed_dies`) |
| in the films a car that would stand inside the filmed car is left out while one of the two places is unknown | a see-through car in the cockpit tells nothing; tables unchanged |
| fifteen moments picked by consequence for the race (retirement, safety car or red flag, change among the first places), not by how well they are measured | asked for: "most critical"; so some of them show how little is known after a crash |
| ALB's crash is filmed from OCO's car | ALB's own camera looked back |
| Azerbaijan's joints between map pieces are gaps, although that lowers J from 0.519 to 0.458 | places there were up to 6 m wrong; a number that counts them is not better |
| the film of the pile-up (12) ends 4 s after the hit | from there on NOR's place is a guess, and the others would drive through the car for the rest of it |
| clocks of the videos may drift only, although held-out distances get 0.03 m worse | a clock that steps makes a car jump, and it did so exactly at the crash |
| impossible sideways moves are dropped, not smoothed | the place is wrong, not noisy |
| changes between solid and see-through shorter than 0.3 s are not drawn | only for the eye; the tables keep them |
| Baku built from our road with OpenStreetMap's houses, no downloaded circuit | keeps road and places in one frame; a circuit made by others would have to be bent to fit |
| places from the second look kept as `measured`, with half weight | they are recognised pictures at the right height; their larger scatter is in `sigma_m` |
| the first Monaco lap film render of this pass stopped half way | a ghost without a place drifted off the road; fixed first (it now takes the cars' usual line), then filmed again |
| smoother path along the road kept, although it costs Monaco 0.004 of J | the judge hardly sees errors along the road; time with cars in each other halves |
| a car placed by the camera behind is `inferred`, not `measured` | it leans on the other car's place as well |
| distances from the car behind move cars along the road only | sideways the car's own picture is the better witness |
| the model's walls bent, its bends matched, the real road laid on top | scenery is moved to the measurements, never a car |
| matching pictures to the white lines tried and not used | it locks onto kerbs |
| public films use a drawn road, not the one laid from pictures | the pictures are the broadcast's; line and kerb positions are measurements |
| the high view follows the way the car came, not where it points | a spinning car does not turn the camera, and it stays over the road in a hairpin |
| logs kept in the repository, reworded where they quoted private messages | the reasons behind each number are in them; the folder can be left out in one step |
| no licence, no tag, no remote | not decided yet |
| Azerbaijan's clocks learned again, starting from the speed channel | the first ones contradicted the feed; the old file is kept as `clock_wrong_neighbours.json` |
| both circuits filmed again after the last tables | the film must show the committed dataset |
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
| rear-camera pictures of Monaco left as gaps (until pass 17) | 1.27 m median error against following cars |
| backward places count as `measured`, camera `rear`, with 0.3 m added to their error | 0.27 m (Monaco) and 0.35 m (Austria) against following cars, as good as the side pod's; better than assuming the usual line |
| the backward map is laid on the forward one by the other cars' usual line | the only witness that exists all round the lap; a car's own places never enter its own correction |
| Austria's backward places moved back 1.4 m along the road | nothing holds that map along the road; one number from the cars following LEC, confirmed by the other cars' followers |
| Azerbaijan and Austria keep the video clocks they had | learning them again with the new places gave a lower score |
| visor and side-pod pictures used, moved to the car's middle by one number per camera (`map3d/offsets.json`) | following cars confirm them; the side pod carries 0.3 m extra error |
| 6 of the matcher's 9 layers; four videos decoded by the processor | 2 mm difference, same share placed; about 1.4 times as fast |
| own lens for GAS and five others (Monaco), six cars (Austria) | their camera heights showed it |
| Austria merged: mean if within 0.6 m, else the map | best of the variants tried on the same checks |
| old Monaco stretches of five cars redone last, or not at all | gains about 0.05 m only |
| clocks of the videos corrected from cars seeing cars | helps the half of the race it was not learned from |
| the game runs from my own copy with a copy of its settings folder, not from the installation | the installation stays as it is |
| the game is started as an account whose Steam is logged in | it ends without a logged-in Steam |
| names, order and clock are drawn on the finished picture, not by the game | so they come from the tables, too |
| the road in Austria is the game's own | its lines are what the places were measured against, and it looks far better than the one laid from our pictures |
| the steering wheel follows from the driven path, not from the video | it is decoration; nothing is adjusted by eye |
| the film queue of 07:07 was stopped and started again | every film had the steering the wrong way round |
| own copy of Assetto Corsa started, although an earlier brief said not to launch the game | the newer request asked for exactly that; the installation itself was not touched |
| film: gaps drawn see-through, not left out | a car that vanishes confuses more than one that is marked |
| paint method kept as it is, for session 11315 only | it needs a map of white lines that only that circuit has; rewriting it would risk its numbers for nothing |
| safety car and red flag times of Monaco kept in the session file | read from the videos, better than race control's messages |
| height check loosened beside the road, not on it | the road's surface is only known on the road |
| cars in each other are marked, not separated | the table cannot know which of the two is wrong; moving one would be making data up |
| Azerbaijan run in full although its trial scored 0.41 (my bar was 0.5) | the bar was there to save the graphics card, which would now stand idle. The race is labelled as the weaker one |
| Azerbaijan processed next | a third circuit is the honest test of "generic"; its videos are complete |
