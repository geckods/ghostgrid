# Can several videos and public track data make the sideways position better?

**Update:** the open questions here (Turn 3, T1/T9, calibration) are answered in [RACE_POSITIONS.md](RACE_POSITIONS.md), which covers
all 22 cars for the whole race.

Race: Austria 2026, session 11315. Car of interest: NOR, lap 1. This builds on `ONBOARD.md`, whose method is unchanged.

Every number carries its basis. **Measured**: read from pictures or files here. **Inferred**: computed from measured
numbers plus a named assumption. **Synthetic**: from a model, not from this race.

## Answer

| question | answer |
|---|---|
| Can car B's camera check car A? | **Yes.** 27 pictures: half agree within 0.27 m, 90 % within 0.62 m, worst 0.65 m (measured) |
| Can it improve car A? | **A little.** It fills holes: 11 samples (1.1 s) of NOR's lap 1 at T1. It does not sharpen the rest |
| Does a better track map help? | **No, not with what I found.** A 2022 aerial photo made the result worse, 0.244 to 0.302 m (measured) |
| Do several cars' videos improve the map? | **For four of five cars, yes; for NOR, no** (0.255 to 0.258 m, measured) |

**What I picked:** the other car's camera, as a check and to fill holes, plus NOR's own full-quality channel as a second run.
**Why:** it is the only source whose errors are independent of NOR's own video, and it passed a test it could have failed.

(Picture: `<data>/out/11315/render/multi_check.png`, not in the repository.)

## What changed for NOR's lap 1

New table: `out/11315/onboard/NOR_lap1_multi.csv`. The finished table is left as it was.

| samples, of 790 | finished result | with the other sources |
|---|---|---|
| measured | 722 | 734 |
| inferred | 35 | 34 |
| synthetic | 33 | 22 |

- HAD's camera gives 6 measured and 5 inferred samples, t 6.1-7.0 s and 7.6 s. NOR's own channel gives 6 more.
- Still synthetic: t 7.7-8.8 s (T1; one filled sample inside was rejected as a lone reading) and t 66.6-67.5 s (T9).
- New columns: `sources`, and the difference between the two runs on NOR's camera (`repeat_offset_diff_m`, `repeat_line_diff_m`).

**A fault found in the finished result.** At Turn 3 (called T4 in an earlier version), t 22.0-22.8 s, the two runs on NOR's camera differ by up to 1.3 m, while the
finished table claims 0.32-0.38 m for t 22.2-22.6 s. Reading the paint by hand did not settle it: NOR was between 4.6 and 5.9 m
from the right line at t 22.3 s (measured). The new table widens sigma and marks these samples suspect.

## How the check works

1. All channels carry the same timecode, but the cameras lag differently: the start lights go out up to 0.34 s apart (measured,
   +-1 frame). At 80 m/s that is 27 m (inferred). Each channel is therefore timed from its own start lights.
2. Car B is placed from the white lines in its own picture, with `ONBOARD.md`'s method and its own camera height and angles.
3. The outer edges of car A's rear tyres are read by hand in B's picture and projected onto the road.
4. That is compared with where A's own video puts A at that instant.

I read the tyres before comparing them with any position. Two doubtful identities are marked `NOR?` in
`data/cross_car_readings.csv` and left out.

| test | result (measured) |
|---|---|
| VER seen by NOR, 13 pictures | median difference 0.31 m, bias +0.24 m |
| NOR seen by HAD, 14 pictures | median difference 0.26 m, bias -0.20 m |
| Control: A's position taken 1 or 2 s too early or late | median 0.45 to 1.12 m, worst 2.5 to 4.5 m |
| Width of the seen car (rule: at most 1.90 m) | median 1.86 m, range 1.61 to 1.98 m, 34 pictures |
| NOR's own channel against the finished result | median 0.06 m, 90 % within 0.22 m, 681 samples |
| Clock: best time shift between those two | 0.00 s, in steps of 0.02 s |

- Each difference holds both cars' errors. If they are equal and independent, one car is off by about 0.19 m (inferred).
  This supports the 0.28 m median sigma in `ONBOARD.md`.
- Both cars use the same track map, so a map error they share would not show.
- The last two rows use one camera twice. They show repeatability, not truth.
- With only every fourth picture tracked, the 27 differences are: median 0.29, 90 % 0.47, worst 0.65 m.

**Limit:** B must follow A closely, and that hardly happens. Among the nine other cars checked in the feed, up to about lap 45,
none was 3-20 m behind NOR for more than 4 s in any one lap after lap 1.

## Routes considered

Times are computing time on this machine. A car-lap also takes 3 GB of disk.

| route | needs | accuracy | cost | verdict |
|---|---|---|---|---|
| B's camera checks and fills A | both videos, cars within about 20 m | 0.27 m median difference (measured) | about 1 min tracking per car-lap, plus hand readings | **used** |
| NOR's own 50 fps channel | that file | repeats to 0.06 m (measured) | about 2 min | **used** as second run |
| Map corrected from other cars | 5 cars, 2 laps each | NOR 0.255 to 0.258 m; others 0.06-0.11 m better (measured) | about 15 min | rejected for NOR |
| Map corrected from an aerial photo | basemap.at tiles | 0.244 to 0.302 m, worse (measured) | about 10 min | rejected |
| Road crown from the game's mesh | game files | 0.255 to 0.299 m, worse (measured) | 1 min | rejected |
| TUM track database | on disk | differs from the game by 1.1 m median (measured, earlier pass) | none | rejected |
| Timecode alone as clock | any channel | up to 0.34 s off (measured) | none | rejected |
| Distance to the car ahead | B's picture | about 0.2 m at 8 m, 0.7 m at 15 m (inferred, 3 px reading error) | hand readings | promising, along the track only |

### Why each was dropped

**Map from other cars.** Fitting only the left or only the right line gives two positions. Their disagreement does repeat between
cars at the same place: correlation 0.52 to 0.64, against -0.12 to 0.22 when shifted by 70 m. So part of the error belongs to the
place. Learned from the other cars and removed, it changes the median disagreement as follows (measured):

| car | before | after | 90 % range of the change |
|---|---|---|---|
| NOR | 0.255 | 0.258 | -0.08 to +0.10 |
| VER | 0.325 | 0.234 | -0.15 to -0.02 |
| HAD | 0.304 | 0.217 | -0.15 to -0.02 |
| ANT | 0.302 | 0.196 | -0.16 to -0.02 |
| BOR | 0.216 | 0.157 | -0.10 to -0.02 |

It is worth using for a study of all cars. For NOR it changes nothing, and applying it anyway would be choosing by hope. I do not
know the cause: neither line positions from the photo nor road crown predict it (correlation 0.05 and about 0).

**Aerial photo.** [basemap.at](https://basemap.at/en), about 0.2 m per pixel, free to use with attribution (CC-BY 4.0 according to
its site). "2022" is printed in the picture, so it shows paint four years older than the race.
- For: the painted lines are clear. The game's road width agrees to 0.09 m median, 90 % within 0.30 m, after taking off a
  constant 0.25 m that I put down to blur (inferred).
- Against: the photo puts both lines up to 2.2 m from the game's, mostly on the main straight and into T1. Moving the map there
  gave worse agreement on the same 934 pictures and did not place more of them (84.6 to 84.7 % on lap 1, 87.6 to 87.1 % on lap 32).
- A shift shared by both lines hardly matters anyway: the car moves with them, and its distance to the lines stays the same.

**The holes at T1 and T9 are not explained.** They appear with both maps, and on a clean lap too: T1 places 50 % of pictures on
lap 1 and 70 % on lap 32, T9 46 % and 60 % (measured, five cars). Traffic is at most part of the reason.

## What would be needed for better than 0.2 m

None of this is available here. The accuracies are my estimates, not measurements.

- **A lens and mounting calibration of the onboard camera.** A height error of 3 cm at a line 8 m away already moves the result by
  0.23 m (inferred from the 1.04 m camera height). This is the most useful missing piece.
- **A 2026 survey of the painted lines with heights**, good to 2-3 cm.
- **The teams' or FIA's own positioning data**, which is not public.
- **A rear-facing or helicopter view with time**, to see NOR when nobody follows.

## Not done

- PIA, RUS, LEC, HAM and the other later channels were not on disk yet. PIA runs just ahead of NOR for much of lap 1, so NOR's camera
  could check PIA over a longer stretch once that file exists.
- Tyre edges are read by hand. An automatic detector would allow hundreds of comparisons instead of 27.
- The camera delay was measured only at the start. Whether it stays constant over the race is not tested.
- The camera's sideways mounting (0.11 m) was measured on NOR's car only and assumed for the others.

## Reproduce

```
python3 scripts/multi.py lights | extract | track      # one at a time; needs the channels, about 30 GB and 20 min
python3 scripts/multi.py all                            # cross, errors, photo, photomap, merge, plot
python3 -m unittest discover -s tests
```

Code: `ghostgrid/channels.py`, `cross.py`, `refine_map.py`, `ortho.py`, `road_shape.py`, `multi_merge.py`, `multi_plot.py`.
`photo` downloads about 1 MB of map tiles once and sends only tile numbers.
