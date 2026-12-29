# Sideways position measured from onboard video (Norris, lap 1)

**Result.** For one car on one lap, the sideways position is now **measured**: a value for 722 of the
790 timeline samples (10 Hz) of the lap, typically good to **±0.3 m (1 sigma)** relative to the
nearest painted white line. 202 of those 722 are marked *suspect* and given ±1 m or more. T1 and T9 are
mostly missing.

Labels: **MEASURED** (read off the picture), **INFERRED** (interpolated across a gap of at most 1 s),
**SYNTHETIC** (the previous model's value, from LATERAL.md).

```sh
cd ~/githome/code/f1-ghost-pack
python3 scripts/onboard.py all        # map, track, check, merge, render: about 3 min on 16 cores
python3 scripts/onboard.py calibrate  # optional: refit the camera on two halves of the frames
python3 scripts/onboard.py controls   # optional: the wrong-map tests
```

Needs the earlier pipeline outputs, `scripts/ac_align.py`, the installed game (read only), `ffmpeg`,
5 GB of disk, and the video at `/mnt/data/f1-ghost-pack/video/norris_lap1_austria2026.mp4`.

## Output (under `/mnt/data/f1-ghost-pack/out/11315/`)

| File | Contents |
|---|---|
| `onboard/NOR_lap1_merged.csv` | **the merge**: 10 Hz timeline, `lateral_offset_m`, `lateral_basis` (measured / inferred / synthetic), `sigma_m`, distance to each line, `suspect`, `gap_reason`, and the previous model's value alongside |
| `onboard/NOR_lap1_frames.csv` | every video frame (29.67 per second) with its value or its gap reason |
| `onboard/summary.json`, `onboard_check.json` | counts and test results |
| `render/onboard_lap1_measured.png` | the lap, measured against the previous model |
| `render/onboard_lap1_MEASURED_vs_model.mp4` | footage with the fitted lines drawn on, above a plan view with both cars. The plan is compressed about 2:1 across the road |

`lateral_offset_m` is the car's centre, positive to the left of the timeline's feed line. **For placing
the car, prefer `to_left_line_m` / `to_right_line_m`.** The feed line wanders across the road and the
game map is only aligned to it to about 1 m, so the offset carries that extra error; the distances do not.

## Method

1. **Footage.** The camera is fixed to the car, looking forward. White lines are visible on one or both
   sides most of the time. The only overlays are the F1 TV logos and a player button.
2. **Map.** The game's Red Bull Ring contains the painted lines as 3-D shapes. I put both track edges
   and the pit-entry line into the timeline's frame.
3. **Clock.** Video time = timeline time + 13.25 s, from matching the picture's left-right swing to the track's
   bends. In corners, where the paint can test it, the best extra shift was within 8 m wherever it was clear, except T9 (12 m).
4. **Camera.** Focal length 926 px, height 1.04 m, tilt 20.4 degrees, almost no lens distortion, fitted
   on frames showing both lines.
5. **Each frame.** Find where asphalt turns white near the predicted lines, and solve for position,
   heading and small pitch and roll changes. Several starting guesses are kept per frame.
6. **The sequence.** Choose the chain of guesses that explains the most paint while moving as its own
   heading says it should. Frames that fit no chain are gaps.

Assumed, not measured: the game's 2016-era lines match 2026's; the camera sits 0.11 m left of the car's
centre (from the front tyres, about ±0.05 m).

## Counts

| Frames from the grid to the end of the clip | 2496 |
|---|---|
| Position accepted | 2131 (85 %) |
| Gap: no line could be fitted | 115 |
| Gap: fits existed but contradicted the car's motion | 250 |

| Samples of lap 1 at 10 Hz | 790 |
|---|---|
| Measured (of which suspect) | 722 (202) |
| Inferred | 35 |
| Synthetic, no measurement | 33 |
| Lines seen: both / left only / right only / a few points | 325 / 191 / 199 / 7 |

Long gaps: T1 (t 6.1-7.0 and 7.6-8.8 s; other cars hide the lines, and the car turns sharply) and T9
(t 66.6-67.5 s; the pit-entry line crosses the road there and the map does not fit the picture).

## Could it be wrong? What I tried

| Test | Result |
|---|---|
| **Reading the lines by hand** on 12 random frames, written down before comparing | 11 comparisons, median difference **0.15 m**. All 8 nearest-line readings within 0.4 m. Three far lines (7-11 m) differ by 0.4, 0.7 and 1.6 m. 7 readings fell in gaps |
| **Left line alone against right line alone** (762 frames) | median difference 0.23 m, 90 % within 0.70 m, max 2.0 m. 82 % within 1 stated sigma and 96 % within 2 |
| **Width of the car ahead**, never used in fitting (rule: at most 1.90 m) | 1.85, 1.91, 1.97 m within 12 m. Farther: 2.02 to 2.25 m, too wide |
| **Camera refitted on separate halves** | height 1.044 and 1.048 m |
| **Sideways movement against heading**, over 0.5 s | median difference 0.35 m, 90 % within 1.1 m, worst 4.5 m. **Fails in places**: this creates the *suspect* flag |
| **Position on the grid** | along the track: 2 m from the game's sixth slot. Sideways: **0.9 m** from it. Not explained |
| **Wrong map on purpose** (mirrored picture; map moved 700 or 1500 m) | frames accepted fall from 186 of 208 to 79-143, and the total score to 68, 67 and 38 % of the true one. **Only a partial pass**: the road is about 11.35 m wide nearly everywhere, so a good fit does not prove the right place |
| **Texture speed against telemetry speed** | **inconclusive**; the matching followed the search limits. Not used, and the script was not kept |

The hand check found real errors. A first version followed the wrong edge at the T7 exit (1.9 m off, on the
paint/gravel boundary) and at T9 (pit-entry line taken for the track edge). I corrected the rules using a first set of
readings (T7 is now right; T9 is now mostly a gap), then drew the 12 new frames above and changed nothing afterwards. My very first hand readings, off
half-size pictures, were up to 20 px wrong and were thrown away.

In the *suspect* stretches the 5 available hand readings agree with the tracker (within 0.4 m). The flag
may mostly reflect along-track error, but five readings do not prove that.

## What it contradicts

- **The previous model's start.** It put Norris in the left grid column, 0.6 m left of the feed line, with Verstappen on his
  right into T1. He was in the **right** column, 5.6 m right of the feed line, with Verstappen on his
  **left**. The likely cause is that the timeline's first position is 0.2 s after its zero, when the car had
  already rolled 13 m towards the next slot, which is in the other column. Other cars may be affected; not checked.
- **"Stay on the feed line" as a default.** Over clean samples the car was a median 1.9 m from it, 4.9 m at the
  90th percentile.
- **The timeline's start/finish line.** In the footage the car crosses the chequered line at about 89.5 s of
  video. Lights-out (about 10.95 s) plus the official 78.958 s lap gives 89.9 s, which roughly agrees. The timeline starts
  lap 2 about 2.7 s and 215 m later. Lap *durations* are unaffected, so the earlier lap-time test could not
  see this. I have not changed the timeline.

## What it is not good for

- **Wheel-on-the-line questions** (track limits, contact). The error is larger than a tyre.
- **Position along the track.** That still comes from the feed, with errors of 10 m or more in places.
- **T1 and T9**, or anything in a *suspect* stretch closer than about 2 m.
- **Distances to other cars.** Nothing here measures them.
- **Any other car, lap or camera** without new footage and a new calibration.
- **Exact 2026 track edges.** Where paint has moved since the game's model, distance to the line that was seen
  is right, and distance to the other line is not.
