# Sideways position: what is real, what is not, and what I built

**Conclusion.** No source I could reach contains the real sideways position of these cars. The
OpenF1 coordinates are a single line for everyone, in every season tested. But the data does show
**when** two cars were alongside, and journalists recorded **which side** for some of the best
moments. I built a model on those two facts. **The sideways distances in it are synthetic.**

If you want real sideways positions, the realistic route is video of specific battles (route 8).

**Update:** route 8 has since been carried out for Norris on lap 1; see [ONBOARD.md](ONBOARD.md). It measured
the position to about ±0.3 m and showed that the model below had Norris in the wrong grid column.

Labels used throughout:

- **MEASURED**: read from a sensor feed or official record.
- **REPORTED**: a person who watched it said so.
- **INFERRED**: follows from measurements plus stated reasoning.
- **SYNTHETIC**: chosen by me so that it looks and fits right.

Numbers come from `scripts/lateral_evidence.py` or `scripts/run.py lateral` unless a source is given.

## 1. Is the feed really one line? Yes (MEASURED)

The FastF1 maintainer says "There is only one line on which the car always is"
([#309](https://github.com/theOehrly/Fast-F1/discussions/309)), that it "tends to approximately
follow the ideal racing line" ([#116](https://github.com/theOehrly/Fast-F1/discussions/116)), and
that the coordinates "aren't real coordinates like GPS"
([#564](https://github.com/theOehrly/Fast-F1/discussions/564)). Tested against our data:

| Test | Result | If sideways data existed |
|---|---|---|
| Main straight, all 22 cars | 0.034 m RMS from one straight line; rounding alone gives 0.029 m | metres |
| Start grid | all 22 cars within +0.01 to +0.10 m | two columns, 7.5 m apart in the game's track model |
| Pit lane beside the boxes | 0.036 m RMS from one straight line | boxes offset from the lane |
| Height | depends on distance only (0.029 m spread) | camber would show |
| 2023, 2024, 2025 Austrian GP | the same line, median 0.04 m | |

The claims hold, for this circuit at least.

## 2. Every route considered

| # | Route | Would give | Verdict |
|---|---|---|---|
| 1 | OpenF1 / FastF1 x, y, z | nothing sideways | ruled out, measured |
| 2 | Older seasons | nothing sideways | ruled out, measured |
| 3 | Published "F1 racelines" | the same line again | ruled out, measured |
| 4 | F1 live-timing archive | probably the same line | login needed; low value |
| 5 | Speed, throttle, brake traces | too noisy | ruled out, measured |
| 6 | **Gaps between cars** | when they were alongside | **used** (INFERRED) |
| 7 | **Officials and press** | which side; off-track moments | **used** (MEASURED / REPORTED) |
| 8 | **Video of the race** | real positions, per battle | **best next step**; needs you |
| 9 | Team / F1 GPS | real positions, all cars | the ideal; no public route found |
| 10 | Your own trackside camera | real positions, one corner | future races only |
| 11 | Game AI racing in AC | plausible racing, not this race | possible complement |
| 12 | Random "natural" variation | nothing real | rejected on principle |

**1-2. The feed.** See section 1.

**3. Published racelines.** [arXiv 2603.07126](https://arxiv.org/html/2603.07126v2) describes this
feed as "global planar GPS position measurements" and calls its reconstruction ground truth. Its
published Spielberg line, averaged from 15 laps of one driver, matches our feed line to a **median
0.04 m** (p95 0.15 m). It is the same normalised line, not a driver's line. I found no check of
this in the paper. Treat any dataset derived from FastF1 the same way.

**4. Live-timing archive.** `livetiming.formula1.com/static/2026/Index.json` returned HTTP 401; I
did not go further. *Dependency:* an F1 account or subscription. *Unlocks:* probably nothing here,
since FastF1's maintainer is describing data from F1's own timing service. I would not pay for it
for this purpose. *Not verified:* the raw 2026 feed itself.

**5. Speed traces.** The idea: a wider line is longer, so integrated speed should show it. Driving
3 m wider adds 4.7 m in a 90-degree corner. Lap-to-lap scatter of the integrated distance is
**6.6 to 14.0 m per sector** (1133 laps). The signal is below the noise, and one length could not
give a line's shape anyway. Throttle, brake and gear do not record position; I did not test
them separately.

**6. Gaps between cars (used).** All cars share the same sample times, so timing jitter largely
cancels between two cars:

| | Median scatter | p95 |
|---|---|---|
| One car's position | 1.38 m | 6.03 m |
| Gap between two cars | **0.32 m** | **2.37 m** |

That is smaller than a car. Two cars at the same place on one line must really have been side by
side. Checks on the detector:

- **OpenF1's overtakes list:** 77 of our 93 same-lap passes after the first 30 s are in it. With
  that list shifted in time, 0 to 3 match. (I do not know how OpenF1 computes the list.)
- **Press:** all 11 moves with a reported side were detected; with laps shifted by 1 to 3, none
  were. For three of them I took the lap from context, and one differs by a lap (30 v 31), so 7 of
  the 11 are fully independent.
- **Stewards:** both "forcing another driver off" incidents (BOR/GAS T5, HAM/VER T6) show the gap
  closing to about 0 m.

It cannot say which side, or how far apart.

**7. Officials and press (used).**
- *Track-limits deletions* (17 usable): a real record of a car off the track at a given turn and
  lap. All 17 match our timing (official time a median 1.4 s later). The exact place is assumed to
  be the corner exit.
- *Press and drivers:* 11 sides, with quotes and sources, in `data/observed_sides_11315.csv`.
  Example: VER inside HAM at T3 on lap 11, then "With the Red Bull on the outside, Hamilton
  claimed the apex" at T6 ([TSN](https://www.tsn.ca/motorsports/article/hamilton-on-verstappen-austrian-gp-battle-you-dont-go-around-the-outside-of-a-champion-n1-49173987/)).
  Others: [Total Motorsport](https://www.total-motorsport.com/live-2026-f1-austrian-grand-prix/),
  [PlanetF1](https://www.planetf1.com/news/2026-austrian-grand-prix-report),
  [Motorsport.com](https://www.motorsport.com/f1/news/f1-austrian-gp-race-report-/10834500/) (one
  row, which I could not re-check directly).

**8. Video (recommended next).** The white lines are visible, and their distance apart is known, so
a car's place between them can be read off a frame.
- *Needs:* F1 TV or another broadcaster. Prices I found conflict and vary by country: about
  EUR 11.90/month for Pro and 17.99 for Premium
  ([Autoblog.nl](https://www.autoblog.nl/nieuws/f1-kijken-in-2026-dit-zijn-de-prijzen-van-viaplay-en-f1-tv-7217622));
  in the US it is now sold through Apple TV
  ([ThePricer](https://www.thepricer.org/how-much-does-f1-tv-cost/)). F1 also has an official clip
  of [this exact battle](https://www.formula1.com/en/video/2026-austrian-grand-prix-hamilton-and-verstappen-go-wheel-to-wheel.1869249033753856129);
  I did not check whether it is viewable where you are.
- *Constraint:* the [F1 TV terms](https://www.formula1.com/en/information/f1-tv-subscription-terms.384sQqjslhQ2Rhm1LdKgfD)
  forbid copying or recording (c), bypassing copy protection (i) and data mining (k). So automated
  extraction from F1 TV needs F1's permission. Watching and noting "inside / outside" by hand
  looks different to me, but that is my reading, not legal advice.
- *By hand:* replaces guessed sides with observed ones. The file format already exists: add a row
  to the CSV and re-run. Small job per battle. Accuracy: the side, not metres.
- *Automated:* a substantial computer-vision project. My estimate is 0.5 to 1 m in good shots,
  **unverified**. The closest project I found measures car-to-car distance from aerial F1 clips
  with a 2.52 m mean error ([f1-battle-vision](https://github.com/dividedjoy/f1-battle-vision)).
  It would cover only what the camera showed.

**9. Team / F1 GPS.** Cars do carry precise positioning: Mercedes' was described as accurate to
centimetres ([Computer Weekly](https://www.computerweekly.com/photostory/450430274/How-data-analytics-helped-Lewis-Hamilton-win-the-F1-drivers-championship/6/Gathering-data-from-Lewis-Hamiltons-F1-car-during-a-pit-stop)).
*Dependency:* a data agreement with F1 or a team. I found no public offer or price. *Unlocks:*
everything. An email asking F1 costs nothing; I would expect a no.

**10. Your own camera.** A fixed camera on one corner, calibrated on kerbs of known position.
*Dependency:* a race ticket, a camera, and the circuit's filming rules (not checked). *Unlocks:*
real lines for one corner at a future race; nothing for this one.

**11. Game AI.** CSP documents `physics.setAISplineOffset` and similar calls (see `AC_SIDE.md`).
AI cars could follow the measured gaps loosely and find their own way past each other. It would
look natural but stop being this race. Needs in-game work; nothing verified.

**12. Random variation.** Adding scatter so the cars look less robotic would be easy and would
look better. It would also be indistinguishable from data, so I left it out.

## 3. What I built: routes 6 + 7

| Part | Basis |
|---|---|
| Position along the track | MEASURED |
| That two cars were alongside, and when | INFERRED from the gap, and only used if something else agrees |
| Which side: 13 episodes | REPORTED |
| Which side: 10 episodes at the start | INFERRED from grid order and the game's grid slots |
| Which side: **199 episodes** | **GUESSED**: attacker takes the inside of the next corner |
| Off-track moments: 17 | MEASURED that it happened; place and size SYNTHETIC |
| Distance between cars (2.5 m centre to centre), 2 s to move across | SYNTHETIC |
| Track edges | From the game's Red Bull Ring; a satellite-derived set ([TUM](https://github.com/TUMFTM/racetrack-database)) differs by a median 1.1 m |

Car width is the 2026 maximum of 1.9 m ([FIA](https://fia.com/node/51855)). Car length, 5.4 m, is my
assumption; I found no published figure.

**The guessed sides are weak.** "Attacker takes the inside" is right for only **6 of the 11**
reported moves. It got T3 right every time (4 of 4) and T6 mostly wrong (1 of 4). For any
battle marked as guessed, the side is close to a coin toss.

**Results**
- 297 episodes detected, 222 used (98 of them backmarkers being lapped, confirmed only by lap
  count). The other 75 are left out; 62 of those are in the first laps, where the pack is dense.
- In the episodes used, time with two cars in the same space falls from **670.9 to 6.1 s** (summed
  over pairs). This shows the model is consistent, **not that it is accurate**.
- **351 s of overlap remains** where the evidence was too weak. Cars will still clip through each
  other there, mostly on lap 1.
- Cars have a modelled offset for 2.9 % of car-time. Otherwise they stay on the feed's line.
- A few moves are too abrupt (up to 18 m/s sideways), mainly at T1 on lap 1 and at pit exit.

**Output**
- `out/11315/render/lap11_lateral_SYNTHETIC.mp4`: VER v HAM, to scale. The title says the sideways
  positions are synthetic; each car's outline shows where its side came from.
- `out/11315/lateral/<ACR>.csv`: 10 Hz, with an `offset_basis` label on every row.
- `out/11315/lateral/episodes.json`: every episode, its evidence, and whether it was used.

## 4. Recommendation

**Use this model now, and replace guesses with observed sides, battle by battle, from video.**

- It keeps what is real (who, where, when) and marks what is not, down to each row.
- It improves without new code: each side you note replaces a guess.
- The best battles for a "race alongside" experience are the ones reporters describe, so the
  reported sides already cover the highlights.

Trade-offs: cars not fighting still share one line; there are no real braking or corner lines; and
most sides are guesses until someone watches them.

If you need true positions in metres, only routes 8 (automated, with permission), 9 and 10 can
give them.

## 5. Not verified

- The true side or distance for any episode, beyond the 11 reported sides.
- Anything in the game. Nothing was launched or changed there.
- Any other circuit or race. The model needs track edges and corner numbers for each.
- What video can achieve in practice; I did not process any.

## Reproduce

```sh
cd ~/githome/code/f1-ghost-pack
python3 scripts/ac_align.py            # once: game frame transform, read-only
python3 scripts/lateral_evidence.py    # sections 1-2; also downloads the corner numbers
python3 scripts/run.py lateral         # the model and its checks
python3 scripts/run.py battle          # the video
python3 -m unittest discover -s tests
```
