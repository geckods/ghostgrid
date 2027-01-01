# ghostgrid: where every car was, metre by metre

Public timing data says how far along the lap a Formula 1 car is, but not where it is **across** the road. This project measures that
from the cars' own onboard cameras: for all 22 cars, over a whole race, ten times a second. The result is a table per car that can be
replayed, for example as a film in Assetto Corsa.

- **Measured, not guessed.** Every sample is marked `measured`, `inferred` or `gap`, and every gap has a reason. Nothing is filled in to look complete.
- **Checked by other cars.** The car behind sees the car in front. Comparing the two is a check that the method itself does not use for the place across the road.
- **Any circuit.** Facts about a race are in one file (`sessions/<name>.json`); the code names no circuit.

## Films

Two clips, drawn in Assetto Corsa from the tables in `dataset/`. The game moves nothing: each picture is one row of the replay,
and a car whose place is not known at that moment is drawn see-through rather than guessed.

Verstappen dives past Hamilton at turn three, Hamilton comes back, Verstappen passes for good — Austria 2026, 42 s:

https://github.com/user-attachments/assets/168e2362-979f-4763-a6ca-6a4a7e17ee3c

The same fight as F1 cut it: their highlights of this race, from 2:49 (lap 22):

[![Race Highlights | 2026 Austrian Grand Prix](https://img.youtube.com/vi/usP9O0zFVaA/maxresdefault.jpg)](https://youtu.be/usP9O0zFVaA?t=169)

The first lap of the same race, shot on the cameras of the official broadcast — 15 shots, our cuts landing on the same picture as
the feed's, with each camera's place, direction and zoom solved from the broadcast's own pictures — 90 s:

https://github.com/user-attachments/assets/0b47f969-0ab9-4b55-9295-3d1b98dd53f7

The same lap as F1 cut it: every opening lap of the 2026 season, Austria at 22:26:

[![Every Opening Lap Of The 2026 F1 Season](https://img.youtube.com/vi/ibQvoJZsPYo/maxresdefault.jpg)](https://youtu.be/ibQvoJZsPYo?t=1346)

Two more films, drawn straight from the tables in `dataset/`, no game and no renderer between the numbers and the picture: every
dot is a row, and each film labels what is measured, what is inferred and what is arranged.

**Every lap of the race, started at the same moment.** 1,140 dots, one per lap of Austria 2026, leave the line together on
the road drawn to scale; on the straights they stretch out, in the slow corners they bunch up, and when the quickest lap
reaches the line time stops and they fall onto a chart of lap times. The crowd is the place across the road: it is what
this dataset has and timing data has not — 49 s:

https://github.com/user-attachments/assets/bc1c6e6d-d7da-43d8-b162-544f69a91694

[![the quickest lap and where it sits against the rest](docs/figures/austria_2026_every_lap_at_once_chart.png)]
(docs/figures/austria_2026_every_lap_at_once_chart.png)

**Every pass of the race, seen from the car being passed.** The passed car is held still in the middle, drawn to scale, so
what is left to look at is how far to the side the other car went by. All 156 passes of the race arrive from behind and
part: the dark space in the middle was not drawn by anyone — 40 s:

https://github.com/user-attachments/assets/80076d0a-6d7b-4227-9f28-a52655572c75

[![the gap in the middle is not drawn](docs/figures/austria_2026_every_pass_the_gap.png)]
(docs/figures/austria_2026_every_pass_the_gap.png)

All four clips are under 10 MB each so that GitHub can serve them as players; the two from the game are 720p at 30 pictures a
second. The rest of the films are not in this repository: the ones from the game, with the tables and the commit each was made
from, are in [docs/log/FILMS.md](docs/log/FILMS.md).

## Results

| race (2026) | measured | inferred | gap | checks by other cars | median difference | within 0.5 m | score J |
|---|---|---|---|---|---|---|---|
| Austria | 91.2 % | 4.0 % | 4.7 % | 22,560 | 0.25 m | 73 % | 0.702 |
| Monaco | 63.9 % | 4.4 % | 31.7 % | 13,868 | 0.21 m | 79 % | 0.710 |
| Azerbaijan | 45.3 % | 24.1 % | 30.6 % | 4,324 | 0.28 m | 70 % | 0.484 |

The first three columns are shares of all samples, rounded to one decimal, so they may add up to 99.9 %. Monaco's include 39 minutes of red flag that were not processed; J leaves them out.
A *difference* holds the errors of both sides: the place from the car's own camera, and the reading of that car in the picture of the one behind.
**J** = share of car-time with a place × share of checks within 0.5 m. Azerbaijan is clearly the weakest of the three.

## Pictures

Lap 22 in motion - the Verstappen-Hamilton fight, 46 seconds, the field on the circuit above and their places
across the road below: [austria_lap22_fight.mp4](https://github.com/user-attachments/assets/902fdac6-5f99-40bb-8ae7-b5847fe7f32f)
(`scripts/lap_across_the_road.py --shape motion --lap 22 --t-from 1553 --t-to 1599 --line <sessions centerline.json>`).


[![one corner, every lap: Austria 2026, turn 3](docs/figures/austria_2026_turn3_every_lap.png)]
(docs/figures/austria_2026_turn3_every_lap.png)

One corner - the turn whose apex is at 1,158 m, the one where Verstappen went by - through the whole race:
1,312 car-laps in their drivers' colours, the bold line each driver's middle, and below it where every car
was at the apex, lap by lap. `--shape corner --apex 1158` draws it.

[![where the field drives, the Austrian Grand Prix 2026](docs/figures/austria_2026_where_the_field_drives.png)]
(docs/figures/austria_2026_where_the_field_drives.png)

Where the field drives: every car, every lap of Austria, 902,240 samples, counted in 4 m of road by 0.3 m across it.

[![one lap on the circuit, lap 22 of Austria](docs/figures/austria_2026_lap22_on_the_circuit.png)]
(docs/figures/austria_2026_lap22_on_the_circuit.png)

One lap, one line per car, with the three places where Verstappen and Hamilton changed order.

[![where every car was across the road, lap 22](docs/figures/austria_2026_lap22_across_the_road.png)]
(docs/figures/austria_2026_lap22_across_the_road.png)

The same lap with the road's two white lines behind it, so the sideways numbers can be read off an axis.
`python3 scripts/lap_across_the_road.py --shape heat --line <sessions centreline.json>` and the same with
`--shape circuit` or `--shape strip` draws all three from the tables.

## The tables

`dataset/<race>/<CAR>.csv.xz`, 10 samples a second. [dataset/README.md](dataset/README.md) explains every column.

A version is a git tag, and the release it points at carries the numbers above and what moved since the last one;
[dataset/README.md](dataset/README.md#versions) has the list, and [CITATION.cff](CITATION.cff) is how to cite a version.

```python
import lzma, csv
with lzma.open("dataset/monaco_2026_race_pointmap/HAM.csv.xz", "rt") as f:
    rows = [r for r in csv.DictReader(f) if r["basis"] == "measured"]
print(rows[0]["t_s"], rows[0]["dist_m"], rows[0]["lateral_offset_m"], rows[0]["sigma_m"])
```

## How it works

1. **A picture map of the street.** One lap each of a few cars gives several thousand pictures. Points that can be recognised again (walls, signs,
   houses, paint) and all camera places are solved together, with distances from the speed channel for scale.
2. **Every picture placed in it.** Each video picture of each car is recognised in the map. That gives the camera's place and direction, and from it the car's.
3. **Cameras that look back** get a map of their own, which is laid on the first one.
4. **Clocks.** A video's clock drifts against the timing feed by hundredths of a second, which is metres at speed. The drift is learned from cars
   seeing cars, the speed channel and official lap times.
5. **Along the road** pictures and speed channel are joined into one smooth path. A car that spins or leaves the road is followed through its own pictures.
6. **Checks.** A general vehicle detector finds the car in front in every picture; its place is compared with that car's own table.

In Austria a second method is merged in: the white lines, compared with a map of them.
The long version, with everything that did not work, is the working log in [docs/log](docs/log).

## Run it

Python 3.10 or newer with numpy, scipy, Pillow and matplotlib; `ffmpeg`; a C compiler. The picture map needs an NVIDIA card with PyTorch and torchvision.
**The videos are not included** and cannot be downloaded with this code: a session expects a folder with one onboard video per car, `<CAR>.mp4`.

```sh
cp local.example.json local.json          # where data, films and the game are on your machine; without it everything goes to work/
python3 -m unittest discover -s tests     # needs no data and no network

python3 scripts/run.py all                                                    # timing data only (OpenF1): centre line, timeline, checks, picture

python3 scripts/session.py new <name> <session key> <folder with the videos>  # a new race
python3 scripts/session.py lights <name>                                      # when the start lights go out in every video
python3 scripts/session.py check <name>                                       # what is missing, and the command that makes it
python3 scripts/street.py map|track|grid|watch <name>                         # graphics card, hours
python3 scripts/street_bank.py <name>                                         # tables, checks, score
```

`session.py check` leads through the rest. A race takes roughly a night on one graphics card. The commands for the backward cameras and for
single moments are in [docs/log/RACE_POSITIONS.md](docs/log/RACE_POSITIONS.md).

### Making the films

`scripts/scene.py` puts the cars into the model of a circuit, `scripts/ac_film.py` writes them as a replay of Assetto Corsa and films it. You need your own copy of the game.
The game moves nothing: a replay is a list of places. Against our tables the cars in the films are off by less than 5 mm. A car drawn see-through is one whose place is not known at that moment.
`scripts/draw_road.py` replaces the road surface, which is laid from the onboard pictures, by a drawing of it; `scripts/demo_films.sh` makes films that hold no broadcast picture.
`web/` holds an older viewer with three.js.

**Not real in the films:** the car model (a 2015 Ferrari of the game in plain team colours), steering, gears, hands, light and weather.

## Limits

- **Wheel-to-wheel contact is out of reach.** Side by side, two cars agree to about 0.3 m (median). Cars overlap in the tables for 17 s (Austria), 25 s (Azerbaijan) and
  39 s (Monaco) of the race. They are marked in the column `conflict`, not pushed apart.
- **`sigma_m` is the method's own estimate**, not a guarantee. The checks in `score.json` are the better guide.
- **Gaps are mostly pictures that do not show the road**: helmet cameras, graphics, replays. No better method would fill those.
- **Monaco's tunnel** is about twice as uncertain as the rest of the lap.
- **Azerbaijan's map** came out in pieces that had to be joined; the joints are gaps.
- **Pit lane in Austria:** only the white-line method has places there, about two thirds of the time. They are not part of the checks.

## What is where

| | |
|---|---|
| `dataset/` | the tables, with `manifest.json` (shares per car, the version and the commit) and `score.json` (all checks) |
| `sessions/` | facts of each race: cars, spans, laps for the map, lenses |
| `data/` | small measured inputs: readings by hand, white-line corrections, the list of filmed moments |
| `ghostgrid/`, `scripts/` | the code, and the commands that run it |
| `ac_app/` | the small app that films inside Assetto Corsa |
| `tests/` | tests that need neither data nor network |
| `docs/log/` | the working log: every pass, what was tried, what failed, all decisions |

## Sources and credits

- Timing data: [OpenF1](https://openf1.org), an unofficial project under CC BY-NC-SA 4.0. The tables use its positions, speeds and lap times.
- Buildings, trees and coast in the Baku model: © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors, ODbL. A film that shows them has to say so.
- Outlines of circuits: [MultiViewer](https://multiviewer.app); racing-line study: [TUMFTM racetrack database](https://github.com/TUMFTM/racetrack-database) (LGPL 3.0); aerial picture for one test: basemap.at.
- Networks, not included: SuperPoint (its [published weights](https://github.com/magicleap/SuperPointPretrainedNetwork) are for **non-commercial research only**), [LightGlue](https://github.com/cvg/LightGlue) (Apache 2.0), Faster R-CNN of torchvision.
- Assetto Corsa is a product of Kunos Simulazioni. No file of the game or of a circuit made for it is in this repository.

This is an unofficial project. It is not associated in any way with the Formula 1 companies, the FIA, any team or driver, or Kunos Simulazioni.
F1, FORMULA 1 and related marks are trade marks of Formula One Licensing B.V. No broadcast picture or video is in this repository.

## Who wrote it

Claude, Anthropic's models (Opus 5.6 for nearly all of it), wrote the code, ran the passes and wrote the logs in
`docs/log/`, working as an agent under geckods' direction. `git log` records it as co-author on 155 of the 171
commits. geckods set the questions and the targets, chose what to try and what to publish, and owns the result:
the licence, the name, the release and every claim made here. What the agent tried, what it got wrong and what
it threw away is in `docs/log/` beside what worked.

## Licence

**The whole repository — code, tables and documentation — is [CC BY-NC-SA 4.0](LICENSE), with the credit line in
[NOTICE](NOTICE):** attribution,
non-commercial, share-alike. Read it, run it, change it, publish what you make with it, as long as you credit
it, do not sell it, and license your version the same way. That is already the licence the timing data
carried, so one licence now covers everything here.

Please credit: this project, and for the fields taken from the timing data — the clock (`t_s`), `lap`, the
speeds and anything read off race control such as `situation` — [OpenF1](https://openf1.org). Everything else
in the tables, namely `lateral_offset_m`, `heading_rad`, `s_m`, `dist_m`, `to_left_wall_m`, `to_right_wall_m`,
`to_left_line_m`, `to_right_line_m`, `basis`, `sigma_m`, `gap_reason`, `camera`, `points`, `conflict`,
`nearest_car`, `nearest_along_m`, was measured by this project.

Creative Commons advises against its licences for software, having no patent grant; it was chosen here so that
code and data carry the same terms.

Where the positions come from: they were measured from F1 TV onboard pictures. F1 TV's terms restrict data
mining, so anyone using the tables commercially should take their own view of that; no picture or video of
the broadcast is in this repository or was ever committed to it.

The networks this project uses but does not ship are named above; SuperPoint's published weights are for
non-commercial research only.
