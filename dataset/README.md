# The tables

| folder | race | OpenF1 session | method |
|---|---|---|---|
| `austria_2026_race_pointmap` | Austrian Grand Prix 2026 | 11315 | picture map merged with white lines: **use this one** |
| `austria_2026_race_lines` | the same race | 11315 | white lines only, older; an input of the one above |
| `monaco_2026_race_pointmap` | Monaco Grand Prix 2026 | 11299 | picture map |
| `azerbaijan_2026_race_pointmap` | Azerbaijan Grand Prix 2026 | 11377 | picture map; the weakest of the three |

Each folder holds one file per car (`<CAR>.csv.xz`, three-letter code, 10 rows a second), `start.csv.xz` (the seconds before t = 0, `*_race_pointmap` only),
`manifest.json` (shares and camera height per car) and `score.json` (all checks).

## Columns of the `*_race_pointmap` tables

| column | meaning |
|---|---|
| `t_s` | seconds since the start of the race's first lap in the timing data; the start lights go out at -2.3 (Austria), 0.05 (Monaco) and -0.3 (Azerbaijan, good to 0.3 s) |
| `lap` | lap number |
| `s_m`, `dist_m` | metres since the start line of this lap; metres in total |
| `lateral_offset_m` | metres to the **left** of the reference line (below) |
| `basis` | `measured`: from a picture within a moment of the sample. `inferred`: between two such places, or from an assumption that is named. `gap`: not known |
| `sigma_m` | the method's own estimate of the error of `lateral_offset_m` |
| `heading_rad` | direction of the car against the road; positive to the left |
| `speed_mps` | speed; empty in some placed rows (1 to 4 % in Monaco and Azerbaijan, about 17 % in Austria, looked up for one car) |
| `nearest_car`, `nearest_along_m` | the nearest other car, and how far ahead (+) or behind (-) it is (not in Austria) |
| `gap_reason` | why there is no place (below) |
| `situation` | `start`, `safety_car`, `pit_lane`, `side_by_side`, `close_behind`, `lone`, `other_traffic` ... |
| `conflict` | another car whose body overlaps this one here: at least one of the two places is wrong |
| `to_left_wall_m`, `to_right_wall_m` | from the car's middle to the walls, where they are known (Monaco, Azerbaijan) |
| `points` | how many points of the map agreed (Monaco, Azerbaijan) |
| `camera` | which camera the place comes from: `top`, `visor`, `side`, `rear`, `other_car` (seen by another car), `own_motion` (followed through its own pictures) |
| `to_left_line_m`, `to_right_line_m` | Austria only: distance to the white lines |
| `route`, `regime` | Austria only: `track` or `pit` (another road with offsets of its own); what the car was doing |
| `source`, `difference_m` | Austria only: which method (`map`, `paint`, `both`; `map_not_paint`: they disagreed and the map was taken), and how far the two were apart |

**The reference line** is not the middle of the road. In Monaco and Azerbaijan it is the path that one car drove on one lap, in Austria the line of the timing data.
Offsets of two cars at the same `s_m` can be compared with each other; to say how far a car is from the edge, use the wall or line columns.

**Gap reasons:** `no_picture_processed` (red flag, or outside the video), `other_picture` (graphics, helmet or another view), `not_recognised`, `not_consistent` (thrown away because it
contradicts what comes before and after), `rear_camera`, `helmet_camera`. In Austria two reasons can stand together, one from each method.

## Using them

- Use `measured` rows alone for anything quantitative, and look at `sigma_m`.
- Do not take contact between cars from these tables: side by side, two cars agree to about 0.3 m (median).
- `austria_2026_race_lines` has slightly different names (`lateral_basis` for `basis`).

## Versions

A version is a git tag, and the release it points at records the numbers of the tables as they stand and
what moved since the version before. `manifest.json` in each folder says where that folder came from:

| field | meaning |
|---|---|
| `version` | the release the folder ships in, `0.1.0` here |
| `commit` | the commit that last wrote this folder's tables |

`scripts/dataset_state.py --stamp <version>` writes both before a release is committed, and
`race_export.py` and `street_export.py` keep them when they write a manifest again. The same script prints
the numbers and a checksum for each folder: sha256 of the folder's tables in name order, which
`LC_ALL=C cat $(LC_ALL=C ls *.csv.xz) | sha256sum` gives in the folder itself.

How the number moves: a correction that changes what a table says is a patch (`0.1.1`); a race or a session
added is a minor (`0.2.0`); a change that makes two versions not comparable with each other — the reference
line, the clock, the columns — is a major (`1.0.0`).

| version | date | what changed |
|---|---|---|
| v0.1.0 | 2026-12-31 | first version: Austria, Monaco and Azerbaijan, 2026, whole race, ten samples a second |
