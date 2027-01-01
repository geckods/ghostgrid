# Films of passes 18 to 21: what each was made from

The films are not in the repository. Written by `scripts/film_list.py`; checksums are in `films.json` beside the films.

## Public set: our own render only

| film | what | tables | tables from commit | filmed with commit | broadcast pictures | s |
|---|---|---|---|---|---|---|
| lap1_austria.mp4 | lap 1 | dataset/austria_2026_race_pointmap | e79b2e3 | f57ee4e | no | 92.5 |
| lap1_austria_broadcast.mp4 | lap 1, on the cameras of the official broadcast | dataset/austria_2026_race_pointmap | e79b2e3 | 86a32e5 | no | 90.0 |
| lap1_austria_trackside.mp4 | lap 1, from the circuit's own trackside cameras | dataset/austria_2026_race_pointmap | e79b2e3 | f57ee4e | no | 91.5 |
| lap1_azerbaijan.mp4 | lap 1 | dataset/azerbaijan_2026_race_pointmap | bc8c94e | e05adcc | no | 135.1 |
| lap1_monaco.mp4 | lap 1 | dataset/monaco_2026_race_pointmap | 785d1f8 | e05adcc | no | 131.3 |
| moment_01_monaco_ver_start.mp4 | VER, second on the grid, does not get away; the whole field goes past | dataset/monaco_2026_race_pointmap | 785d1f8 | e05adcc | no | 23.0 |
| moment_02_monaco_str_crash.mp4 | STR crashes into the wall at the last corner | dataset/monaco_2026_race_pointmap | 785d1f8 | e05adcc | no | 26.0 |
| moment_03_monaco_lec_crash.mp4 | LEC, third, crashes at the same corner as the race goes green | dataset/monaco_2026_race_pointmap | 785d1f8 | e05adcc | no | 26.0 |
| moment_04_monaco_restart.mp4 | standing restart: RUS gets past GAS and HAD on the way to the first corner | dataset/monaco_2026_race_pointmap | 785d1f8 | e05adcc | no | 24.0 |
| moment_05_monaco_sai_collisions.mp4 | SAI hit twice around the hairpin and Portier: HUL, then COL | dataset/monaco_2026_race_pointmap | 785d1f8 | e05adcc | no | 24.0 |
| moment_06_austria_ant_off.mp4 | start; ANT runs off the road at turn 1 and again at turn 3 | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | no | 34.0 |
| moment_07_austria_ver_ham_gravel.mp4 | VER and HAM side by side from turn 3; VER is pushed to the gravel at turn 6 | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | no | 38.0 |
| moment_08_austria_ver_takes_second.mp4 | VER dives past HAM at turn 3, HAM comes back, VER passes for good | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | no | 42.0 |
| moment_09_austria_sai_stops.mp4 | SAI's car dies and stops on the start-finish straight | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | no | 32.0 |
| moment_10_austria_pia_lec_contact.mp4 | PIA attacks LEC into turn 3, they touch; HAM, filming, passes LEC too | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | no | 34.0 |
| moment_11_azerbaijan_alb_crash.mp4 | ALB hits the barrier; seen from OCO, the next car behind (ALB's own camera looked back) | dataset/azerbaijan_2026_race_pointmap | bc8c94e | e05adcc | no | 24.0 |
| moment_12_azerbaijan_col_gas_nor.mp4 | restart: COL locks up, hits GAS, who hits NOR; all three out | dataset/azerbaijan_2026_race_pointmap | bc8c94e | e05adcc | no | 22.0 |
| moment_13_azerbaijan_law_spin.mp4 | same restart, further back: LAW is hit by the team mate LIN and spins | dataset/azerbaijan_2026_race_pointmap | bc8c94e | e05adcc | no | 28.0 |
| moment_14_azerbaijan_pia_lockup.mp4 | PIA, third, locks up at turn 1 defending from HAD and ends in the escape road | dataset/azerbaijan_2026_race_pointmap | bc8c94e | e05adcc | no | 32.0 |
| moment_15_azerbaijan_bot_crash.mp4 | BOT goes straight into the barrier at turn 15 on the last lap | dataset/azerbaijan_2026_race_pointmap | bc8c94e | e05adcc | no | 26.0 |
| reel.mp4 | cut from the other films in this folder | see the single films |  | e05adcc | no | 91.0 |

The lap films got their credit line afterwards (`credit` in `scripts/demo_films.sh`, a later commit); the reel is `scripts/demo_reel.sh`.

`lap1_austria_trackside.mp4` is from pass 19 (`scripts/demo_films.sh feed:austria`, cut list `web/feed_austria.json`). It says "ghostgrid" in its credit line; the films of pass 18 carry the project's former name.

`lap1_austria_broadcast.mp4` is from pass 20 (`scripts/demo_films.sh broadcast:austria`, cameras `web/broadcast_austria.json`). The two other lap films of Austria were made again in the same pass, because the tables had LEC in front of HAM at turn 6. In pass 21 the five Austrian moments (06 to 10) followed, so every Austrian film here is from the corrected tables.

**Still from tables before the correction of the repeated speed readings:** `lap1_monaco`, `lap1_azerbaijan`, moments 01 to 05 and 11 to 15 (the tables are corrected since fff1bb9, the films are not made again), and `reel.mp4`, which is cut from old films of all three races. How far cars moved in them, at samples with a place: `lap1_azerbaijan` BEA 44 m, OCO 17 m, others under 6 m; `lap1_monaco` ANT 15 m, BEA 9 m, others under 4 m; moment 01 ANT 15 m (2 s), 15 up to 5.5 m, 14 up to 4.7 m, 01 to 05 otherwise under 4 m, 11 to 13 under 1.5 m, 04 nothing above half a metre. These films also carry the project's former name in the credit line.

## Comparison set: private, with broadcast pictures

| film | what | tables | tables from commit | filmed with commit | broadcast pictures | s |
|---|---|---|---|---|---|---|
| lap1_austria.mp4 | lap 1 | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | no | 92.5 |
| lap1_monaco.mp4 | lap 1 | dataset/monaco_2026_race_pointmap | 785d1f8 | 750f4a7 | in the road surface | 131.3 |
| moment_01_monaco_ver_start.mp4 | VER, second on the grid, does not get away; the whole field goes past | dataset/monaco_2026_race_pointmap | 785d1f8 | 750f4a7 | yes | 23.0 |
| moment_02_monaco_str_crash.mp4 | STR crashes into the wall at the last corner | dataset/monaco_2026_race_pointmap | 785d1f8 | 750f4a7 | yes | 26.0 |
| moment_03_monaco_lec_crash.mp4 | LEC, third, crashes at the same corner as the race goes green | dataset/monaco_2026_race_pointmap | 785d1f8 | 750f4a7 | yes | 26.0 |
| moment_04_monaco_restart.mp4 | standing restart: RUS gets past GAS and HAD on the way to the first corner | dataset/monaco_2026_race_pointmap | 785d1f8 | 750f4a7 | yes | 24.0 |
| moment_05_monaco_sai_collisions.mp4 | SAI hit twice around the hairpin and Portier: HUL, then COL | dataset/monaco_2026_race_pointmap | 785d1f8 | 750f4a7 | yes | 24.0 |
| moment_06_austria_ant_off.mp4 | start; ANT runs off the road at turn 1 and again at turn 3 | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | yes | 34.0 |
| moment_07_austria_ver_ham_gravel.mp4 | VER and HAM side by side from turn 3; VER is pushed to the gravel at turn 6 | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | yes | 38.0 |
| moment_08_austria_ver_takes_second.mp4 | VER dives past HAM at turn 3, HAM comes back, VER passes for good | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | yes | 42.0 |
| moment_09_austria_sai_stops.mp4 | SAI's car dies and stops on the start-finish straight | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | yes | 32.0 |
| moment_10_austria_pia_lec_contact.mp4 | PIA attacks LEC into turn 3, they touch; HAM, filming, passes LEC too | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | yes | 34.0 |
| moment_11_azerbaijan_alb_crash.mp4 | ALB hits the barrier; seen from OCO, the next car behind (ALB's own camera looked back) | dataset/azerbaijan_2026_race_pointmap | bc8c94e | 750f4a7 | yes | 24.0 |
| moment_12_azerbaijan_col_gas_nor.mp4 | restart: COL locks up, hits GAS, who hits NOR; all three out | dataset/azerbaijan_2026_race_pointmap | bc8c94e | 750f4a7 | yes | 22.0 |
| moment_13_azerbaijan_law_spin.mp4 | same restart, further back: LAW is hit by the team mate LIN and spins | dataset/azerbaijan_2026_race_pointmap | bc8c94e | 750f4a7 | yes | 28.0 |
| moment_14_azerbaijan_pia_lockup.mp4 | PIA, third, locks up at turn 1 defending from HAD and ends in the escape road | dataset/azerbaijan_2026_race_pointmap | bc8c94e | 750f4a7 | yes | 32.0 |
| moment_15_azerbaijan_bot_crash.mp4 | BOT goes straight into the barrier at turn 15 on the last lap | dataset/azerbaijan_2026_race_pointmap | bc8c94e | 750f4a7 | yes | 26.0 |
| side_by_side_austria_NOR.mp4 | lap 1 | dataset/austria_2026_race_pointmap | e79b2e3 | 49f6cf8 | yes | 80.0 |
| side_by_side_austria_broadcast.mp4 | lap 1: the official feed on the left, lap1_austria_broadcast.mp4 on the right | dataset/austria_2026_race_pointmap | e79b2e3 | 86a32e5 | yes | 90.0 |
| side_by_side_monaco_HAM.mp4 | lap 1 | dataset/monaco_2026_race_pointmap | 785d1f8 | 750f4a7 | yes | 80.0 |

Older than this code, so not made from it: lap1_austria_before.mp4, lap1_austria_threejs.mp4, lap1_monaco_before.mp4, lap1_monaco_threejs.mp4, side_by_side_austria_NOR_before.mp4, side_by_side_austria_NOR_threejs.mp4, side_by_side_monaco_HAM_before.mp4, side_by_side_monaco_HAM_threejs.mp4

In pass 21 `lap1_austria.mp4`, `side_by_side_austria_NOR.mp4` and the moments 06 to 10 of this set were made again from the corrected tables. The films of Monaco and Azerbaijan were not, as in the public set.
