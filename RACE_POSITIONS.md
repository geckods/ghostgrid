# Sideways position of every car, whole race

Austria 2026, session 11315. Extends `ONBOARD.md` (method) and `LATERAL_MULTI.md` (other cars' cameras).
**Measured**: read from pictures or files. **Inferred**: computed from measured numbers plus a named assumption.
**Synthetic**: from a model.

## STATE (read this first when resuming)

- **Banked:** 22 start-light times, 22 camera calibrations (`multi/cameras.json`, details `cameras_race.json`).
- **Running:** `/tmp/v1.sh` -> candidate poses of all cars, whole race, 12.5 pictures/s, in `multi/race/v1/`. Log `/tmp/v1.log`,
  finished when `multi/race/v1/DONE` exists. Safe to restart: finished stretches are skipped.
- **Next:** choose and smooth (`race_solve.py`), automatic car-sees-car check, regimes, T1/T9, dataset and manifest, hill climb.

## Facts that differ from the brief (measured)

- The race is **71 laps**, not about 90: 1,318 car-laps for 22 cars. BOT, PER, SAI and STR retired (laps 3, 5, 24, 46).
- The disagreement called "T4" is at **Turn 3** (s 1125-1155 m). I mislabelled it in `LATERAL_MULTI.md`.
- The fit is now in C (`fast.c`): identical answers (differences below 1e-10), 0.4 ms instead of 33 ms per fit.
  The whole race takes hours, not 80 h.

## Q3b: BETTY - no-go now

- The paper promises camera pictures and RTK positions: "GNSS serves as a robust ground-truth due to RTK, which grants
  centimeter-level precision" ([arXiv 2505.07266](https://arxiv.org/abs/2505.07266)). It said this of the labels for other cars.
- The [project page](https://pitt-mit-iac.github.io/betty-dataset)'s "Data" and "Code" buttons both lead to
  "Coming Soon - BETTY Dataset". The repository holds only the website. I found **no data licence**.
- A search summary mentions a 6-run subset; I could not confirm it, and the one demo file host did not answer.
- Even with access it is a different car, camera and track. It could test the method, not calibrate these cameras.
- **To change this:** ask the authors for data and licence.
