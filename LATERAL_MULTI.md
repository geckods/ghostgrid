# Can several videos and public track data make the sideways position better?

**First version, investigation still running.** Parts marked OPEN have no result yet.

Every number carries its basis: **measured** (read from pictures or files here), **inferred** (computed from
measured numbers plus an assumption that is named), **synthetic** (from a model, not from this race).

## Short answer so far

- **Yes, car B's camera can check car A.** NOR's camera sees VER's rear tyres; VER's own video gives his position
  separately. The two agree to a median 0.31 m over 7 pictures, worst 0.49 m (measured).
- **Track map from several cars:** OPEN. Test: does the left/right disagreement repeat between cars at the same place?
- **Public track data:** the only set on disk (TUM, from satellite pictures) differs from the edges used here by a
  median 1.1 m (measured, earlier pass). That is coarser than the 0.28 m being improved.

## What is on disk

Full-race onboard channels, one per driver, 1920x1080 at 50 fps. Eight were part-downloaded when this was done
(NOR VER HAD ANT BOR GAS PER ALO); the start of the race can already be read from the unfinished files.

| fact | value | basis |
|---|---|---|
| timecode | identical on all 8 channels, from 12:55:00:24 | measured |
| start lights going out, by that timecode | differs by up to 0.34 s between cars | measured, +-1 frame |
| what 0.34 s means at 80 m/s | 27 m along the track | inferred |

So the shared timecode alone cannot line the videos up. Each channel is timed from its own start lights.

## Routes

| route | needs | accuracy | work | state |
|---|---|---|---|---|
| B's camera checks A | both videos, cars within about 15 m | 0.31 m median (measured, 7 pictures) | in `f1ghost/cross.py` | works |
| own video for every car | that car's video | OPEN | 145 s of computing per car and lap (measured) | running |
| track map from several cars | 3 or more cars | OPEN | | next |
| public track data | | 1.1 m (measured, earlier pass) | | likely rejected |
