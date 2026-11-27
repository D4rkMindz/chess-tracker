# Video Plan: From Photos to Video

This plan describes how the existing photo pipeline is extended to process a video recording (stretch goal in [`02_project-idea.md`](02_project-idea.md)). It builds on the steps in [`03_method-plan.md`](03_method-plan.md).

## Current state

The pipeline works on a numbered sequence of photos per set (`0` = empty board, `1` = start position, then one photo per move):

1. `calibrate()` (`src/chess_tracker/vision/pipeline.py`) runs once per set on photos 0 and 1: board outline, warp, 9×9 grid, a1 orientation, colour threshold → `Calibration`.
2. `observe()` runs per photo: SIFT + RANSAC alignment to the empty board, difference to the empty board, occupancy and colour per square → `Observation`.
3. `game/tracker.py` and `game/notation.py` (observations → moves) are not written yet.

## Core idea

`observe()` already re-aligns every image to the empty board, so it does not care where the camera was. A video therefore reuses the whole pipeline. The new work is **choosing the right frames**: one clean frame after each move, without a hand over the board and without motion blur.

```
video ──► sample frames ──► motion detector ──► "stable after a change" keyframe
                                                     │
                                       observe(frame, calib)  (existing)
                                                     │
                                 accept only if 2–4 squares changed (one move)
                                                     │
                                   piece classifier / game tracker
                                                     │
                                annotated output video + move list
```

## Steps

### 1. Accept images, not only file paths

- `io.py`: split `load(path)` into `read(path)` and `prepare(img)` (resize to `work_size`). Video frames only go through `prepare()`.
- `pipeline.py`: add `observe_image(img, calib, source)` and `calibrate_images(set_name, empty_img, start_img)`. The existing `observe()` and `calibrate()` become thin wrappers, so the photo workflow stays unchanged.
- `types.py`: `Observation.photo: Path` becomes `source: str` (a file name or e.g. `"frame 1234 @ 41.1s"`). This is the only interface change and must be agreed with the team.

### 2. Video reader

New module `src/chess_tracker/video.py`:

- Read with `cv2.VideoCapture`, sample at about 5 fps (all 30 fps are not needed).
- Yield `(frame_index, timestamp, frame)`.
- The same code accepts a webcam index (`VideoCapture(0)`) for a possible live demo.

### 3. Keyframe detection

- **Motion score:** mean absolute difference between consecutive sampled frames (grayscale, downscaled, blurred). It is cheap, so SIFT does not run on every frame.
- **State machine:** `STABLE → MOVING` (a hand enters) `→ STABLE` for N frames (~1 s). Then emit one keyframe: the median of the stable frames, which reduces noise.
- **Validation** (same rule as the obstruction check in `03_method-plan.md`, step 5): compare the keyframe occupancy with the last accepted one.
  - 0 changed squares: no move (hand only hovered), drop.
  - 2–4 changed squares: one move, accept.
  - more than 6 changed squares: still obstructed, reject.
  - fewer than 80 SIFT inliers: reject.

### 4. Calibration

- **A. Prototype:** calibrate on photos 0 and 1 of the set and align the video frames to them. SIFT handles the different camera position; lighting differences between photo and video may hurt the difference image.
- **B. Final:** the recording starts with a few seconds of empty board, then the start position. The first stable segment becomes the empty board, the first segment with 32 occupied squares becomes the start position.

Build A first, then B.

### 5. Camera setup

- **Main path: phone on a tripod or stand, top-down.** The motion detector stays simple and the homography barely changes.
- **Handheld (optional):** still works at keyframes because SIFT runs per keyframe, but camera shake looks like motion. The detector would then have to compare warped boards instead of raw frames.

### 6. Interface with piece-type detection

- Agree on one function, e.g. `classify(board: np.ndarray, calib: Calibration, obs: Observation) -> 8×8 piece labels`, where `board` is the warped top-down image already stored in `Observation.board`.
- The video part only produces `Observation`s, so it does not depend on how pieces are classified. Photos and video frames give the classifier the same input.

### 7. Output

- CLI: `uv run python src/main.py --video clip.mp4 --set wood-large [--out annotated.mp4]`.
- Annotated video via `cv2.VideoWriter`: original frame with board outline, picture-in-picture of the warped board with grid and piece circles (reusing `debug.draw_observation`), and a status label ("waiting for stable board", "move detected: e2–e4").
- Move list as CSV with timestamps; in SAN once the game tracker exists.

### 8. Data and evaluation

- Record one short video per set (~10 moves): empty board, start position, moves, and a few deliberate hand hovers without a move.
- Lock exposure and white balance on the phone while recording.
- Hand-label timestamp and move per video.
- Metrics: moves detected correctly / missed / false, per-keyframe board accuracy (same per-square metric as for the photos), processing speed in fps.

## Risks

| Risk | Mitigation |
|---|---|
| SIFT is slow (4000 features) | Run it only on keyframes, not on every frame |
| Auto exposure / white balance drifts during the video | Lock exposure when recording; also compare with the previous keyframe (fallback in `03_method-plan.md`, step 5) |
| Motion blur, compression artefacts | Median of the stable frames; record at 1080p (work size is 1024 anyway) |
| Hand resting still on the board | Rejected by the changed-squares check |

## Dependencies on the rest of the team

The video part does not depend on the piece-type detection. It needs only `calibrate()` and `observe()` (done) and produces the same `Observation`s the photos do. Piece types plug in at the end (step 6). Until then, the video output shows occupancy and colour, which is already enough to detect and show moves.

Needs agreement with the team before coding:

- the `Observation.photo` → `source` change (step 1)
- the `classify(...)` signature (step 6)

## Order of work

1. Refactor (step 1)
2. Video reader and keyframe detection with calibration A on one recorded test video
3. Annotated output video (first demo)
4. Calibration B from the video
5. Plug in the piece classifier and game tracker once available
6. Evaluation on all three sets
