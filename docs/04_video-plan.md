# Video Plan: From Photos to Video

This plan describes how the existing photo pipeline is extended to process a video recording (stretch goal in [`02_project-idea.md`](02_project-idea.md)). It builds on the steps in [`03_method-plan.md`](03_method-plan.md).

## Status (06.12.2026)

| Step | Status | Code |
|---|---|---|
| 1. Images instead of paths | done | `io.prepare`, `vision.observe_image`, `vision.calibrate_images` |
| 2. Video reader | done | `video.read_frames` |
| 3. Keyframe detection | done | `keyframes.KeyframeDetector` |
| 3b. Tracker that tolerates vision errors | done (see below) | `game/tracker.py` |
| 4. Calibration from the video | done; with photo calibration, the empty board is rebuilt in the light of the video | `video_calibration.py`, `--calibrate-from-video` |
| 5. Handheld camera | works when held steadily (first recording), no extra code | |
| 6. Piece types | done by the team (`vision/pieces.py`), used only to break ties | |
| 7. Annotated output video | done | `annotate.py`, `--out` |
| 8. Evaluation | done on the photos and one real video (labelled by hand, scored by hand) | `evaluation/metrics.py`, `data/truth/` |

Tested on videos simulated from the photos (photos held still, a moving shape as the hand) and on one real recording (see Results).

## Starting point (before this plan)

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
- **Validation:** ~~accept a keyframe if 2–4 squares changed against the last one~~. Measured on the photos, the vision changes 2–16 squares between two consecutive photos, so a fixed count rejects most real moves. Validation moved into the tracker (step 3b).

### 3b. Tracker that tolerates vision errors

Not in the first plan; needed because the tracker found 1 of 35 moves. `game/tracker.py` now:

- scores every legal move and every pair of moves (for a skipped photo or keyframe) by how many squares disagree with the position after it, compared with the expected position, so one bad photo does not affect the next ones;
- counts unsure squares less, using `Observation.occupied_margin` and `white_margin` (how far a square is from the occupancy and colour thresholds);
- accepts a move if it explains at least 0.75 squares more than not moving (`MIN_GAIN`);
- rejects a photo where more than 8 squares above the usual number disagree (hand over the board);
- uses the piece types only to break ties (56% correct, against 90% for the colours).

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

## Results

Hand-labelled moves in `data/truth/`, scored with `uv run python -m chess_tracker.evaluation.metrics` (photos, 39 scored, 35 moves):

| | Before | After |
|---|---|---|
| Squares (colour or empty) correct | 90% | 90% (vision unchanged) |
| Piece types correct | 56% | 56% |
| Moves found | 1/35 | 33/35 |
| Wrong moves | 0 | 2 |
| Tracked position correct | 4/39 photos | 33/39 photos |

wood-large and wood-small are followed without error. Both crystal errors come from the photos: white castles with the king on b1 and the rook on c1, which is not a legal move; the tracker plays Rc1, where the rook stands. The crystal photos after that cannot be followed with legal moves and are not scored.

Video, simulated from the wood-large photos: all 16 moves and a hand that hovers without a move are found (52 s video, 5 s without output video, 12 s with it).

### First real recording (06.12.2026)

`20261206_201718.mp4`: wood-small, phone held by a second person, portrait 4320×7680, 37 s, dark room (the photos were taken in daylight). Starts with the start position, then 7 moves. Truth: `data/truth/wood-small-20261206_201718.csv`.

| Problem found | Fix | Commit |
|---|---|---|
| Only 5 of 8 still periods gave a keyframe at 5 fps: the slow drift of the handheld phone adds up between two samples and crosses `MOTION_SHARE` | Sample at 10 fps (also without `--out`) | `8914846` |
| Every square differed from the daylight empty-board photo: 47–50 pieces found, no move | Rebuild the empty board from the empty middle of the first keyframe (`relight`) | `8853f7d` |
| King and queen swapped at setup (board set up from the "black" side by its printed letters): the queen move is not legal on the board as seen | Follow the game on the board as seen and mirrored, keep the better one (`MirrorTracker`) | `f35b060` |
| Status text ran off the portrait frame; diagram mirrored against the camera picture | Full-width status bar, mirrored diagram | `228bbe3` |

Result after the fixes: all 8 keyframes found, 31–33 pieces per keyframe, **7 of 7 moves correct** (`1. d4 e5 2. dxe5 Qg5 3. Bxg5 f5 4. e6`, named on the mirrored board), 46 s processing time for the 37 s video including the output video.

**Caveat:** `MIN_GAIN`, `OCCUPIED_UNIT` and `OBSTRUCTED_SQUARES` were chosen on the same photos they are measured on. New recordings should be labelled the same way before the numbers are trusted.

## Next steps

1. Record more videos: the other two sets, a longer game, a few hand hovers without a move, and one with the empty board at the start for `--calibrate-from-video`. Set up the board with the light square on the right and the queen on her colour. Label the moves in `data/truth/`.
2. Run it with `--calibrate-from-video --out` and compare with the labels; adjust `MOTION_SHARE` or `STABLE_SECONDS` in `keyframes.py` if keyframes are missed or doubled.
3. If the vision stays the weak point: the black pawn on d6 in wood-large (dark piece on a dark square) is never detected; that is a step 5 (occupancy) problem in `vision/squares.py`.
