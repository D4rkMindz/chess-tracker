# CVAI HS26 Homework: Chess Board State from a God Cam

Group homework project for the module **Computer Vision & AI (I.BA_CVAI)**, autumn semester 2026, at the Lucerne University of Applied Sciences and Arts (HSLU).

The project is the larger homework assignment of the module. It ends with a presentation in the last semester week and earns bonus points for the exam.

## Quickstart

First, copy ``/.env.example`` to ``/.env``
Then adjust the values in it according to the documentation inside

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.13 or newer.

```bash
uv sync
```

Then open a notebook in `notebooks/` with the `.venv` kernel. Run notebooks from the repository root so the relative `data/chess/...` paths resolve.

## Run the pipeline

Run the commands from the repository root. Each command calibrates on photo `0` (empty board) and photo `1` (start position) of one set, then prints the recognised board of every photo from `1` on.

```bash
uv run chess-tracker --set crystal
# or use: python -m chess_tracker ...
uv run chess-tracker --set wood-large
uv run chess-tracker --set wood-small
```

The printed board shows rank 8 at the top: upper case = white piece, lower case = black piece (`P N B R Q K`), `.` = empty. Photos with fewer than 80 SIFT inliers are marked `UNRELIABLE`.

Below each board the tracker prints the move it matched (SAN), two moves if a photo was skipped, `no move`, or `INVALID` with the reason. The tracker picks the legal move (or pair of moves) whose position disagrees with the fewest squares of the photo; squares the vision is unsure about count less, the classified piece types only decide ties. A move must explain at least 0.75 squares more than not moving, and a photo where more than 8 squares above the usual number disagree (e.g. a hand over the board) is rejected. After an invalid photo the position is kept, and the next photo is again compared with the expected position. The move table is written to `data/moves/<set>.csv`.

Evaluation against the hand-labelled moves in `data/truth/`: `uv run python -m chess_tracker.evaluation.metrics`

Tracker self-check without photos: `PYTHONPATH=src uv run python tests/test_tracker.py`

Occupancy check on the start photo of every set: `PYTHONPATH=src uv run python tests/test_occupancy.py`

### Video

Add `--video` to read a video instead of photos 1 and later. The video must show the board of the chosen set from above and start with the start position. Board outline, grid and orientation come from photos 0 and 1 of the set; the empty board is rebuilt in the light of the video from the empty middle squares of the first keyframe, so the video may be recorded in a different light than the photos (see below for calibrating from the video itself). Every period in which the picture stays still for 1 s (the hand has left the board) gives one keyframe, which then runs through the same steps as a photo. The move table is written to `data/moves/<set>-<video name>.csv`. See [`docs/04_video-plan.md`](docs/04_video-plan.md).

```bash
uv run chess-tracker --set wood-large --video path/to/game.mp4
uv run chess-tracker --set wood-large --video path/to/game.mp4 --out annotated.mp4
```

With `--calibrate-from-video`, photos 0 and 1 are not needed: the video starts with a few seconds of the empty board, then the pieces are set up. The first still period is taken as the empty board, the first later one where at least 54 of 64 squares match the start position as the start (`--set` still picks the board detection settings).

```bash
uv run chess-tracker --set wood-large --video path/to/game.mp4 --calibrate-from-video --out annotated.mp4
```

If the board was set up with king and queen swapped (e.g. from the side whose printed letters say black), the colours alone look the same; the tracker follows the game on the board as seen and mirrored (a ↔ h) and keeps the one that fits better, and prints a note when that is the mirrored one.

With `--out`, an annotated video is written as well: the camera frame with time, motion state and the moves so far, the warped board of the last keyframe with the recognised pieces, and a diagram of the tracked position with the last move highlighted.

#### Record a video

1. Use one of the three boards (`wood-small`, `wood-large`, `crystal`). Hold the phone straight above the board, or put it on a stand, with the whole board in the picture. Held by hand works if the phone is kept still: rest the elbows on the table.
2. Lock exposure and focus (iPhone: press and hold on the board until "AE/AF LOCK" appears). 1080p is enough. On iPhone, choose Settings → Camera → Formats → "Most Compatible".
3. Set the board up the right way round: light square in the bottom-right corner of each player, queen on her own colour.
4. Start recording. Optional: 3 s of the empty board first, then set up the pieces (needed for `--calibrate-from-video`). Otherwise start with the start position.
5. Make one move, take the hand fully out of the picture, wait 2–3 s. Repeat. Put captured pieces outside the picture.
6. Write down the moves you played.

Do not commit the video (too large for GitHub).

#### Check the result

```bash
uv run chess-tracker --set wood-small --video ~/Downloads/game.mp4 --out annotated.mp4
```

- **Terminal:** for every keyframe the recognised board and the move it chose (`-> Qg5`), or `INVALID` with the reason.
- **`data/moves/<set>-<video name>.csv`:** one row per keyframe with time, move and position (FEN). Compare the `move` column with the moves you wrote down.
- **`annotated.mp4`:** the recording with the recognised pieces (green = white, red = black) and the followed game next to it; easiest way to see whether every move was found.

Example: `data/truth/wood-small-20261206_201718.csv` holds the moves of the first recording, and the tracker found all 7 (see [`docs/04_video-plan.md`](docs/04_video-plan.md), Results).

Keyframe self-check without a video: `PYTHONPATH=src uv run python tests/test_keyframes.py`

### Live camera

Use `--camera N` instead of `--video` to follow a game live, e.g. with a webcam or a document camera (such as an ELMO visualiser) looking down at the board. A window shows the same picture as the annotated video: the camera, the recognised pieces and the game so far. Every move is also printed in the terminal as with `--video`. Press `q` or `Esc` in the window (or Ctrl+C in the terminal) to end the game. The move table is then written to `data/moves/<set>-live-<date>_<time>.csv`.

```bash
uv run chess-tracker --set wood-small --camera 1
uv run chess-tracker --set wood-small --camera 1 --calibrate-from-video --out live.mp4
```

- **Camera number:** `0` is the built-in webcam of the laptop, a camera plugged in by USB is usually `1`. A document camera works if it shows up as a webcam: check in QuickTime (File → New Movie Recording, the arrow next to the record button) that it is listed. One that only has HDMI output needs an HDMI-to-USB capture stick.
- **First run on macOS:** allow the terminal to use the camera (System Settings → Privacy & Security → Camera), then start it again.
- **Setup:** the whole board in the picture, camera fixed. With `--calibrate-from-video`, show the empty board for 2–3 s first, then set up the pieces. Otherwise start with the start position on the board. After each move, take the hand out of the picture and wait about 2 s.
- With `--out`, the window is also recorded as a video.

Camera self-check without a camera: `PYTHONPATH=src uv run python tests/test_camera.py`

#### Live demo step by step (e.g. for the presentation)

1. Get the code and install it (once; needs [uv](https://docs.astral.sh/uv/) and Git):

   ```bash
   git clone git@github.com:D4rkMindz/chess-tracker.git
   cd chess-tracker
   git checkout feat/live-camera
   uv sync
   ```

   Already cloned? Then only `git fetch && git checkout feat/live-camera && git pull && uv sync`.

2. Test with the laptop webcam first. This also triggers the macOS camera permission: allow it, then run the command again.

   ```bash
   uv run chess-tracker --set wood-small --camera 0
   ```

   A window with the camera picture must open. Press `q` in the window to stop.

3. Plug in the document camera by USB and check in QuickTime that it is listed (File → New Movie Recording, arrow next to the record button). Put the **empty** board under it, the whole board in the picture, and don't move the camera any more.

4. Start the demo. Use the set that is closest to the board you play on (`wood-small`, `wood-large` or `crystal`):

   ```bash
   uv run chess-tracker --set wood-small --camera 1 --calibrate-from-video --out demo.mp4
   ```

   If the window shows the laptop webcam instead, stop with `q` and try `--camera 2`.

5. Leave the empty board still for 2–3 s (status bar: "empty board found"), then set up the pieces and take the hands away. Once the start position is recognised, play: one move, hand out of the picture, wait about 2 s, next move. Captured pieces go outside the picture.

6. Press `q` to end. The moves are in the terminal and in `data/moves/wood-small-live-<date>_<time>.csv`, and the recording of the window is in `demo.mp4`.

### Debug images

Add `--show` to open one debug image per photo: the warped board with the grid, the `a1` label and one circle per recognised piece (green = white, red = black). Close the window to continue with the next photo.

```bash
uv run chess-tracker --set crystal --show
uv run chess-tracker --set wood-large --show
uv run chess-tracker --set wood-small --show
```

## Question

How reliably can classical computer vision recognise the board state (occupancy and piece type) from handheld top-down photos of a chess game?

## Goal

We read top-down ("god cam") photos of a chess board. For each of the 64 squares (A1–H8) the algorithm outputs:

1. whether a piece stands on the square (**occupancy**)
2. which **piece type** it is (king, queen, rook, bishop, knight, pawn; white or black)

**Stretch goals:** derive the move between two consecutive photos and log the game in standard chess notation; process a video instead of single photos.

The full project description is in [`docs/02_project-idea.md`](docs/02_project-idea.md).

## Approach

Classical computer vision only (Python + OpenCV in Jupyter), based on the lecture material. No deep learning.

1. **Find the board and squares** on the empty-board photo (contrast detection or SIFT).
2. **Align** each handheld photo to the empty board.
3. **Background subtraction:** subtract the empty board from each photo with pieces.
4. **Occupancy:** decide which squares hold a piece.
5. **Piece type:** combine the top-down look of each piece (the start position gives labelled examples per set) with move logic (each photo differs from the previous one by a single move).

## Data

Our own photos, taken by hand above the board with varied lighting. Each set follows the same sequence: `0` = empty board, `1` = start position, then one photo after each move.

| Set | Folder | Photos |
|---|---|---|
| Small wooden set | [`data/chess/wood-small/`](data/chess/wood-small/) | 11 |
| Large wooden set | [`data/chess/wood-large/`](data/chess/wood-large/) | 19 |
| Crystal set | [`data/chess/crystal-noletter/`](data/chess/crystal-noletter/) | 15 |

## Evaluation

We label the photos by hand and compare the recognised board state with the true one:

- **Per-square accuracy** (main metric) for occupancy and piece type, with a confusion matrix
- **Full-board accuracy** (secondary): share of photos with all 64 squares correct

## Status

🟡 **First experiments.** The topic is decided and the photos for all three sets are taken. We are now working on board and square detection ([`notebooks/classification/contrast.ipynb`](notebooks/classification/contrast.ipynb)).

Open points: how to align the handheld photos (contrast detection or SIFT feature matching) and how to handle different lighting between the empty board and the later photos.

## Timeline

| Date | Milestone |
|---|---|
| 17./18.12.2026 (SW14) | Homework presentations |

## Project structure

```
.
├── data/chess/               # Our photos, one folder per chess set
│   ├── crystal-noletter/
│   ├── wood-large/
│   └── wood-small/
├── docs/
│   ├── 01_brainstorming.md   # Candidate topics and comparison
│   └── 02_project-idea.md    # Chosen topic: question, method, evaluation
├── notebooks/
│   └── classification/       # Experiment notebooks
│       └── contrast.ipynb    # First experiments with contrast detection
├── src/chess_tracker/        # Reusable image analysis code (in progress)
├── Effort.md                 # Time log
├── pyproject.toml
└── README.md
```

## Authors

- Natalie Sumbo Filipe (NSF)
- Silas Schuler (SSC)
- Björn Pfoster (BPF)

## Acknowledgments

- **Joachim Wirth** – project coach
- Module instructors: Thomas Koller, Joachim Wirth, Aljosa Smolic, Jan Svoboda

## Troubleshooting

Best option for everything to start with :)

```bash
rm -rf .venv/ && uv sync
```

## License

This project is licensed under the [MIT License](LICENSE).
