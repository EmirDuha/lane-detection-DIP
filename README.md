# Lane Detection

Lane detection on dashcam images and videos with classic computer vision: Python and OpenCV, no deep learning.

![Curve mode on a highway video](docs/curve_demo.gif)

It started as an image processing course project at Kocaeli University and has two detection modes:

| | Straight mode | Curve mode |
|---|---|---|
| Finds paint with | Canny edges | White and yellow color mask |
| Looks at | A region of interest in the camera view | A bird's-eye view of the road |
| Fits | One straight line per lane (Hough transform) | One second-order curve per lane (sliding windows) |
| Works on | Images and videos | Videos |
| Setup per camera | Rough region, optional | Four points on the lane lines, required |

You pick the mode in the menu. The program does not switch between them on its own.

## Setup

Requires Python 3.12 or newer.

```bash
git clone https://github.com/EmirDuha/lane-detection-DIP.git
cd lane-detection-DIP
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

## Usage

Run it from the project root, because the paths in `src/config.py` are relative to it:

```bash
python src/main.py
```

| Option | What it does | Output |
|---|---|---|
| `1` Image | Straight mode on an image, with a figure of every step | `output/result.png`, `output/steps.png` |
| `2` Video | Straight mode on a video | `output/result.mp4` |
| `3` ROI calibration | Set the region of interest for an image or video | `<source>_roi.json` |
| `4` Curve video | Curve mode on a video | `output/result_curve.mp4` |
| `5` Warp calibration | Set the four bird's-eye points for a video | `<video>_warp.json` |

Press `q` or close the window to stop a video. Each run overwrites the previous output.

Three test images are included, so option `1` works right after setup. **Videos are not included.** To use your own:

1. Put the file in `videos/`.
2. Add its path to `VIDEO_PATH` (straight mode) or `CURVE_VIDEO_PATH` (curve mode) in `src/config.py`.
3. Calibrate it with option `3` or `5`.

## Calibration

Calibration is saved next to the image or video and loaded automatically. Points are stored as ratios of the frame size.

**ROI calibration (straight mode).** Click the corners of the road area, at least three points. Put the top edge around the spot where the lanes meet at the horizon, because its middle also separates left from right. Without calibration, a default trapezoid is used.

**Warp calibration (curve mode).** Click two points on the left lane line and two on the right, one near and one far on each. The order does not matter.

- Use a frame where the road is straight. `N` skips ahead one second.
- A bird's-eye preview opens after the fourth point. The lanes should run parallel to the red guide lines.
- With dashed lines, place the far points so that at least two dashes are visible in between.

In both windows, right click undoes the last point, `Enter` saves and `Esc` cancels.

## How it works

### Straight mode

![Steps of straight mode](docs/straight_steps.jpg)

1. Convert to grayscale, blur and find edges with Canny.
2. Keep only the edges inside the region of interest.
3. Find line segments with the probabilistic Hough transform.
4. Split them into left and right by slope and position, and drop implausible slopes.
5. Average each side, weighted by segment length, into one lane line.

### Curve mode

![Steps of curve mode](docs/curve_steps.jpg)

1. Build a color mask of white and yellow paint. A pixel must also stand out from the road beside it, which removes most sunlit asphalt and concrete.
2. Warp the mask to a bird's-eye view, where parallel lanes stay parallel.
3. Follow each lane from bottom to top with nine sliding windows.
4. Fit `x = a*y^2 + b*y + c` to the pixels of each lane.
5. Warp the curves back to the camera view.

### Both modes on video

- **Smoothing:** each lane is averaged over the last 10 detections. Short gaps are filled from that average.
- **Validation:** lanes with an implausible width or a sudden jump are rejected.
- **Lane departure:** the car's distance from the lane center is shown as a share of the lane width. Above 25%, where a wheel is about to touch the line, it turns into a `Lane departure` warning.
- **Missing lanes:** a message is shown when a lane is not detected.

## Results

Share of frames in which curve mode drew both lanes, after smoothing:

| Video | Road | Both lanes drawn |
|---|---|---|
| test1 | Straight country road, dim light | 1295 / 1295 |
| test2 | Straight highway, car hood in view | 516 / 516 |
| test4 | Highway with gentle curves, shadows, concrete | 1260 / 1260 |
| test5 | Highway with an underpass and pavement seams | 484 / 484 |
| test6 | Forest road with sharp turns and strong sunlight | 1047 / 1199 |

This counts drawn lanes, not correct ones: there is no labeled ground truth, and accuracy was only checked by eye on sample frames. On test6 some of the drawn lanes are wrong.

Curve mode ran at about 30 frames per second on 720p video on the development laptop. Wider videos are shrunk to 1280 pixels first.

## Limitations

- **Sharp turns:** curve mode fails when a lane line leaves the bird's-eye area, for example in hairpin turns.
- **Overexposed roads and deep shadow:** if the paint is not visible, the last known lanes are shown for up to 25 frames.
- **Painted lines are required:** unmarked roads and raised lane markers (Botts' dots) are not detected.
- **Other edges and markings:** straight mode can mistake barriers, pavement seams or road texture for lanes. Both modes can be confused by crosswalks and other road markings.
- **Flat road, fixed camera:** the bird's-eye view shifts on hills and bumps, and each camera needs its own calibration.
- **Lane departure is an estimate:** it assumes the camera is mounted in the middle of the car, and it is only as good as the detected lanes. None of the test videos contains a real lane departure, so the warning was only checked with simulated drift.
- **Lane changes** are not handled explicitly.
- **Video format:** output uses the `mp4v` codec, which does not play in browsers or VS Code. VLC works.

## Project structure

```
lane-detection-DIP/
├── docs/                    images used in this README
├── images/                  test images
├── src/
│   ├── main.py              menus, image and video processing
│   ├── config.py            all settings
│   ├── lane_detection.py    straight mode
│   ├── color_mask.py        white and yellow paint mask
│   ├── perspective.py       bird's-eye view
│   ├── curve_detection.py   sliding windows and curve fitting
│   ├── smoothing.py         averaging over frames
│   ├── lane_departure.py    car position in the lane
│   ├── drawing.py           overlays, warnings and the step figure
│   ├── roi_calibration.py   ROI selection window
│   └── warp_calibration.py  bird's-eye point selection window
└── requirements.txt
```
