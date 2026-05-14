# Traffic Analysis with YOLOv8 + ByteTrack

Detect, track, count, and measure the speed of vehicles in traffic videos.

This project takes one or more traffic videos as input and produces, for each one:

- An annotated `.mp4` video with bounding boxes and stable vehicle IDs
- A `.csv` report with per-direction vehicle counts, per-class breakdown, and average speed

It uses [YOLOv8](https://github.com/ultralytics/ultralytics) for detection,
[ByteTrack](https://github.com/ifzhang/ByteTrack) (via the [supervision](https://github.com/roboflow/supervision)
library) for tracking, and an OpenCV perspective transform to convert pixel
distances into real-world distances for speed estimation.

## Demo output

Each input video produces an annotated MP4 plus a CSV like:

| total_vehicles | average_frame_time_ms | direction_a_total | direction_a_cars | direction_a_trucks | direction_a_buses | direction_a_motorcycles | direction_a_avg_speed_kph | direction_b_total | … |
|---|---|---|---|---|---|---|---|---|---|
| 42 | 78.3 | 19 | 14 | 3 | 1 | 1 | 92.4 | 23 | … |

## Requirements

- Python 3.10+
- A GPU is strongly recommended (the project uses `yolov8x.pt`, the largest YOLOv8 variant)

Python dependencies are listed in `requirements.txt`. Video I/O is handled
by OpenCV (which bundles its own ffmpeg), so no system-wide ffmpeg install
is required.

## Setup

```bash
git clone https://github.com/nnursize/yolov8-traffic-analysis.git
cd yolov8-traffic-analysis
pip install -r requirements.txt
```

The YOLOv8x weights (`yolov8x.pt`, ~136 MB) are downloaded automatically by
the `ultralytics` package on first run.

## Usage

1. Drop your input videos in `./input_videos/` (create the folder if it
   doesn't exist).
2. Open `traffic_analysis.ipynb` and run all cells, **or** run it headless
   (requires `pip install jupyter`):

   ```bash
   jupyter nbconvert --to notebook --execute traffic_analysis.ipynb \
       --output traffic_analysis_run.ipynb
   ```

3. Annotated videos and CSV reports appear in `./output_videos/`.

To run on Google Colab, change `INPUT_FOLDER` and `OUTPUT_FOLDER` in the
Configuration cell to `/content/input_videos` and `/content/output_videos`.

## Configuration

All tunable constants live in the **Configuration** cell of the notebook.
The two you almost certainly need to adjust:

### `SOURCE_POLYGON`

A trapezoidal region in the camera frame representing the stretch of road
you want to flatten into a top-down view. The default

```python
SOURCE_POLYGON = np.array([
    [200, 300],    # top-left
    [1000, 310],   # top-right
    [1279, 430],   # bottom-right
    [1, 435],      # bottom-left
])
```

is calibrated for one particular highway camera at 1280×720. You will need
to re-pick these four points for your own footage — pick the corners of a
rectangular section of road in the camera image, going around clockwise
from top-left.

### Auto-calibration constants

Speed estimation depends on knowing how the top-down view (the rectangle
`SOURCE_POLYGON` is mapped to) relates to real meters. The notebook tries
to auto-calibrate by looking at the bbox size of an early detection and
picking between two pre-set target-rectangle heights:

```python
CALIBRATION_NEAR_HEIGHT = 10    # short reference distance (e.g., 3 m between lane dashes)
CALIBRATION_FAR_HEIGHT = 120    # long reference distance (e.g., 50 m between cat's-eyes)
```

These values worked for one Turkish highway camera. **For your own
footage you should set them so the target-rectangle height in pixels
matches the real-world distance in meters** (i.e., 1 unit in the
top-down view = 1 meter). The simplest way:

1. Identify two visible road markings with a known real-world separation
   (e.g., dashed lane lines, or reflective road studs).
2. Place those markings so they lie on the top and bottom edges of
   `SOURCE_POLYGON`.
3. Set the matching `CALIBRATION_*_HEIGHT` equal to the real distance in
   meters (e.g., 3 for 3 m, 50 for 50 m).

### Line zones

Two horizontal lines at `LINE_ZONE_1_Y = 300` and `LINE_ZONE_2_Y = 500`
detect crossings for direction counting. Adjust if your road is at a
different position in the frame.

## Project structure

```
.
├── traffic_analysis.ipynb   # Main notebook
├── requirements.txt         # Python dependencies
├── README.md
├── input_videos/            # Drop input videos here (gitignored)
└── output_videos/           # Generated MP4s and CSVs (gitignored)
```

## How it works

1. **Detection.** Each frame is resized to 1280×720 and passed through
   YOLOv8x. Detections are filtered to four COCO classes: car (2),
   motorcycle (3), bus (5), truck (7).
2. **Tracking.** ByteTrack assigns a stable integer ID to each vehicle
   across frames, so a single car isn't counted twice.
3. **Perspective transform.** The four-point `SOURCE_POLYGON` in the camera
   view is mapped to a rectangular `TARGET_POLYGON` (top-down view) via
   `cv2.getPerspectiveTransform`. Vehicle bottom-center points are
   transformed into this view, where Y-coordinates correspond to position
   along the road in (approximately) real meters.
4. **Speed estimation.** For each tracked vehicle, a deque of recent
   top-down Y-coordinates is kept. Speed = |Δy| / Δt × 3.6 (m/s → km/h),
   clipped at `MAX_REPORTED_SPEED_KPH` to suppress garbage.
5. **Direction counting.** Two horizontal `LineZone`s detect crossings.
   The sign of the per-vehicle Y-displacement decides direction A vs B.
   A `counted_vehicles` set guards against double-counting.
6. **Output.** Annotated frames are written via `sv.VideoSink`; final
   stats are written via `csv.writer`.

## Threading

`process_all_videos` uses a `ThreadPoolExecutor` to process several videos
in parallel. Model inference itself is protected by a `Lock`, so on a
single-GPU machine you're mostly parallelizing I/O and frame
pre/post-processing. Set `MAX_WORKERS = 1` to run sequentially. For true
parallelism across multiple GPUs you'd want a `ProcessPoolExecutor` and
one model instance per process.

## Known limitations

- **Speed accuracy depends entirely on calibration.** With the wrong
  `CALIBRATION_*_HEIGHT` values, speeds will be off by a constant factor.
  The 200 km/h cap hides extreme errors but doesn't fix them.
- **Auto-calibration is approximate.** It picks between two pre-set values
  based on bbox area of the first valid detection. A camera setup that
  doesn't match either preset will need manual calibration.
- **Direction is inferred from Y-displacement** in the top-down view, so
  it works best for roads where traffic moves roughly along the image's
  vertical axis. Diagonal or curved roads need a different scheme.
- **Single-camera, no occlusion handling beyond ByteTrack.** Heavy
  congestion or large occluders (overpasses, trucks blocking smaller
  vehicles) will degrade tracking.


## Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) — detection
- [Roboflow Supervision](https://github.com/roboflow/supervision) — tracking, line zones, annotators
- [ByteTrack](https://github.com/ifzhang/ByteTrack) — multi-object tracking
