# Multi-person Behavior Recognition System

A modular, offline, gRPC-based system for multi-person behavior analysis from images and videos. The pipeline detects people, tracks them across frames, estimates pose (optionally via ViTPose), extracts features or keypoints, predicts per-person behavior (optionally via TimeSformer), and stores results.

The intended use-cases include:

- Analyzing crowd behavior in images/videos (e.g., meetings, conferences, work floors)
- Classifying whether people are actively "listening" (meeting/conference) or "working" (on a task)

This repository includes a complete runnable scaffold with a single-command runner, optional integrations for ViTPose and TimeSformer, and clear input/output conventions.

---

## Folder structure

```
├── README.md
├── requirements.txt
├── protos/
│   └── services.proto
├── scripts/
│   └── generate_proto.sh
├── models/
│   ├── weights/
│   │   ├── yolov8n.pt                           # required for detection
│   │   ├── hrnet_w32_coco_256x192-*.pth         # optional - MMPose (pose)
│   │   └── stgcn_*ntu60*.pth                    # optional - MMAction2 (behavior)
│   └── config_files/
│       ├── hrnet_w32_coco_256x192.py            # MMPose config
│       └── stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d.py  # ST-GCN config
├── services/
│   ├── orchestrator_service.py              # orchestrates the full pipeline via gRPC
│   ├── detection_service.py                 # YOLOv8 person detection
│   ├── tracking_service.py                  # simple multi-object tracker
│   ├── pose_service.py                      # pose estimation (ViTPose optional; fallback heuristic)
│   ├── feature_service.py                   # bbox-based features (fallback when no pose)
│   ├── behavior_service.py                  # behavior classification (TimeSformer optional; fallback heuristic)
│   ├── aggregation_service.py               # aggregate per-person behaviors (optional)
│   ├── storage_service.py                   # logs results to SQLite
│   ├── visualization_service.py             # frame processing service (no image storage)
│   └── frame_source_service.py              # frame source helper (minimal implementation)
├── clients/
│   └── local_run.py                         # convenience wrapper to run the orchestrator
├── generated/                               # auto-generated gRPC stubs (services_pb2*.py)
├── utils/                                   # utility modules and helper functions
│   ├── grpc_helpers.py                      # gRPC connection utilities
│   ├── tracking.py                          # tracking algorithm implementations
│   ├── viz.py                               # visualization helper functions
│   └── model_weight_download.py             # model weight download utilities
├── tests/                                   # test files and test utilities
│   └── package_import_tests.py              # package import validation tests
├── input/                                   # place input images/videos here
└── output/                                  # results: storage.db, meta/
```

---

## System architecture

- Offline, microservice-style pipeline using gRPC for service boundaries
- Each stage runs as an independent service on a dedicated TCP port (localhost)
- An orchestrator client (`services/orchestrator_service.py`) streams frames through the services
- All services are language-agnostic at the API level (defined in `protos/services.proto`)

Data flow per frame:

1. Frame source (file/webcam) → JPEG bytes
2. DetectionService (YOLOv8) → person bounding boxes
3. TrackingService → per-person track IDs across frames
4. PoseService (optional ViTPose) → per-person keypoints
5. FeatureService (fallback) → bbox features if no pose
6. BehaviorService (optional TimeSformer) → per-person label + confidence
7. StorageService (SQLite) → persistent logs
8. VisualizationService → frame processing acknowledgment (no image storage)

Ports (defaults):

- Detection: 50051
- Tracking: 50052
- Pose: 50053
- Feature: 50054
- Behavior: 50055
- Aggregation: 50056
- Storage: 50057
- Visualization: 50058

---

## Pipeline overview

Given a frame (from `input/` video or image):

- Detect persons with YOLOv8n (`models/weights/yolov8n.pt`)
- Assign consistent IDs with a lightweight tracker
- For each tracked person:
  - Crop the person region and run pose estimation (ViTPose if configured; otherwise fallback heuristic keypoints)
  - Build behavior features:
    - If pose is available: flatten keypoints into `[x, y, score, ...]`
    - Otherwise: fallback to bbox-derived features via `FeatureService`
  - Predict behavior with TimeSformer (if configured) or heuristic fallback
  - Store results to `output/storage.db` and append summary row to `output/meta/*.jsonl`
- Process frame through visualization service (no image storage)

---

## Requirements

Core (listed in `requirements.txt`):

- grpcio, grpcio-tools, protobuf
- opencv-python, numpy
- ultralytics (YOLOv8)

Optional (for real pose/action models):

- torch, torchvision
- transformers, huggingface-hub
- python-dotenv

You can run the entire system without the heavy optional deps; the pipeline will gracefully fall back to simple heuristics.

---

## Installation

Create a virtual environment and install requirements:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Place model weights in `models/weights/`:

- Required: `yolov8n.pt`
- Optional: `hrnet_w32_coco_256x192-*.pth`, `stgcn_*ntu60*.pth`

Generate gRPC stubs (or let the runner generate them automatically):

```bash
bash scripts/generate_proto.sh
```

---

## Input/Output conventions

- Input: put images/videos under `input/` (supports: .jpg, .jpeg, .png, .mp4, .avi, .mov, .mkv)
- Output:
  - `output/storage.db` — SQLite with table `behaviors(track_id, label, confidence, timestamp)`
  - `output/meta/*.jsonl` — per-run summary rows `{source, track_id, label, confidence}`
  - `output/meta/comprehensive_results_*.json` — comprehensive metadata and analysis results

**Note**: Frame images are not stored to disk. The system focuses on behavior analysis and metadata generation without visual output accumulation.

---

## Running the system

### Recommended: single command

```bash
python scripts/run_all.py
```

This will:

- Generate gRPC stubs if needed
- Start all services on localhost ports (50051–50058)
- Process all media under `input/`
- Save results under `output/`
- Shut everything down on exit

Override directories via environment variables:

```bash
export MBRS_INPUT_DIR=/absolute/path/to/input
export MBRS_OUTPUT_DIR=/absolute/path/to/output
python scripts/run_all.py
```

### Manual (advanced)

Start services in separate terminals:

```bash
python services/detection_service.py
python services/tracking_service.py
python services/pose_service.py
python services/feature_service.py
python services/behavior_service.py
python services/aggregation_service.py
python services/storage_service.py
python services/visualization_service.py
```

Run the orchestrator:

```bash
python services/orchestrator_service.py    # processes files in input/ by default
```

Use the client convenience wrapper:

```bash
python clients/local_run.py
```

### Testing

Run the package import tests to verify your environment:

```bash
python tests/package_import_tests.py
```

---

## Utility modules and testing

### Utils directory

The `utils/` directory contains helper modules:

- `grpc_helpers.py` - Utilities for gRPC connections and service management
- `tracking.py` - Implementation of tracking algorithms for multi-object tracking
- `viz.py` - Visualization helper functions for drawing bounding boxes and annotations
- `model_weight_download.py` - Utilities for downloading and managing model weights

### Testing

The `tests/` directory contains:

- `package_import_tests.py` - Validation tests to ensure all required packages can be imported correctly

## Protocol definitions (summary)

See `protos/services.proto`. Key messages:

- Frame: JPEG bytes + timestamp
- BoundingBox, DetectionResult
- Track, Tracks
- Crop: JPEG bytes of a person crop
- Keypoint, Keypoints
- FeatureSequence: flattened features for behavior model
- BehaviorResult, SceneSummary

Services (unary RPCs):

- DetectionService.DetectFrame(Frame) → DetectionResult
- TrackingService.UpdateDetections(DetectionResult) → Tracks
- PoseService.EstimatePose(Crop) → Keypoints
- FeatureService.ExtractFeatures(Tracks) → FeatureSequence
- BehaviorService.PredictBehavior(FeatureSequence) → BehaviorResult
- AggregationService.AggregateBehaviors(BehaviorResults) → SceneSummary
- StorageService.LogResult(BehaviorResult) → Ack
- VisualizationService.AnnotateFrame(Frame) → Ack

---

## Optional model integrations

The system will automatically use the real models if these environment variables are set and files exist. Otherwise it falls back to heuristics.

### Pose: ViTPose (Default)

The system now uses ViTPose as the default pose estimation model, which provides state-of-the-art pose estimation performance.

**Setup:**

1. Create a `.env` file in the project root
2. Add your Hugging Face token: `HF_TOKEN=your_token_here`
3. Get your token from: https://huggingface.co/settings/tokens

```bash
# Create .env file
echo "HF_TOKEN=your_actual_token_here" > .env
```

**Effects:**

- `services/pose_service.py` loads ViTPose via Hugging Face Transformers and outputs real keypoints per person
- Automatically uses GPU if available, falls back to CPU
- No need to download or configure model weights manually

**Fallback:**

- If ViTPose is not configured, the system will return empty keypoints and skip behavior analysis

### Behavior: TimeSformer (Video Action Recognition)

The system now uses TimeSformer for video-based action recognition, which provides state-of-the-art performance on action classification tasks.

**Setup:**

1. Ensure your `.env` file contains `HF_TOKEN=your_token_here`
2. The same Hugging Face token used for ViTPose will work for TimeSformer

**How it works:**

- **Frame Collection**: For each detected person, the system collects cropped images across multiple video frames
- **Larger Cropping**: People are cropped with 30% padding around the YOLO bounding box for better context
- **Sequence Processing**: After collecting 8 frames, TimeSformer processes the sequence to classify actions
- **Action Labels**: Uses Kinetics-400 dataset classes (400+ action categories)

**Effects:**

- `services/behavior_service.py` now processes video sequences of cropped person images
- Automatically handles frame collection and sequence management per person
- Provides real-time action classification as sequences become available

**Technical Details:**

- **Model**: `facebook/timesformer-base-finetuned-k400`
- **Input**: 8 evenly-spaced frames per person sequence
- **Output**: Action label + confidence score
- **Device**: Automatically uses GPU if available, falls back to CPU

---

## Configuration

Environment variables:

- `MBRS_INPUT_DIR` — input directory (default: `input/`)
- `MBRS_OUTPUT_DIR` — output directory (default: `output/`)
- `HF_TOKEN` — Hugging Face token for ViTPose and TimeSformer models (required for pose estimation and action recognition)

Model/device notes:

- Detection runs YOLOv8n on CPU by default; to use GPU, edit `services/detection_service.py` and set `device='0'` in the YOLO `predict` call.

---

## Storage and outputs

- SQLite DB at `output/storage.db` with per-person `BehaviorResult` rows
- **Comprehensive JSON metadata** under `output/meta/comprehensive_results_*.json` containing:
  - Video processing summary and statistics
  - Per-frame detection and behavior data
  - Per-track analysis across the entire video sequence
  - Detection, pose, and behavior confidence metrics
- Run summaries under `output/meta/*.jsonl`

**File Management**: The system uses fixed filenames (`current_run`) to avoid accumulation of output files. Each pipeline run overwrites the previous results, keeping the output directory clean.

Quick inspection:

```bash
# View comprehensive results
cat output/meta/comprehensive_results_*.json | jq '.'

# View SQLite results
sqlite3 output/storage.db "SELECT * FROM behaviors ORDER BY timestamp DESC LIMIT 10;"

# View run summaries
tail -n 20 output/meta/*.jsonl
```

---

## Troubleshooting

- Missing YOLO weights: place `yolov8n.pt` in `models/weights/` (exact path used by `detection_service.py`)
- Ports busy: 50051–50058; stop existing processes or change the port in service files
- Python command: prefer `python3` if `python` is unavailable on your system
- gRPC stubs missing: `bash scripts/generate_proto.sh` (run from project root)
- ViTPose not working: ensure `HF_TOKEN` is set in `.env` file and you have internet access for model download
- TimeSformer not working: ensure `HF_TOKEN` is set in `.env` file and you have internet access for model download

---

## Roadmap

- ByteTrack or DeepSORT integration for more robust tracking
- gRPC streaming for higher throughput (frame streams, server-side streaming)
- Output video rendering with overlays (ffmpeg/opencv)
- Configurable behavior label sets and scene-level aggregation
- Docker Compose for one-command multi-service spin-up

---

## License

This repository is provided for research and prototyping. Review third-party model licenses (Ultralytics, ViTPose, TimeSformer) before production use.
