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
├── LICENSE
├── .gitignore
├── protos/
│   └── services.proto
├── scripts/
│   ├── run_all.py                           # main runner script for the entire pipeline
│   └── generate_proto.sh                    # generates gRPC stubs from proto files
├── models/
│   ├── weights/
│   │   ├── yolov8n.pt                       # required for detection
│   │   ├── hrnet_w32_coco_256x192-c78dce93_20200708.pth  # optional - MMPose (pose)
│   │   └── stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221129-484a394a.pth  # optional - MMAction2 (behavior)
│   └── config_files/
│       ├── hrnet_w32_coco_256x192.py        # MMPose config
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
│   ├── frame_source_service.py              # frame source helper (minimal implementation)
│   └── report_generator_service.py          # generates user-friendly reports from technical outputs
├── clients/
│   └── local_run.py                         # convenience wrapper to run the orchestrator
├── generated/                               # auto-generated gRPC stubs (services_pb2*.py)
│   ├── services_pb2.py                      # gRPC message classes
│   ├── services_pb2_grpc.py                 # gRPC service classes
│   └── __init__.py
├── utils/                                   # utility modules and helper functions
│   ├── grpc_helpers.py                      # gRPC connection utilities
│   ├── tracking.py                          # tracking algorithm implementations
│   ├── viz.py                               # visualization helper functions
│   ├── model_weight_download.py             # model weight download utilities
│   ├── generate_report.py                   # generates comprehensive analysis reports
│   ├── generate_visual_output.py            # creates annotated videos/images with behavior labels
│   ├── video_cutter.py                      # utility for cutting videos to specific durations
│   ├── preview_video.py                     # video preview utility
│   └── test_video.py                        # video testing utility
├── tests/                                   # test files and test utilities
│   ├── package_import_tests.py              # package import validation tests
│   ├── api_based_inference_tests.py         # API-based inference testing
│   └── rough.py                             # development/testing scratch file
├── input/                                   # place input images/videos here
│   ├── sample_image.jpg                     # sample input image
│   ├── sample_video.mp4                     # sample input video
│   ├── sample_video_1.mp4                   # additional sample videos
│   ├── sample_video_2.mp4
│   ├── sample_video_cut.mp4                 # cut versions of sample videos
│   ├── sample_video_1_cut.mp4
│   └── sample_video_2_cut.mp4
├── output/                                  # results: storage.db, meta/, reports/, visual_outputs/
│   ├── storage_current_run.db               # SQLite database with behavior results
│   ├── meta/                                # metadata and comprehensive results
│   │   ├── comprehensive_results_current_run.json  # detailed analysis results
│   │   ├── results_current_run.jsonl        # per-run summary in JSONL format
│   │   ├── executive_summary_current_run.md # executive summary markdown
│   │   └── executive_summary_standalone.md  # standalone executive summary
│   ├── reports/                             # user-friendly reports
│   │   └── user_friendly_report_*.md        # timestamped user-friendly reports
│   └── visual_outputs/                      # annotated videos and images
│       ├── sample_video_2_cut_annotated.mp4 # annotated video with behavior labels
│       └── preview_frames/                  # individual annotated frames
│           ├── frame_031.jpg                # sample annotated frames
│           ├── frame_062.jpg
│           └── frame_093.jpg
└── env/                                     # conda environment (if using conda)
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
7. AggregationService → aggregate behaviors across people
8. StorageService (SQLite) → persistent logs
9. VisualizationService → frame processing acknowledgment (no image storage)
10. ReportGeneratorService → user-friendly reports and visual outputs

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
  - Store results to `output/storage_current_run.db` and append summary row to `output/meta/*.jsonl`
- Process frame through visualization service (no image storage)
- Generate comprehensive reports and visual outputs

---

## Requirements

Core (listed in `requirements.txt`):

- grpcio, grpcio-tools, protobuf
- opencv-python, numpy
- ultralytics (YOLOv8)
- torch>=1.12.0, torchvision
- transformers, huggingface-hub
- pillow, python-dotenv
- av (for video processing)

Optional (for real pose/action models):

- mmcv, mmpose, mmaction2 (commented out in requirements.txt)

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
- Optional: `hrnet_w32_coco_256x192-c78dce93_20200708.pth`, `stgcn_8xb16-joint-u100-80e_ntu60-xsub-keypoint-2d_20221129-484a394a.pth`

Generate gRPC stubs (or let the runner generate them automatically):

```bash
bash scripts/generate_proto.sh
```

---

## Input/Output conventions

- Input: put images/videos under `input/` (supports: .jpg, .jpeg, .png, .mp4, .avi, .mov, .mkv)
- Output:
  - `output/storage_current_run.db` — SQLite with table `behaviors(track_id, label, confidence, timestamp)`
  - `output/meta/results_current_run.jsonl` — per-run summary rows `{source, track_id, label, confidence}`
  - `output/meta/comprehensive_results_current_run.json` — comprehensive metadata and analysis results
  - `output/meta/executive_summary_current_run.md` — executive summary in markdown format
  - `output/reports/user_friendly_report_*.md` — timestamped user-friendly reports
  - `output/visual_outputs/` — annotated videos and images with behavior labels
  - `output/visual_outputs/preview_frames/` — individual annotated frames

**Note**: Frame images are not stored to disk by default. The system focuses on behavior analysis and metadata generation, but can generate visual outputs when requested.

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
- Generate comprehensive reports and visual outputs
- Shut everything down on exit

Override directories via environment variables:

```bash
export MBRS_INPUT_DIR=/absolute/path/to/input
export MBRS_OUTPUT_DIR=/absolute/path/to/output
python scripts/run_all.py
```

**Process Specific Video**: To process only a specific video file:

```bash
export MBRS_SPECIFIC_VIDEO=sample_video.mp4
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
python services/report_generator_service.py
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

Run API-based inference tests:

```bash
python tests/api_based_inference_tests.py
```

---

## Utility modules and testing

### Utils directory

The `utils/` directory contains helper modules:

- `grpc_helpers.py` - Utilities for gRPC connections and service management
- `tracking.py` - Implementation of tracking algorithms for multi-object tracking
- `viz.py` - Visualization helper functions for drawing bounding boxes and annotations
- `model_weight_download.py` - Utilities for downloading and managing model weights
- `generate_report.py` - Generates comprehensive analysis reports from pipeline outputs
- `generate_visual_output.py` - Creates annotated videos and images with behavior labels
- `video_cutter.py` - Utility for cutting videos to specific durations with FFmpeg/OpenCV support
- `preview_video.py` - Video preview utility for development and testing
- `test_video.py` - Video testing utility for validation

### Testing

The `tests/` directory contains:

- `package_import_tests.py` - Validation tests to ensure all required packages can be imported correctly
- `api_based_inference_tests.py` - Comprehensive API testing for all services with detailed validation
- `rough.py` - Development and testing scratch file for experimental features

**Testing Features:**

- **Package Validation**: Ensures all dependencies are properly installed and importable
- **API Testing**: Comprehensive testing of all gRPC services and their functionality
- **Development Support**: Scratch files for testing new features and debugging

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
- **Input**: 8 evenly-spaced frames per person sequence with 30% padding around bounding boxes
- **Output**: Action label + confidence score from 400+ Kinetics-400 action categories
- **Device**: Automatically uses GPU if available, falls back to CPU
- **Performance**: State-of-the-art video action recognition with real-time processing capabilities

---

## Configuration

Environment variables:

- `MBRS_INPUT_DIR` — input directory (default: `input/`)
- `MBRS_OUTPUT_DIR` — output directory (default: `output/`)
- `MBRS_RUN_ID` — run identifier for output files (default: `current_run`)
- `MBRS_SPECIFIC_VIDEO` — process only a specific video file (optional, for targeted processing)
- `HF_TOKEN` — Hugging Face token for ViTPose and TimeSformer models (required for pose estimation and action recognition)

Model/device notes:

- Detection runs YOLOv8n on CPU by default; to use GPU, edit `services/detection_service.py` and set `device='0'` in the YOLO `predict` call.

---

## Storage and outputs

- SQLite DB at `output/storage_current_run.db` with per-person `BehaviorResult` rows
- **Comprehensive JSON metadata** under `output/meta/comprehensive_results_current_run.json` containing:
  - Video processing summary and statistics
  - Per-frame detection and behavior data
  - Per-track analysis across the entire video sequence
  - Detection, pose, and behavior confidence metrics
  - **Enhanced behavior analysis** with per-person behavior summaries using majority voting
- Run summaries under `output/meta/results_current_run.jsonl`
- Executive summaries under `output/meta/executive_summary_current_run.md`

### Behavior-Based Summaries

The system now generates comprehensive behavior summaries for each detected person:

- **Majority Voting for Video Inputs**: Aggregates multiple behavior predictions across frames to determine the most prevalent behavior
- **Single Prediction Handling for Images**: Direct behavior classification for image inputs
- **Per-Person Behavior Analysis**: Individual summaries showing dominant behavior, behavior counts, and confidence metrics
- **Overall Scene Statistics**: Comprehensive behavior distribution across all people

### 📊 User-Friendly Reports

**NEW**: The system now automatically generates **easy-to-understand reports** alongside technical outputs:

**Report Types Generated:**

- **Comprehensive User-Friendly Reports**: Detailed analysis in plain English with performance ratings
- **Executive Summaries**: Quick overview for decision-makers and stakeholders
- **Key Insights**: Automatic generation of meaningful insights and recommendations
- **Performance Assessment**: Clear status indicators (Excellent/Good/Fair/Poor)
- **Behavior Analysis**: Per-person behavior summaries with majority voting for videos

- **📄 Comprehensive User-Friendly Report**: Detailed analysis in plain English with performance ratings
- **📊 Executive Summary**: Quick overview for decision-makers and stakeholders
- **🎯 Key Insights**: Automatic generation of meaningful insights and recommendations
- **📈 Performance Assessment**: Clear status indicators (Excellent/Good/Fair/Poor)

**Perfect for non-technical users** - no technical knowledge required to understand results!

### 🎬 Visual Outputs

**NEW**: The system now generates **annotated videos and images** with behavior classifications:

**Visual Output Features:**

- **Annotated Videos**: MP4/AVI videos with bounding boxes, behavior labels, and confidence scores
- **Annotated Images**: JPG images with behavior classifications and visual indicators
- **Preview Frames**: Individual annotated frames for detailed analysis
- **Enhanced Text Rendering**: Large, readable text elements optimized for presentations
- **Color-Coded Confidence**: Different colors represent confidence levels for easy interpretation
- **Professional Quality**: 4K-ready output suitable for stakeholder presentations

- **📹 Annotated Videos**: Videos with bounding boxes, behavior labels, and confidence scores
- **🖼️ Annotated Images**: Images with behavior classifications and visual indicators
- **🎨 Color-Coded Confidence**: Different colors represent confidence levels for easy interpretation
- **🔲 Bounding Boxes**: Visual representation of person detection and tracking

**Perfect for visual verification and stakeholder presentations** - see exactly what the system detected!

### 🎨 Enhanced Text Visibility

**NEW**: The system now features **enhanced text rendering** for better visibility in all output formats:

- **Larger Font Sizes**: All text elements are 50-100% larger for better readability
- **Enhanced Thickness**: Increased font thickness for improved visibility on high-resolution displays
- **Optimized Spacing**: Better spacing between text elements for cleaner appearance
- **4K Ready**: Optimized for high-resolution displays and professional presentations
- **Color-Coded Elements**: Different colors for confidence levels, behavior labels, and status indicators

**Text Elements Enhanced:**

- Behavior labels: 3.0 scale, 6 thickness
- Confidence scores: 2.0 scale, 4 thickness
- Track IDs: 1.5 scale, 4 thickness
- Frame counters: 2.5 scale, 5 thickness
- Processing status: 2.0 scale, 4 thickness

### 📁 Output File Management

The system uses fixed filenames (`current_run`) to avoid accumulation of output files. Each pipeline run overwrites the previous results, keeping the output directory clean:

- `storage_current_run.db` - Current run database
- `comprehensive_results_current_run.json` - Current run comprehensive results
- `results_current_run.jsonl` - Current run summary
- `executive_summary_current_run.md` - Current run executive summary

For detailed information about the behavior summary functionality, see [BEHAVIOR_SUMMARIES.md](BEHAVIOR_SUMMARIES.md).  
For user-friendly reporting, see [USER_FRIENDLY_REPORTS.md](USER_FRIENDLY_REPORTS.md).  
For visual outputs, see [VISUAL_OUTPUTS.md](VISUAL_OUTPUTS.md).

Quick inspection:

```bash
# View comprehensive results
cat output/meta/comprehensive_results_current_run.json | jq '.'

# View SQLite results
sqlite3 output/storage_current_run.db "SELECT * FROM behaviors ORDER BY timestamp DESC LIMIT 10;"

# View run summaries
tail -n 20 output/meta/results_current_run.jsonl

# View executive summary
cat output/meta/executive_summary_current_run.md

# View user-friendly reports
ls -la output/reports/
```

---

## Additional utilities

### Video Processing

- **Video Cutter**: `utils/video_cutter.py` - Cut videos to specific durations using FFmpeg or OpenCV
- **Visual Output Generation**: `utils/generate_visual_output.py` - Generate annotated videos and images from existing results
- **Report Generation**: `utils/generate_report.py` - Generate comprehensive analysis reports

### Enhanced Utilities

- **Video Cutter**: Advanced video processing with FFmpeg/OpenCV support, automatic format detection
- **Visual Output Generation**: Standalone tool for creating annotated videos/images from existing results
- **Report Generation**: Independent report generation from comprehensive results files
- **Preview & Testing**: Development utilities for video preview and testing workflows

### Standalone Usage

You can use utilities independently:

```bash
# Cut videos in input directory
python utils/video_cutter.py --duration 30 --input input/

# Generate visual outputs from existing results
python utils/generate_visual_output.py --type video

# Generate reports from existing results
python utils/generate_report.py
```

---

## Troubleshooting

- Missing YOLO weights: place `yolov8n.pt` in `models/weights/` (exact path used by `detection_service.py`)
- Ports busy: 50051–50058; stop existing processes or change the port in service files
- Python command: prefer `python3` if `python` is unavailable on your system
- gRPC stubs missing: `bash scripts/generate_proto.sh` (run from project root)
- ViTPose not working: ensure `HF_TOKEN` is set in `.env` file and you have internet access for model download
- TimeSformer not working: ensure `HF_TOKEN` is set in `.env` file and you have internet access for model download
- Video processing issues: ensure `av` package is installed for video frame extraction
- Report generation issues: check that output directories exist and have write permissions

---

## Enhanced System Capabilities

### 🚀 Performance Improvements

- **Enhanced Text Visibility**: 50-100% larger text elements for better readability
- **4K Video Support**: Optimized for high-resolution displays and professional presentations
- **Real-time Processing**: Efficient frame processing with optimized service communication
- **Advanced Video Formats**: Support for MP4, AVI, MOV, MKV with automatic codec selection

### 📊 Advanced Analytics

- **Behavior Summaries**: Per-person behavior analysis with majority voting for videos
- **Confidence Metrics**: Detailed confidence scoring and performance assessment
- **Executive Reports**: Stakeholder-friendly summaries with actionable insights
- **Visual Verification**: Annotated outputs for result validation and presentations

### 🔧 Development Features

- **Comprehensive Testing**: API validation and package import testing
- **Development Utilities**: Video preview, testing, and debugging tools
- **Flexible Configuration**: Environment-based configuration for different deployment scenarios
- **Standalone Tools**: Independent utilities for specific use cases

## Roadmap

- ByteTrack or DeepSORT integration for more robust tracking
- gRPC streaming for higher throughput (frame streams, server-side streaming)
- Output video rendering with overlays (ffmpeg/opencv)
- Configurable behavior label sets and scene-level aggregation
- Docker Compose for one-command multi-service spin-up
- Enhanced video processing capabilities with more format support
- Real-time processing capabilities for live video streams

---

## License

This repository is provided for research and prototyping. Review third-party model licenses (Ultralytics, ViTPose, TimeSformer) before production use.
