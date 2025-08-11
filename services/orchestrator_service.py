# Orchestrator: single-process example that calls each service sequentially via gRPC.
import grpc
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
from utils.grpc_helpers import frame_to_jpeg_bytes
import cv2
import os
import json

DETECTION_ADDR = 'localhost:50051'
TRACKING_ADDR = 'localhost:50052'
POSE_ADDR = 'localhost:50053'
FEATURE_ADDR = 'localhost:50054'
BEHAVIOR_ADDR = 'localhost:50055'
STORAGE_ADDR = 'localhost:50057'
VIZ_ADDR = 'localhost:50058'

INPUT_DIR = os.environ.get('MBRS_INPUT_DIR', '../input')
OUTPUT_DIR = os.environ.get('MBRS_OUTPUT_DIR', '../output')
RUN_ID = os.environ.get('MBRS_RUN_ID', str(int(time.time() * 1000)))
META_DIR = os.path.join(OUTPUT_DIR, 'meta')

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)


def _list_media_files(input_dir):
    exts = {'.mp4', '.avi', '.mov', '.mkv', '.jpg', '.jpeg', '.png'}
    files = []
    for name in sorted(os.listdir(input_dir)):
        p = os.path.join(input_dir, name)
        if not os.path.isfile(p):
            continue
        if os.path.splitext(p)[1].lower() in exts:
            files.append(p)
    return files


def _flatten_keypoints(kps_msg):
    flat = []
    for kp in kps_msg.kps:
        flat.extend([kp.x, kp.y, kp.score])
    return flat


def _print_stats(src, frame_idx, results):
    total = len(results)
    by_label = {}
    for r in results:
        by_label[r['label']] = by_label.get(r['label'], 0) + 1
    print(f"[RUN {RUN_ID}] {os.path.basename(src)} frame {frame_idx}: total={total} labels={by_label}")
    for r in results:
        print(f"  - track {r['track_id']}: {r['label']} ({r['confidence']:.2f})")


def run(video_path=0):
    print('[Orchestrator] Connecting to services...')
    det_stub = pb2_grpc.DetectionServiceStub(grpc.insecure_channel(DETECTION_ADDR, options=GRPC_OPTIONS))
    track_stub = pb2_grpc.TrackingServiceStub(grpc.insecure_channel(TRACKING_ADDR, options=GRPC_OPTIONS))
    pose_stub = pb2_grpc.PoseServiceStub(grpc.insecure_channel(POSE_ADDR, options=GRPC_OPTIONS))
    beh_stub = pb2_grpc.BehaviorServiceStub(grpc.insecure_channel(BEHAVIOR_ADDR, options=GRPC_OPTIONS))
    storage_stub = pb2_grpc.StorageServiceStub(grpc.insecure_channel(STORAGE_ADDR, options=GRPC_OPTIONS))
    viz_stub = pb2_grpc.VisualizationServiceStub(grpc.insecure_channel(VIZ_ADDR, options=GRPC_OPTIONS))
    print('[Orchestrator] Services connected')

    sources = []
    if isinstance(video_path, str) and os.path.isdir(video_path):
        sources = _list_media_files(video_path)
    else:
        sources = [video_path]

    meta_path = os.path.join(META_DIR, f'results_{RUN_ID}.jsonl')
    with open(meta_path, 'w') as meta_out:
        for src in sources:
            cap = cv2.VideoCapture(src)
            frame_idx = 0
            if not cap.isOpened():
                if isinstance(src, str):
                    img = cv2.imread(src)
                    if img is None:
                        continue
                    frame = img
                    print('[Orchestrator] Detect → Track on single image')
                    frame_msg = pb2.Frame(data=frame_to_jpeg_bytes(frame), timestamp=int(time.time()*1000))
                    det_out = det_stub.DetectFrame(frame_msg)
                    tracks = track_stub.UpdateDetections(det_out)
                    frame_results = []
                    for tr in tracks.tracks:
                        box = tr.boxes[0]
                        x1,y1,x2,y2 = box.x1, box.y1, box.x2, box.y2
                        cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
                        crop = frame[y1:y2, x1:x2]
                        if crop.size==0:
                            continue
                        print(f'[Orchestrator] Pose inference for track {tr.track_id}')
                        crop_msg = pb2.Crop(data=frame_to_jpeg_bytes(crop), track_temp=tr.track_id)
                        kps = pose_stub.EstimatePose(crop_msg)
                        if not kps.kps:
                            print(f'[Orchestrator][ERROR] No keypoints for track {tr.track_id}; skipping behavior')
                            continue
                        feat_vec = _flatten_keypoints(kps)
                        print(f'[Orchestrator] Behavior inference for track {tr.track_id}')
                        feat_msg = pb2.FeatureSequence(track_id=tr.track_id, features=feat_vec)
                        br = beh_stub.PredictBehavior(feat_msg)
                        print(f"[Orchestrator] Store result track {tr.track_id}: {br.label} ({br.confidence:.2f})")
                        storage_stub.LogResult(br)
                        row = {'source': src, 'frame': frame_idx, 'track_id': br.track_id, 'label': br.label, 'confidence': br.confidence}
                        meta_out.write(json.dumps(row)+'\n')
                        frame_results.append({'track_id': br.track_id, 'label': br.label, 'confidence': br.confidence})
                    _print_stats(src, frame_idx, frame_results)
                    print('[Orchestrator] Visualization save frame')
                    viz_stub.AnnotateFrame(pb2.Frame(data=frame_to_jpeg_bytes(frame), timestamp=int(time.time()*1000)))
                continue

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                print(f'[Orchestrator] Frame {frame_idx}: Detect → Track')
                frame_msg = pb2.Frame(data=frame_to_jpeg_bytes(frame), timestamp=int(time.time()*1000))
                det_out = det_stub.DetectFrame(frame_msg)
                tracks = track_stub.UpdateDetections(det_out)
                frame_results = []
                for tr in tracks.tracks:
                    box = tr.boxes[0]
                    x1,y1,x2,y2 = box.x1, box.y1, box.x2, box.y2
                    cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
                    crop = frame[y1:y2, x1:x2]
                    if crop.size==0:
                        continue
                    print(f'[Orchestrator] Frame {frame_idx}: Pose inference for track {tr.track_id}')
                    crop_msg = pb2.Crop(data=frame_to_jpeg_bytes(crop), track_temp=tr.track_id)
                    kps = pose_stub.EstimatePose(crop_msg)
                    if not kps.kps:
                        print(f'[Orchestrator][ERROR] Frame {frame_idx}: No keypoints for track {tr.track_id}; skipping behavior')
                        continue
                    feat_vec = _flatten_keypoints(kps)
                    print(f'[Orchestrator] Frame {frame_idx}: Behavior inference for track {tr.track_id}')
                    feat_msg = pb2.FeatureSequence(track_id=tr.track_id, features=feat_vec)
                    br = beh_stub.PredictBehavior(feat_msg)
                    print(f"[Orchestrator] Frame {frame_idx}: Store result track {tr.track_id}: {br.label} ({br.confidence:.2f})")
                    storage_stub.LogResult(br)
                    row = {'source': src, 'frame': frame_idx, 'track_id': br.track_id, 'label': br.label, 'confidence': br.confidence}
                    meta_out.write(json.dumps(row)+'\n')
                    frame_results.append({'track_id': br.track_id, 'label': br.label, 'confidence': br.confidence})
                _print_stats(src, frame_idx, frame_results)
                print('[Orchestrator] Visualization save frame')
                viz_stub.AnnotateFrame(pb2.Frame(data=frame_to_jpeg_bytes(frame), timestamp=int(time.time()*1000)))
                frame_idx += 1
            cap.release()

if __name__=='__main__':
    run(INPUT_DIR) 