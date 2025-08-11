import grpc
from concurrent import futures
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
from utils.grpc_helpers import jpeg_bytes_to_frame
import numpy as np
import cv2
import os
from pathlib import Path

# Optional MMPose integration (required now for pose inference)
MMPOSE_AVAILABLE = False
POSE_INFER = None

ROOT_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT_DIR / 'models' / 'weights'
CONFIG_DIR = ROOT_DIR / 'models' / 'config_files'
DEFAULT_HRNET = next(WEIGHTS_DIR.glob('hrnet_w32_coco_256x192*.pth'), None)
MMPOSE_CONFIG = os.environ.get('MBRS_MMPOSE_CONFIG', str(next(CONFIG_DIR.glob('**/hrnet_w32_coco_256x192*.py'), '')))
MMPOSE_CKPT = os.environ.get('MBRS_MMPOSE_CKPT', str(DEFAULT_HRNET) if DEFAULT_HRNET else '')

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

try:
    if MMPOSE_CONFIG and MMPOSE_CKPT and os.path.exists(MMPOSE_CONFIG) and os.path.exists(MMPOSE_CKPT):
        print(f'[Pose] Initializing MMPose HRNet from {MMPOSE_CKPT} (config={MMPOSE_CONFIG})')
        from mmpose.apis import init_model as mmpose_init_model
        from mmpose.apis import inference_top_down_pose_model
        _pose_model = mmpose_init_model(MMPOSE_CONFIG, MMPOSE_CKPT, device='cpu')

        def _infer_keypoints(image_bgr):
            h, w = image_bgr.shape[:2]
            person_results = [{'bbox': np.array([0, 0, w, h])}]
            pose_results, _ = inference_top_down_pose_model(_pose_model, image_bgr, person_results, bbox_thr=0.0, format='xyxy')
            if not pose_results:
                return None
            kps = pose_results[0]['keypoints']  # (K,3)
            return kps

        POSE_INFER = _infer_keypoints
        MMPOSE_AVAILABLE = True
        print('[Pose] HRNet ready')
    else:
        print('[Pose][ERROR] HRNet not configured (set MBRS_MMPOSE_CONFIG / MBRS_MMPOSE_CKPT). Pose inference unavailable.')
except Exception as e:
    print(f'[Pose][ERROR] Failed to initialize HRNet: {e}. Pose inference unavailable.')
    MMPOSE_AVAILABLE = False


class PoseServicer(pb2_grpc.PoseServiceServicer):
    def __init__(self):
        if MMPOSE_AVAILABLE:
            print('PoseService initialized with MMPose (HRNet)')
        else:
            print('PoseService initialized without HRNet (pose calls will return empty)')

    def EstimatePose(self, request, context):
        frame = jpeg_bytes_to_frame(request.data)
        if frame is None:
            print('[Pose][ERROR] Received empty crop')
            return pb2.Keypoints(kps=[], person_id=request.track_temp if request.track_temp else 0)

        if MMPOSE_AVAILABLE and POSE_INFER is not None:
            try:
                kps = POSE_INFER(frame)
            except Exception as e:
                print(f'[Pose][ERROR] HRNet inference failed: {e}')
                kps = None
            if kps is None:
                print('[Pose][ERROR] HRNet returned no keypoints')
                return pb2.Keypoints(kps=[], person_id=request.track_temp if request.track_temp else 0)
            print(f'[Pose] HRNet inference OK: K={kps.shape[0]}')
            out = [pb2.Keypoint(x=float(x), y=float(y), score=float(s)) for (x, y, s) in kps]
            return pb2.Keypoints(kps=out, person_id=request.track_temp if request.track_temp else 0)

        # HRNet not available or failed earlier
        return pb2.Keypoints(kps=[], person_id=request.track_temp if request.track_temp else 0)


def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_PoseServiceServicer_to_server(PoseServicer(), server)
    server.add_insecure_port('[::]:50053')
    server.start()
    print('PoseService started on 50053')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 