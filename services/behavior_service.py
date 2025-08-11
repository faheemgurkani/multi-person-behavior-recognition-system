import grpc
from concurrent import futures
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
import os
from pathlib import Path
import numpy as np

# MMAction2 ST-GCN integration (required now for behavior inference)
MMACTION_AVAILABLE = False
PREDICT_ACTION = None

ROOT_DIR = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT_DIR / 'models' / 'weights'
CONFIG_DIR = ROOT_DIR / 'models' / 'config_files'
DEFAULT_STGCN = next(WEIGHTS_DIR.glob('stgcn_*ntu60*joint*2d*.pth'), None)
MMACTION_CONFIG = os.environ.get('MBRS_MMACTION_CONFIG', str(next(CONFIG_DIR.glob('**/stgcn_*joint*u100*keypoint-2d*.py'), '')))
MMACTION_CKPT = os.environ.get('MBRS_MMACTION_CKPT', str(DEFAULT_STGCN) if DEFAULT_STGCN else '')

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)


def _flatten_to_coco_array(kps_flat):
    arr = np.array(kps_flat, dtype=np.float32)
    if arr.size == 17 * 3:
        return arr.reshape(17, 3)
    if arr.size == 17 * 2:
        arr2 = np.zeros((17, 3), dtype=np.float32)
        arr2[:, :2] = arr.reshape(17, 2)
        arr2[:, 2] = 1.0
        return arr2
    return np.zeros((0, 3), dtype=np.float32)


def _coco_to_ntu(coco_kps):
    if coco_kps.shape != (17, 3):
        return np.zeros((25, 3), dtype=np.float32)
    ntu_kps = np.zeros((25, 3), dtype=np.float32)

    def midpoint(i1, i2):
        return (coco_kps[i1] + coco_kps[i2]) / 2.0

    ntu_kps[0] = midpoint(11, 12)
    ntu_kps[1] = midpoint(5, 6)
    ntu_kps[2] = midpoint(5, 6)
    ntu_kps[3] = coco_kps[0]
    ntu_kps[4] = coco_kps[5]
    ntu_kps[5] = coco_kps[7]
    ntu_kps[6] = coco_kps[9]
    ntu_kps[7] = coco_kps[9]
    ntu_kps[8] = coco_kps[6]
    ntu_kps[9] = coco_kps[8]
    ntu_kps[10] = coco_kps[10]
    ntu_kps[11] = coco_kps[10]
    ntu_kps[12] = coco_kps[11]
    ntu_kps[13] = coco_kps[13]
    ntu_kps[14] = coco_kps[15]
    ntu_kps[15] = coco_kps[12]
    ntu_kps[16] = coco_kps[14]
    ntu_kps[17] = coco_kps[16]
    ntu_kps[18] = midpoint(5, 6)
    ntu_kps[19] = coco_kps[9]
    ntu_kps[20] = coco_kps[9]
    ntu_kps[21] = coco_kps[10]
    ntu_kps[22] = coco_kps[10]
    # 23,24 are zeros
    return ntu_kps


try:
    if MMACTION_CONFIG and MMACTION_CKPT and os.path.exists(MMACTION_CONFIG) and os.path.exists(MMACTION_CKPT):
        print(f'[Behavior] Initializing ST-GCN from {MMACTION_CKPT} (config={MMACTION_CONFIG})')
        from mmaction.apis import init_recognizer, inference_recognizer
        _act_model = init_recognizer(MMACTION_CONFIG, MMACTION_CKPT, device='cpu')

        def _predict_from_keypoints(kps_flat):
            coco = _flatten_to_coco_array(kps_flat)
            if coco.size == 0:
                raise ValueError('Invalid COCO keypoints length')
            ntu = _coco_to_ntu(coco)
            keypoint = ntu[:, :2][None, None, :, :]
            keypoint_score = ntu[:, 2][None, None, :]
            inputs = dict(keypoint=keypoint, keypoint_score=keypoint_score)
            result = inference_recognizer(_act_model, inputs)
            label, score = result[0]
            print(f'[Behavior] ST-GCN inference OK: label={label}, score={score:.3f}')
            return label, float(score)

        PREDICT_ACTION = _predict_from_keypoints
        MMACTION_AVAILABLE = True
        print('[Behavior] ST-GCN ready')
    else:
        print('[Behavior][ERROR] ST-GCN not configured (set MBRS_MMACTION_CONFIG / MBRS_MMACTION_CKPT). Behavior inference unavailable.')
except Exception as e:
    print(f'[Behavior][ERROR] Failed to initialize ST-GCN: {e}. Behavior inference unavailable.')
    MMACTION_AVAILABLE = False


class BehaviorServicer(pb2_grpc.BehaviorServiceServicer):
    def __init__(self):
        if MMACTION_AVAILABLE:
            print('BehaviorService (MMAction2 ST-GCN) ready')
        else:
            print('BehaviorService initialized without ST-GCN (PredictBehavior returns unknown)')

    def PredictBehavior(self, request, context):
        if MMACTION_AVAILABLE and PREDICT_ACTION is not None and request.features:
            try:
                label, conf = PREDICT_ACTION(list(request.features))
                return pb2.BehaviorResult(track_id=request.track_id, label=str(label), confidence=float(conf))
            except Exception as e:
                print(f'[Behavior][ERROR] ST-GCN inference failed: {e}')
                return pb2.BehaviorResult(track_id=request.track_id, label='unknown', confidence=0.0)

        print('[Behavior][ERROR] ST-GCN unavailable or empty features; returning unknown')
        return pb2.BehaviorResult(track_id=request.track_id, label='unknown', confidence=0.0)


def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_BehaviorServiceServicer_to_server(BehaviorServicer(), server)
    server.add_insecure_port('[::]:50055')
    server.start()
    print('BehaviorService started on 50055')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 