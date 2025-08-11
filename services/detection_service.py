import grpc
from concurrent import futures
import time

import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
from utils.grpc_helpers import frame_to_jpeg_bytes, jpeg_bytes_to_frame
import cv2
import numpy as np
import os
from pathlib import Path

# Use Ultralytics YOLO (ultralytics package)
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / 'models' / 'weights' / 'yolov8n.pt'
MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

_DEVICE = 'cpu'

class DetectionServicer(pb2_grpc.DetectionServiceServicer):
    def __init__(self):
        print(f'[Detection] Initializing YOLOv8 model from {MODEL_PATH}')
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"YOLO model not found at {MODEL_PATH}. Place yolov8n.pt under models/weights/.")
        self.model = YOLO(str(MODEL_PATH))
        print(f'[Detection] YOLOv8 ready (device={_DEVICE})')

    def DetectFrame(self, request, context):
        frame = jpeg_bytes_to_frame(request.data)
        if frame is None:
            print('[Detection] Received empty frame')
            return pb2.DetectionResult(boxes=[])
        h, w = frame.shape[:2]
        print(f'[Detection] Inference start: frame_shape=({h},{w}), device={_DEVICE}')
        results = self.model.predict(source=frame, imgsz=640, device=_DEVICE, conf=0.3, verbose=False)
        boxes = []
        r = results[0]
        if r.boxes is not None and len(r.boxes)>0:
            for box in r.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                score = float(box.conf[0].item())
                cls = int(box.cls[0].item())
                if cls==0: # person
                    bb = pb2.BoundingBox(x1=x1,y1=y1,x2=x2,y2=y2,score=score,class_id=cls)
                    boxes.append(bb)
        print(f'[Detection] Inference done: persons={len(boxes)}')
        return pb2.DetectionResult(boxes=boxes)

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_DetectionServiceServicer_to_server(DetectionServicer(), server)
    server.add_insecure_port('[::]:50051')
    server.start()
    print('DetectionService started on 50051')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 