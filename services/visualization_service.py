import grpc
from concurrent import futures
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
from utils.grpc_helpers import jpeg_bytes_to_frame
import cv2
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = Path(os.environ.get('MBRS_OUTPUT_DIR', str(ROOT_DIR / 'output')))
OUTPUT_DIR = OUTPUT_ROOT / 'frames'
RUN_ID = os.environ.get('MBRS_RUN_ID', str(int(time.time() * 1000)))

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

class VizServicer(pb2_grpc.VisualizationServiceServicer):
    def __init__(self):
        print('VisualizationService ready')
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    def AnnotateFrame(self, request, context):
        frame = jpeg_bytes_to_frame(request.data)
        # Save frame with timestamp-based filename
        ts = str(int(time.time() * 1000))
        out_path = OUTPUT_DIR / f'{RUN_ID}_{ts}.jpg'
        cv2.imwrite(str(out_path), frame)
        return pb2.Ack(ok=True,msg='saved')

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_VisualizationServiceServicer_to_server(VizServicer(), server)
    server.add_insecure_port('[::]:50058')
    server.start()
    print('VisualizationService started on 50058')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 