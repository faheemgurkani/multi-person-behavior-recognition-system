import grpc
from concurrent import futures
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RUN_ID = os.environ.get('MBRS_RUN_ID', 'current_run')  # Fixed ID for consistency

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

class VizServicer(pb2_grpc.VisualizationServiceServicer):
    def __init__(self):
        print('VisualizationService ready (frame storage disabled)')

    def AnnotateFrame(self, request, context):
        # Frame processing disabled - no image storage
        # Just acknowledge the request without saving
        return pb2.Ack(ok=True, msg='processed (no storage)')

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