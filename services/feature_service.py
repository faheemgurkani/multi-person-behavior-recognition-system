import grpc
from concurrent import futures
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

class FeatureServicer(pb2_grpc.FeatureServiceServicer):
    def __init__(self):
        print('FeatureService ready')

    def ExtractFeatures(self, request, context):
        # request: Tracks
        # simple feature: for each track, flatten last box coords into features
        if not request.tracks:
            return pb2.FeatureSequence()
        t = request.tracks[0]
        # use first box as features
        b = t.boxes[0]
        feats = [float(b.x1), float(b.y1), float(b.x2), float(b.y2)]
        return pb2.FeatureSequence(track_id=t.track_id, features=feats)

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_FeatureServiceServicer_to_server(FeatureServicer(), server)
    server.add_insecure_port('[::]:50054')
    server.start()
    print('FeatureService started on 50054')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 