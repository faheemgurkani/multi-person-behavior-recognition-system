import grpc
from concurrent import futures
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
from utils.tracking import SimpleTracker

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

class TrackingServicer(pb2_grpc.TrackingServiceServicer):
    def __init__(self):
        self.tracker = SimpleTracker()

    def UpdateDetections(self, request, context):
        # request: DetectionResult
        boxes = []
        for b in request.boxes:
            boxes.append([b.x1, b.y1, b.x2, b.y2])
        tracks = self.tracker.update(boxes)
        out_tracks = []
        for t in tracks:
            tb = pb2.Track(track_id=t['id'])
            x1,y1,x2,y2 = t['box']
            tb.boxes.append(pb2.BoundingBox(x1=x1,y1=y1,x2=x2,y2=y2,score=1.0,class_id=0))
            out_tracks.append(tb)
        return pb2.Tracks(tracks=out_tracks)

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_TrackingServiceServicer_to_server(TrackingServicer(), server)
    server.add_insecure_port('[::]:50052')
    server.start()
    print('TrackingService started on 50052')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 