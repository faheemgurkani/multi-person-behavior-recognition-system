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

class AggregationServicer(pb2_grpc.AggregationServiceServicer):
    def __init__(self):
        pass

    def AggregateBehaviors(self, request, context):
        # In generated stubs the repeated BehaviorResult message might be wrapped; but here assume request is list-like
        # For simplicity request is a wrapper of a single BehaviorResult when called by orchestrator
        brs = request.behaviors if hasattr(request, 'behaviors') else []
        total = len(brs)
        listening = sum(1 for b in brs if b.label=='listening') if total>0 else 0
        working = sum(1 for b in brs if b.label=='working') if total>0 else 0
        ratio = listening/total if total>0 else 0
        return pb2.SceneSummary(total_people=total, listening_count=listening, working_count=working, listening_ratio=ratio)

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_AggregationServiceServicer_to_server(AggregationServicer(), server)
    server.add_insecure_port('[::]:50056')
    server.start()
    print('AggregationService started on 50056')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 