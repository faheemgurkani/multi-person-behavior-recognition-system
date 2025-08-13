import grpc
from concurrent import futures
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
import sqlite3
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = Path(os.environ.get('MBRS_OUTPUT_DIR', str(ROOT_DIR / 'output')))
RUN_ID = os.environ.get('MBRS_RUN_ID', 'current_run')  # Fixed ID to overwrite files instead of accumulating
DB_PATH = OUTPUT_ROOT / f'storage_{RUN_ID}.db'

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

class StorageServicer(pb2_grpc.StorageServiceServicer):
    def __init__(self):
        os.makedirs(DB_PATH.parent, exist_ok=True)
        self.conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
        c = self.conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS behaviors (track_id INTEGER, label TEXT, confidence REAL, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
        self.conn.commit()

    def LogResult(self, request, context):
        c = self.conn.cursor()
        c.execute('INSERT INTO behaviors (track_id,label,confidence) VALUES (?,?,?)', (request.track_id, request.label, request.confidence))
        self.conn.commit()
        return pb2.Ack(ok=True, msg='logged')

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_StorageServiceServicer_to_server(StorageServicer(), server)
    server.add_insecure_port('[::]:50057')
    server.start()
    print('StorageService started on 50057')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 