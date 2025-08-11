import os
import sys
import subprocess
import time
import signal
import shutil
from pathlib import Path

# ROOT is the project root (parent of this scripts/ directory)
ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable

SERVICES = [
    ('detection', 'services/detection_service.py', '50051'),
    ('tracking', 'services/tracking_service.py', '50052'),
    ('pose', 'services/pose_service.py', '50053'),
    ('feature', 'services/feature_service.py', '50054'),
    ('behavior', 'services/behavior_service.py', '50055'),
    ('aggregation', 'services/aggregation_service.py', '50056'),
    ('storage', 'services/storage_service.py', '50057'),
    ('viz', 'services/visualization_service.py', '50058'),
]

INPUT_DIR = ROOT / 'input'
OUTPUT_DIR = ROOT / 'output'
OUTPUT_FRAMES = OUTPUT_DIR / 'frames'
OUTPUT_META = OUTPUT_DIR / 'meta'
GENERATED_DIR = ROOT / 'generated'
RUN_ID = str(int(time.time() * 1000))


def ensure_dirs():
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_FRAMES.mkdir(parents=True, exist_ok=True)
    OUTPUT_META.mkdir(parents=True, exist_ok=True)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    # Ensure importable package (even though namespace packages would also work)
    init_file = GENERATED_DIR / '__init__.py'
    if not init_file.exists():
        init_file.write_text('')


def fix_generated_imports():
    grpc_file = GENERATED_DIR / 'services_pb2_grpc.py'
    if grpc_file.exists():
        text = grpc_file.read_text()
        needle = 'import services_pb2 as services__pb2'
        if needle in text and 'from . import services_pb2 as services__pb2' not in text:
            text = text.replace(needle, 'from . import services_pb2 as services__pb2')
            grpc_file.write_text(text)


def generate_protos_if_needed():
    proto = ROOT / 'protos' / 'services.proto'
    gen_dir = GENERATED_DIR
    pb2 = gen_dir / 'services_pb2.py'
    pb2_grpc = gen_dir / 'services_pb2_grpc.py'
    if not pb2.exists() or not pb2_grpc.exists() or pb2.stat().st_mtime < proto.stat().st_mtime:
        print('Generating gRPC stubs...')
        subprocess.check_call(['bash', str(ROOT / 'scripts' / 'generate_proto.sh')], cwd=str(ROOT))
        # Touch __init__ again just in case
        init_file = gen_dir / '__init__.py'
        if not init_file.exists():
            init_file.write_text('')
    # Always ensure imports are correct
    fix_generated_imports()


def _with_pythonpath(env: dict) -> dict:
    new_env = env.copy()
    existing = new_env.get('PYTHONPATH', '')
    paths = [str(ROOT)]
    if existing:
        paths.append(existing)
    new_env['PYTHONPATH'] = os.pathsep.join(paths)
    return new_env


def start_services():
    procs = []
    base_env = os.environ.copy()
    base_env['MBRS_INPUT_DIR'] = str(INPUT_DIR)
    base_env['MBRS_OUTPUT_DIR'] = str(OUTPUT_DIR)
    base_env['MBRS_RUN_ID'] = RUN_ID
    env = _with_pythonpath(base_env)
    for name, script, port in SERVICES:
        print(f'Starting {name} service on {port}...')
        p = subprocess.Popen([PYTHON, script], cwd=str(ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        procs.append((name, port, p))
    return procs


def wait_for_ports(ports, timeout=30):
    import socket
    start = time.time()
    remaining = set(ports)
    while time.time() - start < timeout and remaining:
        for port in list(remaining):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                try:
                    s.connect(('127.0.0.1', int(port)))
                    remaining.discard(port)
                except Exception:
                    pass
        time.sleep(0.3)
    if remaining:
        print(f'Warning: some ports did not open in time: {sorted(remaining)}')


def stream_logs_async(procs):
    # Non-blocking log readers for diagnostics
    for name, port, p in procs:
        def _stream(proc=p, svc=name):
            try:
                for line in proc.stdout:
                    sys.stdout.write(f'[{svc}] {line}')
            except Exception:
                pass
        import threading
        threading.Thread(target=_stream, daemon=True).start()


def run_orchestrator():
    base_env = os.environ.copy()
    base_env['MBRS_INPUT_DIR'] = str(INPUT_DIR)
    base_env['MBRS_OUTPUT_DIR'] = str(OUTPUT_DIR)
    base_env['MBRS_RUN_ID'] = RUN_ID
    env = _with_pythonpath(base_env)
    print('Running orchestrator on input directory...')
    return subprocess.call([PYTHON, 'services/orchestrator_service.py'], cwd=str(ROOT), env=env)


def shutdown(procs):
    print('Shutting down services...')
    for name, port, p in procs:
        try:
            p.terminate()
        except Exception:
            pass
    # Give some time, then kill if needed
    time.sleep(2)
    for name, port, p in procs:
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass


def main():
    ensure_dirs()
    generate_protos_if_needed()
    procs = start_services()
    try:
        stream_logs_async(procs)
        wait_for_ports([port for _, port, _ in procs], timeout=45)
        code = run_orchestrator()
        if code != 0:
            print(f'Orchestrator exited with code {code}')
    finally:
        shutdown(procs)


if __name__ == '__main__':
    main() 