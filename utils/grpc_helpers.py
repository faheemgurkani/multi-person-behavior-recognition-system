import io
import cv2
import numpy as np
from PIL import Image

def frame_to_jpeg_bytes(frame):
    # frame: numpy BGR
    ret, buf = cv2.imencode('.jpg', frame)
    return buf.tobytes() if ret else None

def jpeg_bytes_to_frame(bts):
    arr = np.frombuffer(bts, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img 