import grpc
from concurrent import futures
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
from utils.grpc_helpers import jpeg_bytes_to_frame
import numpy as np
import cv2
import os
from pathlib import Path
from PIL import Image
import torch
from transformers import AutoProcessor, VitPoseForPoseEstimation
from dotenv import load_dotenv
from huggingface_hub import login

# Load environment variables
load_dotenv()

# Get the token from env vars
HUGGINGFACE_TOKEN = os.getenv("HF_TOKEN")
if not HUGGINGFACE_TOKEN:
    print('[Pose][WARNING] HF_TOKEN not found. Please set it in your .env file for ViTPose to work.')
    HUGGINGFACE_TOKEN = None

# Initialize device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ViTPose model initialization
POSE_MODEL = None
POSE_PROCESSOR = None
POSE_AVAILABLE = False

try:
    if HUGGINGFACE_TOKEN:
        # Login to Hugging Face Hub
        login(HUGGINGFACE_TOKEN)
        
        print(f'[Pose] Initializing ViTPose model on device: {device}')
        pose_processor = AutoProcessor.from_pretrained("usyd-community/vitpose-base-simple", token=HUGGINGFACE_TOKEN)
        pose_model = VitPoseForPoseEstimation.from_pretrained("usyd-community/vitpose-base-simple", token=HUGGINGFACE_TOKEN).to(device)
        
        POSE_MODEL = pose_model
        POSE_PROCESSOR = pose_processor
        POSE_AVAILABLE = True
        print('[Pose] ViTPose model ready')
    else:
        print('[Pose][ERROR] HF_TOKEN not set. ViTPose initialization skipped.')
except Exception as e:
    print(f'[Pose][ERROR] Failed to initialize ViTPose: {e}. Pose inference unavailable.')
    POSE_AVAILABLE = False

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

def _infer_keypoints_vitpose(image_bgr):
    """
    Infer keypoints using ViTPose on a cropped person image.
    The image is already cropped by YOLO, so we treat the entire image as the person region.
    """
    try:
        print(f'[Pose] Processing cropped image with shape: {image_bgr.shape}')
        
        # Convert BGR to RGB and to PIL Image
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        print(f'[Pose] Converted to PIL Image with size: {pil_image.size}')
        
        # Get image dimensions
        h, w = image_bgr.shape[:2]
        print(f'[Pose] Image dimensions: {w}x{h}')
        
        # Since the image is already cropped by YOLO, we use the full image bounds
        # Format: [x1, y1, width, height]
        xywh_box = [0, 0, w, h]
        print(f'[Pose] Using bounding box: {xywh_box}')
        
        # Process the image with ViTPose
        print(f'[Pose] Running ViTPose inference...')
        pose_inputs = POSE_PROCESSOR(
            images=[pil_image],
            boxes=[[xywh_box]],
            return_tensors="pt"
        ).to(device)
        print(f'[Pose] ViTPose inputs prepared, device: {device}')
        
        with torch.no_grad():
            pose_outputs = POSE_MODEL(**pose_inputs)
        print(f'[Pose] ViTPose model inference completed')
        
        # Post-process the pose estimation results
        print(f'[Pose] Post-processing pose results...')
        processed_poses = POSE_PROCESSOR.post_process_pose_estimation(
            pose_outputs,
            boxes=[[xywh_box]],
            target_sizes=[(h, w)]
        )
        print(f'[Pose] Post-processing completed. Result structure: {type(processed_poses)}')
        
        if processed_poses and processed_poses[0]:
            print(f'[Pose] Found {len(processed_poses[0])} persons in processed results')
            # Get keypoints from the first (and only) person
            # The structure is: processed_poses[0] contains list of persons
            # Each person has 'keypoints' which is a tensor of shape (num_keypoints, 3)
            person = processed_poses[0][0]
            print(f'[Pose] Processing first person: {person.keys()}')
            
            if 'keypoints' in person:
                keypoints = person['keypoints']
                print(f'[Pose] Keypoints extracted successfully!')
                print(f'[Pose] Keypoints shape: {keypoints.shape}')
                print(f'[Pose] Keypoints type: {type(keypoints)}')
                print(f'[Pose] Keypoints device: {keypoints.device if hasattr(keypoints, "device") else "N/A"}')
                
                # Print first few keypoints for verification
                if keypoints.shape[0] > 0:
                    print(f'[Pose] First keypoint: {keypoints[0]}')
                    if keypoints.shape[0] > 1:
                        print(f'[Pose] Second keypoint: {keypoints[1]}')
                
                return keypoints
            else:
                print(f'[Pose][ERROR] No keypoints found in person data. Available keys: {person.keys()}')
                return None
        else:
            print(f'[Pose][ERROR] No processed poses found. processed_poses: {processed_poses}')
            return None
        
    except Exception as e:
        print(f'[Pose][ERROR] ViTPose inference failed: {e}')
        import traceback
        traceback.print_exc()
        return None

class PoseServicer(pb2_grpc.PoseServiceServicer):
    def __init__(self):
        if POSE_AVAILABLE:
            print('PoseService initialized with ViTPose')
        else:
            print('PoseService initialized without ViTPose (pose calls will return empty)')

    def EstimatePose(self, request, context):
        print(f'[Pose] EstimatePose called for track_temp: {request.track_temp}')
        frame = jpeg_bytes_to_frame(request.data)
        if frame is None:
            print('[Pose][ERROR] Received empty crop')
            return pb2.Keypoints(kps=[], person_id=request.track_temp if request.track_temp else 0)

        print(f'[Pose] Received crop with shape: {frame.shape}')
        print(f'[Pose] Crop data type: {type(frame)}')
        print(f'[Pose] Crop min/max values: {frame.min()}/{frame.max()}')

        if POSE_AVAILABLE and POSE_MODEL is not None and POSE_PROCESSOR is not None:
            try:
                print(f'[Pose] Starting ViTPose inference...')
                kps = _infer_keypoints_vitpose(frame)
                print(f'[Pose] ViTPose inference returned: {type(kps)}')
                if kps is not None:
                    print(f'[Pose] Keypoints tensor: {kps}')
            except Exception as e:
                print(f'[Pose][ERROR] ViTPose inference failed: {e}')
                import traceback
                traceback.print_exc()
                kps = None
                
            if kps is None:
                print('[Pose][ERROR] ViTPose returned no keypoints')
                return pb2.Keypoints(kps=[], person_id=request.track_temp if request.track_temp else 0)
                
            print(f'[Pose] ViTPose inference OK: K={kps.shape[0]}')
            print(f'[Pose] Keypoints tensor shape: {kps.shape}')
            
            # Ensure keypoints is a tensor with the expected shape
            if not hasattr(kps, 'shape') or len(kps.shape) != 2:
                print(f'[Pose][ERROR] Unexpected keypoints format: {type(kps)}, shape: {getattr(kps, "shape", "N/A")}')
                return pb2.Keypoints(kps=[], person_id=request.track_temp if request.track_temp else 0)
            
            # Convert keypoints to the expected format
            # ViTPose returns keypoints in format [x, y, score] for each keypoint
            out = []
            try:
                print(f'[Pose] Converting {kps.shape[0]} keypoints...')
                for i in range(kps.shape[0]):
                    # Handle different possible formats
                    if kps.shape[1] == 3:  # [x, y, score] format
                        x, y, score = kps[i]
                        print(f'[Pose] Keypoint {i}: x={x:.2f}, y={y:.2f}, score={score:.2f}')
                    elif kps.shape[1] == 2:  # [x, y] format (no score)
                        x, y = kps[i]
                        score = 1.0  # Default confidence
                        print(f'[Pose] Keypoint {i}: x={x:.2f}, y={y:.2f}, score={score:.2f} (default)')
                    else:
                        print(f'[Pose][WARNING] Unexpected keypoint format: {kps.shape}')
                        continue
                    
                    out.append(pb2.Keypoint(x=float(x), y=float(y), score=float(score)))
            except Exception as e:
                print(f'[Pose][ERROR] Failed to process keypoints: {e}')
                print(f'[Pose][ERROR] Keypoints tensor: {kps}')
                import traceback
                traceback.print_exc()
                return pb2.Keypoints(kps=[], person_id=request.track_temp if request.track_temp else 0)
            
            print(f'[Pose] Successfully processed {len(out)} keypoints')
            print(f'[Pose] Returning keypoints for person_id: {request.track_temp if request.track_temp else 0}')
            return pb2.Keypoints(kps=out, person_id=request.track_temp if request.track_temp else 0)

        # ViTPose not available or failed earlier
        print('[Pose][WARNING] ViTPose not available, returning empty keypoints')
        return pb2.Keypoints(kps=[], person_id=request.track_temp if request.track_temp else 0)

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_PoseServiceServicer_to_server(PoseServicer(), server)
    server.add_insecure_port('[::]:50053')
    server.start()
    print('PoseService started on 50053')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 