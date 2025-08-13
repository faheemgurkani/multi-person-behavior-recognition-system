import grpc
from concurrent import futures
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
import os
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
import torch
import av
from transformers import AutoImageProcessor, TimesformerForVideoClassification
from dotenv import load_dotenv
from huggingface_hub import login

# Load environment variables
load_dotenv()

# Get the token from env vars
HUGGINGFACE_TOKEN = os.getenv("HF_TOKEN")
if not HUGGINGFACE_TOKEN:
    print('[Behavior][WARNING] HF_TOKEN not found. Please set it in your .env file for TimeSformer to work.')
    HUGGINGFACE_TOKEN = None

# Initialize device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# TimeSformer model initialization
ACTION_MODEL = None
ACTION_PROCESSOR = None
ACTION_AVAILABLE = False

try:
    if HUGGINGFACE_TOKEN:
        # Login to Hugging Face Hub
        print(f'[Behavior] Attempting to login to HuggingFace with token: {HUGGINGFACE_TOKEN[:10]}...')
        login(HUGGINGFACE_TOKEN)
        print('[Behavior] Successfully logged in to HuggingFace')
        
        print(f'[Behavior] Initializing TimeSformer model on device: {device}')
        print('[Behavior] Loading processor: MCG-NJU/videomae-base-finetuned-kinetics')
        
        # Use the correct model name from the reference code
        action_processor = AutoImageProcessor.from_pretrained("MCG-NJU/videomae-base-finetuned-kinetics", token=HUGGINGFACE_TOKEN)
        print('[Behavior] Processor loaded successfully')
        
        print('[Behavior] Loading model: facebook/timesformer-base-finetuned-k400')
        action_model = TimesformerForVideoClassification.from_pretrained("facebook/timesformer-base-finetuned-k400", token=HUGGINGFACE_TOKEN).to(device)
        print('[Behavior] Model loaded successfully')
        
        ACTION_MODEL = action_model
        ACTION_PROCESSOR = action_processor
        ACTION_AVAILABLE = True
        print('[Behavior] TimeSformer model ready')
        print(f'[Behavior] Available classes: {len(action_model.config.id2label)}')
        print(f'[Behavior] Sample classes: {list(action_model.config.id2label.values())[:10]}')
        print(f'[Behavior] Model device: {action_model.device}')
        print(f'[Behavior] Model dtype: {next(action_model.parameters()).dtype}')
    else:
        print('[Behavior][ERROR] HF_TOKEN not set. TimeSformer initialization skipped.')
        print('[Behavior] Please set HF_TOKEN environment variable with your HuggingFace token')
except Exception as e:
    print(f'[Behavior][ERROR] Failed to initialize TimeSformer: {e}')
    print(f'[Behavior] Error type: {type(e).__name__}')
    import traceback
    traceback.print_exc()
    ACTION_AVAILABLE = False

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

# Number of frames required for behavior classification
SEQUENCE_LENGTH = 8  # Number of frames to collect before classification

def sample_n_frames(frames, n=8):
    """
    Sample n frames evenly from the sequence.
    """
    if len(frames) < n:
        # If we have fewer frames than requested, duplicate the last frame
        last_frame = frames[-1] if frames else None
        while len(frames) < n:
            frames.append(last_frame)
        return frames
    
    # Sample evenly spaced frames
    interval = len(frames) / n
    sampled_frames = [frames[int(i * interval)] for i in range(n)]
    return sampled_frames

def classify_action_from_crop_sequence(crop_sequence):
    """
    Classify action from a sequence of cropped person images.
    Args:
        crop_sequence: List of PIL Images (cropped person regions)
    Returns:
        tuple: (label, confidence)
    """
    try:
        if not ACTION_AVAILABLE or ACTION_MODEL is None or ACTION_PROCESSOR is None:
            print('[Behavior][ERROR] TimeSformer not available')
            raise RuntimeError("TimeSformer model not available")
        
        # Ensure we have exactly 8 frames
        if len(crop_sequence) != SEQUENCE_LENGTH:
            print(f'[Behavior][WARNING] Expected {SEQUENCE_LENGTH} frames, got {len(crop_sequence)}')
            crop_sequence = sample_n_frames(crop_sequence, SEQUENCE_LENGTH)
        
        print(f'[Behavior] Processing {len(crop_sequence)} frames for action classification')
        
        # Convert PIL Images to numpy arrays (RGB format)
        video_frames = []
        for pil_img in crop_sequence:
            # Convert PIL to numpy array in RGB format
            np_img = np.array(pil_img)
            if len(np_img.shape) == 3 and np_img.shape[2] == 3:
                video_frames.append(np_img)
            else:
                print(f'[Behavior][WARNING] Skipping invalid frame shape: {np_img.shape}')
                continue
        
        if len(video_frames) != SEQUENCE_LENGTH:
            print(f'[Behavior][ERROR] Invalid number of video frames: {len(video_frames)}')
            raise RuntimeError(f"Invalid number of video frames: {len(video_frames)}")
        
        print(f'[Behavior] Converted {len(video_frames)} frames to numpy arrays')
        
        # Preprocess video frames and prepare batch tensor
        print('[Behavior] Preparing inputs with processor...')
        inputs = ACTION_PROCESSOR(list(video_frames), return_tensors="pt").to(device)
        print(f'[Behavior] Processor inputs prepared: {type(inputs)}')
        print(f'[Behavior] Input keys: {list(inputs.keys())}')
        for key, value in inputs.items():
            print(f'[Behavior] Input {key}: shape={value.shape}, dtype={value.dtype}, device={value.device}')
        
        # Inference
        print('[Behavior] Running TimeSformer inference...')
        ACTION_MODEL.eval()
        with torch.no_grad():
            print('[Behavior] Model in eval mode, running forward pass...')
            outputs = ACTION_MODEL(**inputs)
            print(f'[Behavior] Model outputs: {type(outputs)}')
            print(f'[Behavior] Output attributes: {dir(outputs)}')
            logits = outputs.logits
            print(f'[Behavior] Logits shape: {logits.shape}')
            print(f'[Behavior] Logits dtype: {logits.dtype}')
            print(f'[Behavior] Logits device: {logits.device}')
        
        # Get predicted label and confidence
        print('[Behavior] Computing probabilities...')
        probabilities = torch.softmax(logits, dim=-1)
        print(f'[Behavior] Probabilities shape: {probabilities.shape}')
        print(f'[Behavior] Probabilities sum: {probabilities.sum().item():.6f}')
        
        predicted_label_idx = logits.argmax(-1).item()
        print(f'[Behavior] Predicted label index: {predicted_label_idx}')
        
        confidence = probabilities[0][predicted_label_idx].item()
        print(f'[Behavior] Confidence score: {confidence:.6f}')
        
        predicted_label = ACTION_MODEL.config.id2label[predicted_label_idx]
        print(f'[Behavior] Predicted label: {predicted_label}')
        
        print(f'[Behavior] TimeSformer inference OK: label={predicted_label}, confidence={confidence:.3f}')
        return predicted_label, confidence
        
    except Exception as e:
        print(f'[Behavior][ERROR] Action classification failed: {e}')
        import traceback
        traceback.print_exc()
        # Remove fallback - let the error propagate
        raise

# Note: Frame accumulation is now handled by the orchestrator
# The behavior service receives crop sequences directly in requests

class BehaviorServicer(pb2_grpc.BehaviorServiceServicer):
    def __init__(self):
        if ACTION_AVAILABLE:
            print('BehaviorService initialized with TimeSformer (video action recognition)')
        else:
            print('BehaviorService initialized without TimeSformer (PredictBehavior returns unknown)')

    # Note: GetSequenceLength is no longer needed since frame accumulation is handled by orchestrator

    def PredictBehavior(self, request, context):
        """
        Predict behavior from crop sequences sent by the orchestrator.
        The orchestrator now sends the crop sequence directly in the request.
        """
        track_id = request.track_id
        print(f'[Behavior] PredictBehavior called for track {track_id}')
        
        if not ACTION_AVAILABLE:
            print('[Behavior][ERROR] TimeSformer not available')
            raise RuntimeError("TimeSformer model not available")
        
        # Check if crop sequence is provided in the request
        if not hasattr(request, 'crop_sequence') or not request.crop_sequence:
            print(f'[Behavior][ERROR] Track {track_id}: No crop sequence provided in request')
            raise RuntimeError(f"Track {track_id}: No crop sequence provided in request")
        
        crop_sequence_bytes = request.crop_sequence
        print(f'[Behavior] Track {track_id}: Received {len(crop_sequence_bytes)} crops in request')
        
        # Convert bytes back to PIL Images for processing
        crop_sequence_pil = []
        for crop_bytes in crop_sequence_bytes:
            try:
                import io
                from PIL import Image
                crop_pil = Image.open(io.BytesIO(crop_bytes))
                crop_sequence_pil.append(crop_pil)
            except Exception as e:
                print(f'[Behavior][WARNING] Failed to convert crop bytes to PIL Image: {e}')
                continue
        
        print(f'[Behavior] Track {track_id}: Successfully converted {len(crop_sequence_pil)} crops to PIL Images')
        
        # Check if we have enough frames
        if len(crop_sequence_pil) < SEQUENCE_LENGTH:
            print(f'[Behavior][ERROR] Track {track_id}: Only {len(crop_sequence_pil)} frames, need {SEQUENCE_LENGTH}')
            raise RuntimeError(f"Track {track_id}: Only {len(crop_sequence_pil)} frames, need {SEQUENCE_LENGTH}")
        
        # Process the crop sequence directly
        try:
            label, confidence = classify_action_from_crop_sequence(crop_sequence_pil)
            print(f'[Behavior] Successfully classified track {track_id}: {label} ({confidence:.3f})')
            return pb2.BehaviorResult(track_id=track_id, label=str(label), confidence=float(confidence))
        except Exception as e:
            print(f'[Behavior][ERROR] Failed to classify track {track_id}: {e}')
            raise RuntimeError(f"Failed to classify track {track_id}: {e}")

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_BehaviorServiceServicer_to_server(BehaviorServicer(), server)
    server.add_insecure_port('[::]:50055')
    server.start()
    print('BehaviorService started on 50055')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 