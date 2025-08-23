# Orchestrator: single-process example that calls each service sequentially via gRPC.
import grpc
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
from utils.grpc_helpers import frame_to_jpeg_bytes
import cv2
import os
import json
from PIL import Image
from collections import defaultdict

DETECTION_ADDR = 'localhost:50051'
TRACKING_ADDR = 'localhost:50052'
POSE_ADDR = 'localhost:50053'
FEATURE_ADDR = 'localhost:50054'
BEHAVIOR_ADDR = 'localhost:50055'
STORAGE_ADDR = 'localhost:50057'
VIZ_ADDR = 'localhost:50058'

INPUT_DIR = os.environ.get('MBRS_INPUT_DIR', '../input')
OUTPUT_DIR = os.environ.get('MBRS_OUTPUT_DIR', '../output')
RUN_ID = os.environ.get('MBRS_RUN_ID', 'current_run')  # Fixed ID to overwrite files instead of accumulating
META_DIR = os.path.join(OUTPUT_DIR, 'meta')

# Check if a specific video file is specified
SPECIFIC_VIDEO = os.environ.get('MBRS_SPECIFIC_VIDEO', None)

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)

# Note: No longer importing from behavior_service since we manage frames internally

# Global metadata storage for the entire video sequence
VIDEO_METADATA = {
    'run_id': RUN_ID,
    'source': None,
    'total_frames': 0,
    'processing_start_time': None,
    'processing_end_time': None,
    'detection_summary': {
        'total_people_detected': 0,
        'unique_tracks': 0,
        'detection_confidence_avg': 0.0
    },
    'pose_summary': {
        'total_pose_estimations': 0,
        'successful_pose_estimations': 0,
        'pose_confidence_avg': 0.0
    },
    'behavior_summary': {
        'total_behavior_predictions': 0,
        'behavior_labels': {},
        'behavior_confidence_avg': 0.0
    },
    'per_frame_data': [],
    'per_track_data': defaultdict(lambda: {
        'track_id': None,
        'first_frame': None,
        'last_frame': None,
        'total_frames': 0,
        'detection_confidence_scores': [],
        'pose_confidence_scores': [],
        'behavior_predictions': [],
        'bounding_boxes': []
    }),
    'behavior_analysis': None  # Will store the comprehensive behavior analysis
}

# Global storage for all behavior results across the entire video
ALL_BEHAVIOR_RESULTS = []

# Frame processing configuration
POSE_PROCESSING_INTERVAL = 8  # Process pose every 8th frame
BEHAVIOR_SEQUENCE_LENGTH = 8  # Accumulate 8 frames before behavior analysis

# Track frame counters for batched processing
TRACK_FRAME_COUNTERS = defaultdict(int)
TRACK_CROP_SEQUENCES = {}  # Store crop sequences internally: {track_id: [crops]}
TRACK_BEHAVIOR_PROCESSED = {}  # Track which tracks have been processed: {track_id: bool}

def update_metadata_for_frame(frame_idx, tracks, frame_results):
    """Update metadata for a specific frame."""
    global VIDEO_METADATA
    
    frame_data = {
        'frame_index': frame_idx,
        'timestamp': int(time.time() * 1000),
        'people_detected': len(tracks.tracks),
        'track_results': []
    }
    
    for tr in tracks.tracks:
        track_id = tr.track_id
        box = tr.boxes[0]
        
        # Update per-track metadata
        if VIDEO_METADATA['per_track_data'][track_id]['track_id'] is None:
            VIDEO_METADATA['per_track_data'][track_id]['track_id'] = track_id
            VIDEO_METADATA['per_track_data'][track_id]['first_frame'] = frame_idx
            VIDEO_METADATA['detection_summary']['unique_tracks'] += 1
        
        VIDEO_METADATA['per_track_data'][track_id]['last_frame'] = frame_idx
        VIDEO_METADATA['per_track_data'][track_id]['total_frames'] += 1
        VIDEO_METADATA['per_track_data'][track_id]['detection_confidence_scores'].append(box.score)
        VIDEO_METADATA['per_track_data'][track_id]['bounding_boxes'].append({
            'frame': frame_idx,
            'x1': box.x1, 'y1': box.y1, 'x2': box.x2, 'y2': box.y2,
            'confidence': box.score
        })
        
        # Add frame result if available
        frame_result = next((r for r in frame_results if r['track_id'] == track_id), None)
        if frame_result:
            frame_data['track_results'].append({
                'track_id': track_id,
                'behavior_label': frame_result['label'],
                'behavior_confidence': frame_result['confidence']
            })
            
            # Update behavior summary
            VIDEO_METADATA['behavior_summary']['total_behavior_predictions'] += 1
            label = frame_result['label']
            if label not in VIDEO_METADATA['behavior_summary']['behavior_labels']:
                VIDEO_METADATA['behavior_summary']['behavior_labels'][label] = 0
            VIDEO_METADATA['behavior_summary']['behavior_labels'][label] += 1
            
            # Update per-track behavior predictions
            VIDEO_METADATA['per_track_data'][track_id]['behavior_predictions'].append({
                'label': frame_result['label'],
                'confidence': frame_result['confidence'],
                'frame': frame_idx
            })
    
    VIDEO_METADATA['per_frame_data'].append(frame_data)
    VIDEO_METADATA['total_frames'] += 1
    VIDEO_METADATA['detection_summary']['total_people_detected'] += len(tracks.tracks)

def update_pose_metadata(track_id, keypoints):
    """Update metadata for pose estimation results."""
    global VIDEO_METADATA
    
    if keypoints and keypoints.kps:
        VIDEO_METADATA['pose_summary']['total_pose_estimations'] += 1
        VIDEO_METADATA['pose_summary']['successful_pose_estimations'] += 1
        
        # Calculate average pose confidence
        pose_confidences = [kp.score for kp in keypoints.kps if kp.score > 0]
        if pose_confidences:
            avg_confidence = sum(pose_confidences) / len(pose_confidences)
            VIDEO_METADATA['per_track_data'][track_id]['pose_confidence_scores'].append(avg_confidence)

def should_process_pose(track_id):
    """Determine if pose estimation should be processed for this track on this frame."""
    global TRACK_FRAME_COUNTERS
    TRACK_FRAME_COUNTERS[track_id] += 1
    if TRACK_FRAME_COUNTERS[track_id] == 1:
        print(f'[Orchestrator] Track {track_id} frame counter started')
    return TRACK_FRAME_COUNTERS[track_id] % POSE_PROCESSING_INTERVAL == 0

def should_process_behavior(track_id):
    """Determine if behavior recognition should be processed for this track on this frame."""
    global TRACK_FRAME_COUNTERS, TRACK_CROP_SEQUENCES, TRACK_BEHAVIOR_PROCESSED
    
    # Only process if we haven't processed this track yet
    if TRACK_BEHAVIOR_PROCESSED.get(track_id, False):
        return False
    
    # Process behavior when we have exactly 8 frames accumulated
    return (track_id in TRACK_CROP_SEQUENCES and 
            len(TRACK_CROP_SEQUENCES[track_id]) >= BEHAVIOR_SEQUENCE_LENGTH)

def add_crop_to_internal_sequence(track_id, crop_pil):
    """Add a crop to the internal sequence storage for a track."""
    global TRACK_CROP_SEQUENCES
    
    if track_id not in TRACK_CROP_SEQUENCES:
        TRACK_CROP_SEQUENCES[track_id] = []
    
    # Keep only the last 8 frames to maintain memory efficiency
    TRACK_CROP_SEQUENCES[track_id].append(crop_pil)
    if len(TRACK_CROP_SEQUENCES[track_id]) > BEHAVIOR_SEQUENCE_LENGTH:
        TRACK_CROP_SEQUENCES[track_id] = TRACK_CROP_SEQUENCES[track_id][-BEHAVIOR_SEQUENCE_LENGTH:]
    
    print(f'[Orchestrator] Added crop to internal sequence for track {track_id}, sequence length: {len(TRACK_CROP_SEQUENCES[track_id])}')

# Note: verify_behavior_sequence_ready is no longer needed since we manage frames internally

def reset_frame_counters():
    """Reset frame counters when starting a new video."""
    global TRACK_FRAME_COUNTERS
    TRACK_FRAME_COUNTERS.clear()
    print('[Orchestrator] Frame counters reset for new video processing')

def generate_behavior_summaries(agg_stub):
    """Generate comprehensive behavior summaries using the aggregation service."""
    global ALL_BEHAVIOR_RESULTS, VIDEO_METADATA
    
    if not ALL_BEHAVIOR_RESULTS:
        print('[Orchestrator] No behavior results to summarize')
        return None
    
    print(f'[Orchestrator] Generating behavior summaries for {len(ALL_BEHAVIOR_RESULTS)} results')
    
    # Create BehaviorResults message
    behavior_results = pb2.BehaviorResults(behaviors=ALL_BEHAVIOR_RESULTS)
    
    try:
        # Call the aggregation service to generate person behavior summaries
        behavior_analysis = agg_stub.GeneratePersonBehaviorSummaries(behavior_results)
        
        # Store the behavior analysis in metadata
        VIDEO_METADATA['behavior_analysis'] = {
            'total_people_analyzed': behavior_analysis.total_people_analyzed,
            'average_confidence': behavior_analysis.average_confidence,
            'overall_behavior_counts': dict(behavior_analysis.overall_behavior_counts),
            'person_summaries': []
        }
        
        # Extract person summaries
        for person_summary in behavior_analysis.person_summaries:
            person_data = {
                'track_id': person_summary.track_id,
                'dominant_behavior': person_summary.dominant_behavior,
                'dominant_confidence': person_summary.dominant_confidence,
                'behavior_counts': dict(person_summary.behavior_counts),
                'behavior_confidences': dict(person_summary.behavior_confidences),
                'total_predictions': person_summary.total_predictions,
                'is_video_input': person_summary.is_video_input
            }
            VIDEO_METADATA['behavior_analysis']['person_summaries'].append(person_data)
        
        print(f'[Orchestrator] Behavior summaries generated for {behavior_analysis.total_people_analyzed} people')
        print(f'[Orchestrator] Overall behavior counts: {dict(behavior_analysis.overall_behavior_counts)}')
        print(f'[Orchestrator] Average confidence: {behavior_analysis.average_confidence:.3f}')
        
        return behavior_analysis
        
    except Exception as e:
        print(f'[Orchestrator][ERROR] Failed to generate behavior summaries: {e}')
        return None

def save_comprehensive_metadata():
    """Save comprehensive metadata to JSON file."""
    global VIDEO_METADATA
    
    # Calculate averages
    if VIDEO_METADATA['detection_summary']['total_people_detected'] > 0:
        all_detection_scores = []
        for track_data in VIDEO_METADATA['per_track_data'].values():
            all_detection_scores.extend(track_data['detection_confidence_scores'])
        if all_detection_scores:
            VIDEO_METADATA['detection_summary']['detection_confidence_avg'] = sum(all_detection_scores) / len(all_detection_scores)
    
    if VIDEO_METADATA['pose_summary']['successful_pose_estimations'] > 0:
        all_pose_scores = []
        for track_data in VIDEO_METADATA['per_track_data'].values():
            all_pose_scores.extend(track_data['pose_confidence_scores'])
        if all_pose_scores:
            VIDEO_METADATA['pose_summary']['pose_confidence_avg'] = sum(all_pose_scores) / len(all_pose_scores)
    
    if VIDEO_METADATA['behavior_summary']['total_behavior_predictions'] > 0:
        all_behavior_scores = []
        for track_data in VIDEO_METADATA['per_track_data'].values():
            for pred in track_data['behavior_predictions']:
                if 'confidence' in pred:
                    all_behavior_scores.append(pred['confidence'])
        if all_behavior_scores:
            VIDEO_METADATA['behavior_summary']['behavior_confidence_avg'] = sum(all_behavior_scores) / len(all_behavior_scores)
    
    # Convert defaultdict to regular dict for JSON serialization
    VIDEO_METADATA['per_track_data'] = dict(VIDEO_METADATA['per_track_data'])
    
    # Save to meta directory
    metadata_filename = f'comprehensive_results_{RUN_ID}.json'
    metadata_path = os.path.join(META_DIR, metadata_filename)
    
    with open(metadata_path, 'w') as f:
        json.dump(VIDEO_METADATA, f, indent=2)
    
    print(f'[Orchestrator] Comprehensive metadata saved to: {metadata_path}')
    return metadata_path

def _list_media_files(input_dir):
    exts = {'.mp4', '.avi', '.mov', '.mkv', '.jpg', '.jpeg', '.png'}
    files = []
    for name in sorted(os.listdir(input_dir)):
        p = os.path.join(input_dir, name)
        if not os.path.isfile(p):
            continue
        if os.path.splitext(p)[1].lower() in exts:
            files.append(p)
    return files

def _flatten_keypoints(kps_msg):
    flat = []
    for kp in kps_msg.kps:
        flat.extend([kp.x, kp.y, kp.score])
    return flat

def _crop_person_with_padding(frame, bbox, padding_factor=0.3):
    """
    Crop person with padding around the bounding box.
    Args:
        frame: Full frame image
        bbox: BoundingBox object with x1,y1,x2,y2
        padding_factor: How much padding to add (0.3 = 30% extra on each side)
    Returns:
        Cropped image with padding
    """
    h, w = frame.shape[:2]
    
    # Get bounding box coordinates
    x1, y1, x2, y2 = bbox.x1, bbox.y1, bbox.x2, bbox.y2
    
    # Calculate padding
    width = x2 - x1
    height = y2 - y1
    pad_x = int(width * padding_factor)
    pad_y = int(height * padding_factor)
    
    # Apply padding with bounds checking
    x1_padded = max(0, x1 - pad_x)
    y1_padded = max(0, y1 - pad_y)
    x2_padded = min(w, x2 + pad_x)
    y2_padded = min(h, y2 + pad_y)
    
    # Crop the padded region
    crop = frame[y1_padded:y2_padded, x1_padded:x2_padded]
    
    print(f'[Orchestrator] Original bbox: ({x1},{y1},{x2},{y2})')
    print(f'[Orchestrator] Padded bbox: ({x1_padded},{y1_padded},{x2_padded},{y2_padded})')
    print(f'[Orchestrator] Crop shape: {crop.shape}')
    
    return crop, (x1_padded, y1_padded, x2_padded, y2_padded)

def _print_stats(src, frame_idx, results):
    total = len(results)
    by_label = {}
    for r in results:
        by_label[r['label']] = by_label.get(r['label'], 0) + 1
    print(f"[RUN {RUN_ID}] {os.path.basename(src)} frame {frame_idx}: total={total} labels={by_label}")
    for r in results:
        print(f"  - track {r['track_id']}: {r['label']} ({r['confidence']:.2f})")

def run(video_path=0):
    print('[Orchestrator] Connecting to services...')
    det_stub = pb2_grpc.DetectionServiceStub(grpc.insecure_channel(DETECTION_ADDR, options=GRPC_OPTIONS))
    track_stub = pb2_grpc.TrackingServiceStub(grpc.insecure_channel(TRACKING_ADDR, options=GRPC_OPTIONS))
    pose_stub = pb2_grpc.PoseServiceStub(grpc.insecure_channel(POSE_ADDR, options=GRPC_OPTIONS))
    beh_stub = pb2_grpc.BehaviorServiceStub(grpc.insecure_channel(BEHAVIOR_ADDR, options=GRPC_OPTIONS))
    storage_stub = pb2_grpc.StorageServiceStub(grpc.insecure_channel(STORAGE_ADDR, options=GRPC_OPTIONS))
    agg_stub = pb2_grpc.AggregationServiceStub(grpc.insecure_channel('localhost:50056', options=GRPC_OPTIONS))
    print('[Orchestrator] Services connected (including Aggregation service)')

    sources = []
    if SPECIFIC_VIDEO:
        # Process only the specified video file
        specific_path = os.path.join(INPUT_DIR, SPECIFIC_VIDEO)
        if os.path.exists(specific_path):
            sources = [specific_path]
            print(f'[Orchestrator] Processing specific video: {SPECIFIC_VIDEO}')
        else:
            print(f'[Orchestrator][ERROR] Specified video not found: {specific_path}')
            return
    elif isinstance(video_path, str) and os.path.isdir(video_path):
        sources = _list_media_files(video_path)
    else:
        sources = [video_path]

    meta_path = os.path.join(META_DIR, f'results_{RUN_ID}.jsonl')
    
    # Initialize processing start time
    VIDEO_METADATA['processing_start_time'] = int(time.time() * 1000)
    
    with open(meta_path, 'w') as meta_out:
        for src in sources:
            VIDEO_METADATA['source'] = src
            
            # Reset frame counters for new video
            reset_frame_counters()
            
            cap = cv2.VideoCapture(src)
            frame_idx = 0
            if not cap.isOpened():
                if isinstance(src, str):
                    img = cv2.imread(src)
                    if img is None:
                        continue
                    frame = img
                    print('[Orchestrator] Detect → Track on single image')
                    frame_msg = pb2.Frame(data=frame_to_jpeg_bytes(frame), timestamp=int(time.time()*1000))
                    det_out = det_stub.DetectFrame(frame_msg)
                    tracks = track_stub.UpdateDetections(det_out)
                    frame_results = []
                    
                    for tr in tracks.tracks:
                        box = tr.boxes[0]
                        x1,y1,x2,y2 = box.x1, box.y1, box.x2, box.y2
                        
                        # DUAL CROPPING APPROACH:
                        # 1. Exact bbox crop for pose estimation
                        pose_crop = frame[y1:y2, x1:x2]
                        if pose_crop.size==0:
                            continue
                        
                        # 2. Padded crop for behavior analysis (30% larger)
                        behavior_crop, padded_bbox = _crop_person_with_padding(frame, box)
                        if behavior_crop.size==0:
                            continue
                        
                        # Convert padded crop to PIL Image for behavior service
                        behavior_crop_rgb = cv2.cvtColor(behavior_crop, cv2.COLOR_BGR2RGB)
                        behavior_crop_pil = Image.fromarray(behavior_crop_rgb)
                        
                        # Add padded crop to behavior service sequence
                        add_crop_to_internal_sequence(tr.track_id, behavior_crop_pil)
                        
                        # Small delay to ensure behavior service processes the frame
                        time.sleep(0.001)  # 1ms delay
                        
                        print(f'[Orchestrator] Behavior crop added to sequence for track {tr.track_id} (padded bbox)')
                        
                        # For single image, we need to accumulate frames for behavior analysis
                        # Since this is a single image, we'll duplicate it to create a sequence
                        print(f'[Orchestrator] Pose inference for track {tr.track_id} (exact bbox)')
                        
                        # Use exact crop for pose estimation
                        crop_msg = pb2.Crop(data=frame_to_jpeg_bytes(pose_crop), track_temp=tr.track_id)
                        kps = pose_stub.EstimatePose(crop_msg)
                        
                        # Update pose metadata
                        update_pose_metadata(tr.track_id, kps)
                        
                        if not kps.kps:
                            print(f'[Orchestrator][ERROR] No keypoints for track {tr.track_id}; skipping behavior')
                            continue
                        
                        # For single image, duplicate the crop to create an 8-frame sequence
                        # This ensures the behavior service has enough frames to work with
                        for _ in range(7):  # Add 7 more copies to make 8 total
                            add_crop_to_internal_sequence(tr.track_id, behavior_crop_pil)
                            time.sleep(0.001)  # 1ms delay
                        
                        feat_vec = _flatten_keypoints(kps)
                        print(f'[Orchestrator] Behavior inference for track {tr.track_id} (with duplicated sequence)')
                        feat_msg = pb2.FeatureSequence(track_id=tr.track_id, features=feat_vec)
                        br = beh_stub.PredictBehavior(feat_msg)
                        print(f"[Orchestrator] Store result track {tr.track_id}: {br.label} ({br.confidence:.2f})")
                        storage_stub.LogResult(br)
                        
                        # Add to global behavior results for summary generation
                        ALL_BEHAVIOR_RESULTS.append(br)
                        
                        row = {'source': src, 'frame': frame_idx, 'track_id': br.track_id, 'label': br.label, 'confidence': br.confidence}
                        meta_out.write(json.dumps(row)+'\n')
                        frame_results.append({'track_id': br.track_id, 'label': br.label, 'confidence': br.confidence})
                    
                    # Update metadata for this frame
                    update_metadata_for_frame(frame_idx, tracks, frame_results)
                    _print_stats(src, frame_idx, frame_results)
                    print('[Orchestrator] Single image processing completed')
                continue

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                print(f'[Orchestrator] Frame {frame_idx}: Detect → Track')
                frame_msg = pb2.Frame(data=frame_to_jpeg_bytes(frame), timestamp=int(time.time()*1000))
                det_out = det_stub.DetectFrame(frame_msg)
                tracks = track_stub.UpdateDetections(det_out)
                frame_results = []
                
                for tr in tracks.tracks:
                    box = tr.boxes[0]
                    x1,y1,x2,y2 = box.x1, box.y1, box.x2, box.y2
                    
                    # DUAL CROPPING APPROACH:
                    # 1. Exact bbox crop for pose estimation
                    pose_crop = frame[y1:y2, x1:x2]
                    if pose_crop.size==0:
                        continue
                    
                    # 2. Padded crop for behavior analysis (30% larger)
                    behavior_crop, padded_bbox = _crop_person_with_padding(frame, box)
                    if behavior_crop.size==0:
                        continue
                    
                    # Convert padded crop to PIL Image for behavior service
                    behavior_crop_rgb = cv2.cvtColor(behavior_crop, cv2.COLOR_BGR2RGB)
                    behavior_crop_pil = Image.fromarray(behavior_crop_rgb)
                    
                    # Add padded crop to internal sequence storage (every frame)
                    add_crop_to_internal_sequence(tr.track_id, behavior_crop_pil)
                    
                    print(f'[Orchestrator] Frame {frame_idx}: Behavior crop added to internal sequence for track {tr.track_id} (padded bbox) - Counter: {TRACK_FRAME_COUNTERS[tr.track_id]}')
                    
                    # Pose estimation: only process every 8th frame per track
                    if should_process_pose(tr.track_id):
                        print(f'[Orchestrator] Frame {frame_idx}: Pose inference for track {tr.track_id} (exact bbox) - 8th frame processing')
                        
                        # Use exact crop for pose estimation
                        crop_msg = pb2.Crop(data=frame_to_jpeg_bytes(pose_crop), track_temp=tr.track_id)
                        kps = pose_stub.EstimatePose(crop_msg)
                        
                        # Update pose metadata
                        update_pose_metadata(tr.track_id, kps)
                        
                        if not kps.kps:
                            print(f'[Orchestrator][ERROR] Frame {frame_idx}: No keypoints for track {tr.track_id}; skipping behavior')
                            continue
                        feat_vec = _flatten_keypoints(kps)
                        
                        # Behavior recognition: only process after accumulating 8 frames per track
                        if should_process_behavior(tr.track_id):
                            print(f'[Orchestrator] Frame {frame_idx}: Behavior inference for track {tr.track_id} (with 8-frame sequence) - Counter: {TRACK_FRAME_COUNTERS[tr.track_id]}')
                            
                            # Get the accumulated crop sequence from internal storage
                            crop_sequence = TRACK_CROP_SEQUENCES[tr.track_id]
                            print(f'[Orchestrator] Frame {frame_idx}: Track {tr.track_id} has {len(crop_sequence)} frames in internal storage')
                            
                            # Send the crop sequence to behavior service for processing
                            try:
                                # Convert PIL images to bytes for transmission
                                crop_bytes_list = []
                                for crop_pil in crop_sequence:
                                    # Convert PIL to bytes
                                    import io
                                    img_byte_arr = io.BytesIO()
                                    crop_pil.save(img_byte_arr, format='JPEG')
                                    crop_bytes_list.append(img_byte_arr.getvalue())
                                
                                # Create feature sequence message with crop data
                                feat_msg = pb2.FeatureSequence(
                                    track_id=tr.track_id, 
                                    features=feat_vec,
                                    crop_sequence=crop_bytes_list  # Add crop sequence
                                )
                                
                                # Call behavior service and wait for result (synchronous)
                                print(f'[Orchestrator] Frame {frame_idx}: Calling behavior service for track {tr.track_id} with {len(crop_sequence)} frames')
                                br = beh_stub.PredictBehavior(feat_msg)
                                
                                # Mark this track as processed
                                TRACK_BEHAVIOR_PROCESSED[tr.track_id] = True
                                
                                print(f"[Orchestrator] Frame {frame_idx}: Store result track {tr.track_id}: {br.label} ({br.confidence:.2f})")
                                storage_stub.LogResult(br)
                                
                                # Add to global behavior results for summary generation
                                ALL_BEHAVIOR_RESULTS.append(br)
                                
                                row = {'source': src, 'frame_idx': frame_idx, 'track_id': br.track_id, 'label': br.label, 'confidence': br.confidence}
                                meta_out.write(json.dumps(row)+'\n')
                                frame_results.append({'track_id': br.track_id, 'label': br.label, 'confidence': br.confidence})
                                
                                # Clear the processed sequence to free memory
                                TRACK_CROP_SEQUENCES[tr.track_id] = []
                                
                            except Exception as e:
                                print(f'[Orchestrator][ERROR] Frame {frame_idx}: Behavior service failed for track {tr.track_id}: {e}')
                                continue
                        else:
                            frames_needed = BEHAVIOR_SEQUENCE_LENGTH - len(TRACK_CROP_SEQUENCES.get(tr.track_id, []))
                            print(f'[Orchestrator] Frame {frame_idx}: Track {tr.track_id} accumulating frames ({frames_needed} more needed) - Internal sequence length: {len(TRACK_CROP_SEQUENCES.get(tr.track_id, []))}')
                    else:
                        print(f'[Orchestrator] Frame {frame_idx}: Track {tr.track_id} skipping pose estimation ({POSE_PROCESSING_INTERVAL - (TRACK_FRAME_COUNTERS[tr.track_id] % POSE_PROCESSING_INTERVAL)} more frames until pose processing) - Counter: {TRACK_FRAME_COUNTERS[tr.track_id]}')
                
                # Update metadata for this frame
                update_metadata_for_frame(frame_idx, tracks, frame_results)
                _print_stats(src, frame_idx, frame_results)
                print(f'[Orchestrator] Frame {frame_idx} processing completed')
                frame_idx += 1
            cap.release()
    
    # Generate behavior summaries before saving metadata
    print('[Orchestrator] Generating behavior summaries...')
    behavior_analysis = generate_behavior_summaries(agg_stub)
    if behavior_analysis:
        print('[Orchestrator] Behavior summaries generated successfully')
    else:
        print('[Orchestrator] Warning: Failed to generate behavior summaries')
    
    # Save comprehensive metadata
    VIDEO_METADATA['processing_end_time'] = int(time.time() * 1000)
    metadata_path = save_comprehensive_metadata()
    print(f'[Orchestrator] Video processing completed. Results saved to: {metadata_path}')
    
    # Generate user-friendly reports
    print('[Orchestrator] Generating user-friendly reports...')
    try:
        from services.report_generator_service import ReportGenerator
        report_generator = ReportGenerator(OUTPUT_DIR)
        
        # Generate comprehensive user-friendly report
        user_report_path = report_generator.generate_user_friendly_report()
        print(f'[Orchestrator] User-friendly report generated: {user_report_path}')
        
        # Generate executive summary
        executive_summary = report_generator.generate_executive_summary()
        print('[Orchestrator] Executive summary generated')
        
        # Save executive summary to a separate file
        summary_path = os.path.join(META_DIR, f'executive_summary_{RUN_ID}.md')
        with open(summary_path, 'w') as f:
            f.write(executive_summary)
        print(f'[Orchestrator] Executive summary saved to: {summary_path}')
        
    except Exception as e:
        print(f'[Orchestrator][ERROR] Failed to generate user-friendly reports: {e}')
        print('[Orchestrator] Technical outputs are still available for analysis')
    
    # Generate visual outputs (annotated videos/images)
    print('[Orchestrator] Generating visual outputs...')
    try:
        from services.visualization_service import VisualOutputGenerator
        visual_generator = VisualOutputGenerator(OUTPUT_DIR)
        
        # Generate visual outputs based on comprehensive results
        visual_outputs = visual_generator.generate_visual_summary(metadata_path)
        
        if visual_outputs:
            print('[Orchestrator] Visual outputs generated successfully:')
            for output_type, output_path in visual_outputs.items():
                print(f'  - {output_type}: {output_path}')
        else:
            print('[Orchestrator] No visual outputs generated (no behavior data with bounding boxes)')
            
    except Exception as e:
        print(f'[Orchestrator][ERROR] Failed to generate visual outputs: {e}')
        print('[Orchestrator] Technical outputs and reports are still available')

if __name__=='__main__':
    run(INPUT_DIR) 