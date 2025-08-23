import grpc
from concurrent import futures
import time
import sys
import os
from pathlib import Path

# Add the project root to the path for imports
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
import cv2
import numpy as np
import json
from typing import Dict, List, Tuple, Optional

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

class VisualOutputGenerator:
    """Generates visual outputs (annotated videos/images) with behavior classifications."""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.visual_output_dir = self.output_dir / "visual_outputs"
        self.visual_output_dir.mkdir(exist_ok=True)
        
        # Color scheme for different confidence levels
        self.confidence_colors = {
            'high': (0, 255, 0),      # Green for high confidence
            'medium': (0, 255, 255),   # Yellow for medium confidence
            'low': (0, 165, 255),      # Orange for low confidence
            'very_low': (0, 0, 255)    # Red for very low confidence
        }
        
        # Font settings - increased for 4K video readability and better visibility
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 3.0  # Increased from 2.0 to 3.0 for better visibility
        self.font_thickness = 6  # Increased from 4 to 6 for better visibility
        self.text_thickness = 3  # Increased from 2 to 3
        
    def get_confidence_color(self, confidence: float) -> Tuple[int, int, int]:
        """Get color based on confidence level."""
        if confidence >= 0.8:
            return self.confidence_colors['high']
        elif confidence >= 0.6:
            return self.confidence_colors['medium']
        elif confidence >= 0.4:
            return self.confidence_colors['low']
        else:
            return self.confidence_colors['very_low']
    
    def get_confidence_label(self, confidence: float) -> str:
        """Get text label for confidence level."""
        if confidence >= 0.8:
            return "Excellent"
        elif confidence >= 0.6:
            return "Good"
        elif confidence >= 0.4:
            return "Fair"
        elif confidence >= 0.2:
            return "Poor"
        else:
            return "Very Poor"
    
    def draw_bounding_box_with_behavior(self, frame: np.ndarray, bbox: Dict, 
                                      behavior_label: str, confidence: float, 
                                      track_id: int) -> np.ndarray:
        """Draw bounding box with behavior label and confidence on frame."""
        x1, y1, x2, y2 = bbox['x1'], bbox['y1'], bbox['x2'], bbox['y2']
        
        # Get color based on confidence
        color = self.get_confidence_color(confidence)
        
        # Draw bounding box - increased thickness for 4K visibility
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 4)  # Increased from 2 to 4
        
        # Prepare text labels
        behavior_text = f"{behavior_label.replace('_', ' ').title()}"
        confidence_text = f"{confidence:.1%}"
        confidence_label = self.get_confidence_label(confidence)
        track_text = f"ID: {track_id}"
        
        # Calculate text positions
        text_y = y1 - 10 if y1 > 30 else y2 + 20
        
        # Draw behavior label (main text)
        (text_width, text_height), _ = cv2.getTextSize(behavior_text, self.font, self.font_scale, self.font_thickness)
        cv2.rectangle(frame, (x1, text_y - text_height - 10), (x1 + text_width + 20, text_y + 10), color, -1)  # Increased padding
        cv2.putText(frame, behavior_text, (x1 + 10, text_y), self.font, self.font_scale, (255, 255, 255), self.font_thickness)
        
        # Draw confidence score
        conf_text = f"{confidence_text} ({confidence_label})"
        (conf_width, conf_height), _ = cv2.getTextSize(conf_text, self.font, 2.0, 4)  # Increased scale and thickness for better visibility
        conf_y = text_y + conf_height + 15  # Increased spacing
        cv2.rectangle(frame, (x1, conf_y - conf_height - 15), (x1 + conf_width + 25, conf_y + 15), (0, 0, 0), -1)  # Increased padding
        cv2.putText(frame, conf_text, (x1 + 8, conf_y), self.font, 2.0, (255, 255, 255), 4)  # Increased scale and thickness for better visibility
        
        # Draw track ID
        cv2.putText(frame, track_text, (x1, y2 + 25), self.font, 1.5, color, 4)  # Increased scale and thickness for better visibility
        
        return frame
    
    def generate_annotated_video(self, video_path: str, behavior_data: List[Dict], 
                                output_filename: str = None) -> str:
        """Generate annotated video with behavior classifications."""
        if not behavior_data:
            print("[VisualOutput] No behavior data provided for video annotation")
            return None
        
        # Group behavior data by frame
        frame_behaviors = {}
        for item in behavior_data:
            frame_idx = item.get('frame', 0)
            if frame_idx not in frame_behaviors:
                frame_behaviors[frame_idx] = []
            frame_behaviors[frame_idx].append(item)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[VisualOutput] Error: Could not open video {video_path}")
            return None
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Set output filename
        if output_filename is None:
            video_name = Path(video_path).stem
            output_filename = f"{video_name}_annotated.mp4"
        
        output_path = self.visual_output_dir / output_filename
        
        # Initialize video writer with better codec
        # Try different codecs for better compatibility
        try:
            # Try H.264 codec first (most compatible)
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
            out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
            if not out.isOpened():
                # Fallback to XVID if H.264 fails
                output_path = str(output_path).replace('.mp4', '.avi')
                fourcc = cv2.VideoWriter_fourcc(*'XVID')
                out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
                print(f"[VisualOutput] Using XVID codec, output: {output_path}")
            else:
                print(f"[VisualOutput] Using H.264 codec, output: {output_path}")
        except Exception as e:
            print(f"[VisualOutput] Codec error: {e}, using XVID fallback")
            output_path = str(output_path).replace('.mp4', '.avi')
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print(f"[VisualOutput] Generating annotated video: {output_path}")
        print(f"[VisualOutput] Video properties: {width}x{height}, {fps} fps, {total_frames} frames")
        
        frame_count = 0
        processed_frames = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Check if we have behavior data for this frame
            if frame_count in frame_behaviors:
                # Add behavior annotations to this frame
                for behavior_item in frame_behaviors[frame_count]:
                    track_id = behavior_item.get('track_id')
                    behavior_label = behavior_item.get('label', 'Unknown')
                    confidence = behavior_item.get('confidence', 0.0)
                    bbox = behavior_item.get('bbox', {})
                    
                    # Use actual bounding box if available, otherwise skip
                    if bbox and bbox.get('x1') is not None and bbox.get('y1') is not None:
                        # Annotate the frame with actual bounding box
                        frame = self.draw_bounding_box_with_behavior(
                            frame, bbox, behavior_label, confidence, track_id
                        )
                        processed_frames += 1
                    else:
                        print(f"[VisualOutput] Warning: No valid bounding box for frame {frame_count}, track {track_id}")
            
            # Add frame counter and processing info - increased sizes for better visibility
            cv2.putText(frame, f"Frame: {frame_count}", (20, 80), self.font, 2.5, (255, 255, 255), 5)
            
            # Add processing status
            if frame_count in frame_behaviors:
                cv2.putText(frame, "Behavior Detected", (20, 150), self.font, 2.0, (0, 255, 0), 4)
            else:
                cv2.putText(frame, "No Behavior Data", (20, 150), self.font, 2.0, (128, 128, 128), 4)
            
            # Write frame
            out.write(frame)
            frame_count += 1
            
            if frame_count % 30 == 0:
                print(f"[VisualOutput] Processed {frame_count}/{total_frames} frames")
        
        # Cleanup
        cap.release()
        out.release()
        
        # Ensure the video file is properly finalized
        cv2.destroyAllWindows()
        
        # Verify the output file exists and has content
        if os.path.exists(output_path):
            file_size = os.path.getsize(output_path)
            if file_size > 0:
                print(f"[VisualOutput] ✅ Annotated video generated successfully: {output_path}")
                print(f"[VisualOutput] 📏 File size: {file_size / (1024*1024):.1f} MB")
                print(f"[VisualOutput] 🎬 Processed {processed_frames} frames with behavior annotations")
                print(f"[VisualOutput] 📊 Total frames: {total_frames}")
                print(f"[VisualOutput] 💡 Video should now be playable in most video players")
            else:
                print(f"[VisualOutput] ⚠️ Warning: Generated video file is empty: {output_path}")
        else:
            print(f"[VisualOutput] ❌ Error: Video file was not created: {output_path}")
        
        return str(output_path)
    
    def generate_annotated_image(self, image_path: str, behavior_data: List[Dict], 
                               output_filename: str = None) -> str:
        """Generate annotated image with behavior classifications."""
        if not behavior_data:
            print("[VisualOutput] No behavior data provided for image annotation")
            return None
        
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"[VisualOutput] Error: Could not load image {image_path}")
            return None
        
        height, width = image.shape[:2]
        
        # Set output filename
        if output_filename is None:
            image_name = Path(image_path).stem
            output_filename = f"{image_name}_annotated.jpg"
        
        output_path = self.visual_output_dir / output_filename
        
        # Add behavior annotations
        for behavior_item in behavior_data:
            track_id = behavior_item.get('track_id')
            behavior_label = behavior_item.get('label', 'Unknown')
            confidence = behavior_item.get('confidence', 0.0)
            
            # For images, we'll create a simple annotation layout
            # You can customize this based on your needs
            bbox = {
                'x1': 50, 'y1': 50 + (track_id * 100), 
                'x2': width - 50, 'y2': 120 + (track_id * 100)
            }
            
            # Annotate the image
            image = self.draw_bounding_box_with_behavior(
                image, bbox, behavior_label, confidence, track_id
            )
        
        # Add title
        cv2.putText(image, "Behavior Recognition Results", (10, 40), self.font, 2.0, (255, 255, 255), 5)
        
        # Save annotated image
        cv2.imwrite(str(output_path), image)
        
        print(f"[VisualOutput] Annotated image generated: {output_path}")
        
        return str(output_path)
    
    def generate_visual_summary(self, comprehensive_results_path: str) -> Dict[str, str]:
        """Generate visual outputs based on comprehensive results."""
        try:
            with open(comprehensive_results_path, 'r') as f:
                data = json.load(f)
            
            source_path = data.get('source')
            if not source_path:
                print("[VisualOutput] No source path found in results")
                return {}
            
            # Check if source is image or video
            source_ext = Path(source_path).suffix.lower()
            is_video = source_ext in ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv']
            
            # Extract behavior data with bounding boxes
            behavior_data = []
            per_track_data = data.get('per_track_data', {})
            
            # Get behavior predictions from per-track data
            for track_id, track_data in per_track_data.items():
                behavior_predictions = track_data.get('behavior_predictions', [])
                bounding_boxes = track_data.get('bounding_boxes', [])
                
                # If we have behavior predictions and bounding boxes, apply behavior to all frames
                if behavior_predictions and bounding_boxes:
                    # Get the first (and usually only) behavior prediction
                    behavior = behavior_predictions[0]
                    behavior_label = behavior.get('label', 'Unknown')
                    behavior_confidence = behavior.get('confidence', 0.0)
                    
                    # Apply this behavior to all frames where this track appears
                    for bbox in bounding_boxes:
                        frame_idx = bbox.get('frame', 0)
                        
                        behavior_data.append({
                            'frame': frame_idx,
                            'track_id': track_id,
                            'label': behavior_label,
                            'confidence': behavior_confidence,
                            'bbox': {
                                'x1': bbox.get('x1', 0),
                                'y1': bbox.get('y1', 0),
                                'x2': bbox.get('x2', 0),
                                'y2': bbox.get('y2', 0)
                            }
                        })
            
            if not behavior_data:
                print("[VisualOutput] No behavior data with bounding boxes found for visual output")
                return {}
            
            print(f"[VisualOutput] Found {len(behavior_data)} behavior predictions with bounding boxes")
            
            outputs = {}
            
            if is_video:
                # Generate annotated video
                video_output = self.generate_annotated_video(source_path, behavior_data)
                if video_output:
                    outputs['annotated_video'] = video_output
            else:
                # Generate annotated image
                image_output = self.generate_annotated_image(source_path, behavior_data)
                if image_output:
                    outputs['annotated_image'] = image_output
            
            return outputs
            
        except Exception as e:
            print(f"[VisualOutput] Error generating visual summary: {e}")
            import traceback
            traceback.print_exc()
            return {}

class VisualizationServicer(pb2_grpc.VisualizationServiceServicer):
    def __init__(self):
        self.visual_generator = VisualOutputGenerator()
        print('VisualizationService initialized with visual output generation capability')

    def AnnotateFrame(self, request, context):
        """Enhanced frame annotation with behavior information."""
        # This method can be enhanced to work with the visual generator
        return pb2.Ack(ok=True, msg="Frame annotation service available")

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_VisualizationServiceServicer_to_server(VisualizationServicer(), server)
    server.add_insecure_port('[::]:50058')
    server.start()
    print('VisualizationService started on 50058 with visual output generation')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 