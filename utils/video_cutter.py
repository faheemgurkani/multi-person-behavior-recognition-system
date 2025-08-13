#!/usr/bin/env python3
"""
Video Cutter Utility

A simplified script to cut videos to specific durations from the start.
Automatically processes videos from the input directory and stores cut videos in the same directory.
"""

import os
import sys
import argparse
import cv2
import subprocess
import glob
from pathlib import Path
from typing import List, Tuple

class VideoCutter:
    def __init__(self, use_ffmpeg: bool = True, input_dir: str = None):
        """
        Initialize VideoCutter.
        
        Args:
            use_ffmpeg: If True, use FFmpeg (faster, more formats). 
                       If False, use OpenCV (slower, limited formats).
            input_dir: Directory containing input videos (default: current working directory)
        """
        self.use_ffmpeg = use_ffmpeg
        self.input_dir = input_dir or os.getcwd()
        
        if use_ffmpeg:
            self._check_ffmpeg()
    
    def _check_ffmpeg(self):
        """Check if FFmpeg is available."""
        try:
            subprocess.run(['ffmpeg', '-version'], 
                         capture_output=True, check=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("Warning: FFmpeg not found. Falling back to OpenCV.")
            self.use_ffmpeg = False
    
    def get_video_info(self, video_path: str) -> dict:
        """
        Get video information (duration, fps, resolution, etc.).
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Dictionary containing video information
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        if self.use_ffmpeg:
            return self._get_video_info_ffmpeg(video_path)
        else:
            return self._get_video_info_opencv(video_path)
    
    def _get_video_info_ffmpeg(self, video_path: str) -> dict:
        """Get video info using FFmpeg."""
        try:
            cmd = [
                'ffprobe', '-v', 'quiet', '-print_format', 'json',
                '-show_format', '-show_streams', video_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            
            import json
            info = json.loads(result.stdout)
            
            # Extract video stream info
            video_stream = next((s for s in info['streams'] if s['codec_type'] == 'video'), None)
            if not video_stream:
                raise ValueError("No video stream found")
            
            # Get duration from format or stream
            duration = float(info['format'].get('duration', 0))
            if duration == 0:
                duration = float(video_stream.get('duration', 0))
            
            return {
                'duration': duration,
                'fps': eval(video_stream.get('r_frame_rate', '0/1')),
                'width': int(video_stream.get('width', 0)),
                'height': int(video_stream.get('height', 0)),
                'codec': video_stream.get('codec_name', 'unknown'),
                'bitrate': int(info['format'].get('bit_rate', 0)),
                'size_mb': int(info['format'].get('size', 0)) / (1024 * 1024)
            }
        except Exception as e:
            print(f"Error getting FFmpeg info: {e}")
            return self._get_video_info_opencv(video_path)
    
    def _get_video_info_opencv(self, video_path: str) -> dict:
        """Get video info using OpenCV."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            return {
                'duration': duration,
                'fps': fps,
                'width': width,
                'height': height,
                'frame_count': frame_count,
                'codec': 'unknown',
                'bitrate': 0,
                'size_mb': os.path.getsize(video_path) / (1024 * 1024)
            }
        finally:
            cap.release()
    
    def cut_video_from_start(self, input_path: str, output_path: str, 
                            target_duration: float) -> bool:
        """
        Cut video to specified duration from the start.
        
        Args:
            input_path: Input video file path
            output_path: Output video file path
            target_duration: Duration to cut from start in seconds
            
        Returns:
            True if successful, False otherwise
        """
        if not os.path.exists(input_path):
            print(f"Error: Input file not found: {input_path}")
            return False
        
        # Ensure output directory exists
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        if self.use_ffmpeg:
            return self._cut_video_ffmpeg(input_path, output_path, 0, target_duration)
        else:
            return self._cut_video_opencv(input_path, output_path, 0, target_duration)
    
    # def _cut_video_ffmpeg(self, input_path: str, output_path: str, 
    #                       start_time: float, duration: float) -> bool:
    #     """Cut video using FFmpeg (faster and more reliable)."""
    #     try:
    #         cmd = [
    #             'ffmpeg', '-y',  # Overwrite output file
    #             '-i', input_path,
    #             '-ss', str(start_time),  # Start time
    #             '-t', str(duration),  # Duration
    #             '-c', 'copy',  # Copy streams without re-encoding
    #             '-avoid_negative_ts', 'make_zero',  # Handle negative timestamps
    #             output_path
    #         ]
            
    #         print(f"Cutting video with FFmpeg...")
    #         print(f"Command: {' '.join(cmd)}")
            
    #         result = subprocess.run(cmd, capture_output=True, text=True)
            
    #         if result.returncode == 0:
    #             print(f"Successfully cut video: {output_path}")
    #             return True
    #         else:
    #             print(f"FFmpeg error: {result.stderr}")
    #             return False
                
    #     except Exception as e:
    #         print(f"Error cutting video with FFmpeg: {e}")
    #         return False

    def _cut_video_ffmpeg(self, input_path: str, output_path: str, 
                        start_time: float, duration: float) -> bool:
        """Cut video using FFmpeg (faster and more reliable)."""
        try:
            cmd = [
                'ffmpeg', '-y',  # Overwrite output file
                '-ss', str(start_time),  # Start time moved before -i for accurate seeking
                '-i', input_path,
                '-t', str(duration),  # Duration
                '-c', 'copy',  # Copy streams without re-encoding
                '-avoid_negative_ts', 'make_zero',  # Handle negative timestamps
                output_path
            ]
            
            print(f"Cutting video with FFmpeg...")
            print(f"Command: {' '.join(cmd)}")
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                print(f"Successfully cut video: {output_path}")
                return True
            else:
                print(f"FFmpeg error: {result.stderr}")
                return False
                
        except Exception as e:
            print(f"Error cutting video with FFmpeg: {e}")
            return False
    
    def _cut_video_opencv(self, input_path: str, output_path: str, 
                          start_time: float, duration: float) -> bool:
        """Cut video using OpenCV (slower but more portable)."""
        try:
            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                print(f"Error: Could not open input video: {input_path}")
                return False
            
            # Get video properties
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Calculate frame numbers
            start_frame = int(start_time * fps)
            end_frame = int((start_time + duration) * fps)
            
            # Set up video writer
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            
            if not out.isOpened():
                print(f"Error: Could not create output video: {output_path}")
                cap.release()
                return False
            
            print(f"Cutting video with OpenCV...")
            print(f"Frames {start_frame} to {end_frame} (FPS: {fps})")
            
            # Skip to start frame
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            
            frame_count = start_frame
            while frame_count < end_frame:
                ret, frame = cap.read()
                if not ret:
                    break
                
                out.write(frame)
                frame_count += 1
                
                # Progress indicator
                if frame_count % 30 == 0:  # Every 30 frames
                    progress = (frame_count - start_frame) / (end_frame - start_frame) * 100
                    print(f"Progress: {progress:.1f}%")
            
            cap.release()
            out.release()
            
            print(f"Successfully cut video: {output_path}")
            return True
            
        except Exception as e:
            print(f"Error cutting video with OpenCV: {e}")
            return False

    def get_input_videos(self, extensions: List[str] = None) -> List[str]:
        """
        Get list of video files in the input directory.
        
        Args:
            extensions: List of video file extensions to look for (default: common video formats)
            
        Returns:
            List of video file paths
        """
        if extensions is None:
            extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv', '*.webm']
        
        video_files = []
        for ext in extensions:
            pattern = os.path.join(self.input_dir, ext)
            video_files.extend(glob.glob(pattern))
        
        # Filter out hidden files and sort
        video_files = [f for f in video_files if not os.path.basename(f).startswith('.')]
        video_files.sort()
        
        return video_files
    
    def generate_output_filename(self, input_path: str, suffix: str = "_cut") -> str:
        """
        Generate output filename for cut video.
        
        Args:
            input_path: Input video file path
            suffix: Suffix to add to filename before extension
            
        Returns:
            Output file path in the same directory as input
        """
        input_file = Path(input_path)
        output_filename = f"{input_file.stem}{suffix}{input_file.suffix}"
        return str(input_file.parent / output_filename)
    
    def batch_cut_videos(self, target_duration: float, 
                         suffix: str = "_cut", extensions: List[str] = None) -> List[Tuple[str, str, bool]]:
        """
        Cut all videos in input directory to specified duration from start.
        
        Args:
            target_duration: Target duration in seconds (from start)
            suffix: Suffix to add to output filenames
            extensions: Video file extensions to process
            
        Returns:
            List of tuples: (input_path, output_path, success)
        """
        video_files = self.get_input_videos(extensions)
        
        if not video_files:
            print(f"No video files found in {self.input_dir}")
            return []
        
        print(f"Found {len(video_files)} video files to process:")
        for video in video_files:
            print(f"  - {os.path.basename(video)}")
        
        results = []
        for i, video_path in enumerate(video_files, 1):
            print(f"\n[{i}/{len(video_files)}] Processing: {os.path.basename(video_path)}")
            
            # Generate output path
            output_path = self.generate_output_filename(video_path, suffix)
            
            # Check if output already exists
            if os.path.exists(output_path):
                print(f"  Output file already exists: {os.path.basename(output_path)}")
                print(f"  Skipping...")
                results.append((video_path, output_path, False))
                continue
            
            # Cut the video from start
            success = self.cut_video_from_start(video_path, output_path, target_duration)
            results.append((video_path, output_path, success))
            
            if success:
                print(f"  ✅ Successfully cut to: {os.path.basename(output_path)}")
            else:
                print(f"  ❌ Failed to cut video")
        
        return results


def main():
    """Main function for command-line usage."""
    parser = argparse.ArgumentParser(
        description='Cut videos to specific duration from start',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Cut all videos in input directory to 30 seconds from start
  python video_cutter.py --batch --duration 30
  
  # List all videos in input directory
  python video_cutter.py --list
  
  # Get video information only
  python video_cutter.py --info
        """
    )
    
    # Batch processing options
    parser.add_argument('--batch', '-b', action='store_true',
                       help='Process all videos in input directory')
    parser.add_argument('--list', '-l', action='store_true',
                       help='List all videos in input directory')
    parser.add_argument('--input-dir', type=str, 
                       help='Input directory path (default: auto-detect)')
    
    # Cutting options
    parser.add_argument('--duration', '-d', type=float, required=True,
                       help='Duration to cut from start in seconds')
    parser.add_argument('--suffix', type=str, default='_cut',
                       help='Suffix for output filenames (default: _cut)')
    
    # Other options
    parser.add_argument('--info', '-i', action='store_true',
                       help='Show video information only')
    parser.add_argument('--no-ffmpeg', action='store_true',
                       help='Use OpenCV instead of FFmpeg')
    
    args = parser.parse_args()
    
    # Auto-detect input directory if not specified
    if args.input_dir:
        input_dir = args.input_dir
    else:
        # Look for input directory in current path or parent directories
        current_dir = Path.cwd()
        input_dir = None
        
        # Check current directory and parent directories for 'input' folder
        for parent in [current_dir] + list(current_dir.parents):
            potential_input = parent / 'input'
            if potential_input.exists() and potential_input.is_dir():
                input_dir = str(potential_input)
                break
        
        if not input_dir:
            print("Warning: Could not find 'input' directory. Using current directory.")
            input_dir = str(current_dir)
    
    print(f"Using input directory: {input_dir}")
    
    # Initialize video cutter
    use_ffmpeg = not args.no_ffmpeg
    cutter = VideoCutter(use_ffmpeg=use_ffmpeg, input_dir=input_dir)
    
    # List videos in input directory
    if args.list:
        video_files = cutter.get_input_videos()
        if video_files:
            print(f"\nFound {len(video_files)} video files in {input_dir}:")
            for i, video in enumerate(video_files, 1):
                try:
                    info = cutter.get_video_info(video)
                    print(f"  {i}. {os.path.basename(video)}")
                    print(f"     Duration: {info['duration']:.2f}s, FPS: {info['fps']:.2f}, "
                          f"Resolution: {info['width']}x{info['height']}")
                except Exception as e:
                    print(f"  {i}. {os.path.basename(video)} (Error reading info: {e})")
        else:
            print(f"No video files found in {input_dir}")
        sys.exit(0)
    
    # Batch processing
    if args.batch:
        print(f"Starting batch processing of videos in {input_dir}")
        print(f"Target duration: {args.duration} seconds (from start)")
        print(f"Output suffix: {args.suffix}")
        
        results = cutter.batch_cut_videos(args.duration, args.suffix)
        
        # Summary
        successful = sum(1 for _, _, success in results if success)
        total = len(results)
        print(f"\n{'='*50}")
        print(f"Batch Processing Complete!")
        print(f"Successfully processed: {successful}/{total} videos")
        
        if successful < total:
            print(f"Failed: {total - successful} videos")
        
        sys.exit(0 if successful == total else 1)
    
    # If no batch mode specified, show help
    print("Error: Must specify --batch to process videos")
    print("Use --list to see available videos")
    print("Use --help for usage information")
    sys.exit(1)


if __name__ == '__main__':
    main() 