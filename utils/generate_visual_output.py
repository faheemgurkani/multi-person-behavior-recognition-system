#!/usr/bin/env python3
"""
Command-line tool to generate visual outputs (annotated videos/images) from existing pipeline results.
This tool creates videos/images with bounding boxes, behavior labels, and confidence scores.
"""

import argparse
import sys
import os
from pathlib import Path

# Add the services directory to the path
sys.path.append(str(Path(__file__).parent.parent / 'services'))

from visualization_service import VisualOutputGenerator

def main():
    parser = argparse.ArgumentParser(
        description='Generate visual outputs (annotated videos/images) from existing pipeline results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate visual output from latest results
  python3 generate_visual_output.py
  
  # Generate visual output from specific results file
  python3 generate_visual_output.py --input output/meta/comprehensive_results_current_run.json
  
  # Generate visual output and save to specific location
  python3 generate_visual_output.py --output custom_visuals/
  
  # Generate only specific type of output
  python3 generate_visual_output.py --type video
  python3 generate_visual_output.py --type image
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        help='Path to comprehensive results JSON file (default: auto-detect latest)'
    )
    
    parser.add_argument(
        '--output', '-o',
        type=str,
        help='Output directory for visual outputs (default: output/visual_outputs/)'
    )
    
    parser.add_argument(
        '--type', '-t',
        choices=['auto', 'video', 'image'],
        default='auto',
        help='Type of visual output to generate (default: auto-detect from input)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Show detailed output'
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize visual output generator
        output_dir = args.output if args.output else "output"
        generator = VisualOutputGenerator(output_dir)
        
        if args.verbose:
            print(f"[VisualOutput] Using output directory: {output_dir}")
        
        # Find input file if not specified
        input_file = args.input
        if not input_file:
            # Auto-detect latest comprehensive results
            meta_dir = Path(output_dir) / "meta"
            pattern = "comprehensive_results_*.json"
            files = list(meta_dir.glob(pattern))
            
            if not files:
                print("❌ Error: No comprehensive results files found.")
                print("💡 Make sure you have run the pipeline at least once to generate results.")
                sys.exit(1)
            
            # Get the most recent file
            input_file = str(max(files, key=lambda x: x.stat().st_mtime))
            print(f"🔍 Auto-detected input file: {input_file}")
        
        # Check if input file exists
        if not os.path.exists(input_file):
            print(f"❌ Error: Input file not found: {input_file}")
            sys.exit(1)
        
        # Generate visual outputs
        print("🎬 Generating visual outputs...")
        visual_outputs = generator.generate_visual_summary(input_file)
        
        if visual_outputs:
            print("\n🎉 Visual outputs generated successfully!")
            print("=" * 60)
            
            for output_type, output_path in visual_outputs.items():
                print(f"📹 {output_type.upper()}: {output_path}")
                
                # Show file size
                if os.path.exists(output_path):
                    file_size = os.path.getsize(output_path)
                    if file_size > 1024 * 1024:
                        size_str = f"{file_size / (1024 * 1024):.1f} MB"
                    else:
                        size_str = f"{file_size / 1024:.1f} KB"
                    print(f"   📏 File size: {size_str}")
            
            print("=" * 60)
            print("💡 You can now view these annotated videos/images to see:")
            print("   • Bounding boxes around detected people")
            print("   • Behavior labels for each person")
            print("   • Confidence scores with color coding")
            print("   • Track IDs for person identification")
            
        else:
            print("⚠️  No visual outputs generated.")
            print("💡 This usually means:")
            print("   • No behavior data with bounding boxes found")
            print("   • The input file doesn't contain required data")
            print("   • There was an error processing the data")
            
            if args.verbose:
                print("\n🔍 Debug information:")
                print(f"   Input file: {input_file}")
                print(f"   Output directory: {output_dir}")
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("💡 Make sure you have run the pipeline at least once to generate results.")
        sys.exit(1)
        
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
