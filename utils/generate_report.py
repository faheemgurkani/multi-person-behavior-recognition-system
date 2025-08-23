#!/usr/bin/env python3
"""
Command-line tool to generate user-friendly reports from existing pipeline results.
This tool allows users to generate reports without running the full pipeline again.
"""

import argparse
import sys
import os
from pathlib import Path

# Add the services directory to the path
sys.path.append(str(Path(__file__).parent.parent / 'services'))

from report_generator_service import ReportGenerator

def main():
    parser = argparse.ArgumentParser(
        description='Generate user-friendly reports from existing pipeline results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate report from latest results
  python3 generate_report.py
  
  # Generate report from specific results file
  python3 generate_report.py --input output/meta/comprehensive_results_current_run.json
  
  # Generate only executive summary
  python3 generate_report.py --summary-only
  
  # Generate report and save to specific location
  python3 generate_report.py --output custom_reports/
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
        help='Output directory for reports (default: output/reports/)'
    )
    
    parser.add_argument(
        '--summary-only', '-s',
        action='store_true',
        help='Generate only the executive summary'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Show detailed output'
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize report generator
        output_dir = args.output if args.output else "output"
        generator = ReportGenerator(output_dir)
        
        if args.verbose:
            print(f"[ReportGenerator] Using output directory: {output_dir}")
        
        # Generate reports
        if args.summary_only:
            # Generate only executive summary
            summary = generator.generate_executive_summary(args.input)
            print("\n" + "="*60)
            print("📊 EXECUTIVE SUMMARY")
            print("="*60)
            print(summary)
            
            # Save to file
            summary_path = os.path.join(output_dir, "meta", "executive_summary_standalone.md")
            os.makedirs(os.path.dirname(summary_path), exist_ok=True)
            with open(summary_path, 'w') as f:
                f.write(summary)
            print(f"\n💾 Executive summary saved to: {summary_path}")
            
        else:
            # Generate full user-friendly report
            print("🔍 Generating user-friendly report...")
            report_path = generator.generate_user_friendly_report(args.input)
            print(f"✅ Report generated successfully: {report_path}")
            
            # Also generate and display executive summary
            print("\n" + "="*60)
            print("📊 EXECUTIVE SUMMARY")
            print("="*60)
            summary = generator.generate_executive_summary(args.input)
            print(summary)
            
            # Save executive summary
            summary_path = os.path.join(output_dir, "meta", "executive_summary_standalone.md")
            os.makedirs(os.path.dirname(summary_path), exist_ok=True)
            with open(summary_path, 'w') as f:
                f.write(summary)
            print(f"\n💾 Executive summary saved to: {summary_path}")
            
            print(f"\n🎉 All reports generated successfully!")
            print(f"📄 Full report: {report_path}")
            print(f"📊 Executive summary: {summary_path}")
        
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
