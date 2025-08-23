#!/usr/bin/env python3
"""
Report Generator Service
Generates user-friendly, easily interpretable reports from the technical pipeline outputs.
This service creates human-readable summaries that non-technical users can easily understand.
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

class ReportGenerator:
    """Generates user-friendly reports from technical pipeline outputs."""
    
    def __init__(self, output_dir: str = "output"):
        self.output_dir = Path(output_dir)
        self.meta_dir = self.output_dir / "meta"
        self.reports_dir = self.output_dir / "reports"
        self.reports_dir.mkdir(exist_ok=True)
    
    def generate_user_friendly_report(self, comprehensive_results_path: str = None) -> str:
        """
        Generate a user-friendly report from the comprehensive results.
        
        Args:
            comprehensive_results_path: Path to comprehensive results JSON file
            
        Returns:
            Path to the generated report file
        """
        # Find the latest comprehensive results file
        if comprehensive_results_path is None:
            comprehensive_results_path = self._find_latest_comprehensive_results()
        
        if not comprehensive_results_path or not os.path.exists(comprehensive_results_path):
            raise FileNotFoundError("No comprehensive results file found")
        
        # Load the technical data
        with open(comprehensive_results_path, 'r') as f:
            data = json.load(f)
        
        # Generate the user-friendly report
        report = self._create_user_friendly_report(data)
        
        # Save the report
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"user_friendly_report_{timestamp}.md"
        report_path = self.reports_dir / report_filename
        
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"[ReportGenerator] User-friendly report generated: {report_path}")
        return str(report_path)
    
    def _find_latest_comprehensive_results(self) -> str:
        """Find the most recent comprehensive results file."""
        pattern = "comprehensive_results_*.json"
        files = list(self.meta_dir.glob(pattern))
        
        if not files:
            return None
        
        # Return the most recent file
        latest_file = max(files, key=lambda x: x.stat().st_mtime)
        return str(latest_file)
    
    def _create_user_friendly_report(self, data: Dict[str, Any]) -> str:
        """Create a user-friendly markdown report from technical data."""
        
        # Extract key information
        video_name = Path(data.get('source', 'Unknown')).name
        total_frames = data.get('total_frames', 0)
        processing_time = (data.get('processing_end_time', 0) - data.get('processing_start_time', 0)) / 1000
        
        detection_summary = data.get('detection_summary', {})
        behavior_summary = data.get('behavior_summary', {})
        behavior_analysis = data.get('behavior_analysis', {})
        
        # Calculate derived metrics
        fps = total_frames / processing_time if processing_time > 0 else 0
        people_per_frame = detection_summary.get('total_people_detected', 0) / total_frames if total_frames > 0 else 0
        
        # Generate the report
        report = f"""# 📹 Video Analysis Report

## 🎬 **Video Information**
- **File Name**: {video_name}
- **Total Frames**: {total_frames:,} frames
- **Processing Time**: {processing_time:.2f} seconds
- **Processing Speed**: {fps:.1f} frames per second

## 👥 **People Detection Summary**
- **Total People Detected**: {detection_summary.get('total_people_detected', 0):,} detections
- **Unique People Tracked**: {detection_summary.get('unique_tracks', 0)} individuals
- **Average People per Frame**: {people_per_frame:.1f} people
- **Detection Quality**: {'Excellent' if detection_summary.get('detection_confidence_avg', 0) > 0.9 else 'Good' if detection_summary.get('detection_confidence_avg', 0) > 0.7 else 'Fair'}

## 🎯 **Behavior Recognition Results**

### **Overall Performance**
- **People Analyzed**: {behavior_analysis.get('total_people_analyzed', 0)} individuals
- **Average Confidence**: {behavior_summary.get('behavior_confidence_avg', 0) * 100:.1f}%
- **Behavior Categories**: {len(behavior_summary.get('behavior_labels', {}))} different behaviors identified

### **Behavior Distribution**
{self._format_behavior_distribution(behavior_summary.get('behavior_labels', {}))}

### **Individual Person Analysis**
{self._format_person_summaries(behavior_analysis.get('person_summaries', []))}

## 📊 **Performance Assessment**

### **Detection Performance**
- **Status**: {'✅ Excellent' if detection_summary.get('detection_confidence_avg', 0) > 0.9 else '✅ Good' if detection_summary.get('detection_confidence_avg', 0) > 0.7 else '⚠️ Fair'}
- **Tracking Consistency**: {'✅ Excellent' if detection_summary.get('unique_tracks', 0) > 0 and detection_summary.get('total_people_detected', 0) / detection_summary.get('unique_tracks', 1) > 10 else '✅ Good' if detection_summary.get('unique_tracks', 0) > 0 else '⚠️ Needs Improvement'}

### **Behavior Recognition Quality**
- **Confidence Level**: {self._get_confidence_level(behavior_summary.get('behavior_confidence_avg', 0))}
- **Classification Accuracy**: {self._get_accuracy_assessment(behavior_summary.get('behavior_confidence_avg', 0))}

## 🔍 **Key Insights**

{self._generate_key_insights(data)}

## 📈 **Recommendations**

{self._generate_recommendations(data)}

## 📅 **Report Generated**
- **Date**: {datetime.now().strftime("%B %d, %Y")}
- **Time**: {datetime.now().strftime("%I:%M %p")}
- **Analysis Duration**: {processing_time:.2f} seconds

---

*This report was automatically generated by the Multi-Person Behavior Recognition System.*
"""
        
        return report
    
    def _format_behavior_distribution(self, behavior_labels: Dict[str, int]) -> str:
        """Format behavior distribution in a user-friendly table."""
        if not behavior_labels:
            return "No behaviors detected."
        
        # Sort by count (descending)
        sorted_behaviors = sorted(behavior_labels.items(), key=lambda x: x[1], reverse=True)
        
        table = "| Behavior | Count | Percentage |\n"
        table += "|----------|-------|------------|\n"
        
        total = sum(behavior_labels.values())
        for behavior, count in sorted_behaviors:
            percentage = (count / total) * 100
            table += f"| {behavior.replace('_', ' ').title()} | {count} | {percentage:.1f}% |\n"
        
        return table
    
    def _format_person_summaries(self, person_summaries: List[Dict[str, Any]]) -> str:
        """Format individual person summaries in a user-friendly table."""
        if not person_summaries:
            return "No individual person analysis available."
        
        table = "| Person ID | Dominant Behavior | Confidence | Performance Rating |\n"
        table += "|-----------|-------------------|------------|-------------------|\n"
        
        for person in person_summaries:
            track_id = person.get('track_id', 'Unknown')
            behavior = person.get('dominant_behavior', 'Unknown').replace('_', ' ').title()
            confidence = person.get('dominant_confidence', 0) * 100
            performance = self._get_performance_rating(confidence)
            
            table += f"| {track_id} | {behavior} | {confidence:.1f}% | {performance} |\n"
        
        return table
    
    def _get_confidence_level(self, confidence: float) -> str:
        """Get a human-readable confidence level description."""
        if confidence >= 0.8:
            return "🟢 **Very High** (80%+)"
        elif confidence >= 0.6:
            return "🟡 **High** (60-79%)"
        elif confidence >= 0.4:
            return "🟠 **Medium** (40-59%)"
        elif confidence >= 0.2:
            return "🔴 **Low** (20-39%)"
        else:
            return "🔴 **Very Low** (<20%)"
    
    def _get_accuracy_assessment(self, confidence: float) -> str:
        """Get an accuracy assessment based on confidence."""
        if confidence >= 0.8:
            return "✅ **Excellent** - Highly reliable behavior classification"
        elif confidence >= 0.6:
            return "✅ **Good** - Reliable behavior classification"
        elif confidence >= 0.4:
            return "⚠️ **Fair** - Moderate reliability, consider reviewing results"
        elif confidence >= 0.2:
            return "⚠️ **Poor** - Low reliability, results may be inaccurate"
        else:
            return "❌ **Very Poor** - Results are not reliable"
    
    def _get_performance_rating(self, confidence: float) -> str:
        """Get a performance rating for individual predictions."""
        if confidence >= 80:
            return "🟢 Excellent"
        elif confidence >= 60:
            return "🟡 Good"
        elif confidence >= 40:
            return "🟠 Fair"
        elif confidence >= 20:
            return "🔴 Poor"
        else:
            return "🔴 Very Poor"
    
    def _generate_key_insights(self, data: Dict[str, Any]) -> str:
        """Generate key insights from the data."""
        insights = []
        
        # Detection insights
        detection_summary = data.get('detection_summary', {})
        behavior_summary = data.get('behavior_summary', {})
        
        total_detections = detection_summary.get('total_people_detected', 0)
        unique_tracks = detection_summary.get('unique_tracks', 0)
        avg_confidence = behavior_summary.get('behavior_confidence_avg', 0)
        
        if total_detections > 0 and unique_tracks > 0:
            tracking_ratio = total_detections / unique_tracks
            if tracking_ratio > 20:
                insights.append("🔍 **Excellent Tracking**: The system maintained consistent tracking across many frames, indicating stable person detection.")
            elif tracking_ratio > 10:
                insights.append("🔍 **Good Tracking**: The system maintained reasonable tracking consistency throughout the video.")
            else:
                insights.append("⚠️ **Limited Tracking**: The system had limited tracking consistency, which may affect behavior analysis quality.")
        
        # Behavior insights
        if avg_confidence > 0.6:
            insights.append("🎯 **High Confidence**: Behavior classifications show high confidence, indicating reliable results.")
        elif avg_confidence > 0.4:
            insights.append("🎯 **Moderate Confidence**: Behavior classifications show moderate confidence, results are reasonably reliable.")
        else:
            insights.append("⚠️ **Low Confidence**: Behavior classifications show low confidence, results may need review.")
        
        # Content insights
        behavior_labels = behavior_summary.get('behavior_labels', {})
        if len(behavior_labels) > 5:
            insights.append("🎭 **Diverse Activities**: The video contains a wide variety of different behaviors and activities.")
        elif len(behavior_labels) > 2:
            insights.append("🎭 **Moderate Activity Variety**: The video shows several different types of behaviors.")
        else:
            insights.append("🎭 **Focused Activities**: The video appears to focus on a limited set of behaviors.")
        
        if not insights:
            insights.append("📊 **Standard Analysis**: The video analysis shows typical performance metrics.")
        
        return "\n".join(insights)
    
    def _generate_recommendations(self, data: Dict[str, Any]) -> str:
        """Generate actionable recommendations based on the results."""
        recommendations = []
        
        detection_summary = data.get('detection_summary', {})
        behavior_summary = data.get('behavior_summary', {})
        avg_confidence = behavior_summary.get('behavior_confidence_avg', 0)
        
        # Detection recommendations
        if detection_summary.get('detection_confidence_avg', 0) < 0.8:
            recommendations.append("🔧 **Improve Detection**: Consider adjusting lighting or camera positioning for better person detection.")
        
        # Behavior recognition recommendations
        if avg_confidence < 0.4:
            recommendations.append("🔧 **Enhance Behavior Recognition**: The model may benefit from additional training data or fine-tuning for your specific use case.")
        elif avg_confidence < 0.6:
            recommendations.append("🔧 **Optimize Behavior Recognition**: Consider adjusting model parameters or using longer video sequences for better behavior classification.")
        
        # General recommendations
        recommendations.append("📹 **Video Quality**: Ensure good lighting and stable camera positioning for optimal results.")
        recommendations.append("⏱️ **Processing Time**: The current processing speed is suitable for offline analysis. For real-time applications, consider hardware acceleration.")
        
        if not recommendations:
            recommendations.append("✅ **Excellent Performance**: Your system is performing well. Continue monitoring for consistency.")
        
        return "\n".join(recommendations)
    
    def generate_executive_summary(self, comprehensive_results_path: str = None) -> str:
        """Generate a brief executive summary for quick review."""
        if comprehensive_results_path is None:
            comprehensive_results_path = self._find_latest_comprehensive_results()
        
        if not comprehensive_results_path or not os.path.exists(comprehensive_results_path):
            return "No results available for summary generation."
        
        with open(comprehensive_results_path, 'r') as f:
            data = json.load(f)
        
        video_name = Path(data.get('source', 'Unknown')).name
        total_frames = data.get('total_frames', 0)
        processing_time = (data.get('processing_end_time', 0) - data.get('processing_start_time', 0)) / 1000
        people_detected = data.get('detection_summary', {}).get('total_people_detected', 0)
        unique_tracks = data.get('detection_summary', {}).get('unique_tracks', 0)
        avg_confidence = data.get('behavior_summary', {}).get('behavior_confidence_avg', 0)
        
        summary = f"""# 📊 Executive Summary

**Video**: {video_name}  
**Duration**: {total_frames} frames ({processing_time:.1f}s)  
**People**: {people_detected} detections, {unique_tracks} unique individuals  
**Confidence**: {avg_confidence * 100:.1f}% average behavior recognition confidence  

**Status**: {'✅ Excellent' if avg_confidence > 0.7 else '✅ Good' if avg_confidence > 0.5 else '⚠️ Needs Improvement' if avg_confidence > 0.3 else '❌ Poor Performance'}

**Key Finding**: The system successfully {'identified and classified behaviors for' if avg_confidence > 0.4 else 'detected but had difficulty classifying behaviors for'} {unique_tracks} people in the video.
"""
        
        return summary

def main():
    """Main function for testing the report generator."""
    generator = ReportGenerator()
    
    try:
        # Generate user-friendly report
        report_path = generator.generate_user_friendly_report()
        print(f"✅ Report generated successfully: {report_path}")
        
        # Generate executive summary
        summary = generator.generate_executive_summary()
        print("\n📊 Executive Summary:")
        print(summary)
        
    except Exception as e:
        print(f"❌ Error generating report: {e}")

if __name__ == "__main__":
    main()
