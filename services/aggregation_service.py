import grpc
from concurrent import futures
import time
import generated.services_pb2 as pb2
import generated.services_pb2_grpc as pb2_grpc
from collections import defaultdict, Counter
import statistics

MAX_MSG = 100 * 1024 * 1024
GRPC_OPTIONS = (
    ('grpc.max_send_message_length', MAX_MSG),
    ('grpc.max_receive_message_length', MAX_MSG),
)

class AggregationServicer(pb2_grpc.AggregationServiceServicer):
    def __init__(self):
        pass

    def AggregateBehaviors(self, request, context):
        # In generated stubs the repeated BehaviorResult message might be wrapped; but here assume request is list-like
        # For simplicity request is a wrapper of a single BehaviorResult when called by orchestrator
        brs = request.behaviors if hasattr(request, 'behaviors') else []
        total = len(brs)
        listening = sum(1 for b in brs if b.label=='listening') if total>0 else 0
        working = sum(1 for b in brs if b.label=='working') if total>0 else 0
        ratio = listening/total if total>0 else 0
        
        # Create enhanced scene summary with behavior analysis
        scene_summary = pb2.SceneSummary(
            total_people=total, 
            listening_count=listening, 
            working_count=working, 
            listening_ratio=ratio
        )
        
        # Generate behavior analysis if we have behaviors
        if total > 0:
            behavior_analysis = self._generate_behavior_analysis(brs, is_video_input=True)
            scene_summary.behavior_analysis.CopyFrom(behavior_analysis)
        
        return scene_summary

    def GeneratePersonBehaviorSummaries(self, request, context):
        """
        Generate per-person behavior summaries using majority voting for video inputs.
        For image inputs, majority voting is less relevant.
        """
        brs = request.behaviors if hasattr(request, 'behaviors') else []
        
        if not brs:
            return pb2.BehaviorAnalysisSummary(
                total_people_analyzed=0,
                average_confidence=0.0
            )
        
        # Group behaviors by track_id
        track_behaviors = defaultdict(list)
        for br in brs:
            track_behaviors[br.track_id].append(br)
        
        person_summaries = []
        overall_behavior_counts = defaultdict(int)
        all_confidences = []
        
        for track_id, behaviors in track_behaviors.items():
            # Determine if this is video input (multiple predictions per track)
            is_video_input = len(behaviors) > 1
            
            # Count behaviors and calculate average confidences
            behavior_counts = Counter()
            behavior_confidences = defaultdict(list)
            
            for behavior in behaviors:
                label = behavior.label
                confidence = behavior.confidence
                
                behavior_counts[label] += 1
                behavior_confidences[label].append(confidence)
                overall_behavior_counts[label] += 1
                all_confidences.append(confidence)
            
            # Apply majority voting for video inputs
            if is_video_input:
                # Find the most prevalent behavior
                dominant_behavior = behavior_counts.most_common(1)[0][0]
                dominant_count = behavior_counts[dominant_behavior]
                
                # Calculate confidence for dominant behavior
                dominant_confidences = behavior_confidences[dominant_behavior]
                dominant_confidence = statistics.mean(dominant_confidences) if dominant_confidences else 0.0
                
                print(f"[Aggregation] Track {track_id}: Majority voting applied. "
                      f"Dominant behavior: {dominant_behavior} (count: {dominant_count}/{len(behaviors)})")
            else:
                # For single predictions (image input), use the single behavior
                dominant_behavior = behaviors[0].label
                dominant_confidence = behaviors[0].confidence
                print(f"[Aggregation] Track {track_id}: Single prediction (image input). "
                      f"Behavior: {dominant_behavior}")
            
            # Calculate average confidence per behavior type
            avg_behavior_confidences = {}
            for label, confidences in behavior_confidences.items():
                avg_behavior_confidences[label] = statistics.mean(confidences)
            
            # Create person behavior summary
            person_summary = pb2.PersonBehaviorSummary(
                track_id=track_id,
                dominant_behavior=dominant_behavior,
                dominant_confidence=dominant_confidence,
                behavior_counts=dict(behavior_counts),
                behavior_confidences=avg_behavior_confidences,
                total_predictions=len(behaviors),
                is_video_input=is_video_input
            )
            
            person_summaries.append(person_summary)
        
        # Calculate overall statistics
        total_people_analyzed = len(person_summaries)
        average_confidence = statistics.mean(all_confidences) if all_confidences else 0.0
        
        # Create comprehensive behavior analysis summary
        behavior_analysis = pb2.BehaviorAnalysisSummary(
            person_summaries=person_summaries,
            overall_behavior_counts=dict(overall_behavior_counts),
            total_people_analyzed=total_people_analyzed,
            average_confidence=average_confidence
        )
        
        print(f"[Aggregation] Generated behavior summaries for {total_people_analyzed} people")
        print(f"[Aggregation] Overall behavior counts: {dict(overall_behavior_counts)}")
        print(f"[Aggregation] Average confidence: {average_confidence:.3f}")
        
        return behavior_analysis

    def _generate_behavior_analysis(self, behaviors, is_video_input=True):
        """
        Helper method to generate behavior analysis for the existing AggregateBehaviors method.
        """
        if not behaviors:
            return pb2.BehaviorAnalysisSummary(
                total_people_analyzed=0,
                average_confidence=0.0
            )
        
        # Group behaviors by track_id
        track_behaviors = defaultdict(list)
        for br in behaviors:
            track_behaviors[br.track_id].append(br)
        
        person_summaries = []
        overall_behavior_counts = defaultdict(int)
        all_confidences = []
        
        for track_id, track_behaviors_list in track_behaviors.items():
            # Count behaviors and calculate average confidences
            behavior_counts = Counter()
            behavior_confidences = defaultdict(list)
            
            for behavior in track_behaviors_list:
                label = behavior.label
                confidence = behavior.confidence
                
                behavior_counts[label] += 1
                behavior_confidences[label].append(confidence)
                overall_behavior_counts[label] += 1
                all_confidences.append(confidence)
            
            # Apply majority voting for video inputs
            if is_video_input and len(track_behaviors_list) > 1:
                dominant_behavior = behavior_counts.most_common(1)[0][0]
                dominant_confidences = behavior_confidences[dominant_behavior]
                dominant_confidence = statistics.mean(dominant_confidences) if dominant_confidences else 0.0
            else:
                dominant_behavior = track_behaviors_list[0].label
                dominant_confidence = track_behaviors_list[0].confidence
            
            # Calculate average confidence per behavior type
            avg_behavior_confidences = {}
            for label, confidences in behavior_confidences.items():
                avg_behavior_confidences[label] = statistics.mean(confidences)
            
            # Create person behavior summary
            person_summary = pb2.PersonBehaviorSummary(
                track_id=track_id,
                dominant_behavior=dominant_behavior,
                dominant_confidence=dominant_confidence,
                behavior_counts=dict(behavior_counts),
                behavior_confidences=avg_behavior_confidences,
                total_predictions=len(track_behaviors_list),
                is_video_input=is_video_input
            )
            
            person_summaries.append(person_summary)
        
        # Calculate overall statistics
        total_people_analyzed = len(person_summaries)
        average_confidence = statistics.mean(all_confidences) if all_confidences else 0.0
        
        return pb2.BehaviorAnalysisSummary(
            person_summaries=person_summaries,
            overall_behavior_counts=dict(overall_behavior_counts),
            total_people_analyzed=total_people_analyzed,
            average_confidence=average_confidence
        )

def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=GRPC_OPTIONS)
    pb2_grpc.add_AggregationServiceServicer_to_server(AggregationServicer(), server)
    server.add_insecure_port('[::]:50056')
    server.start()
    print('AggregationService started on 50056')
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        server.stop(0)

if __name__=='__main__':
    serve() 