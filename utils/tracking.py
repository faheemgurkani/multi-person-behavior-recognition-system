# Very simple tracker that assigns incremental IDs by IoU over last detections.
import numpy as np

class SimpleTracker:
    def __init__(self, iou_threshold=0.3):
        self.next_id = 1
        self.objects = {} # id -> box
        self.iou_threshold = iou_threshold

    def iou(self, a,b):
        ax1,ay1,ax2,ay2 = a
        bx1,by1,bx2,by2 = b
        xi1 = max(ax1,bx1); yi1 = max(ay1,by1)
        xi2 = min(ax2,bx2); yi2 = min(ay2,by2)
        inter = max(0, xi2-xi1)*max(0, yi2-yi1)
        a_area = (ax2-ax1)*(ay2-ay1); b_area = (bx2-bx1)*(by2-by1)
        union = a_area + b_area - inter
        return inter/union if union>0 else 0

    def update(self, detections):
        # detections: list of boxes [x1,y1,x2,y2]
        assigned = {}
        new_objects = {}
        for det in detections:
            best_id = None; best_iou = 0
            for oid,obox in self.objects.items():
                val = self.iou(det, obox)
                if val>best_iou:
                    best_iou = val; best_id = oid
            if best_iou>self.iou_threshold and best_id is not None:
                new_objects[best_id] = det
                assigned[best_id] = det
            else:
                new_objects[self.next_id] = det
                assigned[self.next_id] = det
                self.next_id += 1
        self.objects = new_objects
        # return list of tracks
        tracks = [{'id':tid, 'box':box} for tid,box in self.objects.items()]
        return tracks 