import cv2

def draw_boxes(frame, tracks, keypoints=None, labels=None):
    # tracks: list of track dicts {track_id, x1,y1,x2,y2}
    for t in tracks:
        x1,y1,x2,y2 = t['box']
        tid = t['id']
        cv2.rectangle(frame, (x1,y1),(x2,y2),(0,255,0),2)
        cv2.putText(frame, f"ID:{tid}", (x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0),1)
    return frame 