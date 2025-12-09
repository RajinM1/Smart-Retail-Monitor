# src/shelf_monitor.py
from src.config import SHELF_SEGMENTS, SHELF_COUNT_THRESHOLD, SHELF_LOG
from src.utils import append_csv, now_ts, save_snapshot
import numpy as np

def compute_shelf_counts(detections):
    """
    detections: list of tuples (class_name, bbox)
    bbox = (x1,y1,x2,y2)
    returns alerts: list of dicts
    """
    alerts = []
    # Index product centers
    prod_centers = []
    for cls, bbox in detections:
        if cls == "product" or cls.lower().startswith("product"):
            x1,y1,x2,y2 = bbox
            cx = int((x1+x2)/2); cy = int((y1+y2)/2)
            prod_centers.append((cx,cy))

    for shelf_id, segments in SHELF_SEGMENTS.items():
        for si, seg in enumerate(segments):
            x1,y1,x2,y2 = seg
            count = 0
            for cx,cy in prod_centers:
                if (cx >= x1 and cx <= x2 and cy >= y1 and cy <= y2):
                    count += 1
            # Log segment counts to CSV
            append_csv(SHELF_LOG, [now_ts(), shelf_id, si, count])
            if count < SHELF_COUNT_THRESHOLD:
                alerts.append({
                    "type":"shelf_low",
                    "shelf_id":shelf_id,
                    "segment_id":si,
                    "count":count
                })
    return alerts
