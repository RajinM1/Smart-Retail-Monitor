# src/queue_monitor.py
from src.config import QUEUE_ROIS, QUEUE_THRESHOLD, QUEUE_LOG, QUEUE_WAIT_ALERT_SEC
from src.utils import append_csv, now_ts, save_snapshot
import numpy as np
import time

def point_in_poly(pt, poly):
    # ray casting algorithm
    x,y = pt
    n = len(poly)
    inside = False
    px1,py1 = poly[0]
    for i in range(n+1):
        px2,py2 = poly[i % n]
        if ((py1 > y) != (py2 > y)) and (x < (px2-px1) * (y-py1) / (py2-py1 + 1e-6) + px1):
            inside = not inside
        px1,py1 = px2,py2
    return inside

def compute_queue_stats(tracked_objects, frames_meta, overlay):
    """
    tracked_objects: dict object_id -> bbox
    frames_meta: dict to store entry time per id and other state
    overlay: image with heatmap overlay for snapshots
    returns: alerts list and queue summary
    """
    alerts = []
    queue_summary = []
    ts = now_ts()
    for checkout_id, roi in QUEUE_ROIS.items():
        # count how many tracked centroids are inside ROI
        inside_ids = []
        for oid, bbox in tracked_objects.items():
            if bbox is None:
                continue
            x1,y1,x2,y2 = bbox
            cx = int((x1+x2)/2); cy = int((y1+y2)/2)
            if point_in_poly((cx,cy), roi):
                inside_ids.append(oid)
                # record entry time if new
                if oid not in frames_meta:
                    frames_meta[oid] = {"entered": time.time(), "checkout": checkout_id}
        # compute avg wait seconds for those with entry times
        wait_times = []
        now = time.time()
        for oid in inside_ids:
            ent = frames_meta.get(oid, {}).get("entered", now)
            wait_times.append(now - ent)
        avg_wait = float(np.mean(wait_times)) if wait_times else 0.0
        # log
        append_csv(QUEUE_LOG, [ts, checkout_id, len(inside_ids), round(avg_wait,2)])
        # alerts
        if len(inside_ids) >= QUEUE_THRESHOLD or avg_wait > QUEUE_WAIT_ALERT_SEC:
            alerts.append({
                "type":"queue_alert",
                "checkout_id": checkout_id,
                "queue_length": len(inside_ids),
                "avg_wait": round(avg_wait,2)
            })
            # Add alert text to overlay before saving snapshot
            import cv2
            cv2.putText(overlay, f"QUEUE ALERT {checkout_id} len={len(inside_ids)} avg={round(avg_wait,2)}", 
                       (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            save_snapshot(overlay, prefix=f"queue_{checkout_id}")
        queue_summary.append((checkout_id, len(inside_ids), round(avg_wait,2)))
    # remove stale frames_meta for objects not in any ROI (optional cleanup)
    return alerts, queue_summary
