# src/inference.py
import cv2
import time
from ultralytics import YOLO
from src.config import (
    MODEL_PATH, VIDEO_SOURCE, PERSON_CLASS, PRODUCT_CLASS, PHONE_CLASS,
    DETECTION_CONF_THRESHOLD, PERSON_CONF_THRESHOLD, PRODUCT_CONF_THRESHOLD,
    IOU_THRESHOLD, MODEL_IMG_SIZE, MODEL_DEVICE,
    SAVE_OUTPUT_VIDEO, OUTPUT_VIDEO_DIR, OUTPUT_VIDEO_FPS, OUTPUT_VIDEO_CODEC,
    TRACK_PATHS, SAVE_ROUTE_SNAPSHOT, ROUTE_SNAPSHOT_INTERVAL, SNAPSHOT_DIR
)
from src.tracker import CentroidTracker
from src.heatmap import HeatmapAccumulator
from src.path_tracker import PathTracker
from src.shelf_monitor import compute_shelf_counts
from src.queue_monitor import compute_queue_stats
from src.analytics import DwellTimeAnalyzer, PopularAreasDetector, CustomerFlowAnalyzer, init_analytics_logs
from src.visualization import Heatmap3DVisualizer, RouteGIFExporter, create_heatmap_3d_from_data
from src.utils import append_csv, now_ts, save_snapshot, init_csv_header
from pathlib import Path
from datetime import datetime
import numpy as np

# Logs header initialization
from src.config import COUNT_LOG, QUEUE_LOG, SHELF_LOG
init_csv_header(COUNT_LOG, ["timestamp","count"])
init_csv_header(QUEUE_LOG, ["timestamp","checkout_id","queue_length","avg_wait_seconds"])
init_csv_header(SHELF_LOG, ["timestamp","shelf_id","segment_id","product_count"])

def parse_results_ultralytics(results, model, person_conf_thresh=PERSON_CONF_THRESHOLD, 
                              product_conf_thresh=PRODUCT_CONF_THRESHOLD, 
                              general_conf_thresh=DETECTION_CONF_THRESHOLD):
    """
    results: a single results object from ultralytics YOLO (per-frame)
    returns list of detections: (class_name, bbox, confidence)
    where bbox=(x1,y1,x2,y2) and confidence is float 0-1
    """
    dets = []
    # depending on ultralytics version: results.boxes has .cls, .xyxy, .conf
    if hasattr(results, 'boxes') and results.boxes is not None:
        for box in results.boxes:
            try:
                cls_id = int(box.cls[0].item())
                cls_name = model.names[cls_id]
                confidence = float(box.conf[0].item())
                
                # Apply class-specific confidence thresholds
                if cls_name == PERSON_CLASS:
                    if confidence < person_conf_thresh:
                        continue
                elif cls_name == PRODUCT_CLASS or cls_name.lower().startswith("product"):
                    if confidence < product_conf_thresh:
                        continue
                else:
                    if confidence < general_conf_thresh:
                        continue
                
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                dets.append((cls_name, (x1,y1,x2,y2), confidence))
            except Exception as e:
                continue
    else:
        # fallback if results.pred exists (older ultralytics versions)
        pass  # No detections found in this format
    return dets

def main():
    print("Loading model:", MODEL_PATH)
    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source {VIDEO_SOURCE}")

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Cannot read first frame from source")
    h,w = frame.shape[:2]
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps == 0 or fps is None:
        fps = OUTPUT_VIDEO_FPS
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Setup video writer if saving output
    video_writer = None
    if SAVE_OUTPUT_VIDEO:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = OUTPUT_VIDEO_DIR / f"output_{timestamp}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*OUTPUT_VIDEO_CODEC)
        video_writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))
        print(f"Saving output video to: {output_path}")

    heat = HeatmapAccumulator((h,w))
    tracker = CentroidTracker(dist_thresh=80)
    path_tracker = PathTracker() if TRACK_PATHS else None
    frames_meta = {}  # used by queue monitor to store per-object entry times
    
    # Analytics
    init_analytics_logs()
    dwell_analyzer = DwellTimeAnalyzer()
    popular_areas = PopularAreasDetector()
    flow_analyzer = CustomerFlowAnalyzer()
    
    # Route snapshot timing
    last_route_snapshot = time.time()
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        start = time.time()
        frame_count += 1
        
        # inference with improved settings
        results = model(frame, 
                       imgsz=MODEL_IMG_SIZE, 
                       conf=DETECTION_CONF_THRESHOLD, 
                       iou=IOU_THRESHOLD,
                       device=MODEL_DEVICE,
                       verbose=False)  # Set to True for detailed logs
        r = results[0]  # first batch

        dets = parse_results_ultralytics(r, model)
        # Separate persons and products (now includes confidence)
        person_bboxes = [bbox for cls,bbox,conf in dets if cls == PERSON_CLASS]
        person_dets_with_conf = [(cls,bbox,conf) for cls,bbox,conf in dets if cls == PERSON_CLASS]
        # if your product class name differs, change PRODUCT_CLASS in config
        product_dets = [(cls,bbox) for cls,bbox,conf in dets if cls == PRODUCT_CLASS or cls.lower().startswith("product")]

        # update tracker with person bboxes
        tracked = tracker.update(person_bboxes)  # returns dict id->bbox
        
        # Update path tracker
        if path_tracker is not None:
            path_tracker.update(tracked)
        
        # Create a mapping of bbox to confidence for display
        bbox_to_conf = {}
        for cls, bbox, conf in person_dets_with_conf:
            bbox_to_conf[bbox] = conf
        
        # draw tracked boxes and ids with confidence
        for oid, bbox in tracked.items():
            if bbox is None:
                continue
            x1,y1,x2,y2 = bbox
            cx = int((x1+x2)/2); cy = int((y1+y2)/2)
            # heatmap update
            heat.add_point(cx, cy)
            
            # Get confidence if available
            conf_text = ""
            if bbox in bbox_to_conf:
                conf_text = f" {bbox_to_conf[bbox]:.2f}"
            
            # draw rectangle and id with confidence
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            label = f"ID:{oid}{conf_text}"
            (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1-text_height-baseline-4), (x1+text_width, y1), (0,255,0), -1)
            cv2.putText(frame, label, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)

        # heatmap decay
        heat.decay()

        # overlay heatmap
        overlay = heat.overlay_on_frame(frame.copy())
        
        # Draw customer paths on overlay if tracking enabled
        if path_tracker is not None:
            overlay = path_tracker.draw_paths_on_frame(overlay, alpha=0.6, line_thickness=2)

        # Update analytics
        from src.config import QUEUE_ROIS
        dwell_analyzer.update(tracked, QUEUE_ROIS)
        flow_analyzer.update(tracked, QUEUE_ROIS)
        popular_areas.update(heat.grid)

        # compute shelf alerts
        shelf_alerts = compute_shelf_counts(product_dets)
        for a in shelf_alerts:
            # Add alert text to overlay before saving
            cv2.putText(overlay, f"LOW {a['shelf_id']}:{a['segment_id']} cnt={a['count']}", (20,50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            # Save snapshot with heatmap overlay
            save_snapshot(overlay, prefix="shelf_low")

        # compute queue alerts (pass overlay so snapshots include heatmap)
        # Note: queue_monitor adds alert text and saves snapshot internally
        q_alerts, queue_summary = compute_queue_stats(tracked, frames_meta, overlay)
        # Also add alert text to overlay for display (if not already added by queue_monitor)
        for qa in q_alerts:
            cv2.putText(overlay, f"QUEUE ALERT {qa['checkout_id']} len={qa['queue_length']} avg={qa['avg_wait']}", (20,80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        # draw queue ROIs
        for cid,roi in QUEUE_ROIS.items():
            pts = np.array(roi, np.int32).reshape((-1,1,2))
            cv2.polylines(overlay, [pts], isClosed=True, color=(255,0,0), thickness=2)
        
        # Save route snapshot (single image showing customer routes)
        if SAVE_ROUTE_SNAPSHOT and path_tracker is not None:
            current_time = time.time()
            should_save = False
            
            if ROUTE_SNAPSHOT_INTERVAL > 0:
                # Save periodically
                if current_time - last_route_snapshot >= ROUTE_SNAPSHOT_INTERVAL:
                    should_save = True
                    last_route_snapshot = current_time
            else:
                # Save only at end (check if video is ending)
                if not ret or frame_count >= total_frames - 1:
                    should_save = True
            
            if should_save:
                # Create route visualization
                route_frame = frame.copy()
                
                # Draw all paths
                route_frame = path_tracker.draw_paths_on_frame(route_frame, alpha=0.8, line_thickness=3)
                
                # Add heatmap overlay
                route_frame = heat.overlay_on_frame(route_frame, alpha=0.5)
                
                # Add title
                cv2.putText(route_frame, "Customer Routes & Movement Patterns", 
                          (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3)
                cv2.putText(route_frame, f"Total Customers Tracked: {len(path_tracker.get_all_paths())}", 
                          (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                
                # Save route snapshot
                save_snapshot(route_frame, prefix="customer_routes")
                print(f"Route snapshot saved at frame {frame_count}")

        # log count
        cnt = len(person_bboxes)
        append_csv(COUNT_LOG, [now_ts(), cnt])
        
        # Calculate FPS
        fps_actual = 1.0 / (time.time() - start) if (time.time() - start) > 0 else 0
        
        # display stats with FPS and progress
        stats_text = f"People: {cnt} | FPS: {fps_actual:.1f}"
        if total_frames > 0:
            progress = (frame_count / total_frames) * 100
            stats_text += f" | Progress: {progress:.1f}%"
        cv2.putText(overlay, stats_text, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        
        # Save frame to output video
        if video_writer is not None:
            video_writer.write(overlay)

        # show
        cv2.imshow("Smart Retail Monitor", overlay)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

    # Create visualizations
    if path_tracker is not None and heat.grid.max() > 0:
        # Create 3D heatmap visualization
        try:
            visualizer_3d = Heatmap3DVisualizer(heat.grid, (h, w))
            heatmap_3d_path = visualizer_3d.create_3d_plot(
                SNAPSHOT_DIR / f"3d_heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
            print(f"3D heatmap saved: {heatmap_3d_path}")
            
            # Also create contour plot
            contour_path = visualizer_3d.create_contour_plot(
                SNAPSHOT_DIR / f"heatmap_contour_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            )
            print(f"Heatmap contour saved: {contour_path}")
        except Exception as e:
            print(f"Could not create 3D visualization: {e}")
        
        # Create animated GIF of routes
        try:
            # Get a frame for background
            cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
            ret, bg_frame = cap.read()
            if ret:
                gif_exporter = RouteGIFExporter(path_tracker, bg_frame, fps=5)
                gif_path = gif_exporter.create_animated_gif(
                    SNAPSHOT_DIR / f"routes_animation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.gif",
                    duration_seconds=10
                )
                if gif_path:
                    print(f"Route animation GIF saved: {gif_path}")
        except Exception as e:
            print(f"Could not create route GIF: {e}")
    
    # Save final route snapshot if enabled
    if SAVE_ROUTE_SNAPSHOT and path_tracker is not None:
        # Read last frame for final snapshot
        cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames - 1)
        ret, last_frame = cap.read()
        if ret:
            route_frame = last_frame.copy()
        else:
            route_frame = overlay.copy() if 'overlay' in locals() else None
        
        if route_frame is not None:
            route_frame = path_tracker.draw_paths_on_frame(route_frame, alpha=0.8, line_thickness=3)
            route_frame = heat.overlay_on_frame(route_frame, alpha=0.5)
            cv2.putText(route_frame, "Final Customer Routes & Movement Patterns", 
                      (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 3)
            cv2.putText(route_frame, f"Total Customers Tracked: {len(path_tracker.get_all_paths())}", 
                      (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            save_snapshot(route_frame, prefix="final_customer_routes")
            print("Final route snapshot saved!")
    
    cap.release()
    if video_writer is not None:
        video_writer.release()
        print(f"Output video saved successfully!")
    cv2.destroyAllWindows()
    print(f"Processed {frame_count} frames")
    
    # Print analytics summary
    if path_tracker is not None:
        print(f"Total unique customers tracked: {len(path_tracker.get_all_paths())}")
    zone_stats = dwell_analyzer.get_zone_stats()
    if zone_stats:
        print("\nZone Analytics:")
        for zone_id, stats in zone_stats.items():
            print(f"  {zone_id}: {stats['total_visitors']} visitors, avg dwell: {stats['avg_dwell']:.1f}s")

if __name__ == "__main__":
    main()
