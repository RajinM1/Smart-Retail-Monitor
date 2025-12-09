# src/path_tracker.py
import numpy as np
import cv2
from collections import defaultdict
from src.config import MAX_PATH_LENGTH

class PathTracker:
    """
    Tracks individual customer paths over time to visualize movement patterns.
    """
    def __init__(self):
        self.paths = defaultdict(list)  # object_id -> list of (x, y) points
        self.active_ids = set()  # Currently active object IDs
        
    def update(self, tracked_objects):
        """
        tracked_objects: dict object_id -> bbox (x1,y1,x2,y2) or None
        Updates paths for all tracked objects
        """
        current_ids = set()
        
        for oid, bbox in tracked_objects.items():
            if bbox is None:
                continue
                
            current_ids.add(oid)
            x1, y1, x2, y2 = bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            # Add point to path
            self.paths[oid].append((cx, cy))
            
            # Limit path length
            if len(self.paths[oid]) > MAX_PATH_LENGTH:
                self.paths[oid].pop(0)
        
        # Remove paths for objects that are no longer tracked
        inactive_ids = self.active_ids - current_ids
        for oid in inactive_ids:
            # Keep path for a while in case object reappears
            pass
        
        self.active_ids = current_ids
    
    def get_all_paths(self):
        """Returns all paths: dict object_id -> list of (x,y) points"""
        return dict(self.paths)
    
    def draw_paths_on_frame(self, frame, alpha=0.7, line_thickness=2):
        """
        Draws all customer paths on the frame.
        Returns frame with paths drawn.
        """
        overlay = frame.copy()
        
        # Draw each path
        for oid, path in self.paths.items():
            if len(path) < 2:
                continue
            
            # Convert path to numpy array
            points = np.array(path, dtype=np.int32)
            
            # Choose color based on object ID (for visual distinction)
            color = self._get_color_for_id(oid)
            
            # Draw path as connected lines
            for i in range(len(path) - 1):
                pt1 = tuple(path[i])
                pt2 = tuple(path[i + 1])
                cv2.line(overlay, pt1, pt2, color, line_thickness)
            
            # Draw current position as a circle
            if len(path) > 0:
                cv2.circle(overlay, path[-1], 5, color, -1)
        
        # Blend with original frame
        result = cv2.addWeighted(frame, 1-alpha, overlay, alpha, 0)
        return result
    
    def _get_color_for_id(self, oid):
        """Generate a consistent color for an object ID"""
        # Use HSV color space for better color distribution
        hue = (oid * 137) % 180  # Golden angle approximation
        color_hsv = np.uint8([[[hue, 255, 255]]])
        color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
        return tuple(map(int, color_bgr))
    
    def get_route_heatmap(self, frame_shape):
        """
        Creates a heatmap showing all customer routes.
        Returns a heatmap image.
        """
        h, w = frame_shape
        heatmap = np.zeros((h, w), dtype=np.float32)
        
        # Accumulate all paths into heatmap
        for oid, path in self.paths.items():
            for x, y in path:
                if 0 <= x < w and 0 <= y < h:
                    # Add Gaussian-like contribution
                    y_idx = int(y)
                    x_idx = int(x)
                    if 0 <= y_idx < h and 0 <= x_idx < w:
                        heatmap[y_idx, x_idx] += 1.0
        
        return heatmap

