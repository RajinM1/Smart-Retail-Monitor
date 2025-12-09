# src/analytics.py
"""
Additional analytics functions for retail monitoring:
- Dwell time analysis
- Popular area detection
- Customer flow analysis
- Zone analytics
"""
import numpy as np
import cv2
import time
from collections import defaultdict
from src.utils import append_csv, now_ts
from src.config import LOG_DIR

# Analytics log files
DWELL_TIME_LOG = LOG_DIR / "dwell_time.csv"
POPULAR_AREAS_LOG = LOG_DIR / "popular_areas.csv"
FLOW_ANALYSIS_LOG = LOG_DIR / "flow_analysis.csv"

def init_analytics_logs():
    """Initialize CSV headers for analytics logs"""
    from src.utils import init_csv_header
    init_csv_header(DWELL_TIME_LOG, ["timestamp", "zone_id", "object_id", "dwell_seconds"])
    init_csv_header(POPULAR_AREAS_LOG, ["timestamp", "zone_id", "visitor_count", "avg_dwell_seconds"])
    init_csv_header(FLOW_ANALYSIS_LOG, ["timestamp", "from_zone", "to_zone", "customer_count"])

class DwellTimeAnalyzer:
    """Tracks how long customers spend in different zones"""
    def __init__(self):
        self.zone_entries = defaultdict(dict)  # zone_id -> {object_id: entry_time}
        self.zone_dwell_times = defaultdict(list)  # zone_id -> list of dwell times
        
    def update(self, tracked_objects, zones):
        """
        tracked_objects: dict object_id -> bbox
        zones: dict zone_id -> list of polygon points
        """
        from src.queue_monitor import point_in_poly
        
        current_time = time.time()
        
        # Check which objects are in which zones
        for oid, bbox in tracked_objects.items():
            if bbox is None:
                continue
            
            x1, y1, x2, y2 = bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            # Check each zone
            for zone_id, zone_poly in zones.items():
                if point_in_poly((cx, cy), zone_poly):
                    # Object entered or is in zone
                    if oid not in self.zone_entries[zone_id]:
                        # Just entered
                        self.zone_entries[zone_id][oid] = current_time
                    break
                else:
                    # Object left zone
                    if oid in self.zone_entries[zone_id]:
                        # Calculate dwell time
                        entry_time = self.zone_entries[zone_id].pop(oid)
                        dwell_time = current_time - entry_time
                        self.zone_dwell_times[zone_id].append(dwell_time)
                        # Log
                        append_csv(DWELL_TIME_LOG, [now_ts(), zone_id, oid, round(dwell_time, 2)])
    
    def get_zone_stats(self):
        """Returns statistics for each zone"""
        stats = {}
        for zone_id, dwell_times in self.zone_dwell_times.items():
            if dwell_times:
                stats[zone_id] = {
                    "total_visitors": len(dwell_times),
                    "avg_dwell": np.mean(dwell_times),
                    "max_dwell": np.max(dwell_times),
                    "min_dwell": np.min(dwell_times)
                }
        return stats

class PopularAreasDetector:
    """Identifies most popular areas based on heatmap"""
    def __init__(self, grid_shape=(10, 10)):
        self.grid_shape = grid_shape
        self.visit_counts = np.zeros(grid_shape, dtype=np.float32)
        
    def update(self, heatmap_grid):
        """Update with heatmap data"""
        # Resize heatmap to grid
        h, w = heatmap_grid.shape
        grid_h, grid_w = self.grid_shape
        
        # Simple downsampling
        step_h = h // grid_h
        step_w = w // grid_w
        
        for i in range(grid_h):
            for j in range(grid_w):
                y_start = i * step_h
                y_end = min((i + 1) * step_h, h)
                x_start = j * step_w
                x_end = min((j + 1) * step_w, w)
                
                self.visit_counts[i, j] += np.sum(heatmap_grid[y_start:y_end, x_start:x_end])
    
    def get_top_areas(self, top_n=5):
        """Returns top N most popular areas"""
        flat_indices = np.argsort(self.visit_counts.flatten())[::-1][:top_n]
        top_areas = []
        grid_h, grid_w = self.grid_shape
        
        for idx in flat_indices:
            i = idx // grid_w
            j = idx % grid_w
            count = self.visit_counts[i, j]
            top_areas.append({
                "grid_pos": (i, j),
                "visit_count": float(count)
            })
        
        return top_areas

class CustomerFlowAnalyzer:
    """Analyzes customer flow between zones"""
    def __init__(self):
        self.object_zones = {}  # object_id -> current_zone
        self.flow_matrix = defaultdict(lambda: defaultdict(int))  # from_zone -> to_zone -> count
        
    def update(self, tracked_objects, zones):
        """
        tracked_objects: dict object_id -> bbox
        zones: dict zone_id -> list of polygon points
        """
        from src.queue_monitor import point_in_poly
        
        # Check which zone each object is in
        for oid, bbox in tracked_objects.items():
            if bbox is None:
                continue
            
            x1, y1, x2, y2 = bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            current_zone = None
            for zone_id, zone_poly in zones.items():
                if point_in_poly((cx, cy), zone_poly):
                    current_zone = zone_id
                    break
            
            # Track zone transitions
            if oid in self.object_zones:
                previous_zone = self.object_zones[oid]
                if previous_zone != current_zone and current_zone is not None:
                    # Transition detected
                    self.flow_matrix[previous_zone][current_zone] += 1
                    append_csv(FLOW_ANALYSIS_LOG, [now_ts(), previous_zone, current_zone, 1])
            
            if current_zone is not None:
                self.object_zones[oid] = current_zone
            elif oid in self.object_zones:
                # Object left all zones
                del self.object_zones[oid]
    
    def get_flow_matrix(self):
        """Returns flow matrix as dict"""
        return dict(self.flow_matrix)

