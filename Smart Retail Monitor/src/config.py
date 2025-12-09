# src/config.py
import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "gpModel.pt"   # use uploaded model
SNAPSHOT_DIR = BASE_DIR / "snapshots"
LOG_DIR = BASE_DIR / "logs"
OUTPUT_VIDEO_DIR = BASE_DIR / "output_videos"

# Create directories if missing
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_VIDEO_DIR.mkdir(parents=True, exist_ok=True)

# Camera / Video source (0 for webcam, or path to mp4)
VIDEO_SOURCE = "C:/Users/union/Downloads/video.mp4" # change to "video.mp4" to test with a file

# Detection settings - Lowered thresholds to catch more people
DETECTION_CONF_THRESHOLD = 0.25  # Minimum confidence for detections (0.0-1.0)
PERSON_CONF_THRESHOLD = 0.25     # Minimum confidence specifically for person detection (lowered to catch more)
PRODUCT_CONF_THRESHOLD = 0.3      # Minimum confidence for product detection
IOU_THRESHOLD = 0.5              # IoU threshold for NMS (higher = less suppression, more detections)

# Classes - update according to your model's class names
# If your model uses COCO names, 'person' and 'cell phone' exist.
PERSON_CLASS = "person"
PRODUCT_CLASS = "product"   # if your model can't detect product, use 'bottle'/'book', etc.
PHONE_CLASS = "cell phone"  # optional

# Video output settings
SAVE_OUTPUT_VIDEO = True        # Set to True to save output video
OUTPUT_VIDEO_FPS = 30.0         # Output video FPS
OUTPUT_VIDEO_CODEC = 'XVID'     # Video codec (XVID works well on Windows, mp4v, H264, etc.)

# Heuristics / thresholds
QUEUE_ROIS = {
    # Each ROI is list of polygon points: (x,y) in pixels; we'll convert relative if needed
    # Replace these with coords according to your camera resolution
    "checkout_1": [(800, 100), (1200, 100), (1200, 500), (800, 500)]
}
QUEUE_THRESHOLD = 3  # number of people to trigger alert
QUEUE_WAIT_ALERT_SEC = 60  # average wait seconds threshold to alert

# Shelf segments (x1,y1,x2,y2) in pixel coords per shelf
# You must draw coordinates for your camera. Example below is placeholder.
SHELF_SEGMENTS = {
    "shelf_A": [
        (100, 200, 300, 300),
        (310, 200, 510, 300),
        (520, 200, 720, 300)
    ]
}
SHELF_COUNT_THRESHOLD = 2  # if product detections < threshold => low stock

# Heatmap settings
HEATMAP_GRID_SHAPE = (64, 36)  # (width_cells, height_cells) -> grid resolution of heatmap
HEATMAP_DECAY = 0.97  # decay per frame for older activity
HEATMAP_SAVE_EVERY = 60  # seconds

# Logging files (CSV)
COUNT_LOG = LOG_DIR / "counts.csv"
QUEUE_LOG = LOG_DIR / "queue.csv"
SHELF_LOG = LOG_DIR / "shelf.csv"

# Model inference settings
MODEL_IMG_SIZE = 1280           # Larger image size for better detection (640, 1280, etc.)
MODEL_DEVICE = 'cpu'            # 'cpu' or '0' for GPU (if available)

# Path/Route tracking settings
SAVE_ROUTE_SNAPSHOT = True      # Save single snapshot with customer routes
ROUTE_SNAPSHOT_INTERVAL = 300   # Save route snapshot every N seconds (0 = only at end)
TRACK_PATHS = True              # Track individual customer paths
MAX_PATH_LENGTH = 100           # Maximum points to store per customer path

# Notification settings
ENABLE_NOTIFICATIONS = True     # Enable notification system
EMAIL_NOTIFICATIONS = False      # Enable email notifications (requires SMTP config)
HIGH_TRAFFIC_THRESHOLD = 20     # Number of people to trigger high traffic alert

# Performance settings
AUTO_OPTIMIZE = True            # Automatically optimize based on system capabilities
MONITOR_PERFORMANCE = True      # Monitor and log performance metrics
