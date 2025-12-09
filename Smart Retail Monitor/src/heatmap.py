# src/heatmap.py
import numpy as np
import cv2
import time
from scipy.ndimage import gaussian_filter
from src.config import HEATMAP_GRID_SHAPE, HEATMAP_DECAY, HEATMAP_SAVE_EVERY
from src.utils import append_csv, now_ts
from pathlib import Path

class HeatmapAccumulator:
    def __init__(self, frame_shape, grid_shape=HEATMAP_GRID_SHAPE):
        # frame_shape: (h,w)
        self.h, self.w = frame_shape
        self.grid_w, self.grid_h = grid_shape
        self.grid = np.zeros((self.grid_h, self.grid_w), dtype=np.float32)
        self.last_save = time.time()

    def add_point(self, cx, cy):
        # cx,cy in pixels -> convert to grid coords
        gx = int(cx / self.w * self.grid_w)
        gy = int(cy / self.h * self.grid_h)
        gx = np.clip(gx, 0, self.grid_w-1)
        gy = np.clip(gy, 0, self.grid_h-1)
        self.grid[gy, gx] += 1.0

    def decay(self):
        self.grid *= HEATMAP_DECAY

    def overlay_on_frame(self, frame, cmap=cv2.COLORMAP_JET, alpha=0.6):
        # produce heatmap image resized to frame
        arr = gaussian_filter(self.grid, sigma=1.0)
        arr_norm = (arr - arr.min()) / (arr.max() - arr.min() + 1e-6)
        heat = (arr_norm * 255).astype('uint8')
        heat = cv2.resize(heat, (self.w, self.h))
        heat_color = cv2.applyColorMap(heat, cmap)
        overlay = cv2.addWeighted(frame, 1-alpha, heat_color, alpha, 0)
        return overlay

    def maybe_save(self, out_path: Path):
        now = time.time()
        if now - self.last_save > HEATMAP_SAVE_EVERY:
            # flatten grid for CSV summary
            flat = self.grid.flatten()
            # Save a small summary if needed (not implemented here)
            self.last_save = now
