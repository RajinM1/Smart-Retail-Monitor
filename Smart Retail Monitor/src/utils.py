# src/utils.py
import csv
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2

def now_ts():
    return datetime.utcnow().isoformat()

def save_snapshot(frame, prefix="alert"):
    from src.config import SNAPSHOT_DIR
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = SNAPSHOT_DIR / f"{prefix}_{ts}.jpg"
    cv2.imwrite(str(path), frame)
    return str(path)

def append_csv(path, row, header=None):
    p = Path(path)
    write_header = not p.exists()
    with open(p, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header and header:
            writer.writerow(header)
        if row is not None:
            writer.writerow(row)

def init_csv_header(path, header):
    """Initialize CSV file with header only if file doesn't exist"""
    p = Path(path)
    if not p.exists() and header:
        with open(p, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
