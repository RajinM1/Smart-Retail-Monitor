#!/usr/bin/env python3
"""
Visualization tools script
Usage examples:
  python visualize_data.py 3d_heatmap
  python visualize_data.py compare_days 2024-01-15 2024-01-14
  python visualize_data.py gif
"""
import sys
import argparse
from datetime import datetime, date, timedelta
from pathlib import Path
import cv2
import numpy as np
from src.visualization import (
    Heatmap3DVisualizer, DayComparison, create_heatmap_3d_from_data,
    create_day_comparison
)
from src.config import SNAPSHOT_DIR, OUTPUT_VIDEO_DIR, LOG_DIR
from src.heatmap import HeatmapAccumulator

def create_3d_heatmap():
    """Create 3D heatmap visualization"""
    print("Creating 3D heatmap...")
    
    # Load or create sample heatmap data
    # In real usage, you'd load this from saved heatmap data
    # For demo, create sample data
    sample_heatmap = np.random.rand(100, 150) * 10
    frame_shape = (720, 1280)
    
    visualizer = Heatmap3DVisualizer(sample_heatmap, frame_shape)
    output_path = visualizer.create_3d_plot()
    print(f"3D heatmap saved to: {output_path}")
    
    # Also create contour plot
    contour_path = visualizer.create_contour_plot()
    print(f"Contour plot saved to: {contour_path}")

def compare_days(date1_str, date2_str=None):
    """Compare two days"""
    try:
        date1 = datetime.strptime(date1_str, "%Y-%m-%d").date()
        date2 = None
        if date2_str:
            date2 = datetime.strptime(date2_str, "%Y-%m-%d").date()
        
        print(f"Comparing days: {date1} vs {date2 if date2 else 'previous day'}")
        output_path = create_day_comparison(date1, date2)
        
        if output_path:
            print(f"Comparison chart saved to: {output_path}")
        else:
            print("No data available for comparison")
    except ValueError as e:
        print(f"Invalid date format. Use YYYY-MM-DD: {e}")

def create_gif_from_snapshot():
    """Create GIF from route snapshot (placeholder - needs path tracker data)"""
    print("GIF creation requires path tracker data from a running session.")
    print("This feature is best used after running the main inference.")
    print("The GIF will be created automatically when routes are tracked.")

def main():
    parser = argparse.ArgumentParser(description='Visualization Tools for Retail Monitor')
    parser.add_argument('command', choices=['3d_heatmap', 'compare_days', 'gif', 'all'],
                       help='Visualization command to run')
    parser.add_argument('--date1', help='First date for comparison (YYYY-MM-DD)')
    parser.add_argument('--date2', help='Second date for comparison (YYYY-MM-DD)')
    
    args = parser.parse_args()
    
    if args.command == '3d_heatmap':
        create_3d_heatmap()
    elif args.command == 'compare_days':
        if not args.date1:
            print("Error: --date1 is required for compare_days")
            sys.exit(1)
        compare_days(args.date1, args.date2)
    elif args.command == 'gif':
        create_gif_from_snapshot()
    elif args.command == 'all':
        create_3d_heatmap()
        if args.date1:
            compare_days(args.date1, args.date2)
        else:
            # Compare today with yesterday
            today = date.today()
            compare_days(str(today), str(today - timedelta(days=1)))

if __name__ == "__main__":
    main()

