# src/visualization.py
"""
Advanced visualization tools for retail monitoring:
- 3D heatmap visualization
- Timeline replay
- Comparison views (day vs day)
- Export animated GIFs of routes
"""
import numpy as np
import cv2
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation, PillowWriter
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
from src.config import LOG_DIR, COUNT_LOG, SNAPSHOT_DIR, OUTPUT_VIDEO_DIR
from src.heatmap import HeatmapAccumulator

class Heatmap3DVisualizer:
    """Create 3D visualization of heatmap data"""
    
    def __init__(self, heatmap_data, frame_shape):
        """
        heatmap_data: 2D numpy array of heatmap values
        frame_shape: (height, width) of original frame
        """
        self.heatmap = heatmap_data
        self.h, self.w = frame_shape
    
    def create_3d_plot(self, output_path=None, title="3D Heatmap Visualization"):
        """Create and save 3D heatmap plot"""
        if output_path is None:
            output_path = SNAPSHOT_DIR / f"3d_heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        
        # Prepare data
        h, w = self.heatmap.shape
        x = np.linspace(0, self.w, w)
        y = np.linspace(0, self.h, h)
        X, Y = np.meshgrid(x, y)
        Z = self.heatmap
        
        # Create 3D plot
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Create surface plot
        surf = ax.plot_surface(X, Y, Z, cmap='hot', alpha=0.8, linewidth=0, antialiased=True)
        
        ax.set_xlabel('Width (pixels)')
        ax.set_ylabel('Height (pixels)')
        ax.set_zlabel('Activity Level')
        ax.set_title(title)
        
        # Add colorbar
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
        
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(output_path)
    
    def create_contour_plot(self, output_path=None, title="Heatmap Contour"):
        """Create 2D contour plot of heatmap"""
        if output_path is None:
            output_path = SNAPSHOT_DIR / f"heatmap_contour_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        h, w = self.heatmap.shape
        x = np.linspace(0, self.w, w)
        y = np.linspace(0, self.h, h)
        X, Y = np.meshgrid(x, y)
        
        contour = ax.contourf(X, Y, self.heatmap, levels=20, cmap='hot')
        ax.contour(X, Y, self.heatmap, levels=20, colors='black', alpha=0.3, linewidths=0.5)
        
        ax.set_xlabel('Width (pixels)')
        ax.set_ylabel('Height (pixels)')
        ax.set_title(title)
        
        plt.colorbar(contour, ax=ax)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(output_path)

class TimelineReplay:
    """Create timeline replay of customer movement"""
    
    def __init__(self, path_data, frame_shape, fps=30):
        """
        path_data: dict of {object_id: list of (x, y, frame_num) tuples}
        frame_shape: (height, width)
        fps: frames per second for replay
        """
        self.path_data = path_data
        self.h, self.w = frame_shape
        self.fps = fps
    
    def create_replay_video(self, background_frame, output_path=None, duration_seconds=None):
        """Create video replay of customer paths over time"""
        if output_path is None:
            output_path = OUTPUT_VIDEO_DIR / f"timeline_replay_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        
        # Find max frame number
        max_frame = 0
        for paths in self.path_data.values():
            if paths:
                max_frame = max(max_frame, max(p[2] for p in paths if len(p) > 2))
        
        if duration_seconds:
            total_frames = int(duration_seconds * self.fps)
        else:
            total_frames = int(max_frame)
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_path), fourcc, self.fps, (self.w, self.h))
        
        # Create frame for each time step
        for frame_num in range(total_frames):
            frame = background_frame.copy()
            
            # Draw paths up to current frame
            for oid, path in self.path_data.items():
                # Filter path points up to current frame
                current_path = [p for p in path if len(p) > 2 and p[2] <= frame_num]
                
                if len(current_path) < 2:
                    continue
                
                # Get color for this object
                color = self._get_color_for_id(oid)
                
                # Draw path
                for i in range(len(current_path) - 1):
                    pt1 = (int(current_path[i][0]), int(current_path[i][1]))
                    pt2 = (int(current_path[i+1][0]), int(current_path[i+1][1]))
                    cv2.line(frame, pt1, pt2, color, 2)
                
                # Draw current position
                if current_path:
                    cv2.circle(frame, 
                             (int(current_path[-1][0]), int(current_path[-1][1])), 
                             5, color, -1)
            
            # Add frame number
            cv2.putText(frame, f"Frame: {frame_num}/{total_frames}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            out.write(frame)
        
        out.release()
        return str(output_path)
    
    def _get_color_for_id(self, oid):
        """Generate consistent color for object ID"""
        hue = (oid * 137) % 180
        color_hsv = np.uint8([[[hue, 255, 255]]])
        color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
        return tuple(map(int, color_bgr))

class DayComparison:
    """Compare data between different days"""
    
    def __init__(self, date1, date2=None):
        """
        date1: datetime.date for first day
        date2: datetime.date for second day (defaults to yesterday)
        """
        self.date1 = date1
        self.date2 = date2 if date2 else date1 - timedelta(days=1)
    
    def load_daily_data(self, date):
        """Load count data for a specific date"""
        try:
            df = pd.read_csv(COUNT_LOG)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df[df['timestamp'].dt.date == date]
            return df
        except:
            return pd.DataFrame()
    
    def create_comparison_chart(self, output_path=None):
        """Create side-by-side comparison chart"""
        if output_path is None:
            output_path = SNAPSHOT_DIR / f"day_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        
        df1 = self.load_daily_data(self.date1)
        df2 = self.load_daily_data(self.date2)
        
        if df1.empty and df2.empty:
            print("No data available for comparison")
            return None
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Day Comparison: {self.date1} vs {self.date2}', fontsize=16)
        
        # Hourly comparison
        if not df1.empty:
            df1['hour'] = df1['timestamp'].dt.hour
            hourly1 = df1.groupby('hour')['count'].mean()
        else:
            hourly1 = pd.Series(dtype=float)
        
        if not df2.empty:
            df2['hour'] = df2['timestamp'].dt.hour
            hourly2 = df2.groupby('hour')['count'].mean()
        else:
            hourly2 = pd.Series(dtype=float)
        
        # Plot 1: Hourly averages
        ax1 = axes[0, 0]
        if not hourly1.empty:
            ax1.plot(hourly1.index, hourly1.values, marker='o', label=str(self.date1), linewidth=2)
        if not hourly2.empty:
            ax1.plot(hourly2.index, hourly2.values, marker='s', label=str(self.date2), linewidth=2)
        ax1.set_xlabel('Hour of Day')
        ax1.set_ylabel('Average People Count')
        ax1.set_title('Hourly Average Comparison')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Total visitors
        ax2 = axes[0, 1]
        totals = [
            df1['count'].sum() if not df1.empty else 0,
            df2['count'].sum() if not df2.empty else 0
        ]
        ax2.bar([str(self.date1), str(self.date2)], totals, color=['blue', 'orange'])
        ax2.set_ylabel('Total Visitors')
        ax2.set_title('Total Visitors Comparison')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Plot 3: Peak hours
        ax3 = axes[1, 0]
        peak_hours = []
        peak_counts = []
        labels = []
        
        if not hourly1.empty:
            peak_hours.append(hourly1.idxmax())
            peak_counts.append(hourly1.max())
            labels.append(f"{self.date1}\nPeak: {hourly1.idxmax()}:00")
        
        if not hourly2.empty:
            peak_hours.append(hourly2.idxmax())
            peak_counts.append(hourly2.max())
            labels.append(f"{self.date2}\nPeak: {hourly2.idxmax()}:00")
        
        if peak_hours:
            ax3.bar(range(len(peak_hours)), peak_counts, color=['blue', 'orange'][:len(peak_hours)])
            ax3.set_xticks(range(len(labels)))
            ax3.set_xticklabels(labels)
            ax3.set_ylabel('Peak Hour Count')
            ax3.set_title('Peak Hour Comparison')
            ax3.grid(True, alpha=0.3, axis='y')
        
        # Plot 4: Statistics summary
        ax4 = axes[1, 1]
        ax4.axis('off')
        
        stats_text = f"Date 1 ({self.date1}):\n"
        if not df1.empty:
            stats_text += f"  Avg: {df1['count'].mean():.2f}\n"
            stats_text += f"  Max: {df1['count'].max()}\n"
            stats_text += f"  Min: {df1['count'].min()}\n"
            stats_text += f"  Total: {df1['count'].sum()}\n"
        else:
            stats_text += "  No data\n"
        
        stats_text += f"\nDate 2 ({self.date2}):\n"
        if not df2.empty:
            stats_text += f"  Avg: {df2['count'].mean():.2f}\n"
            stats_text += f"  Max: {df2['count'].max()}\n"
            stats_text += f"  Min: {df2['count'].min()}\n"
            stats_text += f"  Total: {df2['count'].sum()}\n"
        else:
            stats_text += "  No data\n"
        
        if not df1.empty and not df2.empty:
            diff = df1['count'].sum() - df2['count'].sum()
            stats_text += f"\nDifference: {diff:+d} visitors"
        
        ax4.text(0.1, 0.5, stats_text, fontsize=12, verticalalignment='center',
                family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        return str(output_path)

class RouteGIFExporter:
    """Export customer routes as animated GIF"""
    
    def __init__(self, path_tracker, background_frame, fps=10):
        """
        path_tracker: PathTracker instance
        background_frame: base frame to draw on
        fps: frames per second for GIF
        """
        self.path_tracker = path_tracker
        self.background_frame = background_frame
        self.fps = fps
    
    def create_animated_gif(self, output_path=None, duration_seconds=None, max_paths=50):
        """Create animated GIF showing route evolution"""
        if output_path is None:
            output_path = SNAPSHOT_DIR / f"routes_animation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.gif"
        
        all_paths = self.path_tracker.get_all_paths()
        
        if not all_paths:
            print("No paths to animate")
            return None
        
        # Limit number of paths for performance
        if len(all_paths) > max_paths:
            # Take paths with most points
            sorted_paths = sorted(all_paths.items(), key=lambda x: len(x[1]), reverse=True)
            all_paths = dict(sorted_paths[:max_paths])
        
        # Find maximum path length
        max_length = max(len(path) for path in all_paths.values())
        
        if duration_seconds:
            total_frames = int(duration_seconds * self.fps)
        else:
            total_frames = min(max_length, 100)  # Limit to 100 frames max
        
        # Create frames
        frames = []
        for frame_idx in range(total_frames):
            frame = self.background_frame.copy()
            
            # Draw paths up to current frame
            progress = (frame_idx + 1) / total_frames
            current_length = int(max_length * progress)
            
            for oid, path in all_paths.items():
                if len(path) < 2:
                    continue
                
                # Get portion of path to draw
                path_to_draw = path[:min(current_length, len(path))]
                
                if len(path_to_draw) < 2:
                    continue
                
                # Get color
                color = self._get_color_for_id(oid)
                
                # Draw path
                for i in range(len(path_to_draw) - 1):
                    pt1 = tuple(map(int, path_to_draw[i]))
                    pt2 = tuple(map(int, path_to_draw[i + 1]))
                    cv2.line(frame, pt1, pt2, color, 2)
                
                # Draw current position
                if path_to_draw:
                    cv2.circle(frame, tuple(map(int, path_to_draw[-1])), 5, color, -1)
            
            # Add progress text
            cv2.putText(frame, f"Progress: {int(progress * 100)}%", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            # Convert BGR to RGB for matplotlib
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)
        
        # Create GIF using matplotlib
        fig, ax = plt.subplots(figsize=(12, 8))
        ax.axis('off')
        
        im = ax.imshow(frames[0])
        
        def animate(frame_num):
            im.set_array(frames[frame_num])
            return [im]
        
        anim = FuncAnimation(fig, animate, frames=len(frames), interval=1000/self.fps, blit=True)
        
        # Save as GIF
        writer = PillowWriter(fps=self.fps)
        anim.save(output_path, writer=writer)
        plt.close()
        
        return str(output_path)
    
    def _get_color_for_id(self, oid):
        """Generate consistent color for object ID"""
        hue = (oid * 137) % 180
        color_hsv = np.uint8([[[hue, 255, 255]]])
        color_bgr = cv2.cvtColor(color_hsv, cv2.COLOR_HSV2BGR)[0][0]
        return tuple(map(int, color_bgr))

def create_heatmap_3d_from_data(heatmap_grid, frame_shape, output_path=None):
    """Helper function to create 3D heatmap from heatmap grid"""
    visualizer = Heatmap3DVisualizer(heatmap_grid, frame_shape)
    return visualizer.create_3d_plot(output_path)

def create_day_comparison(date1, date2=None, output_path=None):
    """Helper function to create day comparison"""
    comparator = DayComparison(date1, date2)
    return comparator.create_comparison_chart(output_path)

