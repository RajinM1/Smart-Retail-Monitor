# src/performance.py
"""
Performance monitoring and optimization utilities
"""
import time
import numpy as np
try:
    import psutil
except ImportError:
    psutil = None
try:
    import torch
except ImportError:
    torch = None

def check_gpu_availability():
    """Check if GPU is available and return device string"""
    if torch is None:
        return {"available": False, "device": "cpu", "name": "CPU", "memory_gb": None}
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)  # GB
        return {
            "available": True,
            "device": "cuda:0",
            "name": gpu_name,
            "memory_gb": round(gpu_memory, 2)
        }
    return {
        "available": False,
        "device": "cpu",
        "name": "CPU",
        "memory_gb": None
    }

def get_system_info():
    """Get system performance information"""
    if psutil is None:
        return {"error": "psutil not installed", "gpu": check_gpu_availability()}
    return {
        "cpu_percent": psutil.cpu_percent(interval=1),
        "cpu_count": psutil.cpu_count(),
        "memory_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "memory_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        "memory_percent": psutil.virtual_memory().percent,
        "gpu": check_gpu_availability()
    }

def optimize_model_settings():
    """
    Automatically optimize model settings based on system capabilities
    Returns recommended settings
    """
    gpu_info = check_gpu_availability()
    system_info = get_system_info()
    
    recommendations = {
        "device": gpu_info["device"],
        "img_size": 640,
        "batch_size": 1
    }
    
    if gpu_info["available"]:
        # Use GPU with larger image size
        recommendations["img_size"] = 1280
        recommendations["batch_size"] = 4 if gpu_info["memory_gb"] and gpu_info["memory_gb"] > 8 else 2
        print(f"✅ GPU detected: {gpu_info['name']} ({gpu_info['memory_gb']}GB)")
        print(f"   Recommended: img_size={recommendations['img_size']}, batch_size={recommendations['batch_size']}")
    else:
        # CPU optimization
        if system_info["cpu_count"] >= 8:
            recommendations["img_size"] = 960
        else:
            recommendations["img_size"] = 640
        print(f"⚠️  Using CPU. Recommended: img_size={recommendations['img_size']}")
    
    return recommendations

class PerformanceMonitor:
    """Monitor performance metrics during processing"""
    
    def __init__(self):
        self.frame_times = []
        self.detection_times = []
        self.start_time = None
    
    def start(self):
        """Start monitoring"""
        self.start_time = time.time()
        self.frame_times = []
        self.detection_times = []
    
    def record_frame(self, frame_time, detection_time=None):
        """Record frame processing time"""
        self.frame_times.append(frame_time)
        if detection_time:
            self.detection_times.append(detection_time)
    
    def get_stats(self):
        """Get performance statistics"""
        if not self.frame_times:
            return None
        
        stats = {
            "total_frames": len(self.frame_times),
            "avg_fps": 1.0 / np.mean(self.frame_times) if self.frame_times else 0,
            "avg_frame_time_ms": np.mean(self.frame_times) * 1000,
            "total_time": time.time() - self.start_time if self.start_time else 0
        }
        
        if self.detection_times:
            stats["avg_detection_time_ms"] = np.mean(self.detection_times) * 1000
        
        return stats
    
    def print_summary(self):
        """Print performance summary"""
        stats = self.get_stats()
        if stats:
            print("\n" + "="*50)
            print("PERFORMANCE SUMMARY")
            print("="*50)
            print(f"Total Frames: {stats['total_frames']}")
            print(f"Average FPS: {stats['avg_fps']:.2f}")
            print(f"Average Frame Time: {stats['avg_frame_time_ms']:.2f} ms")
            if 'avg_detection_time_ms' in stats:
                print(f"Average Detection Time: {stats['avg_detection_time_ms']:.2f} ms")
            print(f"Total Processing Time: {stats['total_time']:.2f} seconds")
            print("="*50 + "\n")

