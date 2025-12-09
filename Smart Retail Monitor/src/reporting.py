# src/reporting.py
"""
Reporting and analytics functions for generating summaries and insights
"""
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from src.config import LOG_DIR, COUNT_LOG, QUEUE_LOG, SHELF_LOG
from src.analytics import DWELL_TIME_LOG, POPULAR_AREAS_LOG, FLOW_ANALYSIS_LOG

def generate_daily_report(date=None):
    """
    Generate a comprehensive daily report
    Returns dict with all statistics
    """
    if date is None:
        date = datetime.now().date()
    
    report = {
        "date": str(date),
        "generated_at": datetime.now().isoformat(),
        "customer_stats": {},
        "queue_stats": {},
        "shelf_stats": {},
        "peak_hours": {},
        "insights": []
    }
    
    # Load data
    try:
        counts_df = pd.read_csv(COUNT_LOG)
        counts_df['timestamp'] = pd.to_datetime(counts_df['timestamp'])
        counts_df = counts_df[counts_df['timestamp'].dt.date == date]
        
        if not counts_df.empty:
            report["customer_stats"] = {
                "total_detections": len(counts_df),
                "avg_people": float(counts_df['count'].mean()),
                "max_people": int(counts_df['count'].max()),
                "min_people": int(counts_df['count'].min()),
                "total_visitors": int(counts_df['count'].sum())
            }
            
            # Peak hours analysis
            counts_df['hour'] = counts_df['timestamp'].dt.hour
            hourly_avg = counts_df.groupby('hour')['count'].mean()
            if not hourly_avg.empty:
                peak_hour = hourly_avg.idxmax()
                report["peak_hours"] = {
                    "peak_hour": int(peak_hour),
                    "avg_customers_at_peak": float(hourly_avg.max()),
                    "hourly_averages": hourly_avg.to_dict()
                }
    except Exception as e:
        report["customer_stats"]["error"] = str(e)
    
    # Queue stats
    try:
        queue_df = pd.read_csv(QUEUE_LOG)
        queue_df['timestamp'] = pd.to_datetime(queue_df['timestamp'])
        queue_df = queue_df[queue_df['timestamp'].dt.date == date]
        
        if not queue_df.empty:
            report["queue_stats"] = {
                "total_alerts": len(queue_df[queue_df['queue_length'] >= 3]),
                "avg_queue_length": float(queue_df['queue_length'].mean()),
                "max_queue_length": int(queue_df['queue_length'].max()),
                "avg_wait_time": float(queue_df['avg_wait_seconds'].mean()),
                "max_wait_time": float(queue_df['avg_wait_seconds'].max())
            }
    except Exception as e:
        report["queue_stats"]["error"] = str(e)
    
    # Shelf stats
    try:
        shelf_df = pd.read_csv(SHELF_LOG)
        shelf_df['timestamp'] = pd.to_datetime(shelf_df['timestamp'])
        shelf_df = shelf_df[shelf_df['timestamp'].dt.date == date]
        
        if not shelf_df.empty:
            low_stock_count = len(shelf_df[shelf_df['product_count'] < 2])
            report["shelf_stats"] = {
                "total_low_stock_alerts": low_stock_count,
                "avg_product_count": float(shelf_df['product_count'].mean()),
                "shelves_monitored": shelf_df['shelf_id'].nunique()
            }
    except Exception as e:
        report["shelf_stats"]["error"] = str(e)
    
    # Generate insights
    insights = []
    if "peak_hours" in report and "peak_hour" in report["peak_hours"]:
        insights.append(f"Peak shopping hour: {report['peak_hours']['peak_hour']}:00")
    
    if "queue_stats" in report and "avg_wait_time" in report["queue_stats"]:
        if report["queue_stats"]["avg_wait_time"] > 60:
            insights.append("High average wait times detected - consider adding more checkout lanes")
    
    if "shelf_stats" in report and "total_low_stock_alerts" in report["shelf_stats"]:
        if report["shelf_stats"]["total_low_stock_alerts"] > 10:
            insights.append("Multiple low stock alerts - review inventory management")
    
    report["insights"] = insights
    
    return report

def export_report_to_text(report, output_path=None):
    """Export report to readable text file"""
    if output_path is None:
        output_path = LOG_DIR / f"daily_report_{report['date']}.txt"
    
    with open(output_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write(f"DAILY RETAIL MONITORING REPORT\n")
        f.write(f"Date: {report['date']}\n")
        f.write(f"Generated: {report['generated_at']}\n")
        f.write("=" * 60 + "\n\n")
        
        # Customer Stats
        f.write("CUSTOMER STATISTICS\n")
        f.write("-" * 60 + "\n")
        if "error" not in report.get("customer_stats", {}):
            cs = report["customer_stats"]
            f.write(f"Total Detections: {cs.get('total_detections', 'N/A')}\n")
            f.write(f"Average People: {cs.get('avg_people', 'N/A'):.2f}\n")
            f.write(f"Max People: {cs.get('max_people', 'N/A')}\n")
            f.write(f"Total Visitors: {cs.get('total_visitors', 'N/A')}\n")
        f.write("\n")
        
        # Peak Hours
        if "peak_hours" in report and "peak_hour" in report["peak_hours"]:
            f.write("PEAK HOURS ANALYSIS\n")
            f.write("-" * 60 + "\n")
            ph = report["peak_hours"]
            f.write(f"Peak Hour: {ph['peak_hour']}:00\n")
            f.write(f"Average Customers at Peak: {ph['avg_customers_at_peak']:.2f}\n")
            f.write("\n")
        
        # Queue Stats
        f.write("QUEUE STATISTICS\n")
        f.write("-" * 60 + "\n")
        if "error" not in report.get("queue_stats", {}):
            qs = report["queue_stats"]
            f.write(f"Average Queue Length: {qs.get('avg_queue_length', 'N/A'):.2f}\n")
            f.write(f"Max Queue Length: {qs.get('max_queue_length', 'N/A')}\n")
            f.write(f"Average Wait Time: {qs.get('avg_wait_time', 'N/A'):.2f} seconds\n")
            f.write(f"Max Wait Time: {qs.get('max_wait_time', 'N/A'):.2f} seconds\n")
        f.write("\n")
        
        # Insights
        if report.get("insights"):
            f.write("INSIGHTS & RECOMMENDATIONS\n")
            f.write("-" * 60 + "\n")
            for insight in report["insights"]:
                f.write(f"• {insight}\n")
            f.write("\n")
        
        f.write("=" * 60 + "\n")
    
    return str(output_path)

def get_peak_hours_analysis(days=7):
    """Analyze peak hours over multiple days"""
    try:
        counts_df = pd.read_csv(COUNT_LOG)
        counts_df['timestamp'] = pd.to_datetime(counts_df['timestamp'])
        
        # Get last N days
        cutoff_date = datetime.now().date() - timedelta(days=days)
        counts_df = counts_df[counts_df['timestamp'].dt.date >= cutoff_date]
        
        if counts_df.empty:
            return None
        
        counts_df['hour'] = counts_df['timestamp'].dt.hour
        hourly_stats = counts_df.groupby('hour')['count'].agg(['mean', 'max', 'std']).round(2)
        
        return {
            "period_days": days,
            "hourly_statistics": hourly_stats.to_dict('index'),
            "busiest_hour": int(hourly_stats['mean'].idxmax()),
            "quietest_hour": int(hourly_stats['mean'].idxmin())
        }
    except Exception as e:
        return {"error": str(e)}

