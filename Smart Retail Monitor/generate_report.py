#!/usr/bin/env python3
"""
Standalone script to generate daily reports
Usage: python generate_report.py [date]
"""
import sys
from datetime import datetime
from src.reporting import generate_daily_report, export_report_to_text

def main():
    date = None
    if len(sys.argv) > 1:
        try:
            date = datetime.strptime(sys.argv[1], "%Y-%m-%d").date()
        except ValueError:
            print(f"Invalid date format. Use YYYY-MM-DD")
            return
    
    print("Generating daily report...")
    report = generate_daily_report(date)
    
    output_path = export_report_to_text(report)
    print(f"Report saved to: {output_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("REPORT SUMMARY")
    print("="*60)
    if "customer_stats" in report:
        cs = report["customer_stats"]
        print(f"Average People: {cs.get('avg_people', 'N/A'):.2f}")
        print(f"Max People: {cs.get('max_people', 'N/A')}")
    
    if "peak_hours" in report and "peak_hour" in report["peak_hours"]:
        print(f"Peak Hour: {report['peak_hours']['peak_hour']}:00")
    
    if report.get("insights"):
        print("\nInsights:")
        for insight in report["insights"]:
            print(f"  • {insight}")

if __name__ == "__main__":
    main()

