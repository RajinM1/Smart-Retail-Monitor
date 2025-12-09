# src/notifications.py
"""
Notification system for alerts and important events
"""
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from pathlib import Path
import json
from datetime import datetime
from src.config import LOG_DIR

NOTIFICATION_LOG = LOG_DIR / "notifications.json"

class NotificationManager:
    """Manages notifications for alerts"""
    
    def __init__(self):
        self.notification_history = []
        self.load_history()
    
    def load_history(self):
        """Load notification history"""
        if NOTIFICATION_LOG.exists():
            try:
                with open(NOTIFICATION_LOG, 'r') as f:
                    self.notification_history = json.load(f)
            except:
                self.notification_history = []
    
    def save_history(self):
        """Save notification history"""
        with open(NOTIFICATION_LOG, 'w') as f:
            json.dump(self.notification_history, f, indent=2)
    
    def log_notification(self, alert_type, message, severity="info"):
        """Log a notification"""
        notification = {
            "timestamp": datetime.now().isoformat(),
            "type": alert_type,
            "message": message,
            "severity": severity
        }
        self.notification_history.append(notification)
        self.save_history()
        
        # Keep only last 1000 notifications
        if len(self.notification_history) > 1000:
            self.notification_history = self.notification_history[-1000:]
    
    def send_email_alert(self, subject, message, recipients=None, smtp_config=None):
        """
        Send email alert
        smtp_config: dict with 'smtp_server', 'smtp_port', 'username', 'password'
        recipients: list of email addresses
        """
        if smtp_config is None or recipients is None:
            print("Email configuration not provided. Skipping email notification.")
            return False
        
        try:
            msg = MIMEMultipart()
            msg['From'] = smtp_config.get('username')
            msg['To'] = ', '.join(recipients)
            msg['Subject'] = subject
            
            msg.attach(MIMEText(message, 'plain'))
            
            server = smtplib.SMTP(smtp_config['smtp_server'], smtp_config['smtp_port'])
            server.starttls()
            server.login(smtp_config['username'], smtp_config['password'])
            server.send_message(msg)
            server.quit()
            
            self.log_notification("email", f"Email sent: {subject}", "info")
            return True
        except Exception as e:
            self.log_notification("email", f"Email failed: {str(e)}", "error")
            print(f"Failed to send email: {e}")
            return False
    
    def notify_queue_alert(self, checkout_id, queue_length, avg_wait):
        """Send notification for queue alert"""
        message = f"Queue Alert: Checkout {checkout_id} has {queue_length} customers. Average wait: {avg_wait:.1f} seconds"
        self.log_notification("queue_alert", message, "warning")
        print(f"⚠️  {message}")
        return message
    
    def notify_shelf_alert(self, shelf_id, segment_id, count):
        """Send notification for shelf alert"""
        message = f"Shelf Alert: {shelf_id} segment {segment_id} has low stock (count: {count})"
        self.log_notification("shelf_alert", message, "warning")
        print(f"⚠️  {message}")
        return message
    
    def notify_high_traffic(self, people_count):
        """Send notification for high traffic"""
        message = f"High Traffic Alert: {people_count} people detected in store"
        self.log_notification("traffic_alert", message, "info")
        print(f"📊 {message}")
        return message

# Global notification manager instance
notification_manager = NotificationManager()

