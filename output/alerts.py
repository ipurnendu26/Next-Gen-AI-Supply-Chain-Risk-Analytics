import logging
import smtplib
from typing import Dict, Any, List
from email.mime.text import MIMEText
import requests
from config.settings import settings

logger = logging.getLogger(__name__)

class Alerts:
    """Handles alerting via Email, Slack, SMS"""

    def send_slack_alert(self, message: str):
        """Send a Slack alert using webhook"""
        try:
            webhook_url = settings.api.slack_webhook_url
            if not webhook_url:
                logger.warning("Slack webhook URL not configured")
                return False
            payload = {"text": message}
            resp = requests.post(webhook_url, json=payload)
            return resp.status_code == 200
        except Exception as e:
            logger.error(f"Slack alert error: {e}")
            return False

    def send_email_alert(self, subject: str, body: str, recipients: List[str]):
        """Send an email alert"""
        try:
            smtp_server = "smtp.gmail.com"
            smtp_port = 587
            sender_email = "alerts@example.com"  # Replace or pull from config
            sender_password = "password"         # Replace or use secure method

            msg = MIMEText(body)
            msg["Subject"] = subject
            msg["From"] = sender_email
            msg["To"] = ", ".join(recipients)

            with smtplib.SMTP(smtp_server, smtp_port) as server:
                server.starttls()
                server.login(sender_email, sender_password)
                server.sendmail(sender_email, recipients, msg.as_string())
            return True
        except Exception as e:
            logger.error(f"Email alert error: {e}")
            return False

    def send_sms_alert(self, number: str, message: str):
        """Placeholder for SMS alert integration (e.g. Twilio)"""
        logger.info(f"Sending SMS to {number}: {message}")
        # Integration with Twilio or other SMS provider here
        return True
