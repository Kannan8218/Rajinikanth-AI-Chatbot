import streamlit as st
import os
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

class Mail:
    def __init__(self):  
        self.sender = st.secrets.get("GMAIL_SENDER", os.getenv("GMAIL_SENDER", ""))
        self.app_password = st.secrets.get("GMAIL_APP_PASSWORD", os.getenv("GMAIL_APP_PASSWORD", ""))
        self.recipient = self.sender
        self.subject = "Feedback - Rajini Chatbot"

    def send_gmail(self,name, gender,body):
        try:
            body = f"Name: {name}\nGender: {gender}\n\n\nFeedback:\t{body}"
            msg = MIMEMultipart()
            msg["From"] = self.sender
            msg["To"] = self.recipient
            msg["Subject"] = self.subject
            msg.attach(MIMEText(body, "plain"))
            with smtplib.SMTP("smtp.gmail.com", 587) as server:
                server.starttls()
                server.login(self.sender, self.app_password)
                server.sendmail(self.sender, self.recipient, msg.as_string())
        except Exception as e:
                st.error("Error path: send_gmail()\nERROR: {e}")


