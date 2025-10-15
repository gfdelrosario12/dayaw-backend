import os
import time
import threading
import pandas as pd
from datetime import datetime
from services.s3_loader import load_gaa_from_s3
from services.dbm_scraper import scrape_latest_gaa_excel

class BudgetDataAgent:
    def __init__(self, refresh_interval=3600):
        self.df = None
        self.last_updated = None
        self.status = "idle"
        self.logs = []
        self.refresh_interval = refresh_interval
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def log(self, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        entry = f"[{timestamp}] {message}"
        self.logs.append(entry)
        print(entry)

    def load_data(self):
        self.status = "loading"
        self.log("🔄 Loading GAA data from S3...")
        df = load_gaa_from_s3()

        if df is None or df.empty:
            self.log("⚠️ S3 load failed or data empty — scraping DBM site...")
            df = scrape_latest_gaa_excel()

        if df is not None and not df.empty:
            self.df = df
            self.last_updated = datetime.now()
            self.status = "ready"
            self.log(f"✅ Data ready: {len(df)} rows")
        else:
            self.status = "error"
            self.log("❌ Failed to load or scrape data.")

    def auto_refresh(self):
        while True:
            time.sleep(self.refresh_interval)
            self.log("⏰ Auto-refresh triggered.")
            self.load_data()

    def run(self):
        self.log("🚀 BudgetDataAgent starting up...")
        self.load_data()
        self.auto_refresh()

    def get_status(self):
        return {
            "status": self.status,
            "last_updated": self.last_updated,
            "rows": len(self.df) if self.df is not None else 0,
            "log_tail": self.logs[-5:],  # recent log entries
        }

    def get_data(self):
        return self.df
