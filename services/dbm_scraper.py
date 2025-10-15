import re
import requests
import pandas as pd
from io import BytesIO
from bs4 import BeautifulSoup

DBM_BASE_URL = "https://www.dbm.gov.ph"

def scrape_latest_gaa_excel():
    """
    Scrape the DBM website to find and load the latest GAA Excel file.
    Returns a pandas DataFrame.
    """
    try:
        # Step 1: Load the main DBM page
        res = requests.get(DBM_BASE_URL, timeout=15)
        res.raise_for_status()

        soup = BeautifulSoup(res.text, "lxml")

        # Step 2: Try to find a link that mentions "GAA" or "Appropriations"
        links = soup.find_all("a", href=True)
        gaa_links = [
            DBM_BASE_URL + link["href"]
            for link in links
            if any(keyword in link.text.upper() for keyword in ["GAA", "APPROPRIATIONS"])
        ]

        if not gaa_links:
            raise Exception("No GAA links found on DBM homepage")

        # Step 3: Visit the first relevant GAA page
        gaa_page = requests.get(gaa_links[0], timeout=15)
        gaa_page.raise_for_status()
        gaa_soup = BeautifulSoup(gaa_page.text, "lxml")

        # Step 4: Find Excel (.xlsx, .xls) download link
        file_links = [
            link["href"]
            for link in gaa_soup.find_all("a", href=True)
            if re.search(r"\.xlsx?$", link["href"])
        ]

        if not file_links:
            raise Exception("No Excel file found on GAA page")

        # Step 5: Download the first Excel file
        excel_url = file_links[0]
        if not excel_url.startswith("http"):
            excel_url = DBM_BASE_URL + excel_url

        print(f"📥 Downloading Excel from {excel_url}")
        excel_data = requests.get(excel_url, timeout=30)
        excel_data.raise_for_status()

        df = pd.read_excel(BytesIO(excel_data.content))
        df.columns = df.columns.str.strip()

        return df

    except Exception as e:
        print(f"⚠️ Failed to scrape DBM site: {e}")
        return None
