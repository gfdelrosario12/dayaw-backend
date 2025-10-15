import os
import boto3
import pandas as pd
from io import BytesIO
from dotenv import load_dotenv

load_dotenv()

def load_gaa_from_s3():
    """Load GAA CSV from S3 and ensure AMT column is numeric"""
    try:
        s3 = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_REGION"),
        )
        bucket = os.getenv("S3_BUCKET_NAME")
        key = os.getenv("S3_GAA_KEY")

        obj = s3.get_object(Bucket=bucket, Key=key)
        data = obj["Body"].read()

        # Read CSV with robust options
        df = pd.read_csv(
            BytesIO(data),
            dtype=str,           # Force all columns to string first
            keep_default_na=False,  # Treat empty strings as empty, not NaN
            low_memory=False
        )

        # Convert numeric columns
        if "AMT" in df.columns:
            df["AMT"] = (
                pd.to_numeric(df["AMT"].str.replace(",", "").replace("nan", "0"), errors="coerce")
                .fillna(0)
            )
        else:
            df["AMT"] = 0

        print(f"✅ Loaded GAA CSV with {len(df)} rows")
        return df

    except Exception as e:
        print(f"❌ Failed to load GAA CSV from S3: {e}")
        return pd.DataFrame()
