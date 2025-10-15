from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from dotenv import load_dotenv
import os
import pandas as pd
import boto3
import openai
import logging
from services.s3_loader import load_gaa_from_s3
from services.gaa_analyzer import (
    analyze_overview,
    analyze_by_sector,
    analyze_by_region,
    analyze_by_agency,
    analyze_by_expense,
    analyze_by_fund,
)

# --- Load environment variables ---
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

# --- Logging setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("gaa_api")

# --- FastAPI App ---
app = FastAPI(title="PH Budget GAA API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # TODO: Restrict to frontend domain later
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Load GAA Data ---
def init_gaa_df():
    global gaa_df, gaa_csv_text
    df = load_gaa_from_s3()
    if df.empty:
        logger.warning("GAA DataFrame is empty ❌")
        gaa_csv_text = ""
    else:
        gaa_csv_text = df.to_csv(index=False)
        logger.info(f"GAA DataFrame initialized with {len(df)} rows ✅")
    return df

gaa_df = init_gaa_df()

# --- Routes ---
@app.get("/")
def root():
    return {"message": "PH Budget GAA API — Chat-enabled, no autonomous execution."}

@app.get("/api/load")
def reload_data():
    global gaa_df
    gaa_df = init_gaa_df()
    return {"message": "Data reloaded successfully", "rows": len(gaa_df)}

@app.get("/api/overview")
def get_overview():
    return analyze_overview(gaa_df)

@app.get("/api/dashboard")
def get_dashboard():
    return {
        "sectors": analyze_by_sector(gaa_df),
        "agencies": analyze_by_agency(gaa_df),
        "regions": analyze_by_region(gaa_df),
        "expenses": analyze_by_expense(gaa_df),
        "fundSources": analyze_by_fund(gaa_df),
    }

@app.get("/api/by-region")
def by_region():
    return analyze_by_region(gaa_df)

@app.get("/api/by-agency")
def by_agency():
    return analyze_by_agency(gaa_df)

@app.get("/api/by-expense")
def by_expense():
    return analyze_by_expense(gaa_df)

# --- Chat endpoint with logging ---
@app.post("/api/chat")
def chat(query: dict):
    user_message = query.get("message", "").strip()
    if not user_message:
        return JSONResponse(content={"error": "No message provided"}, status_code=400)

    # Log received message
    logger.info(f"Received chat message: {user_message}")

    try:
        completion = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant for the PH Budget Transparency API. "
                        "Answer questions or explain data clearly, but do not execute backend actions."
                    ),
                },
                {"role": "user", "content": user_message},
            ],
            max_tokens=300,
            temperature=0.5,
        )
        response = completion.choices[0].message["content"]

        # Log AI response
        logger.info(f"Chat response: {response}")

        return {"response": response}

    except Exception as e:
        logger.error(f"Chat error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)

# --- Presigned CSV endpoint ---
@app.get("/api/presigned-gaa-csv")
def get_csv():
    """Return CSV contents from S3"""
    try:
        s3 = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID"),
            aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY"),
            region_name=os.getenv("AWS_REGION"),
        )
        bucket = os.getenv("S3_BUCKET_NAME")
        key = os.getenv("S3_GAA_KEY")

        url = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": key},
            ExpiresIn=300,
        )

        import requests
        resp = requests.get(url)
        resp.raise_for_status()
        return PlainTextResponse(resp.text, media_type="text/csv")

    except Exception as e:
        logger.error(f"CSV download error: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=500)
