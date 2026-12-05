import os, time, uuid
import boto3
from botocore.config import Config
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

BUCKET = os.environ["BUCKET"]
TABLE = os.environ.get("TABLE_NAME", "jobs")
REGION = os.environ.get("AWS_REGION", "ap-south-1")

s3 = boto3.client("s3", region_name=REGION,
                  endpoint_url=f"https://s3.{REGION}.amazonaws.com",
                  config=Config(signature_version="s3v4"))
table = boto3.resource("dynamodb", region_name=REGION).Table(TABLE)
app = FastAPI()
HERE = os.path.dirname(__file__)


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/upload-url")
def upload_url():
    job_id = uuid.uuid4().hex
    table.put_item(Item={"job_id": job_id, "status": "PENDING", "created": int(time.time())})
    url = s3.generate_presigned_url(
        "put_object", Params={"Bucket": BUCKET, "Key": f"inbox/{job_id}.txt"}, ExpiresIn=300)
    return {"job_id": job_id, "upload_url": url}


@app.get("/result/{job_id}")
def result(job_id: str):
    item = table.get_item(Key={"job_id": job_id}).get("Item")
    if not item:
        raise HTTPException(404, "unknown job")
    return {"job_id": job_id, "status": item["status"],
            "label": item.get("label"),
            "score": float(item["score"]) if "score" in item else None}