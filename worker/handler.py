import json, os, urllib.parse
from decimal import Decimal

import boto3, numpy as np, onnxruntime as ort
from botocore.exceptions import ClientError
from tokenizers import Tokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", "/opt/model")
TABLE_NAME = os.environ.get("TABLE_NAME", "jobs")

s3 = boto3.client("s3")
table = boto3.resource("dynamodb").Table(TABLE_NAME)

# runs once per cold start, reused on warm invocations
tok = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")
tok.enable_truncation(max_length=256)
sess = ort.InferenceSession(f"{MODEL_DIR}/model_int8.onnx")
INPUTS = {i.name for i in sess.get_inputs()}


def predict(text):
    enc = tok.encode(text)
    feed = {"input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64)}
    logits = sess.run(None, {k: v for k, v in feed.items() if k in INPUTS})[0][0]
    p = np.exp(logits - logits.max()); p /= p.sum()
    i = int(p.argmax())
    return ["NEGATIVE", "POSITIVE"][i], float(p[i])


def process(bucket, key):
    job_id = os.path.splitext(os.path.basename(key))[0]
    raw = s3.get_object(Bucket=bucket, Key=key)["Body"].read(1_000_000)
    text = raw.decode("utf-8")              # bad bytes -> exception -> retry -> DLQ
    if not text.strip():
        raise ValueError("empty file")
    label, score = predict(text)
    try:
        table.update_item(
            Key={"job_id": job_id},
            UpdateExpression="SET #s=:d, label=:l, score=:sc",
            ConditionExpression="attribute_not_exists(job_id) OR #s=:p",
            ExpressionAttributeNames={"#s": "status"},
            ExpressionAttributeValues={":d": "DONE", ":p": "PENDING", ":l": label,
                                       ":sc": Decimal(str(round(score, 4)))},
        )
    except ClientError as e:
        if e.response["Error"]["Code"] != "ConditionalCheckFailedException":
            raise                            # already DONE = duplicate delivery, safe to skip


def handler(event, ctx):
    failures = []
    for msg in event["Records"]:
        try:
            body = json.loads(msg["body"])
            for r in body.get("Records", []):   # S3 event wrapped inside the SQS body
                process(r["s3"]["bucket"]["name"],
                        urllib.parse.unquote_plus(r["s3"]["object"]["key"]))
        except Exception as e:
            print("ERR", msg["messageId"], repr(e))
            failures.append({"itemIdentifier": msg["messageId"]})
    return {"batchItemFailures": failures}