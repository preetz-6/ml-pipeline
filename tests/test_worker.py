import io, json, os, sys
os.environ.setdefault("AWS_DEFAULT_REGION", "ap-south-1")
os.environ["MODEL_DIR"] = "worker/model"
sys.path.insert(0, "worker")
import handler


class FakeS3:
    def __init__(self, text): self.text = text
    def get_object(self, **k): return {"Body": io.BytesIO(self.text.encode())}

class FakeTable:
    def __init__(self): self.calls = []
    def update_item(self, **k): self.calls.append(k)

def ev(key="inbox/abc.txt"):
    body = {"Records": [{"s3": {"bucket": {"name": "b"}, "object": {"key": key}}}]}
    return {"Records": [{"messageId": "m1", "body": json.dumps(body)}]}


def test_predict():
    assert handler.predict("I love this")[0] == "POSITIVE"
    assert handler.predict("this is awful")[0] == "NEGATIVE"

def test_success(monkeypatch):
    t = FakeTable()
    monkeypatch.setattr(handler, "s3", FakeS3("great stuff"))
    monkeypatch.setattr(handler, "table", t)
    assert handler.handler(ev(), None) == {"batchItemFailures": []}
    assert t.calls[0]["Key"] == {"job_id": "abc"}

def test_empty_file_fails(monkeypatch):
    monkeypatch.setattr(handler, "s3", FakeS3("   "))
    monkeypatch.setattr(handler, "table", FakeTable())
    assert handler.handler(ev(), None)["batchItemFailures"] == [{"itemIdentifier": "m1"}]