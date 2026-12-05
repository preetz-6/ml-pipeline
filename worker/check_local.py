# test_local.py
import numpy as np, onnxruntime as ort
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("model_fp32")
sess = ort.InferenceSession("model_int8.onnx")

def predict(text):
    enc = tok(text, return_tensors="np", truncation=True, max_length=256)
    logits = sess.run(None, {k: v for k, v in enc.items()
                             if k in [i.name for i in sess.get_inputs()]})[0][0]
    p = np.exp(logits - logits.max()); p /= p.sum()
    return ("POSITIVE" if p[1] > p[0] else "NEGATIVE"), float(p.max())

print(predict("this project is going great"))
print(predict("this is a terrible idea"))