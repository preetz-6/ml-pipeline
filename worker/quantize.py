# quantize.py
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic("model_fp32/model.onnx", "model_int8.onnx", weight_type=QuantType.QInt8)