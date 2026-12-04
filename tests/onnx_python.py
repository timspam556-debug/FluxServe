import sys
sys.path.insert(0, "scripts")
from onnx_backend import OnnxBackend
model = OnnxBackend("build/double.onnx")
assert model.run([[1,2],[3,4]]) == [[2,4],[6,8]]
try:
    model.run([[1]])
    raise AssertionError("invalid shape accepted")
except ValueError:
    pass
