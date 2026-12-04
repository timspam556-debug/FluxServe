"""Portable ONNX executor for rank-two dynamic-batch float32 graphs."""
import numpy as np
import onnxruntime as ort

class OnnxBackend:
    def __init__(self, path):
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("expected one input and output")
        self.input, self.output = inputs[0], outputs[0]
        for node in (self.input, self.output):
            if (node.type != "tensor(float)" or len(node.shape) != 2
                    or isinstance(node.shape[0], int) or not isinstance(node.shape[1], int)
                    or node.shape[1] <= 0):
                raise ValueError("expected dynamic-batch rank-2 float32 tensor")

    def run(self, batch):
        x = np.asarray(batch, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != self.input.shape[1] or not len(x):
            raise ValueError("invalid input shape")
        y = self.session.run([self.output.name], {self.input.name: x})[0]
        if y.shape != (len(x), self.output.shape[1]):
            raise RuntimeError("unexpected output shape")
        return y.tolist()
