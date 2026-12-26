"""Train a tiny digits MLP, export logits and compare both adapter modes with ORT."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from onnx_backend import OnnxBackend


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output-dir', type=Path, default=Path('build/onnx-digits'))
    args = p.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    x, y = load_digits(return_X_y=True)
    x = x.astype(np.float32) / 16
    train, test, y_train, _ = train_test_split(x, y, test_size=.25, random_state=42, stratify=y)
    model = MLPClassifier(hidden_layer_sizes=(32,), max_iter=200, random_state=42, early_stopping=True)
    model.fit(train, y_train)
    w1, w2 = [a.astype(np.float32) for a in model.coefs_]
    b1, b2 = [a.astype(np.float32) for a in model.intercepts_]
    inputs = [helper.make_tensor_value_info('pixels', TensorProto.FLOAT, ['batch', 64])]
    outputs = [helper.make_tensor_value_info('logits', TensorProto.FLOAT, ['batch', 10])]
    weights = [numpy_helper.from_array(a, name) for a, name in [(w1,'w1'),(b1,'b1'),(w2,'w2'),(b2,'b2')]]
    nodes = [helper.make_node('Gemm', ['pixels','w1','b1'], ['hidden']),
             helper.make_node('Relu',['hidden'],['activated']),
             helper.make_node('Gemm',['activated','w2','b2'],['logits'])]
    graph = helper.make_graph(nodes,'digits_mlp',inputs,outputs,weights)
    exported = helper.make_model(graph, opset_imports=[helper.make_opsetid('',17)], ir_version=8)
    onnx.checker.check_model(exported)
    path = out/'digits32.onnx'
    onnx.save(exported,str(path))
    sample = test[:16]
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    direct = ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
    expected = direct.run(['logits'],{'pixels':sample})[0]
    reference = np.maximum(0,sample@w1+b1)@w2+b2
    np.testing.assert_allclose(expected,reference,rtol=1e-5,atol=1e-5)
    adapter = OnnxBackend(str(path))
    singles = np.array([adapter.run([row])[0] for row in sample],dtype=np.float32)
    grouped = np.array(adapter.run(sample),dtype=np.float32)
    np.testing.assert_allclose(singles,expected,rtol=1e-5,atol=1e-5)
    np.testing.assert_allclose(grouped,expected,rtol=1e-5,atol=1e-5)
    np.savetxt(out/'golden.txt',np.concatenate([sample,expected],axis=1),fmt='%.9g')
    report = dict(onnx=onnx.__version__,ort=ort.__version__,samples=len(sample),width=64,output_width=10,
                  seed=42,train_count=len(train),held_out_count=len(test),atol=1e-5,rtol=1e-5,
                  single_max_abs=float(np.max(np.abs(singles-expected))),
                  grouped_max_abs=float(np.max(np.abs(grouped-expected))),
                  numpy_max_abs=float(np.max(np.abs(reference-expected))))
    (out/'python-report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
