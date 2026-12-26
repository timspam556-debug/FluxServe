# Actual-input ONNX adapter parity

The synthetic double-input ONNX smoke test remains useful for shape validation. This separate optional test trains a 32-hidden-unit MLP on the public scikit-learn handwritten digits dataset, converts its affine/ReLU/logit graph to dynamic-batch rank-2 float32 ONNX, and compares 16 held-out 64-pixel inputs against direct ONNX Runtime CPU inference. Seed 42, stratified split 1,347 train / 450 held-out. Comparison is of logits, not class probabilities or a new accuracy claim.

The dataset and model/golden inputs/weights are recreated in `build/onnx-digits` only; no dataset or model is committed. Dataset documentation: [scikit-learn load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Dependencies: NumPy 2.3.5, scikit-learn 1.8.0, ONNX 1.17.0, ONNX Runtime 1.22.0. Linux x64 native SDK from [official v1.22.0 release](https://github.com/microsoft/onnxruntime/releases/tag/v1.22.0), archive `onnxruntime-linux-x64-1.22.0.tgz`, observed SHA-256 `8344d55f93d5bc5021ce342db50f62079daf39aaafb5d311a451846228be49b3`. g++ 14.2.0, C++20 `-O2`, CPU only.

Python-only, in an isolated environment:

```sh
pip install numpy==2.3.5 scikit-learn==1.8.0 onnx==1.17.0 onnxruntime==1.22.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python tests/onnx_digits.py
```

Native comparison, after extracting the SDK; this is optional and separate from CI:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 make onnx-digits ORT_ROOT=/absolute/path/to/onnxruntime-linux-x64-1.22.0
```

The observed native run used the exact C++ source with g++ `-Iinclude -I<SDK>/include -L<SDK>/lib -Wl,-rpath,<SDK>/lib -lonnxruntime` after the Python command generated the model and reference logits. Single mode calls the adapter once per input, grouped mode submits all 16 together; direct runtime reference uses the same model and inputs. Both implementations use `atol=1e-5, rtol=1e-5` and test output size. The native test checks finite errors explicitly; it is not a new HTTP/gRPC gateway or scheduler latency test. The separate existing tiny native integration test exercises the scheduler.

| Actual comparison | Samples | Maximum absolute error |
|---|---:|---:|
| Python adapter, single | 16 | 0.0 |
| Python adapter, grouped | 16 | 0.0 |
| C++ adapter, single | 16 | 0.0 |
| C++ adapter, grouped | 16 | 0.0 |
| NumPy trained logits vs direct ORT | 16 | 7.1525574e-7 |

[Python run report](../results/onnx-digits/python-report.json), [native run result](../results/onnx-digits/native-report.json). Observed exact output equality is a small sample parity observation, not a guarantee across models/platforms. CI does not download the SDK; native verification was performed separately on the shared Linux host.
