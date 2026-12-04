import sys
sys.path.insert(0, "scripts")
from concurrent.futures import ThreadPoolExecutor
import grpc
import fluxserve_pb2 as pb
import fluxserve_pb2_grpc as rpc
from grpc_server import Inference
from server import Worker
from service import Service

w = Worker()
server = grpc.server(ThreadPoolExecutor(max_workers=4))
rpc.add_InferenceServicer_to_server(Inference(Service(w)), server)
port = server.add_insecure_port("127.0.0.1:0")
server.start()
try:
    with grpc.insecure_channel(f"127.0.0.1:{port}") as channel:
        stub = rpc.InferenceStub(channel)
        y = stub.Predict(pb.PredictRequest(model="mlp:v1", inputs=[0]*64), timeout=5)
        assert list(y.outputs) == [0]*16
        try:
            stub.Predict(pb.PredictRequest(model="invalid"), timeout=5)
            raise AssertionError("accepted invalid request")
        except grpc.RpcError as e:
            assert e.code() == grpc.StatusCode.INVALID_ARGUMENT
finally:
    server.stop(0).wait()
    w.proc.terminate()
    w.proc.wait()
