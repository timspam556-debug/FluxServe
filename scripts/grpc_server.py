"""Optional gRPC transport sharing the HTTP gateway's service layer."""
from concurrent.futures import ThreadPoolExecutor
import os
import grpc
import fluxserve_pb2 as pb
import fluxserve_pb2_grpc as rpc
from server import Worker
from service import Service

class Inference(rpc.InferenceServicer):
    def __init__(self, service):
        self.service = service

    def Predict(self, request, context):
        try:
            return pb.PredictResponse(outputs=self.service.infer(request.model, list(request.inputs)))
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        except OverflowError:
            context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "gateway overloaded")
        except TimeoutError:
            context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "inference timeout")
        except (RuntimeError, OSError):
            context.abort(grpc.StatusCode.UNAVAILABLE, "worker unavailable")

def main():
    worker = Worker()
    server = grpc.server(ThreadPoolExecutor(max_workers=32), maximum_concurrent_rpcs=256)
    rpc.add_InferenceServicer_to_server(Inference(Service(worker)), server)
    server.add_insecure_port(os.getenv("GRPC_ADDRESS", "127.0.0.1:50051"))
    server.start()
    try:
        server.wait_for_termination()
    finally:
        server.stop(1).wait()
        worker.proc.terminate()
        worker.proc.wait()

if __name__ == "__main__":
    main()
