"""Local HTTP inference gateway for the C++ scheduler."""
import json
from service import Service
import os
import queue
import subprocess
import threading
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

class Worker:
    def __init__(self):
        self.proc = subprocess.Popen(["./build/worker"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True, bufsize=1)
        self.pending = queue.Queue()
        self.lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(256)
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.proc.stdout:
            future = self.pending.get()
            if line.startswith("OK "):
                future.set_result([float(x) for x in line.split()[1:]])
            else:
                future.set_exception(RuntimeError(line.strip()))
            self.slots.release()
        with self.lock:
            while not self.pending.empty():
                self.pending.get().set_exception(RuntimeError("worker exited"))
                self.slots.release()

    def infer(self, model, inputs):
        if not self.slots.acquire(blocking=False):
            raise OverflowError("gateway overloaded")
        with self.lock:
            if self.proc.poll() is not None:
                self.slots.release()
                raise RuntimeError("worker unavailable")
            f = Future()
            self.pending.put(f)
            self.proc.stdin.write(model + " " + " ".join(map(str, inputs)) + "\n")
            self.proc.stdin.flush()
        return f.result(timeout=10)

class Handler(BaseHTTPRequestHandler):
    def respond(self, status, data):
        body = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            healthy = self.server.worker.proc.poll() is None
            self.respond(200 if healthy else 503, {"healthy": healthy})
        elif self.path == "/metrics":
            body = self.server.service.metrics().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/models":
            self.respond(200, {"models": ["mlp:v1"]})
        else:
            self.respond(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/infer":
            return self.respond(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 16384:
                raise ValueError("invalid content length")
            data = json.loads(self.rfile.read(length))
            model, values = data["model"], data["inputs"]
            self.respond(200, {"outputs": self.server.service.infer(model, values)})
        except (ValueError, KeyError, TypeError, UnicodeError) as e:
            self.respond(400, {"error": str(e)})
        except (RuntimeError, OverflowError, TimeoutError, OSError):
            self.respond(503, {"error": "inference unavailable"})

if __name__ == "__main__":
    server = ThreadingHTTPServer((os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8080"))), Handler)
    server.worker = Worker()
    server.service = Service(server.worker, int(os.getenv("CACHE_CAPACITY", "128")))
    try:
        server.serve_forever()
    finally:
        server.worker.proc.terminate()
        server.worker.proc.wait()
        server.server_close()
