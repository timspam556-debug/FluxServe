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
        self.write_lock = threading.Lock()
        self.slots = threading.BoundedSemaphore(256)
        self.failed = False
        threading.Thread(target=self.read, daemon=True).start()

    def fail_locked(self):
        self.failed = True
        while not self.pending.empty():
            self.pending.get_nowait().set_exception(RuntimeError("worker unavailable"))
            self.slots.release()

    def read(self):
        try:
            for line in self.proc.stdout:
                with self.lock:
                    if self.failed:
                        return
                    if self.pending.empty():
                        self.fail_locked()
                        return
                    future = self.pending.get_nowait()
                    try:
                        if line.startswith("OK "):
                            future.set_result([float(x) for x in line.split()[1:]])
                        else:
                            future.set_exception(RuntimeError(line.strip()))
                    except ValueError:
                        future.set_exception(RuntimeError("invalid worker response"))
                    finally:
                        self.slots.release()
        finally:
            with self.lock:
                self.fail_locked()

    def healthy(self):
        with self.lock:
            return not self.failed and self.proc.poll() is None

    def infer(self, model, inputs):
        if not self.slots.acquire(blocking=False):
            raise OverflowError("gateway overloaded")
        with self.write_lock:
            with self.lock:
                if self.failed or self.proc.poll() is not None:
                    self.slots.release()
                    raise RuntimeError("worker unavailable")
                f = Future()
                self.pending.put(f)
            try:
                self.proc.stdin.write(model + " " + " ".join(map(str, inputs)) + "\n")
                self.proc.stdin.flush()
            except (OSError, ValueError):
                with self.lock:
                    self.fail_locked()
                raise RuntimeError("worker pipe failed")
        return f.result(timeout=10)

    def close(self):
        with self.lock:
            self.fail_locked()
            if self.proc.poll() is None:
                self.proc.terminate()
        self.proc.wait(timeout=5)
        self.proc.stdin.close()
        self.proc.stdout.close()

class BoundedServer(ThreadingHTTPServer):
    daemon_threads = True
    max_handlers = 64
    # Allow a burst to wait for accept() before the handler limit is applied.
    request_queue_size = max_handlers

    def __init__(self, *args):
        self.slots = threading.BoundedSemaphore(self.max_handlers)
        super().__init__(*args)
    def process_request(self, request, address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except Exception:
            self.slots.release()
            raise
    def process_request_thread(self, request, address):
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

class Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(10)
        super().setup()

    def respond(self, status, data):
        body = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            healthy = self.server.worker.healthy()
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
    server = BoundedServer((os.getenv("HOST", "127.0.0.1"), int(os.getenv("PORT", "8080"))), Handler)
    server.worker = Worker()
    server.service = Service(server.worker, int(os.getenv("CACHE_CAPACITY", "128")))
    try:
        server.serve_forever()
    finally:
        server.worker.close()
        server.server_close()
