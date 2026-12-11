"""Dashboard. Shows what Bob reports and forwards the attack buttons to Eve."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import zmq
import wire

PAGE = (Path(__file__).parent / "dashboard.html").read_bytes()
state, lock = {}, threading.Lock()


def listen():
    s = wire.ctx.socket(zmq.SUB)
    s.bind(f"tcp://*:{wire.PORT['status']}")
    s.setsockopt(zmq.SUBSCRIBE, b"")
    while True:
        m = s.recv_json()
        with lock:
            state.update(m)


class H(BaseHTTPRequestHandler):
    def reply(self, body, kind="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(PAGE, "text/html; charset=utf-8")
        elif self.path == "/state":
            with lock:
                body = json.dumps(state).encode()
            self.reply(body)
        else:
            self.reply(b"{}", code=404)

    def do_POST(self):
        # JSON only, so another web page cannot post here with a plain form
        if self.path != "/attack" or self.headers.get("Content-Type") != "application/json":
            return self.reply(b"{}", code=404)
        try:
            m = json.loads(self.rfile.read(min(int(self.headers["Content-Length"]), 1000)))
            q = wire.client(zmq.REQ, "eve", wire.PORT["eve_ctl"], 2000)
            q.send_json(dict(kind=m["kind"], jsr=m["jsr"]))
            out = q.recv()
            q.close()
            self.reply(out)
        except (ValueError, KeyError, TypeError, zmq.Again) as e:
            self.reply(json.dumps(dict(ok=False, error=str(e))).encode(), code=400)

    def log_message(self, *a):
        pass


threading.Thread(target=listen, daemon=True).start()
print("console: http://localhost:8080")
ThreadingHTTPServer(("0.0.0.0", 8080), H).serve_forever()
