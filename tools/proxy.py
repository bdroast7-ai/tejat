#!/usr/bin/env python3
# Host-side bridge: browser <-> 127.0.0.1:8080  ==>  ONE persistent socket to QEMU COM2 chardev (9000)
import socket, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

QEMU = ("127.0.0.1", 9001)
REPLY_TIMEOUT = 10.0
lock = threading.Lock()
qsock = None

def log(*a): print("[proxy]", *a, flush=True)

def qconnect():
    global qsock
    if qsock is not None:
        return qsock
    last = None
    for _ in range(50):
        try:
            s = socket.create_connection(QEMU, timeout=2)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            qsock = s
            log("connected to QEMU chardev (persistent)")
            return s
        except OSError as e:
            last = e
            time.sleep(0.2)
    raise last

def qdrop():
    global qsock
    if qsock:
        try: qsock.close()
        except OSError: pass
    qsock = None

def drain(s):
    s.setblocking(False)
    n = 0
    try:
        while True:
            d = s.recv(4096)
            if not d:
                raise ConnectionError("qemu closed socket")
            n += len(d)
    except BlockingIOError:
        pass
    finally:
        s.setblocking(True)
    return n

def recv_some(s, deadline, idle=None):
    t = idle if idle is not None else max(0.05, deadline - time.time())
    s.settimeout(t)
    try:
        d = s.recv(4096)
    except socket.timeout:
        raise TimeoutError("guest reply timeout")
    if not d:
        raise ConnectionError("qemu closed socket")
    return d

def read_reply(s):
    deadline = time.time() + REPLY_TIMEOUT
    buf = b""
    while b"\r\n\r\n" not in buf:
        buf += recv_some(s, deadline)
    head, _, body = buf.partition(b"\r\n\r\n")
    lines = head.split(b"\r\n")
    clen = None
    for ln in lines[1:]:
        k, _, v = ln.partition(b":")
        if k.strip().lower() == b"content-length":
            clen = int(v.strip())
    if clen is None:
        try:
            while True:
                body += recv_some(s, deadline, idle=0.5)
        except TimeoutError:
            pass
    else:
        while len(body) < clen:
            body += recv_some(s, deadline)
        body = body[:clen]
    return lines, body

PACE_CHUNK = 4096
PACE_GAP = 0

def send_paced(s, req):
    for i in range(0, len(req), PACE_CHUNK):
        s.sendall(req[i:i+PACE_CHUNK])
        time.sleep(PACE_GAP)

def transact(req):
    with lock:
        for attempt in (1, 2):
            try:
                s = qconnect()
                stale = drain(s)
                if stale: log("drained", stale, "stale bytes")
                s.settimeout(5)
                send_paced(s, req)
                return read_reply(s)
            except TimeoutError:
                raise
            except (ConnectionError, OSError) as e:
                log("qemu link error:", e, "(attempt", attempt, ")")
                qdrop()
        raise ConnectionError("cannot talk to QEMU")

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass

    def handle_any(self):
        if self.path.startswith("/favicon.ico"):
            self.send_response(204); self.send_header("Content-Length", "0")
            self.send_header("Connection", "close"); self.end_headers()
            self.close_connection = True
            return
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(min(n, 1500)) if n else b""
        req = f"{self.command} {self.path} HTTP/1.1\r\n".encode()
        if body:
            req += f"Content-Length: {len(body)}\r\n".encode()
        req += b"\r\n" + body
        t0 = time.time()
        log(f"{self.command} {self.path}  -> guest ({len(req)} bytes)")
        try:
            lines, rbody = transact(req)
        except TimeoutError:
            self.send_error(504, "guest did not reply"); self.close_connection = True
            log("504 timeout"); return
        except Exception as e:
            self.send_error(502, "bridge error"); self.close_connection = True
            log("502", e); return
        try: code = int(lines[0].split()[1])
        except Exception: code = 200
        self.send_response(code)
        for ln in lines[1:]:
            k, _, v = ln.partition(b":")
            kl = k.strip().lower()
            if kl in (b"content-length", b"connection", b"transfer-encoding", b""):
                continue
            self.send_header(k.strip().decode("latin1"), v.strip().decode("latin1"))
        self.send_header("Content-Length", str(len(rbody)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(rbody)
        self.close_connection = True
        log(f"<- guest {code}, {len(rbody)} body bytes, {(time.time()-t0)*1000:.0f} ms")

    do_GET = do_POST = do_OPTIONS = handle_any

if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", 8080), H)
    srv.daemon_threads = True
    log("http://127.0.0.1:8080  ->  persistent QEMU chardev 127.0.0.1:9001")
    srv.serve_forever()
