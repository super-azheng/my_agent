#!/usr/bin/env python3
"""Whitelist forward proxy for sandboxes.

Sandboxes have no direct egress (enforced by iptables on the host).
Their only way out is this proxy, and it only allows whitelisted
domains: npm registry, PyPI/pip, and git hosts (GitHub/Gitee).
Supports HTTP proxying and HTTPS CONNECT tunneling.
Standard library only; compatible with Python 3.6+.
"""
import os
import select
import socket
import socketserver
from urllib.parse import urlparse

LISTEN_HOST = os.environ.get("SANDBOX_PROXY_HOST", "172.30.0.1")
LISTEN_PORT = int(os.environ.get("SANDBOX_PROXY_PORT", "8766"))

WHITELIST_SUFFIXES = [
    # npm
    "registry.npmjs.org",
    "registry.npmmirror.com",
    # pip / PyPI
    "pypi.org",
    "files.pythonhosted.org",
    "pypi.tuna.tsinghua.edu.cn",  # Tsinghua PyPI mirror (default index)
    # git
    "github.com",
    "githubusercontent.com",
    "gitee.com",
]


def allowed(host):
    host = (host or "").lower().rstrip(".")
    return any(host == suffix or host.endswith("." + suffix)
               for suffix in WHITELIST_SUFFIXES)


class ProxyHandler(socketserver.StreamRequestHandler):
    def handle(self):
        try:
            request_line = self.rfile.readline(65536).decode("latin-1").strip()
            if not request_line:
                return
            parts = request_line.split()
            if len(parts) < 2:
                return self.reject(400)
            method, target = parts[0].upper(), parts[1]
            headers = {}
            while True:
                line = self.rfile.readline(65536).decode("latin-1")
                if line in ("\r\n", "\n", ""):
                    break
                if ":" in line:
                    key, value = line.split(":", 1)
                    headers[key.strip().lower()] = value.strip()
            if method == "CONNECT":
                host, _, port = target.rpartition(":")
                self.tunnel(host, int(port or 443))
            else:
                self.forward(method, target, headers)
        except Exception:
            try:
                self.reject(502)
            except Exception:
                pass

    def reject(self, code):
        reasons = {400: "Bad Request", 403: "Forbidden", 502: "Bad Gateway"}
        body = "blocked by sandbox whitelist proxy\n".encode()
        self.wfile.write(
            "HTTP/1.1 {} {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n".format(
                code, reasons.get(code, "Error"), len(body)).encode() + body)

    def tunnel(self, host, port):
        if not allowed(host):
            print("DENY CONNECT {}:{}".format(host, port), flush=True)
            return self.reject(403)
        print("ALLOW CONNECT {}:{}".format(host, port), flush=True)
        upstream = socket.create_connection((host, port), timeout=15)
        self.wfile.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        self.wfile.flush()
        sockets = [self.connection, upstream]
        while True:
            readable, _, _ = select.select(sockets, [], [], 60)
            if not readable:
                break
            for sock in readable:
                data = sock.recv(65536)
                if not data:
                    upstream.close()
                    return
                other = upstream if sock is self.connection else self.connection
                other.sendall(data)

    def forward(self, method, target, headers):
        parsed = urlparse(target)
        host = parsed.hostname or ""
        if not allowed(host):
            print("DENY {} {}".format(method, target), flush=True)
            return self.reject(403)
        print("ALLOW {} {}".format(method, target), flush=True)
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        length = int(headers.get("content-length") or 0)
        body = self.rfile.read(length) if length else b""
        upstream = socket.create_connection((host, port), timeout=15)
        lines = ["{} {} HTTP/1.1".format(method, path),
                 "Host: {}".format(parsed.netloc),
                 "Connection: close"]
        for key, value in headers.items():
            if key not in ("host", "connection", "proxy-connection"):
                lines.append("{}: {}".format(key, value))
        upstream.sendall(("\r\n".join(lines) + "\r\n\r\n").encode() + body)
        while True:
            data = upstream.recv(65536)
            if not data:
                break
            self.wfile.write(data)
        upstream.close()


class ThreadingTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


def main():
    server = ThreadingTCPServer((LISTEN_HOST, LISTEN_PORT), ProxyHandler)
    print("whitelist proxy listening on {}:{}".format(LISTEN_HOST, LISTEN_PORT),
          flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
