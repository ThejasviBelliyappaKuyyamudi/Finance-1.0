"""Accept PUT uploads on 127.0.0.1 with CORS so a JupyterLab page can push files back to this laptop.

Usage: python recv_local.py <folder> [port]      PUT /<name>?offset=<bytes> writes the body at that offset.
"""
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(sys.argv[1]).resolve()
ROOT.mkdir(parents=True, exist_ok=True)


class Handler(BaseHTTPRequestHandler):
    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "PUT, OPTIONS")

    def do_OPTIONS(self):
        self.send_response(204)
        self.cors()
        self.end_headers()

    def do_PUT(self):
        url = urlparse(self.path)
        target = (ROOT / Path(url.path).name).resolve()
        offset = int(parse_qs(url.query).get("offset", ["0"])[0])
        body = self.rfile.read(int(self.headers["Content-Length"]))
        with open(target, "r+b" if target.exists() else "wb") as f:
            f.seek(offset)
            f.write(body)
        self.send_response(200)
        self.cors()
        self.end_headers()
        self.wfile.write(str(offset + len(body)).encode())


port = int(sys.argv[2]) if len(sys.argv) > 2 else 8766
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
