"""Serve a folder on 127.0.0.1 with CORS so a JupyterLab page can pull files from this laptop.

Usage: python serve_local.py <folder> [port]
"""
import sys
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Allow-Headers", "*")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.end_headers()


port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
ThreadingHTTPServer(("127.0.0.1", port), partial(Handler, directory=sys.argv[1])).serve_forever()
