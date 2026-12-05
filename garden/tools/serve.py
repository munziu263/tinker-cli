"""Preview the viewer locally.

    python tools/serve.py                      # http://localhost:8765
    python tools/serve.py --offline DIR        # without an internet connection: see below

viewer/index.html is written as page content only (no <html>/<head>/<body>), the form a
Claude artifact is published in. This wraps it in the same skeleton for a normal browser.

The page loads three.js from cdn.jsdelivr.net (an import map at the top of the page names
the exact version), as the published copy does: a host that lets a page be shared will
not pass a large bundled library it cannot read. On a machine that cannot reach that
host, --offline DIR serves the same files from DIR, an unpacked copy of the npm package
of the same version (`npm install three@0.170.0`, then DIR is node_modules/three).
"""
import argparse
import http.server
import mimetypes
import os
import socketserver

HERE = os.path.dirname(os.path.abspath(__file__))
VIEWER = os.path.normpath(os.path.join(HERE, "..", "viewer"))
CDN = "https://cdn.jsdelivr.net/npm/three@0.170.0/"      # as the page's import map has it
LOCAL = "/local-three/"                                   # where --offline serves the same files

SKELETON = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>:root{color-scheme:light;padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}
html{box-sizing:border-box}body{margin:0;font:14px system-ui,sans-serif}img{max-width:100%}[hidden]{display:none!important}</style>
</head><body>
__PAGE__
</body></html>"""


def make_handler(offline):
    class Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=VIEWER, **kw)

        def log_message(self, *a):
            pass

        def _send(self, body, ctype):
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                html = open(os.path.join(VIEWER, "index.html"), encoding="utf8").read()
                if offline:
                    if CDN not in html:
                        print(f"note: the page does not load {CDN}; --offline changes nothing", flush=True)
                    html = html.replace(CDN, LOCAL)
                return self._send(SKELETON.replace("__PAGE__", html).encode("utf8"), "text/html; charset=utf-8")
            if offline and path.startswith(LOCAL):
                fp = os.path.normpath(os.path.join(offline, path[len(LOCAL):]))
                if fp.startswith(os.path.normpath(offline)) and os.path.isfile(fp):
                    return self._send(open(fp, "rb").read(), mimetypes.guess_type(fp)[0] or "text/javascript")
                return self.send_error(404)
            return super().do_GET()
    return Handler


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--offline", default=None, metavar="DIR", help="an unpacked three@0.170.0 npm package to use instead of the CDN")
    a = ap.parse_args()
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", a.port), make_handler(a.offline)) as srv:
        print(f"Garden viewer at http://localhost:{a.port}")
        srv.serve_forever()
