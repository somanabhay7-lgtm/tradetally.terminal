#!/usr/bin/env python3
"""Tally relay. Forwards Upstox option-chain and contract requests to the
browser with the CORS headers it needs.

- Listens on 127.0.0.1 only, so other devices on your network cannot use it.
- Forwards only /v2/option/... paths. Anything else is refused.
- Passes your Authorization header through. It does not store or log the token.

Run:  python3 relay.py     (Python 3.8+, no installs needed)
"""
import http.server
import json
import urllib.error
import urllib.request

UPSTOX = "https://api.upstox.com"
LOCAL_PREFIX = "/upstox"
ALLOWED = ("/upstox/v2/option/",)
PORT = 8787


class Handler(http.server.BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Accept")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self._cors()
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        if not self.path.startswith(ALLOWED):
            self._send(403, json.dumps({"errors": [{"message": "path not allowed"}]}).encode())
            return
        target = UPSTOX + self.path[len(LOCAL_PREFIX):]
        req = urllib.request.Request(target, headers={
            "Authorization": self.headers.get("Authorization", ""),
            "Accept": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                self._send(r.status, r.read())
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read())
        except Exception as e:
            self._send(502, json.dumps({"errors": [{"message": "relay could not reach Upstox: " + str(e)}]}).encode())

    def log_message(self, *args):
        pass  # keep request paths and tokens out of the console


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Tally relay running at http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Relay stopped.")
