"""Open the memory debugger for one character home on a local HTTP server."""

import argparse
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlsplit

from pm.utils.llm_validation import format_error
from pm.constants import INSPECTOR_HOST, INSPECTOR_PORT
from simulation.ghost_inspector import GhostInspector, InspectorResponse
from simulation.prompt_debugger import DebuggerError


class InspectorServer(ThreadingHTTPServer):
    def __init__(self, inspector: GhostInspector, host: str, port: int) -> None:
        self.inspector = inspector
        super().__init__((host, port), InspectorHandler)


class InspectorHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.respond()

    def do_POST(self) -> None:
        self.respond()

    def respond(self) -> None:
        url = urlsplit(self.path)
        assert isinstance(self.server, InspectorServer)
        try:
            if self.command == "POST":
                if self.headers.get("Origin") not in (None, "http://" + self.headers["Host"]):
                    response = InspectorResponse.document(DebuggerError(error="Cross-origin action rejected."), 403)
                else:
                    body = self.rfile.read(int(self.headers["Content-Length"]))
                    response = self.server.inspector.post(url.path, body)
            else:
                response = self.server.inspector.get(url.path, parse_qs(url.query))
        except (ValueError, KeyError, FileNotFoundError, RuntimeError) as error:
            print(format_error(error, full=True), file=sys.stderr)
            response = InspectorResponse.document(DebuggerError(error=format_error(error)), 400)
        except (Exception, asyncio.CancelledError) as error:
            print(format_error(error, full=True), file=sys.stderr)
            response = InspectorResponse.document(DebuggerError(error=format_error(error)), 500)
        self.send_response(response.status)
        self.send_header("Content-Type", response.content_type)
        self.send_header("Content-Length", str(len(response.body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-ancestors 'self'")
        self.end_headers()
        try:
            self.wfile.write(response.body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return  # Navigation may cancel a completed read before the browser consumes it.


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", required=True, type=Path, help="Character folder containing ghost.db")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--host", default=INSPECTOR_HOST)
    parser.add_argument("--port", type=int, default=INSPECTOR_PORT)
    args = parser.parse_args(argv)
    config = args.config.resolve() if args.config.is_file() else None
    inspector = GhostInspector(args.home, config)
    browser = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    with InspectorServer(inspector, args.host, args.port) as http:
        print(f"Memory debugger for {inspector.home}\nhttp://{browser}:{http.server_port}/", flush=True)
        if config is None:
            print("READ ONLY - NO MODEL CONFIGURED", flush=True)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
