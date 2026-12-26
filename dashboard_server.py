import http.server
import socketserver
import os
import sys

PORT = 8050
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def end_headers(self):
        # Prevent caching for live JSON metrics updates
        self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate, max-age=0')
        self.send_header('Pragma', 'no-cache')
        self.send_header('Expires', '0')
        super().end_headers()

class ReusableTCPServer(socketserver.TCPServer):
    allow_reuse_address = True


def run_server():
    os.chdir(DIRECTORY)
    with ReusableTCPServer(("127.0.0.1", PORT), Handler) as httpd:
        print(f"[Dashboard Server] Serving learning dashboard at http://127.0.0.1:{PORT}/dashboard.html")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[Dashboard Server] Stopping...")

if __name__ == "__main__":
    run_server()
