"""Dev server with watch mode and hot refresh.

Usage:
    uv run --extra story python article/scripts/serve.py [port]

- Polls src/ twice a second and re-renders index.html on any edit.
- Also watches assets/styles.css, assets/app.js, and data/results.json.
- Every change bumps a version counter; a tiny script injected into served
  pages (never into the on-disk index.html) polls /__version__ and reloads
  the browser automatically.
- Serves with no-store cache headers. Build errors are printed and the last
  good page keeps serving.
"""
from __future__ import annotations

import http.server
import sys
import threading
import time
from functools import partial
from urllib.parse import urlsplit

from build_site import SITE, SRC, render_article


ASSETS = SITE / "assets"
WATCHED_ASSETS = (
    ASSETS / "styles.css",
    ASSETS / "app.js",
    SITE / "data" / "results.json",
)
SERVE_ALIASES = {
    "/naked-vn.pdf": SITE / "dist" / "naked-vn.pdf",
}

_version = 0
_version_lock = threading.Lock()


def bump_version() -> None:
    global _version
    with _version_lock:
        _version += 1


def current_version() -> int:
    with _version_lock:
        return _version


RELOAD_SCRIPT = """<script>
(() => {
  const served = "__SERVED_VERSION__";
  setInterval(async () => {
    try {
      const now = await (await fetch("/__version__", {cache: "no-store"})).text();
      if (now !== served) location.reload();
    } catch {}
  }, 1000);
})();
</script>
"""


class DevHandler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        alias = SERVE_ALIASES.get(urlsplit(path).path)
        return str(alias) if alias is not None else super().translate_path(path)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/__version__":
            body = str(current_version()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ("/", "/index.html"):
            served_version = current_version()
            page = (SITE / "index.html").read_text()
            script = RELOAD_SCRIPT.replace("__SERVED_VERSION__", str(served_version))
            body = page.replace("</body>", script + "</body>", 1).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, format: str, *args) -> None:
        pass  # keep the watch log readable


def watch() -> None:
    mtimes: dict[str, float] = {}
    while True:
        src_changed = False
        asset_changed = False
        for path in sorted(SRC.iterdir()):
            stamp = path.stat().st_mtime
            if mtimes.get(str(path)) != stamp:
                mtimes[str(path)] = stamp
                src_changed = True
        for path in WATCHED_ASSETS:
            stamp = path.stat().st_mtime
            if mtimes.get(str(path)) != stamp:
                mtimes[str(path)] = stamp
                asset_changed = True
        if src_changed:
            try:
                (SITE / "index.html").write_text(render_article())
                bump_version()
                print(f"[{time.strftime('%H:%M:%S')}] rebuilt index.html", flush=True)
            except Exception as error:  # keep serving while the author mid-edits
                print(f"[{time.strftime('%H:%M:%S')}] BUILD ERROR: {error}", flush=True)
        elif asset_changed:
            bump_version()
            print(f"[{time.strftime('%H:%M:%S')}] assets changed — reloading clients", flush=True)
        time.sleep(0.5)


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    threading.Thread(target=watch, daemon=True).start()
    handler = partial(DevHandler, directory=str(SITE))
    with http.server.ThreadingHTTPServer(("0.0.0.0", port), handler) as server:
        print(
            f"serving {SITE.name} on http://localhost:{port}/ "
            "(watching src/ + assets, hot refresh on)",
            flush=True,
        )
        server.serve_forever()


if __name__ == "__main__":
    main()
