"""Starts the platform on this computer only and opens it in a browser."""
from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn


# The platform has no login, so it must not listen on the network.
HOST = "127.0.0.1"


def open_when_ready(server: uvicorn.Server, url: str) -> None:
    while not server.started:
        if server.should_exit:
            return
        time.sleep(0.2)
    webbrowser.open(url)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser")
    args = parser.parse_args()

    server = uvicorn.Server(uvicorn.Config("app.main:app", host=HOST, port=args.port))
    if not args.no_browser:
        url = f"http://{HOST}:{args.port}"
        threading.Thread(target=open_when_ready, args=(server, url), daemon=True).start()
    server.run()


if __name__ == "__main__":
    main()
