"""Launch the Quant Monitor web dashboard (local or cloud PaaS)."""

from __future__ import annotations

import argparse
import os

import uvicorn


def main() -> None:
    default_port = int(os.getenv("PORT", "8000"))
    default_host = os.getenv("HOST", "0.0.0.0" if os.getenv("PORT") else "127.0.0.1")

    parser = argparse.ArgumentParser(description="Start the Quant Monitor dashboard.")
    parser.add_argument(
        "--host", default=default_host, help=f"Bind host (default: {default_host})"
    )
    parser.add_argument(
        "--port", type=int, default=default_port, help=f"Bind port (default: {default_port})"
    )
    args = parser.parse_args()

    print(f"Starting Quant Local Monitor at http://{args.host}:{args.port}")
    uvicorn.run("quant.web.server:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
