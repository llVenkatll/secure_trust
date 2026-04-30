from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustmed.api import build_app
from trustmed.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    import os

    os.environ["TRUSTMED_CONFIG_PATH"] = args.config
    app = build_app(config["deployment"]["auth_token_env"])
    uvicorn.run(
        app,
        host=config["deployment"]["host"],
        port=config["deployment"]["port"],
    )


if __name__ == "__main__":
    main()
