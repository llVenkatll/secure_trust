from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trustmed.config import ensure_output_dirs, load_config
from trustmed.pipeline import run_full_pipeline, save_deployment_assets, train_deployment_assets
from trustmed.reporting import write_json, write_markdown_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    random.seed(config["seed"])
    try:
        import numpy as np

        np.random.seed(config["seed"])
    except Exception:
        pass

    output_dir = ensure_output_dirs(config)
    summary = run_full_pipeline(config)
    write_json(output_dir / "summary.json", summary)
    write_markdown_summary(output_dir / "summary.md", summary)
    deployment_assets = train_deployment_assets(config)
    save_deployment_assets(deployment_assets, output_dir)


if __name__ == "__main__":
    main()
