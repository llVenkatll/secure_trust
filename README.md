# TrustMed Replication Package

This repository contains the code needed to reproduce the TrustMed experiments for secure and fair AI in healthcare.

## Contents

```text
configs/default_config.json   Experiment configuration
scripts/run_pipeline.py       End-to-end experiment runner
scripts/run_ablations.py      Ablation study runner
scripts/run_api.py            Local API runner
src/trustmed/                 Core package implementation
requirements.txt              Python dependencies
run_all.sh                    Convenience runner
test_improvements.py          Quick verification checks
```

Generated outputs, slides, paper drafts, website files, virtual environments, and local notes are intentionally not tracked.

## Dataset

No external dataset download is required for replication. The experiments generate a synthetic TKA temperature-trajectory dataset from `configs/default_config.json` using `src/trustmed/data.py`.

The default configuration controls:

- number of patients
- number of hourly temperature readings
- trajectory group proportions
- complication rates
- temperature bounds

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

Run quick verification checks:

```bash
python test_improvements.py
```

Run the full pipeline:

```bash
python scripts/run_pipeline.py --config configs/default_config.json
```

Run ablations:

```bash
python scripts/run_ablations.py --config configs/default_config.json
```

Start the local API:

```bash
export TRUSTMED_API_TOKEN=dev-token
python scripts/run_api.py --config configs/default_config.json
```

Or use the convenience runner:

```bash
./run_all.sh verify
./run_all.sh pipeline
./run_all.sh api
```

## Outputs

The scripts write generated results to `outputs/`. That directory is ignored so teammates can reproduce outputs locally without committing generated artifacts.
