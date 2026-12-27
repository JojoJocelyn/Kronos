#!/usr/bin/env bash
# Run the pipeline on a CUDA machine (Google Colab, Lightning AI). Research only.
#
# Prereq: this folder sits at <Kronos repo>/personal_experiment/crypto_forecast, with the Kronos repo
# at commit 67b630e. On a fresh machine:
#   git clone https://github.com/shiyu-coder/Kronos.git && cd Kronos && git checkout 67b630e67f6a18c9e9be918d9b4337c960db1e9a
#   mkdir -p personal_experiment   # then upload/unzip crypto_forecast/ into it (include data/ to reuse the
#                                  # exact candle snapshot; otherwise `fetch` re-downloads from Coinbase)
#   cd personal_experiment/crypto_forecast && bash scripts/cloud_run.sh
set -euo pipefail
cd "$(dirname "$0")/.."

# Keep the machine's CUDA build of torch; install the other pinned dependencies.
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
grep -oE '"[a-zA-Z_]+==[^"]+"' pyproject.toml | tr -d '"' | grep -v '^torch==' > /tmp/kronos_reqs.txt
pip install -q -r /tmp/kronos_reqs.txt

export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python -m pytest -q -p no:warnings                       # unit + real-model equivalence tests (CPU)
[ -d data/coinbase ] || python cli.py fetch
python cli.py forecast --device cuda:0                   # 200 paths, hourly + daily
python cli.py backtest --device cuda:0                   # walk-forward, resumable
python cli.py backtest --budget-study --device cuda:0    # 1..1000 paths vs runtime/quality
python cli.py report
echo "Done. Download outputs/ (report.md, runs/, backtest_n100/, budget_study_*/)."
