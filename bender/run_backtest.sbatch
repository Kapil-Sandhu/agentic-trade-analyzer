#!/bin/bash -l
#SBATCH --job-name=btc-backtest
#SBATCH --partition=A100short
#SBATCH --gpus=1
#SBATCH --time=8:00:00
#SBATCH --export=NONE
#SBATCH --output=btc-backtest_%j.out

# Runs the historical backtest on Bender with Qwen3.8-27B as the AI. Everything stays on the one GPU node.
#   sbatch bender/run_backtest.sbatch --start 2026-07-01 --end 2026-08-01
# First test: sbatch --partition=A100devel --time=0:59:00 bender/run_backtest.sbatch --start 2026-07-01 --end 2026-07-02 --name qwen-test
# If the time runs out, submit the same line again: finished weeks are kept.
#
# Uses what the 1_BTC news labelling already set up: ~/venvs/vllm and ~/models/Qwen3.8-27B.
set -eo pipefail
trap 'echo "JOB STOPPED at line $LINENO: $BASH_COMMAND (exit $?)" >&2' ERR

MODEL=$HOME/models/Qwen3.8-27B
BOT_VENV=$HOME/venvs/btc-bot
PORT=$((20000 + SLURM_JOB_ID % 20000))
SERVER_LOG=vllm_${SLURM_JOB_ID}.log
cd "$SLURM_SUBMIT_DIR"

module purge
if [[ "$MODULEPATH" != *AMD_A100* ]]; then
  module unuse /software/easybuild-INTEL_A40/modules/all || true
  module use /software/easybuild-AMD_A100/modules/all
fi
module load Python/3.12.3-GCCcore-13.3.0

# The bot gets its own environment, made once, so its packages cannot disturb the vLLM one.
if [[ ! -f "$BOT_VENV/ready" ]]; then
  python -m venv --clear "$BOT_VENV"
  "$BOT_VENV/bin/pip" install --no-cache-dir numpy==2.2.6 \
    pandas==2.3.3 \
    pandas-ta==0.4.71b0 \
    scipy==1.17.1 \
    pyarrow==27.0.0 \
    redis==5.3.1 \
    ccxt==4.5.59 \
    openai==2.43.0 \
    python-dotenv==1.2.2 \
    aiohttp==3.14.1
  touch "$BOT_VENV/ready"
fi

# flashinfer compiles GPU code on first use and needs nvcc, so load the newest CUDA 12/13 module.
CUDA_MOD=$(module -t avail CUDA 2>&1 | grep -E '^CUDA/1[23]\.' | sort -V | tail -1 || true)
if [[ -n "$CUDA_MOD" ]]; then
  module load "$CUDA_MOD"
  CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
  export CUDA_HOME
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE=$HOME/.cache

# Thinking is off so the comparison with Gemini is like for like. Delete the enable_thinking line to turn it on.
(
  source "$HOME/venvs/vllm/bin/activate"
  exec vllm serve "$MODEL" --served-model-name Qwen3.8-27B --host 127.0.0.1 --port "$PORT" \
    --max-model-len 32768 --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking": false}'
) > "$SERVER_LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT

echo "node $(hostname): loading the model, log in $SERVER_LOG"
until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
  if ! kill -0 "$SERVER" 2>/dev/null; then
    tail -40 "$SERVER_LOG"
    echo "STOP: the model server did not start" >&2
    exit 1
  fi
  sleep 5
done

export LLM_BASE_URL=http://127.0.0.1:$PORT/v1 LLM_MODEL=Qwen3.8-27B
"$BOT_VENV/bin/python" -u src/backtest/run_backtest.py --data data/minute --parallel 16 "$@"
