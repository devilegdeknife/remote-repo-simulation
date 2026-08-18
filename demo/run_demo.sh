#!/usr/bin/env bash
# Configure and run the llm-as-a-verifier demo end to end:
#   1. create/reuse a venv and install llm-verifier + flask
#   2. start the local mock verifier backend (demo/mock_verifier_server.py)
#   3. run the Quickstart-equivalent demo (demo/run_demo.py) against it
#
# No API key required: the mock backend stands in for DeepSeek/Gemini/vLLM.
# To use a real backend instead, put DEEPSEEK_API_KEY / VERTEX_API_KEY /
# OPENAI_BASE_URL in a `.env` file (see llm-as-a-verifier's `.env.example`)
# and run `python run_demo.py` directly with a real `model=...`.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

VENV_DIR="${VENV_DIR:-.venv}"
PORT="${PORT:-8000}"

if [ ! -d "$VENV_DIR" ]; then
  python3 -m venv "$VENV_DIR"
fi
"$VENV_DIR/bin/pip" install -q --upgrade pip
"$VENV_DIR/bin/pip" install -q -r requirements.txt

"$VENV_DIR/bin/python" mock_verifier_server.py --port "$PORT" >mock_verifier_server.log 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null; then
    break
  fi
  sleep 0.2
done

OPENAI_BASE_URL="http://127.0.0.1:$PORT/v1" OPENAI_API_KEY="EMPTY" \
  "$VENV_DIR/bin/python" run_demo.py
