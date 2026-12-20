#!/bin/zsh
set -eu
cd "$(dirname "$0")"
url="http://127.0.0.1:8765/"
if curl --silent --max-time 2 --fail "$url" | grep -q '<title>Inkline'; then
  open "$url"
  exit 0
fi
if [[ ! -x .venv/bin/python ]]; then
  echo 'Run make setup in this checkout before launching Inkline.'
  exit 1
fi
export PYTHONPATH="$PWD/src"
export HF_HOME="$PWD/.cache/hub-m3"
.venv/bin/python -m uvicorn cursive_htr.api:app --host 127.0.0.1 --port 8765 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for attempt in {1..120}; do
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "Could not start Inkline. See the error above."
    exit 1
  fi
  if curl --silent --max-time 1 --fail "$url" | grep -q '<title>Inkline'; then
    open "$url"
    echo 'Leave this window open while using Inkline. Press Control-C to stop.'
    wait "$pid"
    exit 0
  fi
  sleep 0.5
done
echo 'Inkline did not start within a minute.'
exit 1
