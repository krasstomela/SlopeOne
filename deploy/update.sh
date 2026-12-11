#!/usr/bin/env bash
# Run by the server every 15 minutes when AUTO_UPDATE=1 (and safe by hand).
# Pulls the checked-out branch, installs changed requirements and refreshes
# yt-dlp once a day (YouTube changes often). Prints "restart" when the server
# code changed; the server then exits once no job is running and systemd
# starts it again. Changes under web/ need no restart.
set -euo pipefail
cd "$(dirname "$0")/.."
UV="$HOME/.local/bin/uv"
PY=.venv/bin/python
DATA="${DATA_DIR:-$HOME/.local/share/nota}"

before="$(git rev-parse HEAD)"
git pull --ff-only --quiet
after="$(git rev-parse HEAD)"
if [ "$before" != "$after" ]; then
  changed="$(git diff --name-only "$before" "$after")"
  echo "updated ${before:0:7} -> ${after:0:7}" >&2
  if grep -q '^requirements' <<<"$changed"; then
    "$UV" pip install --python "$PY" -q --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
  fi
  if grep -qE '^(nota/models.py|nota/separate.py|requirements)' <<<"$changed"; then
    DATA_DIR="$DATA" HF_HOME="${HF_HOME:-$DATA/cache/hf}" "$PY" -m nota.models download >&2 \
      || echo "model indirilemedi; ilk iş yeniden deneyecek" >&2
  fi
  if grep -qE '^(nota/|requirements)' <<<"$changed"; then
    echo restart
  fi
fi

stamp="$DATA/cache/yt-dlp-updated"
if [ ! -f "$stamp" ] || [ -n "$(find "$stamp" -mmin +1440)" ]; then
  "$UV" pip install --python "$PY" -q -U "yt-dlp[default]" deno
  mkdir -p "$(dirname "$stamp")"
  touch "$stamp"
fi
