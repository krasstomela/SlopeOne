#!/usr/bin/env bash
# Nota: install on a Debian home server behind Tailscale. Safe to run again.
#   cd ~/nota && bash deploy/install.sh
# Creates a Python environment in .venv (CPU-only PyTorch), /etc/nota.env,
# the systemd service `nota` and `tailscale serve` on HTTPS port 8443, so it
# sits next to Tracker (port 443) without touching it. See HOME-SERVER.md.
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
RUN_USER="$(id -un)"
PORT="${PORT:-8788}"
HTTPS_PORT="${HTTPS_PORT:-8443}"
ENV_FILE=/etc/nota.env
DATA_DIR="$HOME/.local/share/nota"
PYTHON_VERSION=3.12
UV="$HOME/.local/bin/uv"

say() { printf '\n== %s\n' "$1"; }
# Running as root (no sudo on minimal Debian): run the commands directly.
if [ "$(id -u)" -eq 0 ]; then sudo() { "$@"; }; fi

say "Sistem paketleri (ffmpeg, cairo)"
sudo apt-get update -qq
sudo apt-get install -y -qq git curl ffmpeg libcairo2 fontconfig fluidsynth fluid-soundfont-gm >/dev/null
echo "Tamam."

say "uv (Python ve paket kurucusu)"
if [ ! -x "$UV" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
fi
"$UV" --version

say "Python ortamı (.venv) - ilk seferde 5-10 dakika sürebilir"
cd "$APP_DIR"
if [ ! -x .venv/bin/python ]; then
  "$UV" venv --python "$PYTHON_VERSION" .venv
fi
# PyTorch from the CPU-only index (the default one pulls several GB of CUDA).
"$UV" pip install --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cpu torch torchaudio
"$UV" pip install --python .venv/bin/python -r requirements.txt

say "Modeller (Pop2Piano ve ses ayırma, bir kere indirilir)"
mkdir -p "$DATA_DIR"
chmod 700 "$DATA_DIR"
DATA_DIR="$DATA_DIR" HF_HOME="$DATA_DIR/cache/hf" HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python -m nota.models download

say "Tailscale adresi"
TS_NAME="$(tailscale status --json | python3 -c 'import json,sys; print((json.load(sys.stdin)["Self"].get("DNSName") or "").rstrip("."))')"
if [ -z "$TS_NAME" ]; then
  echo "Tailscale adı bulunamadı. Tailscale çalışıyor mu? (tailscale status)"; exit 1
fi
PUBLIC_URL="https://$TS_NAME:$HTTPS_PORT"
echo "$PUBLIC_URL"

say "Ayarlar ($ENV_FILE)"
if [ ! -f "$ENV_FILE" ]; then
  sudo tee "$ENV_FILE" >/dev/null <<EOF
PORT=$PORT
HOST=127.0.0.1
DATA_DIR=$DATA_DIR
MAX_MINUTES=12
MAX_UPLOAD_MB=200
AUTO_UPDATE=1
EOF
  sudo chown "$RUN_USER" "$ENV_FILE"
  sudo chmod 600 "$ENV_FILE"
  echo "Oluşturuldu."
else
  echo "Zaten var, dokunulmadı."
fi

say "Servis (nota.service)"
sudo tee /etc/systemd/system/nota.service >/dev/null <<EOF
[Unit]
Description=Nota piano sheet music server
After=network-online.target tailscaled.service
Wants=network-online.target

[Service]
Type=simple
User=$RUN_USER
WorkingDirectory=$APP_DIR
EnvironmentFile=$ENV_FILE
Environment=HOME=$HOME
Environment=HF_HOME=$DATA_DIR/cache/hf
Environment=PATH=$APP_DIR/.venv/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=$APP_DIR/.venv/bin/python -m nota.server
Restart=always
RestartSec=3
# Long jobs use every core; let Tracker and the rest of the machine go first.
Nice=10

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now nota
sudo systemctl restart nota
for _ in $(seq 1 30); do
  if curl -fsS "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then break; fi
  sleep 1
done
if ! curl -fsS "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1; then
  echo "Servis yanıt vermiyor. Kayıtlar: journalctl -u nota -n 50"; exit 1
fi
echo "Servis çalışıyor."

say "Tailscale HTTPS (port $HTTPS_PORT)"
sudo tailscale serve --bg --https="$HTTPS_PORT" "http://127.0.0.1:$PORT"

say "Hazır"
echo "Adres:     $PUBLIC_URL"
echo
echo "Kayıtlar:  journalctl -u nota -f"
echo "Ayarlar:   sudo nano $ENV_FILE   (sonra: sudo systemctl restart nota)"
