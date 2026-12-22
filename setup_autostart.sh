#!/usr/bin/env bash
# Start the server on boot and restart it if it crashes. Usage: ./setup_autostart.sh [--uninstall]
set -euo pipefail

SERVICE_NAME="christmas-tree"                             # systemd unit name, used by systemctl/journalctl
UNIT_PATH="/etc/systemd/system/${SERVICE_NAME}.service"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" # resolved: the folder this script is in
PYTHON="${PYTHON:-/usr/bin/python3}"                      # override for a venv: PYTHON=... ./setup_autostart.sh

if [[ "${1:-}" == "--uninstall" ]]; then
    sudo systemctl disable --now "$SERVICE_NAME" 2>/dev/null || true
    sudo rm -f "$UNIT_PATH"
    sudo systemctl daemon-reload
    echo "Removed $SERVICE_NAME service."
    exit 0
fi

echo "Repo:   $REPO_DIR"
echo "Python: $PYTHON"

if [[ ! -x "$PYTHON" ]]; then
    echo "Error: $PYTHON not found or not executable." >&2
    exit 1
fi

# the service runs as root, so check the packages are visible to root's python
if ! sudo "$PYTHON" -c "import flask, neopixel, numpy, psutil" 2>/dev/null; then
    echo "Error: $PYTHON (as root) is missing packages. Install them with:" >&2
    echo "  sudo pip3 install --break-system-packages -r $REPO_DIR/christmas_tree/rpi/requirements.txt" >&2
    exit 1
fi

if [[ ! -f "$REPO_DIR/coordinates.csv" ]]; then
    echo "Warning: $REPO_DIR/coordinates.csv not found - effects won't work until you copy it there."
fi

# a server started by hand would hold port 5000 and make the service fail
if ! systemctl is-active --quiet "$SERVICE_NAME" && grep -q LISTEN < <(ss -ltn 'sport = :5000'); then
    echo "Error: something is already listening on port 5000 (a server started by hand?). Stop it first." >&2
    exit 1
fi

sudo tee "$UNIT_PATH" >/dev/null <<EOF
[Unit]
Description=Christmas tree light server
After=network-online.target
Wants=network-online.target

[Service]
WorkingDirectory=$REPO_DIR
ExecStart=$PYTHON -m christmas_tree.rpi.server
User=root
Restart=always
RestartSec=5
# behave like Ctrl+C on stop, so the server clears the LEDs
KillSignal=SIGINT

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable "$SERVICE_NAME" >/dev/null
sudo systemctl restart "$SERVICE_NAME"
sleep 3

if systemctl is-active --quiet "$SERVICE_NAME"; then
    echo "Service is running and will start on boot."
    echo "Logs: journalctl -u $SERVICE_NAME -f"
else
    echo "Service failed to start. Last log lines:" >&2
    sudo journalctl -u "$SERVICE_NAME" -n 20 --no-pager >&2
    exit 1
fi
