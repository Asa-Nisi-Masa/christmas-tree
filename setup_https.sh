#!/usr/bin/env bash
# Generate a local self-signed TLS certificate so mobile browsers allow camera access
# (getUserMedia requires HTTPS on non-localhost origins).
# Usage: ./setup_https.sh [extra-ip-or-hostname ...]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CERT_DIR="$REPO_DIR/certs"
CERT_FILE="$CERT_DIR/cert.pem"
KEY_FILE="$CERT_DIR/key.pem"

if ! command -v openssl >/dev/null 2>&1; then
    echo "Error: openssl is required but not installed. Install with: sudo apt install openssl" >&2
    exit 1
fi

mkdir -p "$CERT_DIR"

HOST="$(hostname)"
SAN_ENTRIES=("DNS:localhost" "DNS:${HOST}" "DNS:${HOST}.local" "IP:127.0.0.1")

# Add all detected local IPv4 addresses
for ip in $(hostname -I 2>/dev/null || true); do
    if [[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        SAN_ENTRIES+=("IP:${ip}")
    fi
done

# Add any user-supplied IPs or hostnames
for extra in "$@"; do
    if [[ "$extra" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        SAN_ENTRIES+=("IP:${extra}")
    else
        SAN_ENTRIES+=("DNS:${extra}")
    fi
done

SAN_STRING="$(IFS=,; echo "${SAN_ENTRIES[*]}")"

openssl req -x509 -newkey rsa:2048 -nodes \
    -keyout "$KEY_FILE" \
    -out "$CERT_FILE" \
    -days 3650 \
    -subj "/CN=${HOST}.local" \
    -addext "subjectAltName=${SAN_STRING}" \
    2>/dev/null

chmod 600 "$KEY_FILE"

echo "Generated local HTTPS certificate:"
echo "  Cert: $CERT_FILE"
echo "  Key:  $KEY_FILE"
echo "  SANs: $SAN_STRING"
echo ""
echo "Restart the server (e.g. 'sudo systemctl restart christmas-tree') and open:"
FIRST_IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
if [[ -n "$FIRST_IP" ]]; then
    echo "  https://${FIRST_IP}:5000/"
fi
echo "  https://${HOST}.local:5000/"
echo "(Accept the self-signed certificate warning once in your phone browser.)"
