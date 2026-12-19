#!/usr/bin/env bash
# Run as root on Ubuntu 24.04 with a public IPv4 address.
set -euo pipefail
cd "$(dirname "$0")"
if [[ $EUID != 0 ]]; then echo "Run as root" >&2; exit 1; fi
if [[ -n ${1:-} || ! -f .env ]]; then
    ip=${1:?Usage: ./start.sh PUBLIC_IPV4}
    python3 -c 'import ipaddress, sys; ipaddress.IPv4Address(sys.argv[1])' "$ip"
    echo "PUBLIC_IP=$ip" > .env
fi

if ! docker compose version >/dev/null 2>&1; then
    apt-get update
    apt-get install -y docker.io docker-compose-v2 apache2-utils
fi
systemctl enable --now docker

if [[ ! -s .htpasswd ]]; then
    if ! command -v htpasswd >/dev/null; then
        apt-get update
        apt-get install -y apache2-utils
    fi
    htpasswd -cB .htpasswd tinydisco
fi
chown root:101 .htpasswd  # nginx worker group in the Debian image
chmod 640 .htpasswd
install -d -m 700 -o 10001 -g 10001 data
docker compose up -d --wait --wait-timeout 180
