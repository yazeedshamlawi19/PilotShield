#!/usr/bin/env bash
# Switch the attack: ./attack.sh pilot_spoof 0     ./attack.sh none
set -euo pipefail
cd "$(dirname "$0")"
docker compose exec eve python lab/eve.py set "${1:-none}" "${2:-0}"
