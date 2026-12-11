#!/usr/bin/env bash
# One command: make a fresh secret pilot key if there is none, build, start.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -s secrets/pilot.key ]; then
  mkdir -p secrets
  openssl rand -hex 16 > secrets/pilot.key
  chmod 644 secrets/pilot.key     # read by the unprivileged container user
  chmod 700 secrets
  echo "new pilot key created"
fi
mkdir -p ../Results && chmod 777 ../Results
docker compose up -d --build
echo "dashboard: http://localhost:8080"
