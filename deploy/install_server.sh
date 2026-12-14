#!/usr/bin/env bash
# Install the always-on pieces on the home server (Ubuntu, run from the repo root):
#   bash deploy/install_server.sh
# - systemd service for the MCP server (HTTP on :8765, restarts on failure and on boot)
# - systemd service for the /ask REST API (:8766) used by the TOMDUM voice agent
# - cron: daily notice scrape 07:00, weekly law-library scrape Sunday 06:00
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"
USER_NAME="$(id -un)"
PORT="${MCP_PORT:-8765}"

sudo tee /etc/systemd/system/kmc-mcp.service >/dev/null <<UNIT
[Unit]
Description=KMC notices + law knowledge MCP server
After=network-online.target docker.service
Wants=network-online.target

[Service]
User=${USER_NAME}
WorkingDirectory=${REPO}
ExecStart=${REPO}/.venv/bin/python -m kmc_rag.mcp_server --http --host 0.0.0.0 --port ${PORT}
Restart=always
RestartSec=10
# keep the 4 GB box healthy: the ONNX query model needs ~1 GB
MemoryMax=1800M
Nice=5

[Install]
WantedBy=multi-user.target
UNIT

# Short-answer REST API for the TOMDUM voice agent (GET /ask), read-only, LAN only
ASK_PORT="${ASK_PORT:-8766}"
sudo tee /etc/systemd/system/kmc-ask.service >/dev/null <<UNIT
[Unit]
Description=KMC business-rule answers REST API (read-only, LAN only)
After=network-online.target docker.service
Wants=network-online.target

[Service]
User=${USER_NAME}
WorkingDirectory=${REPO}
ExecStart=${REPO}/.venv/bin/python -m kmc_rag.ask_api --host 0.0.0.0 --port ${ASK_PORT}
Restart=always
RestartSec=10
# its own copy of the ONNX query model (~1 GB), next to the MCP server's
MemoryMax=1500M
Nice=5

[Install]
WantedBy=multi-user.target
UNIT

sudo systemctl daemon-reload
sudo systemctl enable --now kmc-mcp.service kmc-ask.service
sudo ufw allow from 192.168.0.0/24 to any port "${PORT}" proto tcp || true
sudo ufw allow from 192.168.0.0/24 to any port "${ASK_PORT}" proto tcp || true

mkdir -p data/logs
( crontab -l 2>/dev/null | grep -v 'kmc_rag.cli' ;
  echo "0 7 * * * cd ${REPO} && .venv/bin/python -m kmc_rag.cli run --scrape-only >> data/logs/cron.log 2>&1"
  echo "0 6 * * 0 cd ${REPO} && .venv/bin/python -m kmc_rag.cli law scrape >> data/logs/cron.log 2>&1"
) | crontab -

systemctl --no-pager status kmc-mcp.service | head -5
systemctl --no-pager status kmc-ask.service | head -5
echo "MCP endpoint: http://$(hostname -I | awk '{print $1}'):${PORT}/mcp"
echo "Ask API:      http://$(hostname -I | awk '{print $1}'):${ASK_PORT}/docs"
