#!/usr/bin/env bash
# Update the server to a branch or commit, and go back to the old version if it does not come up.
#
#   deploy/update.sh [ref]    default: main
#
# GitHub Actions runs this over SSH with a key that can run nothing else.
set -euo pipefail

ROOT=/mnt/block-volume/mechbase
REF=${1:-main}
exec 9>"$ROOT/deploy.lock"
flock 9
cd "$ROOT/repo"

# Joined with && because `set -e` is off inside an `if`, and a half-installed version must fail.
install_version() {
  git reset -q --hard "$1" &&
    "$HOME/.local/bin/uv" pip install -q -p "$ROOT/venv" -e . &&
    sudo install -m 644 deploy/mechbase-qdrant.service deploy/mechbase-api.service \
      /etc/systemd/system/ &&
    sudo systemctl daemon-reload &&
    sudo systemctl enable -q --now mechbase-qdrant.service &&
    sudo systemctl enable -q mechbase-api.service &&
    sudo systemctl restart mechbase-api.service
}

healthy() {
  for _ in $(seq 1 30); do
    if curl -fsS -o /dev/null http://127.0.0.1:8642/health; then return 0; fi
    sleep 1
  done
  sudo journalctl -u mechbase-api.service -n 60 --no-pager
  return 1
}

previous=$(git rev-parse HEAD)
git fetch -q origin "$REF"
target=$(git rev-parse FETCH_HEAD)
if install_version "$target" && healthy; then
  echo "running $(git log -1 --format='%h %s')"
  exit 0
fi
echo "$target did not come up; going back to $previous" >&2
install_version "$previous" && healthy
exit 1
