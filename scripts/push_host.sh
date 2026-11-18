#!/usr/bin/env bash
# Copy the working tree to the worker host: every file git tracks or would track (untracked but not ignored), so
# no .env, storage, .venv, node_modules or reports. Usage: scripts/push_host.sh <ssh-host> [remote dir]
set -euo pipefail
host=${1:?usage: scripts/push_host.sh <ssh-host> [remote dir, default docintel]}
dir=${2:-docintel}
cd "$(dirname "$0")/.."
git ls-files -z --cached --others --exclude-standard \
  | rsync -az --from0 --files-from=- --ignore-missing-args ./ "$host:$dir/"
echo "pushed to $host:$dir"
