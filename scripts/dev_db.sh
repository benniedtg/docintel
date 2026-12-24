#!/usr/bin/env bash
# Local Postgres cluster for development: data in ./.pgdata, port 5433.
# Usage: scripts/dev_db.sh [start|stop]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PGDATA="$ROOT/.pgdata"
PORT="${LEXER_STUDIO_PG_PORT:-5433}"
# Postgres on macOS refuses to start without a valid locale in the environment.
export LC_ALL="${LC_ALL:-en_US.UTF-8}"

if [ "${1:-start}" = "stop" ]; then
  pg_ctl -D "$PGDATA" stop -m fast
  exit 0
fi

if [ ! -f "$PGDATA/PG_VERSION" ]; then
  initdb -D "$PGDATA" -U postgres --auth=trust --encoding=UTF8 >/dev/null
fi

if ! pg_ctl -D "$PGDATA" status >/dev/null 2>&1; then
  pg_ctl -D "$PGDATA" -l "$PGDATA/server.log" -o "-p $PORT -k $PGDATA -c listen_addresses=localhost" -w start >/dev/null
fi

for db in docintel docintel_test docintel_eval; do
  if ! psql -h localhost -p "$PORT" -U postgres -tAc "SELECT 1 FROM pg_database WHERE datname='$db'" | grep -q 1; then
    createdb -h localhost -p "$PORT" -U postgres "$db"
  fi
done

echo "Postgres ready: postgresql://postgres@localhost:$PORT/docintel"
