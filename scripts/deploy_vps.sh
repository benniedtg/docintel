#!/usr/bin/env bash
set -euo pipefail
umask 077
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
unset BASH_ENV ENV

die() { printf '%s\n' "$*" >&2; exit 1; }

# The SSH key can invoke only the three exact commands. The Modal override is local to the VPS.
modal_ready=false
if [[ ${SSH_ORIGINAL_COMMAND+x} ]]; then
  [[ $# == 0 ]] || die 'Unexpected forced-command arguments.'
  command=$SSH_ORIGINAL_COMMAND
else
  command=${1:-status}
  if [[ $command == rollback && $# == 2 && $2 == --modal-ready ]]; then
    modal_ready=true
  else
    [[ $# -le 1 ]] || die 'Expected status, apply, or rollback [--modal-ready].'
  fi
fi
case $command in
  status|apply|rollback) ;;
  *) die 'Expected status, apply, or rollback.' ;;
esac

# Installed by the VPS administrator. This file is a trusted shell configuration.
source /etc/docintel/deploy.conf
approved_compose=/etc/docintel/approved-compose.yaml
cd "$INSTALL_DIR"
state_dir=$INSTALL_DIR/.deploy
releases=$state_dir/releases
[[ -f $state_dir/state && -f $INSTALL_DIR/.env && -d $BACKUP_DIR ]] ||
  die 'Initialize the VPS baseline before deployment.'

sha_pattern='^[0-9a-f]{40}$'
parse_pattern='^[0-9a-f]{32}$'
docker_env=(env -i "PATH=$PATH" "HOME=$HOME")
services=(api worker worker-models janitor models web)
temporary=
auth_dir=
backup_tmp=
active_tmp=
cleanup() {
  [[ -z $auth_dir ]] || rm -rf -- "$auth_dir"
  [[ -z $temporary ]] || rm -rf -- "$temporary"
  [[ -z $backup_tmp ]] || rm -f -- "$backup_tmp"
  [[ -z $active_tmp ]] || rm -f -- "$active_tmp"
}
trap cleanup EXIT
trap 'exit 1' HUP INT TERM

# Copy only a bounded envelope. Keep the token in memory until a temporary Docker config is needed.
if [[ $command == apply ]]; then
  for field in expected sha parse gpu backend web modal_ready registry_user; do
    IFS= read -r -n 257 -t 15 "$field" || die 'Incomplete apply header.'
    value=${!field}
    [[ ${#value} -le 256 ]] || die 'Oversize apply header.'
  done
  unset value
  IFS= read -r -n 8193 -t 15 token || die 'Incomplete registry token.'
  [[ ${#token} -le 8192 && $token =~ ^[A-Za-z0-9_.-]{20,}$ ]] || die 'Invalid registry token.'
  [[ $expected =~ $sha_pattern && $sha =~ $sha_pattern && $parse =~ $parse_pattern && $gpu =~ $sha_pattern &&
     $backend =~ ^ghcr\.io/benniedtg/lexer-studio-backend@sha256:[0-9a-f]{64}$ &&
     $web =~ ^ghcr\.io/benniedtg/lexer-studio-web@sha256:[0-9a-f]{64}$ &&
     $modal_ready =~ ^(true|false)$ && $registry_user =~ ^[A-Za-z0-9][A-Za-z0-9-]{0,38}$ ]] || die 'Invalid apply header.'
  temporary=$(mktemp -d "$releases/.incoming.XXXXXXXX")
  timeout 20s head -c 65537 > "$temporary/compose.yaml" || die 'Incomplete Compose payload.'
  bytes=$(wc -c < "$temporary/compose.yaml")
  (( bytes > 0 && bytes <= 65536 )) || die 'Invalid Compose payload size.'
  printf '%s %s %s %s %s\n' "$sha" "$parse" "$gpu" "$backend" "$web" > "$temporary/manifest"
fi

exec 9>"$state_dir/lock"
flock -w 5 9 || die 'Another deployment command holds the VPS lock.'
read -r current previous pending database < "$state_dir/state"
read -r live_sha live_parse live_gpu _ < "$releases/$current/manifest"

if [[ $command == status ]]; then
  pending_sha=-
  if [[ $pending != - ]]; then
    read -r pending_sha _ < "$releases/$pending/manifest"
  fi
  printf '%s %s %s %s\n' "$live_sha" "$live_parse" "$live_gpu" "$pending_sha"
  exit
fi

write_state() {
  printf '%s %s %s %s\n' "$1" "$2" "$3" "$database" > "$state_dir/.state"
  sync -f "$state_dir"
  mv -f -- "$state_dir/.state" "$state_dir/state"
  sync -f "$state_dir"
}

# Release pins take precedence over the two entries in the active .env during staging and rollback.
# A release from before the rename to Lexer Studio has the earlier name in its settings and its Python package.
select_release() {
  release_dir=$releases/$1
  read -r sha parse gpu backend web < "$release_dir/manifest"
  settings=LEXER_STUDIO package=lexer_studio
  if ! grep -q LEXER_STUDIO_BACKEND_IMAGE "$release_dir/compose.yaml"; then
    settings=DOCINTEL package=docintel
  fi
}
dc() {
  timeout "$1" "${docker_env[@]}" "${settings}_BACKEND_IMAGE=$backend" "${settings}_WEB_IMAGE=$web" \
    docker compose --project-name "$COMPOSE_PROJECT_NAME" --project-directory "$INSTALL_DIR" \
    --env-file "$INSTALL_DIR/.env" --file "$release_dir/compose.yaml" "${@:2}"
}
configuration_signature() {
  dc 30s config --format json | python3 -c '
import json
import sys

config = json.load(sys.stdin)
project, backend, web = sys.argv[1:]
services = config["services"]
backend_services = ("api", "worker", "worker-models", "janitor", "models")
expected_images = {**dict.fromkeys(backend_services, backend), "web": web}
assert config["name"] == project and set(services) == {*expected_images, "db"}
assert all(services[name]["image"] == image for name, image in expected_images.items())
print(json.dumps({
    "db": services["db"],
    "volumes": config["volumes"],
    "mounts": {name: service.get("volumes", []) for name, service in services.items()},
    "ports": {name: service.get("ports", []) for name, service in services.items()},
}, sort_keys=True))
' "$COMPOSE_PROJECT_NAME" "$backend" "$web"
}

activate() {
  active_tmp=$(mktemp "$INSTALL_DIR/.env.XXXXXXXX")
  awk '!/^[[:space:]]*(export[[:space:]]+)?(DOCINTEL|LEXER_STUDIO)_(BACKEND|WEB)_IMAGE[[:space:]]*(=|$)/' \
    "$INSTALL_DIR/.env" > "$active_tmp"
  printf '%s_BACKEND_IMAGE=%s\n%s_WEB_IMAGE=%s\n' "$settings" "$backend" "$settings" "$web" >> "$active_tmp"
  mv -f -- "$active_tmp" "$INSTALL_DIR/.env"
  active_tmp=$(mktemp "$INSTALL_DIR/.compose.XXXXXXXX")
  cat "$release_dir/compose.yaml" > "$active_tmp"
  mv -f -- "$active_tmp" "$INSTALL_DIR/compose.yaml"
  active_tmp=
  sync -f "$INSTALL_DIR"
  dc 66m up -d --no-build --no-deps --pull never "${services[@]}" >/dev/null 2>&1 ||
    die 'Compose rollout failed. The release remains pending. Review compatibility and run rollback.'
}

http_ok() {
  [[ $(curl -q --silent --output /dev/null --write-out '%{http_code}' --max-time 5 --noproxy '*' "$@") == 200 ]]
}
smoke() {
  local key service image ids id result backend_id web_id
  smoke_error='Postgres container differs from the recorded database container'
  [[ $(dc 5s ps -q db) == "$database" ]] || return 1
  smoke_error='Studio API key is missing or invalid in the web container'
  key=$(dc 5s exec -T web printenv "${settings}_API_KEY") || return 1
  [[ $key =~ ^dik_[A-Za-z0-9_-]+$ ]] || return 1
  smoke_error='Studio GET / did not return HTTP 200'
  http_ok http://127.0.0.1:3000/ || return 1
  smoke_error='Authenticated API GET /v1/documents did not return HTTP 200'
  printf 'Authorization: Bearer %s\n' "$key" |
    http_ok --header @- 'http://127.0.0.1:8000/v1/documents?limit=1' || return 1
  smoke_error='Studio proxy GET /api/v1/me did not return HTTP 200'
  http_ok http://127.0.0.1:3000/api/v1/me || return 1
  smoke_error='Docker cannot resolve the backend release image'
  backend_id=$(timeout 5s "${docker_env[@]}" docker image inspect --format '{{.Id}}' "$backend") || return 1
  smoke_error='Docker cannot resolve the Studio release image'
  web_id=$(timeout 5s "${docker_env[@]}" docker image inspect --format '{{.Id}}' "$web") || return 1
  for service in "${services[@]}"; do
    image=$backend_id
    [[ $service != web ]] || image=$web_id
    smoke_error="Service $service has no discoverable container"
    ids=$(dc 5s ps -a -q "$service") || return 1
    [[ -n $ids ]] || return 1
    smoke_error="Service $service is not running the recorded image without restarts"
    while read -r id; do
      result=$(timeout 5s "${docker_env[@]}" docker inspect \
        --format '{{.State.Status}} {{.RestartCount}} {{.Image}}' "$id") || return 1
      [[ $result == "running 0 $image" ]] || return 1
    done <<< "$ids"
  done
  smoke_error='Running worker did not report the release parse version'
  result=$(dc 5s exec -T worker python -c \
    "from $package.parse.version import parse_version; print(parse_version())") || return 1
  [[ $result == "$parse" ]]
}
wait_for_smoke() {
  local deadline=$((SECONDS + 90)) healthy=0 smoke_error
  local last_failure='timed out waiting for two consecutive healthy checks'
  while (( SECONDS < deadline )); do
    if smoke >/dev/null 2>&1; then
      healthy=$((healthy + 1))
      (( healthy < 2 )) || return 0
    else
      last_failure=$smoke_error
      healthy=0
    fi
    sleep 3
  done
  die "Smoke checks failed ($last_failure). The release remains pending. Review compatibility and run rollback."
}

if [[ $command == apply ]]; then
  [[ $pending == - ]] || die 'Resolve the pending release with rollback first.'
  [[ $expected == "$live_sha" ]] || die 'The live release changed. Rerun the workflow against the new status.'
  [[ $sha != "$live_sha" ]] || die 'The selected commit is already the last healthy release.'
  if [[ $parse != "$live_parse" || $gpu != "$live_gpu" ]]; then
    [[ $modal_ready == true ]] || die 'Deploy the matching Modal apps and acknowledge the change.'
  fi
  [[ -f $approved_compose && ! -L $approved_compose &&
     $(stat -c '%u %a' -- "$approved_compose") == '0 644' ]] ||
    die 'Install the reviewed Compose file at /etc/docintel/approved-compose.yaml with root ownership and mode 0644.'
  cmp -s -- "$approved_compose" "$temporary/compose.yaml" ||
    die 'Compose differs from the administrator-approved file. Review and install the exact Compose file from the release SHA.'
  attempt=${temporary##*/}
  candidate=release.${attempt##*.}
  mv -T -- "$temporary" "$releases/$candidate"
  temporary=$releases/$candidate
else
  if [[ $pending == - ]]; then
    [[ $previous != - ]] || die 'No previous release is recorded.'
    candidate=$previous
  else
    candidate=$current
    read -r _ live_parse live_gpu _ < "$releases/$pending/manifest"
  fi
fi

select_release "$current"
live_config=$(configuration_signature 2>/dev/null) || die 'Unable to validate the recorded Compose configuration.'
select_release "$candidate"
candidate_config=$(configuration_signature 2>/dev/null) || die 'Unable to validate the target Compose configuration.'
[[ $candidate_config == "$live_config" ]] || die 'Target changes a database, named volume, mount, or port.'
[[ $(dc 10s ps -q db 2>/dev/null) == "$database" ]] || die 'The recorded database container is not running.'
unset live_config candidate_config

if [[ $command == apply ]]; then
  auth_dir=$(mktemp -d /run/lexer-studio-ghcr.XXXXXXXX)
  printf '%s:%s' "$registry_user" "$token" | python3 -c '
import base64
import json
import sys
print(json.dumps({"auths": {"ghcr.io": {"auth": base64.b64encode(sys.stdin.buffer.read()).decode()}}}))
' > "$auth_dir/config.json"
  unset token
  timeout 7m "${docker_env[@]}" docker --config "$auth_dir" pull "$backend" >/dev/null 2>&1 ||
    die 'GHCR pull failed for the backend before rollout. Check package access and disk space.'
  timeout 2m "${docker_env[@]}" docker --config "$auth_dir" pull "$web" >/dev/null 2>&1 ||
    die 'GHCR pull failed for Studio before rollout. Check package access and disk space.'
  rm -rf -- "$auth_dir"
  auth_dir=

  backup_tmp=$(mktemp "$BACKUP_DIR/.pre-$sha.XXXXXXXX")
  if ! dc 4m exec -T db pg_dump --no-password -U docintel -d docintel 2>/dev/null | gzip -c > "$backup_tmp" ||
     (( $(wc -c < "$backup_tmp") <= 20 )) || ! gzip -t "$backup_tmp"; then
    die 'Database backup failed before rollout.'
  fi
  backup_path=$BACKUP_DIR/pre-$sha.sql.gz
  if [[ -e $backup_path || -L $backup_path ]]; then
    backup_path=$BACKUP_DIR/pre-$sha-${candidate#release.}.sql.gz
  fi
  ln -- "$backup_tmp" "$backup_path" || die 'Unable to preserve the new database backup.'
  rm -f -- "$backup_tmp"
  backup_tmp=
  sync -f "$BACKUP_DIR"
  printf 'Database backup saved to %s\n' "$backup_path"
  # Retain the release directory if writing state fails after the rename.
  temporary=
  write_state "$current" "$previous" "$candidate"
  dc 4m run --rm -T --no-deps --pull never api lexer-studio init-db >/dev/null 2>&1 ||
    die 'The candidate API image failed to run lexer-studio init-db. The release remains pending. Review compatibility before rollback.'
else
  if [[ $parse != "$live_parse" || $gpu != "$live_gpu" ]]; then
    [[ $modal_ready == true ]] || die 'Restore compatible Modal apps, then run rollback --modal-ready locally on the VPS.'
  fi
  for image in "$backend" "$web"; do
    timeout 10s "${docker_env[@]}" docker image inspect "$image" >/dev/null 2>&1 ||
      die 'The rollback image is missing locally. Restore it before retrying.'
  done
  if [[ $pending == - ]]; then
    write_state "$current" "$previous" "$candidate"
  fi
fi

activate
wait_for_smoke
if [[ $pending == - ]]; then
  write_state "$candidate" "$current" -
else
  write_state "$current" "$previous" -
fi
printf 'Healthy release %s\n' "$sha"
