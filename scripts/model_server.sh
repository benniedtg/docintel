#!/usr/bin/env bash
# Model server for docintel search (M2a) and answers (M2c), run ON the GPU pod: three vLLM processes, one model each
# (embedding, reranker, VLM), listening on 127.0.0.1 only. docintel reaches them through an SSH tunnel
# (docs/model-server.md), so document text never crosses a public port or the host's HTTP proxy.
#
# Usage (on the pod):
#   MODEL_API_KEY=... bash model_server.sh setup   # once per volume, and again when a model is added: Python env,
#                                                  # vLLM, pinned models
#   MODEL_API_KEY=... bash model_server.sh start   # after each pod start (or the key as stdin's first line)
#   bash model_server.sh status | stop
#   bash model_server.sh hostkey                   # once per volume, for managed mode: prints the line to pin
# In managed mode (docintel models-supervisor) the supervisor copies this script to the volume and runs
# `start --watchdog`: the pod then removes itself when the supervisor's heartbeat stops.
set -euo pipefail

VLLM_VERSION=0.32.0
EMBEDDING_MODEL=Qwen/Qwen3-Embedding-0.6B
EMBEDDING_REVISION=97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3
RERANKER_MODEL=Qwen/Qwen3-Reranker-0.6B
RERANKER_REVISION=e61197ed45024b0ed8a2d74b80b4d909f1255473
VLM_MODEL=Qwen/Qwen3.5-4B
VLM_REVISION=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
# vLLM's score template for the original Qwen3-Reranker, from the same release as the server.
TEMPLATE_URL="https://raw.githubusercontent.com/vllm-project/vllm/v${VLLM_VERSION}/examples/pooling/score/template/qwen3_reranker.jinja"

ROOT=/workspace/docintel-models  # the pod's volume: kept while the pod is stopped
# The Python environment runs from the container disk. The volume is a network filesystem that is slow on many small
# files: importing vLLM from it took a model about 4 minutes before its engine started, against 22 s from the
# container disk (docs/model-server.md, Measured). The volume keeps the environment as one file, which it reads fast,
# and `start` unpacks it.
VENV=/opt/docintel-venv
VENV_TAR="$ROOT/venv.tar"
OLD_VENV="$ROOT/venv"  # where setup put the environment before 2026-11-18: used until setup runs again
export HF_HOME="$ROOT/hf"
export VLLM_CACHE_ROOT="$ROOT/vllm-cache"  # compiled kernels: the next pod reuses them
# The CUDA driver's and Triton's own kernel caches, on the volume too: with them on the container disk, every new
# pod on an RTX PRO 4000 Blackwell spent 92-144 s per model capturing CUDA graphs; with them here, 3-4 s.
export CUDA_CACHE_PATH="$ROOT/cuda-cache" CUDA_CACHE_MAXSIZE=4294967296 TRITON_CACHE_DIR="$ROOT/triton-cache"
export HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
LOGS="$ROOT/logs"
PIDS=/tmp/docintel-models  # container-local: a pod restart clears it, so a stale pid never names another process
# Pod-side ports, off the ones RunPod templates proxy publicly (nginx forwards :8001 to :8000, and 3000, 7860, 8080,
# 9090). The tunnel maps them to 8001, 8002 and 8003 on your machine.
EMBEDDING_PORT=18001
RERANKER_PORT=18002
VLM_PORT=18003
HOST_KEY="$ROOT/ssh/ssh_host_ed25519_key"  # docintel/gpu/runpod.py installs it at boot, before the template's /start.sh
HEARTBEAT="$PIDS/heartbeat"  # the supervisor touches it every minute while it keeps the pod
RUNPOD_API=https://api.runpod.io/v2  # as in docintel/gpu/runpod.py
IDLE_S="${IDLE_S:-420}"  # no heartbeat for this long: the watchdog removes the pod (the supervisor waits 300)

wait_up() {  # port, name: until /health answers, or fail if the process died
  until curl -fs -o /dev/null "http://127.0.0.1:$1/health"; do
    kill -0 "$(cat "$PIDS/$2.pid")" 2>/dev/null || { tail -n 30 "$LOGS/$2.log"; echo "$2 failed to start" >&2; exit 1; }
    sleep 2
  done
}

unpack() {  # the environment from the volume to the container disk; a half-unpacked copy is never used
  local s=$SECONDS
  rm -rf "$VENV.part" && mkdir -p "$VENV.part"
  tar -C "$VENV.part" -xf "$VENV_TAR"
  mv "$VENV.part/$(basename "$VENV")" "$VENV" && rmdir "$VENV.part"
  echo "environment unpacked in $((SECONDS - s)) s"
}

case "${1:-}" in
setup)
  mkdir -p "$ROOT" "$LOGS"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
  rm -rf "$OLD_VENV"  # first: the volume has no room for both
  if [ ! -x "$VENV/bin/python" ]; then  # kept when setup runs again to add a model
    if [ -f "$VENV_TAR" ]; then unpack; else uv venv --python 3.12 "$VENV"; fi
  fi
  uv pip install --python "$VENV/bin/python" "vllm==$VLLM_VERSION"
  # Bytecode in the tar: uv installs none, so every new pod would compile vLLM's and torch's Python on first import.
  "$VENV/bin/python" -m compileall -q -j 0 "$VENV/lib" >/dev/null || true  # a few package files never compile; unused
  "$VENV/bin/hf" download "$EMBEDDING_MODEL" --revision "$EMBEDDING_REVISION"
  "$VENV/bin/hf" download "$RERANKER_MODEL" --revision "$RERANKER_REVISION"
  "$VENV/bin/hf" download "$VLM_MODEL" --revision "$VLM_REVISION"
  curl -fsSL "$TEMPLATE_URL" -o "$ROOT/qwen3_reranker.jinja"
  # The volume's quota has no room for two copies: the old one goes first. If writing fails, run setup again.
  rm -f "$VENV_TAR.part" "$VENV_TAR"
  tar -C "$(dirname "$VENV")" -cf "$VENV_TAR.part" "$(basename "$VENV")"
  mv "$VENV_TAR.part" "$VENV_TAR"
  echo "setup done: vLLM $VLLM_VERSION, models in $HF_HOME, the environment in $VENV_TAR"
  ;;
start)
  [ -n "${MODEL_API_KEY:-}" ] || read -r MODEL_API_KEY || true  # stdin keeps it off the command line
  : "${MODEL_API_KEY:?set MODEL_API_KEY (the same value as DOCINTEL_MODEL_API_KEY)}"
  export HF_HUB_OFFLINE=1  # serve exactly what setup downloaded
  cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\)\..*/\1/p')
  [ "${cuda:-0}" -ge 13 ] || { echo "this host's driver supports CUDA ${cuda:-?}; vLLM $VLLM_VERSION needs 13" >&2; exit 1; }
  if [ ! -x "$VENV/bin/python" ]; then
    if [ -f "$VENV_TAR" ]; then
      unpack
    elif [ -x "$OLD_VENV/bin/python" ]; then
      VENV=$OLD_VENV
      echo "the environment is still on the volume: run setup once to make starts faster"
    else
      echo "no environment: run setup first" >&2
      exit 1
    fi
  fi
  mkdir -p "$PIDS"
  if [ "${2:-}" = --watchdog ]; then
    touch "$HEARTBEAT"
    nohup bash "$0" watchdog >>"$LOGS/watchdog.log" 2>&1 &
  fi
  common=(--host 127.0.0.1 --runner pooling --api-key "$MODEL_API_KEY" --disable-uvicorn-access-log
          --gpu-memory-utilization 0.2 --max-model-len 8192)
  nohup "$VENV/bin/vllm" serve "$EMBEDDING_MODEL" --revision "$EMBEDDING_REVISION" --port "$EMBEDDING_PORT" "${common[@]}" \
    >"$LOGS/embedding.log" 2>&1 &
  echo $! >"$PIDS/embedding.pid"
  wait_up "$EMBEDDING_PORT" embedding  # it claims its GPU memory before the second server measures what is free
  nohup "$VENV/bin/vllm" serve "$RERANKER_MODEL" --revision "$RERANKER_REVISION" --port "$RERANKER_PORT" "${common[@]}" \
    --hf-overrides '{"architectures":["Qwen3ForSequenceClassification"],"classifier_from_token":["no","yes"],"is_original_qwen3_reranker":true}' \
    --chat-template "$ROOT/qwen3_reranker.jinja" \
    >"$LOGS/reranker.log" 2>&1 &
  echo $! >"$PIDS/reranker.pid"
  wait_up "$RERANKER_PORT" reranker
  # The VLM last, with half the GPU: vLLM sizes its cache from the memory the two pooling servers left. Thinking is
  # off server-wide; one image per prompt, no video. At the default 256 sequences, profiling copies the linear-
  # attention state of a 256-sequence batch and runs out of memory in half of 24 GB; 16 covers the 8 concurrent
  # requests of the handwriting pass. FlashInfer's sampler would compile its kernel at warmup, and the pod has no
  # compiler on PATH: vLLM's own sampler instead.
  VLLM_USE_FLASHINFER_SAMPLER=0 nohup "$VENV/bin/vllm" serve "$VLM_MODEL" --revision "$VLM_REVISION" --port "$VLM_PORT" \
    --host 127.0.0.1 --api-key "$MODEL_API_KEY" --disable-uvicorn-access-log \
    --gpu-memory-utilization 0.5 --max-model-len 8192 --max-num-seqs 16 \
    --limit-mm-per-prompt '{"image": 1, "video": 0}' \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    >"$LOGS/vlm.log" 2>&1 &
  echo $! >"$PIDS/vlm.pid"
  wait_up "$VLM_PORT" vlm
  echo "serving on 127.0.0.1: embedding :$EMBEDDING_PORT, reranker :$RERANKER_PORT, VLM :$VLM_PORT"
  ;;
status)
  for port in "$EMBEDDING_PORT" "$RERANKER_PORT" "$VLM_PORT"; do
    curl -fs -o /dev/null "http://127.0.0.1:$port/health" && echo "$port up" || echo "$port down"
  done
  ;;
stop)
  for name in embedding reranker vlm; do
    [ -f "$PIDS/$name.pid" ] && kill "$(cat "$PIDS/$name.pid")" 2>/dev/null && rm "$PIDS/$name.pid" || true
  done
  ;;
hostkey)
  # The SSH host key every managed pod presents, kept on the volume. Pin the printed line on your machine (in
  # ~/.config/docintel/pod_known_hosts); the supervisor then refuses any pod with another key.
  mkdir -p "$(dirname "$HOST_KEY")"
  [ -f "$HOST_KEY" ] || ssh-keygen -q -t ed25519 -N "" -C docintel-model-pod -f "$HOST_KEY"
  chmod 600 "$HOST_KEY"
  echo "docintel-model-pod $(cut -d' ' -f1,2 "$HOST_KEY.pub")"
  ;;
watchdog)
  # Started by `start --watchdog`. When the heartbeat goes stale (the supervisor was killed, the machine slept or
  # lost its network), stop the servers and delete this pod with its own pod-scoped RunPod key. That key may read
  # and delete its own pod through the REST API, but runpodctl can't use it: `runpodctl config` fails with
  # "Unauthorized" (docs/model-server.md, Measured).
  pod_env() { tr '\0' '\n' </proc/1/environ | sed -n "s/^$1=//p"; }  # the pod's variables: not in an SSH session
  while sleep 30; do
    age=$(( $(date +%s) - $(stat -c %Y "$HEARTBEAT" 2>/dev/null || echo 0) ))
    [ "$age" -gt "$IDLE_S" ] || continue
    echo "$(date -u +%FT%TZ) no heartbeat for ${age}s: stopping the servers and removing this pod"
    bash "$0" stop
    for _ in 1 2 3 4 5; do  # the pod bills until it is gone: try again on a failure
      printf 'Authorization: Bearer %s\n' "$(pod_env RUNPOD_API_KEY)" |  # a header from stdin keeps the key off argv
        curl -sS -f -o /dev/null -w "DELETE %{http_code}\n" -X DELETE -H @- \
          "$RUNPOD_API/pods/$(pod_env RUNPOD_POD_ID)" && exit
      sleep 30
    done
    exit 1
  done
  ;;
*)
  echo "usage: $0 setup|start|status|stop|hostkey" >&2
  exit 2
  ;;
esac
