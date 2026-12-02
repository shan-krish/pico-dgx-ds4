#!/bin/bash
# Migrate dgx1 from the current pico-vision service to the spark-max-dual branch, with rollback.
#
#   bash tools/migrate-sparkmax.sh --check     # read-only: paths, binaries, weights, fleet, old health
#   bash tools/migrate-sparkmax.sh --apply     # stop old, build new, start new, validate, rollback on failure
#   bash tools/migrate-sparkmax.sh --rollback  # stop new, start the untouched old service
#
# The new service uses its own DSGB10_HOME (~/dsgb10/service-sparkmax). The old service's
# ~/dsgb10/service (binaries, run/settings, logs) is never modified, so rollback is:
# stop the new service, start the old one. The ring is exclusive; the old service is stopped
# for the whole apply. Nothing here converts weights; the current ~/rankfiles are reused.
set -euo pipefail

# The build.sh environment: non-interactive ssh does not put CUDA or cargo on PATH.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$HOME/.cargo/bin:$CUDA_HOME/bin:$PATH"

OLD_TREE="${OLD_TREE:-$HOME/pico-vision}"
OLD_HOME="${OLD_HOME:-$HOME/dsgb10/service}"
OLD_FLEET="${OLD_FLEET:-$HOME/pico-ds4/ds41f-4xgx10-switchless/fleet/spark-ds4-ring.conf}"
NEW_TREE="${NEW_TREE:-$HOME/pico-sparkmax}"
NEW_HOME="${NEW_HOME:-$HOME/dsgb10/service-sparkmax}"
NEW_FLEET="${NEW_FLEET:-$NEW_TREE/ds41f-4xgx10-switchless/fleet/spark-ds4-ring.conf}"
KEY="${KEY:-$HOME/dsgb10-data/dev-api-key}"
PORT="${PORT:-8888}"
RANKFILES="${RANKFILES:-$HOME/rankfiles}"
MODELS="${MODELS:-$HOME/models}"
VISION_WEIGHTS="${VISION_WEIGHTS:-$RANKFILES/vision.safetensors}"
ABLIT_DIR="${ABLIT_DIR:-$MODELS/ablit-dual}"
ABLIT_MODEL_NAME="${ABLIT_MODEL_NAME:-DeepSeek-v4.1-Flash-Abliterated}"
MODEL_NAME="${MODEL_NAME:-DeepSeek-v4.1-Flash}"
TOKENIZER_SRC="${TOKENIZER_SRC:-$MODELS/DeepSeek-V4.1-Flash-1017/tokenizer.json}"
DATA_DIR="${DATA_DIR:-$HOME/dsgb10}"
SLOTS="${SLOTS:-4}"
BIG_SLOTS="${BIG_SLOTS:-0}"
WIDE_ROWS="${WIDE_ROWS:-64}"
MAX_CTX="${MAX_CTX:-1048576}"
MIN_AVAIL_GIB="${MIN_AVAIL_GIB:-95}"
TS="$(date +%Y%m%d-%H%M%S)"
LOG="${LOG:-$HOME/migrate-sparkmax-$TS.log}"
OLD_SH="$OLD_TREE/ds41f-4xgx10-switchless/engine/server/service.sh"
NEW_SH="$NEW_TREE/ds41f-4xgx10-switchless/engine/server/service.sh"
ROLLED_BACK=0

say() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }
die() { say "ERROR: $*"; exit 1; }

[ -f "$OLD_FLEET" ] || OLD_FLEET="$OLD_TREE/ds41f-4xgx10-switchless/fleet/spark-ds4-ring.conf"
[ -f "$NEW_FLEET" ] || NEW_FLEET="$NEW_TREE/ds41f-4xgx10-switchless/fleet/spark-ds4-ring.conf"

health() { curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null || true; }
api() {
  local path="$1"; shift
  curl -s -m "${CURL_MAX:-60}" -H "Authorization: Bearer $(cat "$KEY")" "$@" "http://127.0.0.1:$PORT$path"
}
wait_health() {
  local i
  for i in $(seq 1 90); do
    [ "$(health)" = 200 ] && return 0
    sleep 2
  done
  return 1
}
old_start() {
  [ -f "$OLD_HOME/run/settings" ] || { say "old settings missing: $OLD_HOME/run/settings"; return 1; }
  # shellcheck disable=SC1090
  source "$OLD_HOME/run/settings"
  export DSGB10_ADDR="$ADDR" DSGB10_PORT="$PORT" DSGB10_KEY_FILE="$KEY"
  export DSGB10_PROD=1  # port 8888 is refused by service.sh without it
  export DSGB10_ENGINE_ARGS="$EARGS" DSGB10_FRONT_ARGS="$FARGS"
  export DSGB10_BIN="$BIN" DSGB10_FRONT_BIN="$FBIN"
  export MIN_AVAIL_GIB="$MIN_AVAIL_GIB" DSGB10_YIELD_IDLE_S="$YIELD_IDLE_S"
  export DSGB10_HOLD_S="$HOLD_S" DSGB10_KEEP_GIB="$KEEP_GIB"
  ( cd "$OLD_TREE" && DSGB10_HOME="$OLD_HOME" FLEET="$OLD_FLEET" "$OLD_SH" start )
}
old_stop() { ( cd "$OLD_TREE" && DSGB10_HOME="$OLD_HOME" FLEET="$OLD_FLEET" "$OLD_SH" stop ) || true; }
new_stop() { ( cd "$NEW_TREE" && DSGB10_HOME="$NEW_HOME" FLEET="$NEW_FLEET" "$NEW_SH" stop ) || true; }
new_env() {
  export DSGB10_HOME="$NEW_HOME" FLEET_CONF="$NEW_FLEET" FLEET="$NEW_FLEET"
  export PROFILE=lossless MODEL_VARIANT=official MODEL_NAME
  export LISTEN_ADDR="127.0.0.1 10.10.1.230 10.10.30.20" LISTEN_PORT="$PORT"
  export API_KEY_FILE="$KEY" DATA_DIR
  export USE_HAIRPIN=0 ENABLE_VISION=0
  export VISION_WEIGHTS ABLIT_DIR ABLIT_MODEL_NAME
  export MAX_CTX SLOTS BIG_SLOTS WIDE_ROWS MIN_AVAIL_GIB
  export CF_MLP_FILE="$HOME/cfmlp_wave3.bin"
  export CF_MLP_LOSSLESS_FILE="$HOME/cfmlp_cml.bin"
  export DRAFT_WEIGHTS_TEMPLATE=""
}

check_links() {
  local f
  for f in "$RANKFILES/rank0.dsw" "$RANKFILES/engram-l1-r0of4.bin" "$RANKFILES/engram-l14-r0of4.bin" \
           "$RANKFILES/engram_hashmap.bin" "$VISION_WEIGHTS" "$ABLIT_DIR/ablit.bin" "$TOKENIZER_SRC" "$KEY"; do
    [ -e "$f" ] || { say "missing: $f"; return 1; }
  done
  [ -x "$OLD_SH" ] || { say "missing old service.sh: $OLD_SH"; return 1; }
  [ -f "$OLD_HOME/run/settings" ] || { say "missing old settings: $OLD_HOME/run/settings"; return 1; }
  [ -f "$OLD_FLEET" ] || { say "missing old fleet: $OLD_FLEET"; return 1; }
  [ -x "$NEW_TREE/start.sh" ] || { say "missing new tree/start.sh: $NEW_TREE/start.sh"; return 1; }
  [ -x "$NEW_SH" ] || { say "missing new service.sh: $NEW_SH"; return 1; }
  [ -f "$NEW_TREE/cfmlp_wave3.bin" ] || { say "missing $NEW_TREE/cfmlp_wave3.bin"; return 1; }
  [ -f "$NEW_TREE/ds41f-4xgx10-switchless/tools/stack4/cfmlp_cml.bin" ] || { say "missing cfmlp_cml.bin"; return 1; }
  [ -f "$NEW_FLEET" ] || { say "missing new fleet: $NEW_FLEET"; return 1; }
  bash -n "$NEW_TREE/start.sh" || return 1
  local need=0
  [ -x "$NEW_TREE/ds41f-4xgx10-switchless/engine/build/server/dsgb10_rank" ] || need=1
  [ -x "$NEW_TREE/ds41f-4xgx10-switchless/frontend/target/release/dsfront" ] || need=1
  if [ "$need" = 1 ]; then
    command -v nvcc >/dev/null || { say "new binaries missing and nvcc not found"; return 1; }
    command -v cmake >/dev/null || { say "new binaries missing and cmake not found"; return 1; }
    command -v cargo >/dev/null || { say "new binaries missing and cargo not found"; return 1; }
    say "new binaries missing: --apply will build (downtime)"
  else
    say "new binaries present"
  fi
  local free_kb
  free_kb=$(df -Pk "$HOME" | awk 'NR==2{print $4}')
  [ "${free_kb:-0}" -ge $((20 * 1024 * 1024)) ] || { say "less than 20 GiB free under $HOME"; return 1; }
}

prepare_links() {
  mkdir -p "$DATA_DIR/weights" "$DATA_DIR/engram" "$DATA_DIR/ckpt-official"
  ln -sfn "$RANKFILES/rank0.dsw" "$DATA_DIR/weights/rank0.dsw"
  ln -sfn "$RANKFILES/engram-l1-r0of4.bin" "$DATA_DIR/engram/engram-l1-r0of4.bin"
  ln -sfn "$RANKFILES/engram-l14-r0of4.bin" "$DATA_DIR/engram/engram-l14-r0of4.bin"
  ln -sfn "$RANKFILES/engram_hashmap.bin" "$DATA_DIR/engram/engram_hashmap.bin"
  ln -sfn "$TOKENIZER_SRC" "$DATA_DIR/ckpt-official/tokenizer.json"
}

prepare_gates() {
  # The CF_MLP gate is loaded by every rank; the new tree exists only on rank 0.
  cp -f "$NEW_TREE/cfmlp_wave3.bin" "$HOME/cfmlp_wave3.bin"
  cp -f "$NEW_TREE/ds41f-4xgx10-switchless/tools/stack4/cfmlp_cml.bin" "$HOME/cfmlp_cml.bin"
  # shellcheck disable=SC1090
  source "$NEW_FLEET"
  local target
  for target in "$RANK1_SSH" "$RANK2_SSH" "$RANK3_SSH"; do
    scp -q "$HOME/cfmlp_wave3.bin" "$HOME/cfmlp_cml.bin" "$target:~/"
  done
}

validate() {
  local code body
  code=$(health); [ "$code" = 200 ] || { say "health $code"; return 1; }
  body=$(api /v1/models)
  printf '%s' "$body" | grep -q "\"$MODEL_NAME\"" || { say "models: missing $MODEL_NAME"; return 1; }
  printf '%s' "$body" | grep -q "\"$ABLIT_MODEL_NAME\"" || { say "models: missing $ABLIT_MODEL_NAME"; return 1; }
  body=$(api /v1/chat/completions -H 'content-type: application/json' \
    -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply OK\"}],\"max_tokens\":8,\"temperature\":0}")
  printf '%s' "$body" | grep -q '"choices"' || { say "stock chat failed: $(printf '%s' "$body" | head -c 800)"; return 1; }
  body=$(api /v1/chat/completions -H 'content-type: application/json' \
    -d "{\"model\":\"$ABLIT_MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply OK\"}],\"max_tokens\":8,\"temperature\":0}")
  printf '%s' "$body" | grep -q '"choices"' || { say "ablit chat failed (model=$ABLIT_MODEL_NAME): $(printf '%s' "$body" | head -c 800)"; return 1; }
  local img='data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl2nK0AAAAASUVORK5CYII='
  body=$(api /v1/chat/completions -H 'content-type: application/json' \
    -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"What is in this image?\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"$img\"}}]}],\"max_tokens\":8,\"temperature\":0}")
  printf '%s' "$body" | grep -q '"choices"' || { say "image chat failed: $(printf '%s' "$body" | head -c 800)"; return 1; }
  say "new service validates: health, models, stock, ablit, image"
}

rollback() {
  local rc=$?
  trap - ERR INT TERM
  [ "$ROLLED_BACK" = 1 ] && exit "$rc"
  ROLLED_BACK=1
  say "ROLLBACK: stopping new service"
  new_stop
  say "ROLLBACK: starting old service"
  if old_start && wait_health; then
    say "ROLLBACK OK: old recipe is serving on $PORT"
  else
    say "CRITICAL: old service did not come back; old binaries/settings are intact under $OLD_HOME"
  fi
  exit 1
}

apply() {
  check_links || exit 1
  [ "$(health)" = 200 ] || die "old service is not serving before the migration"
  say "log: $LOG"
  exec > >(tee -a "$LOG") 2>&1
  trap rollback ERR INT TERM
  say "stopping old service"
  old_stop
  local i
  for i in $(seq 1 60); do
    [ "$(health)" != 200 ] && break
    sleep 2
  done
  say "building new tree"
  ( cd "$NEW_TREE" && ./build.sh )
  say "preparing data links"
  prepare_links
  say "copying CF_MLP gates to all ranks"
  prepare_gates
  say "starting new service"
  ( cd "$NEW_TREE" && new_env && ./start.sh )
  say "validating new service"
  validate
  trap - ERR INT TERM
  say "MIGRATION OK: spark-max-dual is serving on $PORT"
  say "rollback if needed: bash $NEW_TREE/tools/migrate-sparkmax.sh --rollback"
}

case "${1:-}" in
  --check)
    check_links
    [ "$(health)" = 200 ] && say "old service: serving" || say "old service: NOT serving"
    say "check OK (no changes made)"
    ;;
  --apply) apply ;;
  --rollback)
    new_stop
    old_start && wait_health && say "ROLLBACK OK: old recipe is serving on $PORT" || die "old service did not come back"
    ;;
  --help|-h|"")
    sed -n '2,16p' "$0"
    ;;
  *) die "unknown argument: $1 (use --check, --apply, --rollback)" ;;
esac
