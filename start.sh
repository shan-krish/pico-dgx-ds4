#!/bin/bash
# Launch Pico v2 (spark-max) on 4x NVIDIA DGX Spark.
# Reads .env (copied from .env.example) and fleet.conf (copied from fleet.conf.example).
#
# Usage:
#   ./start.sh                    # Uses PROFILE from .env (default: max-speed)
#   PROFILE=lossless ./start.sh   # Override to strictly lossless mode
#   PICO_EXTRA="--setenv ..." ./start.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SRC="$ROOT/ds41f-4xgx10-switchless"

[ -f "$ROOT/.env" ] && source "$ROOT/.env"

PROFILE="${PROFILE:-max-speed}"
MODEL_VARIANT="${MODEL_VARIANT:-official}"
MODEL_NAME="${MODEL_NAME:-DeepSeek-V4.1-Flash-1017}"
LISTEN_ADDR="${LISTEN_ADDR:-127.0.0.1 0.0.0.0}"
LISTEN_PORT="${LISTEN_PORT:-8888}"
API_KEY_FILE="${API_KEY_FILE:-$HOME/api-key}"
DATA_DIR="${DATA_DIR:-$HOME/dsgb10}"
FLEET_CONF="${FLEET_CONF:-$ROOT/fleet.conf}"
USE_HAIRPIN="${USE_HAIRPIN:-1}"
DRAFT_WEIGHTS_TEMPLATE="${DRAFT_WEIGHTS_TEMPLATE:-}"
CF_MLP_FILE="${CF_MLP_FILE:-$HOME/cfmlp_wave3.bin}"
CF_MLP_LOSSLESS_FILE="${CF_MLP_LOSSLESS_FILE:-$HOME/cfmlp_cml.bin}"
MAX_CTX="${MAX_CTX:-1048576}"
SLOTS="${SLOTS:-126}"
BIG_SLOTS="${BIG_SLOTS:-1}"
WIDE_ROWS="${WIDE_ROWS:-640}"
ENABLE_VISION="${ENABLE_VISION:-0}"
VISION_PORT="${VISION_PORT:-18950}"
VISION_WEIGHTS="${VISION_WEIGHTS:-}"
ABLIT_DIR="${ABLIT_DIR:-}"
ABLIT_MODEL_NAME="${ABLIT_MODEL_NAME:-}"

TOKENIZER="$DATA_DIR/ckpt-official/tokenizer.json"
[ "$MODEL_VARIANT" = "abliterated" ] && [ -f "$DATA_DIR/ckpt-ablit/tokenizer.json" ] && TOKENIZER="$DATA_DIR/ckpt-ablit/tokenizer.json"

export FLEET="$FLEET_CONF"
test -f "$FLEET" || { echo "ERROR: Missing $FLEET (copy fleet.conf.example -> fleet.conf)"; exit 1; }
test -x "$SRC/engine/build/server/dsgb10_rank" || { echo "ERROR: Missing dsgb10_rank (run ./build.sh)"; exit 1; }
test -x "$SRC/frontend/target/release/dsfront" || { echo "ERROR: Missing dsfront (run ./build.sh)"; exit 1; }
test -f "$DATA_DIR/weights/rank0.dsw" || { echo "ERROR: Missing rank0.dsw (run ./prepare-weights.sh)"; exit 1; }
test -f "$DATA_DIR/engram/engram_hashmap.bin" || { echo "ERROR: Missing engram_hashmap.bin (run ./prepare-weights.sh)"; exit 1; }
test -f "$TOKENIZER" || { echo "ERROR: Missing tokenizer at $TOKENIZER"; exit 1; }
test -s "$API_KEY_FILE" || { echo "ERROR: Missing API key at $API_KEY_FILE"; exit 1; }

# Common lossless core flags
ARGS=(
  "--max-ctx" "$MAX_CTX" "--slots" "$SLOTS" "--big-slots" "$BIG_SLOTS"
  "--setenv" "DSGB10_BUDGET=1" "--setenv" "DSGB10_DRAFT1=6" "--setenv" "DSGB10_WIDE=$WIDE_ROWS"
  "--setenv" "DSGB10_BATCH_PREFILL=1024,4" "--setenv" "DSGB10_BATCH_PREFILL_WAIT_MS=6,5,35"
  "--draft-head4" "--draft-markov8" "--setenv" "DSGB10_HEAD4_C1=1"
  "--setenv" "DSGB10_CF_ALPHA=1.0" "--setenv" "DSGB10_CERT=1"
  "--setenv" "DSGB10_WIDE_SH=1" "--setenv" "DSGB10_WIDE_AR=2"
  "--setenv" "DSGB10_PF_TUNE=${PICO_PF_TUNE:-hc,small,down}"
  "--setenv" "DSGB10_PF_DP=1" "--setenv" "DSGB10_PF_SH=1"
  "--setenv" "DSGB10_PF_RSB=16,8,8"
  "--setenv" "DSGB10_DRAFT_MAX=7"
  "--setenv" "DSGB10_REUSE_EXACT=1" "--setenv" "DSGB10_HEADG=2" "--setenv" "DSGB10_HEAD_GEMM=1"
  "--setenv" "DSGB10_WIDE_PIPE=4" "--setenv" "DSGB10_WIDE_ATTN_PIPE=2" "--setenv" "DSGB10_WIDE_PIPE_BLOCKS=12"
  "--setenv" "DSGB10_GSAMPLE=1" "--setenv" "DSGB10_GCOUPLE=0.8"
  "--setenv" "DSGB10_GATE_SEP=1"
  "--setenv" "DSGB10_DRAFT_FP4=111"
  "--setenv" "DSGB10_COPY=1" "--setenv" "DSGB10_COPY_ROWS=64" "--setenv" "DSGB10_COPY_SHARED=0"
  "--setenv" "DSGB10_COPY_ENTER=32" "--setenv" "DSGB10_COPY_SW=1" "--setenv" "DSGB10_COPY_DELTA=1"
  "--setenv" "DSGB10_EXACT_SOLO=136" "--setenv" "DSGB10_NORM_EXACT=1" "--setenv" "DSGB10_WIDE_EXACT=95"
  "--setenv" "DSGB10_WIDE_EXACT_MT=2"
  "--setenv" "DSGB10_END_EARLY=1"
)

# Optional lossless external self-distilled drafter
if [ -n "$DRAFT_WEIGHTS_TEMPLATE" ]; then
  ARGS+=("--draft-weights" "$DRAFT_WEIGHTS_TEMPLATE")
fi

# Native vision tower (in-engine ViT + aligner): prompts may hold images
if [ -n "$VISION_WEIGHTS" ]; then
  ARGS+=("--vision" "$VISION_WEIGHTS")
fi

# Dual-variant serving: the runtime rank-1 abliteration artifact (stock + abliterated from one checkpoint)
if [ -n "$ABLIT_DIR" ]; then
  ARGS+=("--ablit" "$ABLIT_DIR")
fi

# Optional lossless ConnectX-7 hardware ASIC hairpin
if [ "$USE_HAIRPIN" = "1" ]; then
  ARGS+=("--setenv" "DSGB10_RING_DIRECT=3" "--setenv" "DSGB10_RING_RSBAL=1")
fi

case "$PROFILE" in
  max-speed)
    test -f "$CF_MLP_FILE" || { echo "ERROR: Missing $CF_MLP_FILE"; exit 1; }
    ARGS+=(
      "--setenv" "DSGB10_CF_MLP=$CF_MLP_FILE"
      "--setenv" "DSGB10_WIDE_FP4=15"
      "--setenv" "DSGB10_WIDE_THRESH=0.12"
      "--setenv" "DSGB10_WIDE_COST=24,2.2,70,0.24"
      "--setenv" "DSGB10_L2PF=d:d0=30,da=25,db=35,dh=25/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=60,w2=30,w3=15,w3i=30,w4=35"
      "--setenv" "DSGB10_PF_ATTN32=3"
      "--setenv" "DSGB10_PF_WOA_FP8=1"
      "--setenv" "DSGB10_PF_DENSE_FP4=12"
      "--setenv" "DSGB10_PF_MOE_FP4=1"
      "--setenv" "DSGB10_PF_MHC_PARTS=1"
      "--setenv" "DSGB10_PF_MHC_R=16"
      "--setenv" "DSGB10_PF_MOE_AT=10"
      "--setenv" "DSGB10_PF_MOE_AT_BF16=1"
      "--setenv" "DSGB10_PF_MOE_BF16RS=1"
      "--setenv" "DSGB10_DEC_FP4=15"
      "--setenv" "DSGB10_DEC_FP4_SKIP=2"
      "--setenv" "DSGB10_DEC_GATE=1"
      "--setenv" "DSGB10_DRAFT_DYN=3"
      "--setenv" "DSGB10_RELAX_P=0.005"
      "--setenv" "DSGB10_RELAX_THRESH=0.05"
      "--setenv" "DSGB10_RELAX_MAXT=0.25"
      "--setenv" "DSGB10_RELAX_TGAP=1.8"
      "--setenv" "DSGB10_RELAX_NOREP=2048"
      "--setenv" "DSGB10_THINK_EXACT=1"
      "--setenv" "DSGB10_MOE_PRUNE=0.14,4,1.0,1,0"
      "--setenv" "DSGB10_OEA=1,24,9"
      "--setenv" "DSGB10_MOE_PRUNE_WIDE=0.0,2,1"
    )
    ;;
  lossless)
    test -f "$CF_MLP_LOSSLESS_FILE" || { echo "ERROR: Missing $CF_MLP_LOSSLESS_FILE"; exit 1; }
    ARGS+=(
      "--setenv" "DSGB10_CF_MLP=$CF_MLP_LOSSLESS_FILE"
      "--setenv" "DSGB10_WIDE_COST=24,2.2,57,1.1"
      "--setenv" "DSGB10_L2PF=d:d0=50,da=40,db=60,dh=35/c2:plan=wqa+wqb+woa+wob+gate+sh13+sh2,u1=wob,u2=wob,u3=wob,u4=sh2,w1=110,w2=50,w3=20,w3i=40,w4=60"
      "--setenv" "DSGB10_PF_ATTN32=1"
      "--setenv" "DSGB10_PF_MOE_AT=0"
      "--setenv" "DSGB10_DRAFT_DYN=5"
      "--setenv" "DSGB10_WIDE_BF16RS=0"
    )
    ;;
  *)
    echo "ERROR: Unknown PROFILE='$PROFILE' (expected: max-speed | lossless)"
    exit 2
    ;;
esac

if [ "$ENABLE_VISION" = "1" ]; then
  "$ROOT/vision-enc.sh" || echo "WARNING: vision sidecar failed to start; text serving continues."
fi

export DSGB10_PROD=1
export DSGB10_ADDR="$LISTEN_ADDR"
export DSGB10_PORT="$LISTEN_PORT"
export DSGB10_KEY_FILE="$API_KEY_FILE"
export DSGB10_ENGINE_ARGS="${ARGS[*]} ${PICO_EXTRA:-}"
export DSGB10_FRONT_ARGS="--tokenizer $TOKENIZER --model-name $MODEL_NAME --encoding 1017 --prediction --max-image-rows-in-flight 40000"
[ -n "$ABLIT_DIR" ] && [ -n "$ABLIT_MODEL_NAME" ] && DSGB10_FRONT_ARGS="$DSGB10_FRONT_ARGS --ablit-model-name $ABLIT_MODEL_NAME"
# Native tower: accept image parts without the sidecar (the engine gets --vision above).
[ -n "$VISION_WEIGHTS" ] && DSGB10_FRONT_ARGS="$DSGB10_FRONT_ARGS --vision"
[ "$ENABLE_VISION" = "1" ] && DSGB10_FRONT_ARGS="$DSGB10_FRONT_ARGS --vision-addr 127.0.0.1:$VISION_PORT"

echo "Starting Pico v2 (spark-max) | profile=$PROFILE | hairpin=$USE_HAIRPIN | port=$LISTEN_PORT"
cd "$SRC"
exec engine/server/service.sh start
