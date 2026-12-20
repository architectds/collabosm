#!/usr/bin/env bash
# vLLM adapter for baidu/Unlimited-SVG (sourced by bootstrap.sh / serve.sh on the Colab VM).
set -uo pipefail

VLLM_DIR=${VLLM_DIR:-/content/vllm-unlimited-svg}
VLLM_VERSION=${VLLM_VERSION:-0.33.0}
VLLM_TORCH_VERSION=${VLLM_TORCH_VERSION:-2.14.0}
VLLM_CUDNN_VERSION=${VLLM_CUDNN_VERSION:-9.24.0.43}
VLLM_IMAGE_SIZE=${VLLM_IMAGE_SIZE:-2048}
VLLM_CROP_MODE=${VLLM_CROP_MODE:-0}
VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN:-8192}
VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-16}
VLLM_GPU_MEM_UTIL=${VLLM_GPU_MEM_UTIL:-0.45}
VLLM_KV_MEM_BYTES=${VLLM_KV_MEM_BYTES:-}
VLLM_ASYNC_SCHED=${VLLM_ASYNC_SCHED:-1}
VLLM_CUDAGRAPH_SIZES=${VLLM_CUDAGRAPH_SIZES:-[1,2,4,8,12,16]}
VLLM_QUANTIZATION=${VLLM_QUANTIZATION:-}
VLLM_SPEC_NGRAM=${VLLM_SPEC_NGRAM:-0}
VLLM_MIN_VRAM_GIB=${VLLM_MIN_VRAM_GIB:-20}
VLLM_PY=$VLLM_DIR/.venv/bin/python
VLLM_BIN=$VLLM_DIR/.venv/bin/vllm

vllm_svg_fail() { say "!! vLLM-SVG: $*"; return 1; }

vllm_svg_preflight() {
  local mib total
  command -v nvidia-smi >/dev/null || { vllm_svg_fail "nvidia-smi not found"; return 1; }
  mib=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '[:space:]')
  [[ "$mib" =~ ^[0-9]+$ ]] || { vllm_svg_fail "GPU unavailable"; return 1; }
  total=$((mib / 1024))
  (( total >= VLLM_MIN_VRAM_GIB )) || { vllm_svg_fail "GPU has ${total} GiB; need ${VLLM_MIN_VRAM_GIB} GiB"; return 1; }
}

vllm_svg_patch_ocr() {
  "$VLLM_PY" - "$VLLM_IMAGE_SIZE" "$VLLM_CROP_MODE" <<'PY'
import re, sys, sysconfig
from pathlib import Path

img_size = int(sys.argv[1])
crop_mode = sys.argv[2] in ("1", "true", "True")
path = Path(sysconfig.get_path("purelib")) / "vllm/transformers_utils/processors/deepseek_ocr.py"
if not path.exists():
    raise SystemExit(f"missing {path}")
source = path.read_text(encoding="utf-8")
for name, value in {"BASE_SIZE": img_size, "IMAGE_SIZE": img_size, "CROP_MODE": crop_mode}.items():
    source, count = re.subn(rf"^{name} = .+$", f"{name} = {value}", source, flags=re.M)
    if count != 1:
        raise SystemExit(f"cannot patch {name} in {path} (matches={count})")
tmp = path.with_suffix(".py.tmp")
tmp.write_text(source, encoding="utf-8")
tmp.replace(path)
print(f"patched {path}: BASE_SIZE={img_size} IMAGE_SIZE={img_size} CROP_MODE={crop_mode}")
PY
}

vllm_svg_install() {
  status "stage=runtime"
  mkdir -p "$VLLM_DIR" "$MODEL_DIR"
  vllm_svg_preflight || return 1

  # Ensure uv is available for fast wheel installs (~45s vs ~4min with pip).
  local uv_bin
  uv_bin=$(command -v uv 2>/dev/null || ls "$HOME/.local/bin/uv" /usr/local/bin/uv 2>/dev/null | head -1 || true)
  if [[ -z "$uv_bin" ]]; then
    say "installing uv"
    curl -fsSL https://astral.sh/uv/install.sh | sh >/dev/null 2>&1 || true
    uv_bin=$(command -v uv 2>/dev/null || ls "$HOME/.local/bin/uv" /root/.local/bin/uv 2>/dev/null | head -1 || true)
  fi

  local want_rt="vllm==${VLLM_VERSION}|torch==${VLLM_TORCH_VERSION}|cudnn==${VLLM_CUDNN_VERSION}"
  if [[ -x "$VLLM_BIN" ]] && [[ "$(cat "$VLLM_DIR/.runtime-stamp" 2>/dev/null || true)" == "$want_rt" ]]; then
    say "vLLM runtime already present: $want_rt"
  else
    say "installing isolated vLLM runtime ($want_rt)"
    local t0
    t0=$(date +%s)
    rm -rf "$VLLM_DIR/.venv"
    if [[ -n "$uv_bin" ]]; then
      "$uv_bin" venv --python 3.12 "$VLLM_DIR/.venv" || { vllm_svg_fail "uv venv failed"; return 1; }
      "$uv_bin" pip install --python "$VLLM_PY" \
        "vllm==${VLLM_VERSION}" \
        "torch==${VLLM_TORCH_VERSION}" \
        "nvidia-cudnn-cu13==${VLLM_CUDNN_VERSION}" \
        "pillow" "huggingface_hub" "hf_transfer" \
        || { vllm_svg_fail "uv pip install failed"; return 1; }
    else
      python3 -m venv "$VLLM_DIR/.venv" || { vllm_svg_fail "venv failed"; return 1; }
      "$VLLM_PY" -m pip install --no-cache-dir -q \
        "vllm==${VLLM_VERSION}" \
        "torch==${VLLM_TORCH_VERSION}" \
        "nvidia-cudnn-cu13==${VLLM_CUDNN_VERSION}" \
        "pillow" "huggingface_hub" "hf_transfer" \
        || { vllm_svg_fail "pip install failed"; return 1; }
    fi
    echo "$want_rt" > "$VLLM_DIR/.runtime-stamp"
    say "vLLM runtime installed in $(( $(date +%s) - t0 ))s"
  fi

  vllm_svg_patch_ocr || { vllm_svg_fail "deepseek_ocr.py patch failed"; return 1; }

  status "stage=weights"
  local want="$MODEL_REPO@$MODEL_REVISION"
  if [[ -f "$MODEL_DIR/config.json" ]] && [[ "$(cat "$MODEL_DIR/.collabosm-revision" 2>/dev/null || true)" == "$want" ]]; then
    say "weights already present: $want in $MODEL_DIR"
  else
    say "downloading $want -> $MODEL_DIR"
    local t0
    t0=$(date +%s)
    HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_XET=${HF_HUB_DISABLE_XET:-0} "$VLLM_PY" - <<'PY' || { vllm_svg_fail "weight download failed"; return 1; }
import os
from huggingface_hub import snapshot_download
p = snapshot_download(
    repo_id=os.environ["MODEL_REPO"],
    revision=os.environ["MODEL_REVISION"],
    local_dir=os.environ["MODEL_DIR"],
    max_workers=8,
)
print("snapshot at", p)
PY
    [[ -f "$MODEL_DIR/config.json" ]] && echo "$want" > "$MODEL_DIR/.collabosm-revision"
    say "weights downloaded in $(( $(date +%s) - t0 ))s"
  fi
  [[ -f "$MODEL_DIR/config.json" ]] || { vllm_svg_fail "config.json missing in $MODEL_DIR"; return 1; }
}

vllm_svg_start() {
  [[ -n "${KEY:-}" ]] || { vllm_svg_fail "API key not initialized"; return 1; }
  [[ -x "$VLLM_BIN" ]] || { vllm_svg_fail "vllm binary missing at $VLLM_BIN"; return 1; }
  # Re-apply patch in case VLLM_IMAGE_SIZE / VLLM_CROP_MODE was overridden at launch time.
  vllm_svg_patch_ocr || return 1

  local cudnn_lib
  cudnn_lib=$("$VLLM_PY" -c 'import sysconfig, pathlib; p = pathlib.Path(sysconfig.get_path("purelib")) / "nvidia/cudnn/lib"; print(p if p.exists() else "")' 2>/dev/null || true)
  if [[ -n "$cudnn_lib" ]]; then
    export LD_LIBRARY_PATH="${cudnn_lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export VLLM_USE_V2_MODEL_RUNNER=0
  export VLLM_USE_FLASHINFER_SAMPLER=0
  export VLLM_ENABLE_V1_MULTIPROCESSING=0
  export TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1

  local extra=()
  if [[ -n "${VLLM_QUANTIZATION:-}" ]]; then
    extra+=(--quantization "$VLLM_QUANTIZATION")
  fi
  if [[ -n "${VLLM_KV_MEM_BYTES:-}" ]]; then
    extra+=(--kv-cache-memory-bytes "$VLLM_KV_MEM_BYTES")
  else
    extra+=(--gpu-memory-utilization "$VLLM_GPU_MEM_UTIL")
  fi
  if [[ "${VLLM_ASYNC_SCHED:-0}" == "1" ]]; then
    extra+=(--async-scheduling)
  fi
  if [[ "${VLLM_SPEC_NGRAM:-0}" != "0" ]]; then
    extra+=(--speculative-config "{\"method\":\"ngram\",\"num_speculative_tokens\":${VLLM_SPEC_NGRAM},\"prompt_lookup_max\":5}")
  fi

  say "starting vLLM serve on loopback :$PORT (model=$MODEL_ID img=${VLLM_IMAGE_SIZE} len=${VLLM_MAX_MODEL_LEN} seqs=${VLLM_MAX_NUM_SEQS} kv_bytes=${VLLM_KV_MEM_BYTES:-auto} mem=${VLLM_GPU_MEM_UTIL} async=${VLLM_ASYNC_SCHED} quant=${VLLM_QUANTIZATION:-bf16} ngram=${VLLM_SPEC_NGRAM})"
  nohup "$VLLM_BIN" serve "$MODEL_DIR" \
    --served-model-name "$MODEL_ID" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --api-key "$KEY" \
    --trust-remote-code \
    --no-enable-prefix-caching \
    --mm-processor-cache-gb 0 \
    --limit-mm-per-prompt '{"image":1}' \
    --max-model-len "$VLLM_MAX_MODEL_LEN" \
    --max-num-seqs "$VLLM_MAX_NUM_SEQS" \
    --compilation-config "{\"cudagraph_mode\":\"FULL_DECODE_ONLY\",\"cudagraph_capture_sizes\":${VLLM_CUDAGRAPH_SIZES}}" \
    "${extra[@]}" \
    > "$LOG" 2>&1 &
  VLLM_PROC='vllm serve'
}
