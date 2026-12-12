#!/usr/bin/env bash
# MiniCPM5-15B-A2.5B × ik_llama.cpp 一鍵部署（本機 CPU 雙插槽最佳化）
#
#   ./oneclick.sh            # 全部：clone/打patch/編譯 → 模型轉出 → 啟動 server
#   ./oneclick.sh build      # 只做 clone + patch + 編譯
#   ./oneclick.sh model      # 只做模型（有現成 GGUF 就複製，否則 BF16 + imatrix 轉出）
#   ./oneclick.sh serve      # 只啟動 server
#   ./oneclick.sh test       # 送一個測試請求
#   ./oneclick.sh bench      # 跑 llama-bench 驗證速度
#   ./oneclick.sh stop       # 停止 server
#
# 可用環境變數覆蓋：REPO_DIR PORT CTX UBATCH THREADS CPUSET JOBS MODEL_DIR PREBUILT_GGUF
# MFlashKV 檔案後端：MFLASHKV_FILE=1（建置預設）、KV_FILE=/path/to/kv-prefix（執行期選用）
# KV_SSD=1：每次 ubatch 後 flush+evict page cache，強制 KV 讀寫真的走 SSD（很慢）
set -euo pipefail

PKG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$PKG_DIR/ik_llama.cpp}"
REPO_URL="${REPO_URL:-https://github.com/ikawrakow/ik_llama.cpp.git}"
COMMIT="${COMMIT:-40d4ad0}"
PATCH_FILE="$PKG_DIR/ikllama-minicpm5-cpu-opt-20261211.patch"
MFLASHKV_PATCH_FILE="$PKG_DIR/ikllama-mflashkv-file-20261212.patch"
MFLASHKV_FILE="${MFLASHKV_FILE:-1}"
MFLASHKV_DIR="${MFLASHKV_DIR:-$PKG_DIR/MFlashKV}"
MFLASHKV_REPO_URL="${MFLASHKV_REPO_URL:-https://github.com/MiniMax-AI/MFlashKV.git}"
MFLASHKV_COMMIT="${MFLASHKV_COMMIT:-bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8}"
KV_FILE="${KV_FILE:-}"
KV_SSD="${KV_SSD:-0}"

MODEL_DIR="${MODEL_DIR:-$PKG_DIR/models}"
MODEL_NAME="MiniCPM5-15B-A2.5B-IQ4_KS_R16-IMX"
MODEL_FILE="$MODEL_DIR/$MODEL_NAME.gguf"
# 可選：已有轉好的 GGUF 時指定路徑，直接複製、跳過下載與量化
PREBUILT_GGUF="${PREBUILT_GGUF:-}"
BF16_FILE="$MODEL_DIR/MiniCPM5-15B-A2.5B-BF16.gguf"
IMATRIX_OUT="$MODEL_DIR/imatrix-mcp5.gguf"
HF_BASE="https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main"

PORT="${PORT:-8080}"
CTX="${CTX:-16384}"
UBATCH="${UBATCH:-4096}"
THREADS="${THREADS:-40}"
CPUSET="${CPUSET:-0-39}"
JOBS="${JOBS:-60}"
LOG_DIR="$PKG_DIR/logs"

case "$MFLASHKV_FILE" in
  0|1) ;;
  *) echo "ERROR: MFLASHKV_FILE must be 0 or 1"; exit 1 ;;
esac
case "$KV_SSD" in
  0|1) ;;
  *) echo "ERROR: KV_SSD must be 0 or 1"; exit 1 ;;
esac

say() { printf '\n=== %s ===\n' "$*"; }

step_repo() {
  say "1/4 repo + patches"
  [ -f "$PATCH_FILE" ] || { echo "ERROR: patch not found: $PATCH_FILE"; echo "請一併拷貝 patch 檔（不要只拷 oneclick.sh）"; exit 1; }
  if [ ! -d "$REPO_DIR/.git" ]; then
    git clone "$REPO_URL" "$REPO_DIR"
  fi
  cd "$REPO_DIR"
  if [ -n "$COMMIT" ]; then git checkout -q "$COMMIT" 2>/dev/null || true; fi
  if git apply --check "$PATCH_FILE" 2>/dev/null; then
    git apply "$PATCH_FILE"
    echo "patch applied"
  elif git apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
    echo "patch already applied, skip"
  else
    echo "WARNING: patch does not apply cleanly (tree modified?); continuing"
  fi
  if [ "$MFLASHKV_FILE" = 1 ]; then
    [ -f "$MFLASHKV_PATCH_FILE" ] || { echo "ERROR: patch not found: $MFLASHKV_PATCH_FILE"; exit 1; }
    if git apply --check "$MFLASHKV_PATCH_FILE" 2>/dev/null; then
      git apply "$MFLASHKV_PATCH_FILE"
      echo "MFlashKV file-backend patch applied"
    elif git apply --reverse --check "$MFLASHKV_PATCH_FILE" 2>/dev/null; then
      echo "MFlashKV file-backend patch already applied, skip"
    else
      echo "ERROR: MFlashKV file-backend patch does not apply cleanly"
      exit 1
    fi
    if [ ! -d "$MFLASHKV_DIR/.git" ]; then
      git clone "$MFLASHKV_REPO_URL" "$MFLASHKV_DIR"
    fi
    git -C "$MFLASHKV_DIR" checkout -q "$MFLASHKV_COMMIT"
    [ -f "$MFLASHKV_DIR/include/mflashkv/batch.hpp" ] || {
      echo "ERROR: MFlashKV header not found in $MFLASHKV_DIR"; exit 1;
    }
  fi
}

step_build() {
  say "2/4 build"
  cd "$REPO_DIR"
  local mflashkv_cmake=OFF
  local targets=(llama-server llama-cli llama-bench llama-quantize llama-perplexity llama-imatrix)
  if [ "$MFLASHKV_FILE" = 1 ]; then
    mflashkv_cmake=ON
    targets+=(test-mflashkv-file)
  fi
  cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_NATIVE=ON -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON \
    -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_MFLASHKV_FILE="$mflashkv_cmake" -DMFLASHKV_DIR="$MFLASHKV_DIR"
  cmake --build build --config Release -j "$JOBS" --target "${targets[@]}"
  if [ "$MFLASHKV_FILE" = 1 ]; then
    ctest --test-dir build -R '^test-mflashkv-file$' --output-on-failure
  fi
}

# 從 wikitext-2 小語料現場計算 imatrix（不上傳任何大檔/黑箱檔）
compute_imatrix() {
  say "compute imatrix from scratch"
  local data_dir="$PKG_DIR/data"
  mkdir -p "$data_dir"
  local zip="$data_dir/wikitext-2-raw-v1.zip"
  if [ ! -f "$zip" ]; then
    curl -fsSL -o "$zip" "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
  fi
  python3 - "$zip" "$data_dir" <<'PY'
import zipfile, sys
zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])
PY
  local raw
  raw=$(find "$data_dir" -name wiki.test.raw | head -1)
  [ -n "$raw" ] || { echo "corpus not found"; exit 1; }
  head -c 400000 "$raw" > "$data_dir/imatrix-corpus.txt"
  cd "$REPO_DIR"
  ./build/bin/llama-imatrix -m "$BF16_FILE" -f "$data_dir/imatrix-corpus.txt" \
    -o "$IMATRIX_OUT" -c 512 -t "$THREADS" -fa 1 --chunks 100
}

step_model() {
  say "3/4 model"
  mkdir -p "$MODEL_DIR"
  if [ -f "$MODEL_FILE" ]; then
    echo "model ready: $MODEL_FILE"
    return
  fi
  if [ -n "$PREBUILT_GGUF" ] && [ -f "$PREBUILT_GGUF" ]; then
    echo "use prebuilt: $PREBUILT_GGUF"
    cp "$PREBUILT_GGUF" "$MODEL_FILE"
    return
  fi
  if [ ! -f "$BF16_FILE" ]; then
    echo "download BF16 (~30GB) ..."
    env -u HF_TOKEN curl -fL -C - --retry 5 --retry-delay 5 \
      -o "$BF16_FILE" "$HF_BASE/MiniCPM5-15B-A2.5B-BF16.gguf"
  fi
  if [ ! -f "$IMATRIX_OUT" ]; then
    compute_imatrix
  fi
  cd "$REPO_DIR"
  ./build/bin/llama-quantize --imatrix "$IMATRIX_OUT" \
    "$BF16_FILE" "$MODEL_FILE" IQ4_KS_R16 "$THREADS"
  echo "quantized: $MODEL_FILE"
}

step_serve() {
  say "4/4 serve"
  mkdir -p "$LOG_DIR"
  if [ -f "$LOG_DIR/server.pid" ] && kill -0 "$(cat "$LOG_DIR/server.pid")" 2>/dev/null; then
    echo "already running: pid $(cat "$LOG_DIR/server.pid")"
    return
  fi
  cd "$REPO_DIR"
  local kv_file_env=()
  if [ -n "$KV_FILE" ]; then
    [ "$MFLASHKV_FILE" = 1 ] || { echo "ERROR: KV_FILE requires MFLASHKV_FILE=1 at build time"; exit 1; }
    mkdir -p "$(dirname "$KV_FILE")"
    kv_file_env=("LLAMA_KV_FILE=$KV_FILE")
    if [ "$KV_SSD" = 1 ]; then
      kv_file_env+=("LLAMA_KV_FILE_SSD=1")
    fi
  elif [ "$KV_SSD" = 1 ]; then
    echo "ERROR: KV_SSD=1 requires KV_FILE"; exit 1
  fi
  env GGML_NUMA_INTERLEAVE=1 GGML_TINY_REPLICA=1 "${kv_file_env[@]}" \
  taskset -c "$CPUSET" ./build/bin/llama-server \
    -m "$MODEL_FILE" -t "$THREADS" -ub "$UBATCH" -c "$CTX" -fa 1 --no-mmap \
    -ctk q8_0 -ctv q8_0 --jinja --port "$PORT" \
    > "$LOG_DIR/server.log" 2>&1 &
  echo $! > "$LOG_DIR/server.pid"
  echo "pid $(cat "$LOG_DIR/server.pid"), log $LOG_DIR/server.log"
  for _ in $(seq 1 90); do
    if curl -sf -o /dev/null "http://127.0.0.1:$PORT/health"; then
      echo "READY: http://127.0.0.1:$PORT  (OpenAI-compatible /v1)"
      return
    fi
    sleep 2
  done
  echo "not ready yet, check $LOG_DIR/server.log"
}

step_test() {
  say "test request"
  curl -s --max-time 180 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"m","messages":[{"role":"user","content":"用一句話介紹巴黎"}],"max_tokens":48}' \
  | python3 -c 'import json,sys
d=json.load(sys.stdin); m=d["choices"][0]["message"]; t=d.get("timings",{})
print("reasoning:", (m.get("reasoning_content") or "")[:200])
print("content:", (m.get("content") or "")[:200])
print("pp t/s %.1f, tg t/s %.1f" % (t.get("prompt_per_second",0), t.get("predicted_per_second",0)))'
}

step_bench() {
  say "bench"
  cd "$REPO_DIR"
  local kv_file_env=()
  if [ -n "$KV_FILE" ]; then
    [ "$MFLASHKV_FILE" = 1 ] || { echo "ERROR: KV_FILE requires MFLASHKV_FILE=1 at build time"; exit 1; }
    mkdir -p "$(dirname "$KV_FILE")"
    kv_file_env=("LLAMA_KV_FILE=$KV_FILE")
    if [ "$KV_SSD" = 1 ]; then
      kv_file_env+=("LLAMA_KV_FILE_SSD=1")
    fi
  elif [ "$KV_SSD" = 1 ]; then
    echo "ERROR: KV_SSD=1 requires KV_FILE"; exit 1
  fi
  env GGML_NUMA_INTERLEAVE=1 GGML_TINY_REPLICA=1 "${kv_file_env[@]}" \
  taskset -c "$CPUSET" ./build/bin/llama-bench \
    -m "$MODEL_FILE" -fa 1 -mmp 0 -t "$THREADS" -ub "$UBATCH" \
    -ctk q8_0 -ctv q8_0 -p 512,2048 -n 128 -r 3
}

step_stop() {
  say "stop"
  if [ -f "$LOG_DIR/server.pid" ]; then
    kill "$(cat "$LOG_DIR/server.pid")" 2>/dev/null || true
    rm -f "$LOG_DIR/server.pid"
    echo "stopped"
  else
    echo "no pid file"
  fi
}

cmd="${1:-all}"
case "$cmd" in
  all)    step_repo; step_build; step_model; step_serve; step_test ;;
  repo)   step_repo ;;
  build)  step_repo; step_build ;;
  model)  step_model ;;
  serve)  step_serve ;;
  test)   step_test ;;
  bench)  step_bench ;;
  stop)   step_stop ;;
  *)      echo "usage: $0 [all|repo|build|model|serve|test|bench|stop]"; exit 1 ;;
esac
