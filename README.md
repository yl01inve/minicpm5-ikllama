# MiniCPM5-15B-A2.5B × ik_llama.cpp — CPU 雙插槽一鍵包

在雙插槽 CPU 機器上一鍵完成：建置 ik_llama.cpp → 套用本機最佳化 patch → 下載 BF16 → 現場計算 imatrix → 量化出 `IQ4_KS_R16` → 啟動 OpenAI 相容的 `llama-server`。

**本 repo 只有小文字檔**：沒有 GGUF、沒有 imatrix、沒有任何二進位大檔。所有模型與產物都由腳本從上游來源現場產生，並被 `.gitignore` 排除。

---

## 所在系統（調校與數據的基準機）

| 項目 | 內容 |
|---|---|
| CPU | 2× Intel Sapphire Rapids 級（2 socket × 20 實體核 × 2 HT = 80 threads） |
| 指令集 | AVX512F / AVX512_VBMI / AVX512_VNNI / AVX512_BF16、AMX |
| NUMA | node0: CPU `0-19,40-59`；node1: `20-39,60-79` |
| 記憶體 | 約 251 GiB、無 GPU（純 CPU 推理） |
| 儲存 | 4× Intel SSDPE2KX020T8 1.8TB NVMe SSD（共約 7.2 TB；工作區在 `nvme2n1p1`、ext4、1.2 TB 已用／約 611 GiB 可用，65%） |
| 頻率政策 | `powersave` governor（HWP EPP=performance），max 3.3 GHz |
| 特殊限制 | 容器禁用 mbind/numactl 記憶體策略 → 以 first-touch 交錯繞過 |

> 換機器時請對應調整 `CPUSET` / `THREADS` / `UBATCH`（見下方環境變數）。

## 模型

| 產出 | 規格 |
|---|---|
| `MiniCPM5-15B-A2.5B-IQ4_KS_R16-IMX.gguf` | 4.25 bpw、7.59 GiB、28 層 MoE（160 專家取 16 + 1 共享）、ctx 524288 |

- 來源：HF `openbmb/MiniCPM5-15B-A2.5B-GGUF` 的 **BF16** 權重
- 量化：`llama-quantize --imatrix` + **現場計算的 imatrix**（wikitext-2 前 400KB、100 chunks）
- 品質：PPL **10.2523**（wikitext-2 test、ctx512），對照 Q4_K_M 9.9653、BF16 9.8793

## 建置方法

### 一鍵
```bash
./oneclick.sh          # clone → patch → 編譯 → BF16 下載 → imatrix → 量化 → 啟動 → 測試
./oneclick.sh stop     # 停止 server
./oneclick.sh bench    # 速度驗證
```
子命令：`repo` / `build` / `model` / `serve` / `test` / `bench` / `stop`。

### 手動（等同 oneclick.sh 的步驟）
```bash
# 1) 原始碼 + patches
git clone https://github.com/ikawrakow/ik_llama.cpp.git
git clone https://github.com/MiniMax-AI/MFlashKV.git
(cd MFlashKV && git checkout bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8)
cd ik_llama.cpp && git checkout 40d4ad0
git apply ../ikllama-minicpm5-cpu-opt-20261211.patch
git apply ../ikllama-mflashkv-file-20261212.patch

# 2) 編譯（MFlashKV file backend 不需要 CUDA；LLAMA_MFLASHKV_FILE=OFF 可關閉）
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DGGML_AVX512=ON -DGGML_AVX512_VBMI=ON \
  -DGGML_AVX512_VNNI=ON -DGGML_AVX512_BF16=ON -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=ON \
  -DLLAMA_MFLASHKV_FILE=ON -DMFLASHKV_DIR="$PWD/../MFlashKV"
cmake --build build --config Release -j 60 \
  --target llama-server llama-cli llama-bench llama-quantize llama-perplexity llama-imatrix test-mflashkv-file
ctest --test-dir build -R '^test-mflashkv-file$' --output-on-failure

# 3) 模型：BF16（~30GB）→ imatrix（~5 分鐘）→ 量化（~1–2 分鐘）
curl -L -C - -o BF16.gguf "https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-BF16.gguf"
curl -fsSL -o wikitext.zip "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip"
python3 -c "import zipfile;zipfile.ZipFile('wikitext.zip').extractall('data')"
head -c 400000 data/wikitext-2-raw/wiki.test.raw > data/imatrix-corpus.txt
./build/bin/llama-imatrix -m BF16.gguf -f data/imatrix-corpus.txt \
  -o imatrix.gguf -c 512 -t 40 -fa 1 --chunks 100
./build/bin/llama-quantize --imatrix imatrix.gguf \
  BF16.gguf MiniCPM5-15B-A2.5B-IQ4_KS_R16-IMX.gguf IQ4_KS_R16 40

# 4) 啟動
GGML_NUMA_INTERLEAVE=1 GGML_TINY_REPLICA=1 \
taskset -c 0-39 ./build/bin/llama-server \
  -m MiniCPM5-15B-A2.5B-IQ4_KS_R16-IMX.gguf \
  -t 40 -ub 4096 -c 16384 -fa 1 --no-mmap \
  -ctk q8_0 -ctv q8_0 --jinja --port 8080
```

### 原 CPU patch 內容（針對本機，2 檔 +260 行）
1. **tiny-op 排程**（預設開，`GGML_TINY_REPLICA=0` 關閉）：小 op 由第 0 執行緒單獨執行、連續小 op 不 barrier → ADD −85%、RMS −59%、ROPE −55%
2. **`GGML_NUMA_INTERLEAVE=1`**：以 node-pinned 執行緒 2MB 交錯 first-touch，讓權重頁交錯落在兩個 NUMA node（繞過被禁的 mbind）→ decode +8~10%
3. 選配：`GGML_HUGEPAGE=1`（MADV_HUGEPAGE）、`GGML_PROFILE=1`（per-node 計時分析）

### MFlashKV 適配：一般檔案-backed KV（選配）

第二個 patch `ikllama-mflashkv-file-20261212.patch` 引入 MFlashKV 的 4 KiB block 佈局，但**不使用 block device**。純 CPU KV buffer 可改由一般檔案的共享 `mmap` 承載，attention、K/V 量化型別與 cell 管理完全不變。預設模式由 OS page cache 處理 I/O；若檔案在 RAM 內，就會是 cache 命中，不是純 SSD I/O。

```bash
# oneclick 預設編入支援，但必須指定 KV_FILE 才會在執行期啟用
KV_FILE="$PWD/data/kv/minicpm5" CTX=32768 ./oneclick.sh serve
KV_FILE="$PWD/data/kv/bench" ./oneclick.sh bench

# 強制真的走 SSD：每個 ubatch 後 flush + evict page cache（很慢）
KV_FILE="$PWD/data/kv/bench" KV_SSD=1 ./oneclick.sh bench

# 不編入此功能，也不需要 clone MFlashKV
MFLASHKV_FILE=0 ./oneclick.sh build
```

- `KV_FILE` 是前綴；程式用 `mkstemp` 建立 `<prefix>.XXXXXX` 全零一般檔（支援 sparse 的檔案系統上初始為稀疏），每個 KV tensor 的起始位址及 buffer 容量均以 4 KiB 對齊。正常釋放時會刪除自己的暫存檔；異常終止後可清理該前綴留下的檔案。
- **不會開啟或寫入任何 block device（包含 NVMe、loop device），也不會載入 MFlashKV target/kernel module，不需要 CUDA、Hopper、DOCA 或 root。**
- 只支援 CPU-only inference（KV 未 offload 到 GPU）。這是針對本 repo 純 CPU 路徑的 file backend，不是上游 MFlashKV 的 GPU→NVMe 直接 I/O 資料路徑。
- 檔案大小約等於完整 KV cache（16K 約 238 MiB、64K 約 952 MiB），會隨實際寫入占用空間；請確認所在檔案系統容量。它可減少常駐匿名 RAM 需求，但超出 RAM 後速度取決於儲存與 page cache，**不保證加速**。
- `KV_SSD=1`（等同 `LLAMA_KV_FILE_SSD=1`）會在每個 ubatch 後對 KV 檔 `msync` 並 evict page cache，讓下一個 ubatch 真正從 SSD 讀回；這會非常慢，適合驗證 SSD 路徑，不適合一般推理。
- `test-mflashkv-file` 驗證一般檔、tensor/buffer 的 4 KiB 對齊、tensor set/get、映射內容落入檔案、SSD eviction 後資料仍可讀、clear 與清理。

### 16K benchmark：MFlashKV file-backed vs RAM KV（r=3）

| 測試 | RAM KV | MFlashKV file | delta |
|---|---:|---:|---:|
| pp16384 | 286.25 ± 9.05 t/s | 281.59 ± 16.10 t/s | -1.6% |
| tg128@pp16256（總 ctx=16384） | 40.98 ± 1.07 t/s | 39.83 ± 0.80 t/s | -2.8% |
| tg128@pp16384（總 ctx=16512） | 40.99 ± 0.47 t/s | 40.23 ± 0.58 t/s | -1.9% |

> 上述差異都在誤差範圍內，沒有可靠增益；此表是預設 page-cache 模式，不是 `KV_SSD=1` 的純 SSD 模式。先前單次跑出的 115.60/281.02 組合受當時系統負載影響，不具參考性。

設定：MiniCPM5-15B-A2.5B IQ4_KS_R16、CPU t40、ub4096、KV q8_0、FA on、no-mmap、r=3、無 warmup。

### 強制 SSD 模式：prefill/decode（16K，r=1）

| 模式 | pp16384 | tg32 |
|---|---:|---:|
| RAM KV | 294.10 t/s | 37.52 t/s |
| 檔案 page-cache | 288.30 t/s（-2.0%） | 47.19 t/s（單次雜訊） |
| 強制 SSD `KV_SSD=1` | 270.73 t/s（-7.9%） | 15.78 t/s（-57.9%） |

完整原始輸出、NVMe I/O 統計與重現指令見 `results/2026-12-12-kv-ssd/`。單次 decode 抖動較大；穩定 page-cache 數據以上方 r=3 為準。

## 比較數據（基準機實測）

### 速度：原始碼 vs 補丁（r=5，t40、ub4096、KV q8_0、fa、no-mmap）
| 配置 | pp512 | pp2048 | tg128 |
|---|---:|---:|---:|
| 原始碼 | 838.7 | 683.5 | 57.80 |
| **補丁（tiny + NUMA interleave）** | 833.2 | 690.6 | **60.40** |

其他窗口的 NUMA 交錯 A/B：tg128 53.9 → **59.3**（+8~10%）；llama-server 端到端 tg 53.73 → **58.22**。prefill 無損，**PPL 完全不變（10.2523）**。

### 速度：執行參數（同窗對比）
| 變因 | 結果 |
|---|---|
| ubatch @8k | ub2048 405 → ub4096 **439** t/s（+8~15%），短上下文無差 |
| KV 型別 @8k | f16 324 → **q8_0 449** t/s（+38%）；q4_0 反而 288（更差） |
| 執行緒 | t40（兩插槽各 20 實體核）最佳；44+ 觸發 HT 反而大降 |
| NUMA 策略 | `distribute` pp −20%；`isolate` tg 62 但 pp 只剩 ~250 |

### 量化變體（pp512 / tg128）
| 模型 | bpw | PPL | pp512 | tg128 |
|---|---|---|---:|---:|
| Q4_K_M（官方） | ~4.8 | 9.9653 | 525 | 51.0 |
| IQ3_KS_R16 | 3.19 | 14.1732 | 608 | ~63 |
| IQ4_KS_R16（Q8 來源） | 4.25 | 10.8827 | 815 | 51.3 |
| **IQ4_KS_R16-IMX（BF16+imatrix）** | **4.25** | **10.2523** | ~833 | ~60 |
| IQ5_KS_R16 | 5.25 | 10.0017 | 780 | 48.0 |

### 深上下文（ub4096、KV q8_0）
| 上下文 | pp | tg |
|---|---:|---:|
| 8192 | ~439 | ~57 |
| 16384 | 283 | ~59 |

### 瓶頸分析摘要
- decode 有效頻寬僅 ~73 GB/s（機器串流可達 209–240）→ 非頻寬飽和，而是小 op 同步與 GEMV 不平衡
- 40 執行緒 barrier 佔 31%；小 op 在 40 執行緒下 10–17µs（單執行緒 1–5µs）
- 權重全落 node0 會使 node1 執行緒變慢（straggler）→ interleave 解決

## 常用覆蓋
```bash
PORT=8090 CTX=32768 ./oneclick.sh serve           # port / context
REPO_DIR=/path/to/ik_llama.cpp ./oneclick.sh all  # reuse 既有 checkout
THREADS=40 CPUSET=0-39 UBATCH=4096 JOBS=60 ./oneclick.sh build
PREBUILT_GGUF=/path/to/xxx.gguf ./oneclick.sh model   # 跳過下載與量化
KV_FILE=/fast-file-system/kv/mcp5 CTX=32768 ./oneclick.sh serve  # 一般檔案-backed KV
KV_FILE=/fast-file-system/kv/mcp5 KV_SSD=1 ./oneclick.sh bench   # 每次 ubatch 都強制走 SSD
MFLASHKV_FILE=0 ./oneclick.sh build                    # 完全停用 MFlashKV 適配
```

## 來源與授權
- 推理框架：[ikawrakow/ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)（commit `40d4ad0`）＋本 repo 的 patches
- KV block 佈局：[MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV)（commit `bb41d635687cb3e2e5ae3ab09d13bcba4e5e1ae8`，MIT）；沿用其公開 `batch.hpp` 的 4 KiB block contract，實際儲存為一般檔案 `mmap`
- 模型權重：[openbmb/MiniCPM5-15B-A2.5B-GGUF](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF)（BF16）
- imatrix 語料：wikitext-2-raw-v1（`ggml-org/ci`）
