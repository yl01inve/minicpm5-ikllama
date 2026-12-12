# KV backend 16K prefill/decode 比較（2026-12-12）

## 環境

- 模型：`MiniCPM5-15B-A2.5B-IQ4_KS_R16-IMX.gguf`
- 推理框架：ik_llama.cpp `40d4ad0` + 本 repo 的 CPU patch + MFlashKV file patch
- CPU：40 threads（`taskset -c 0-39`）
- 設定：`-fa 1 -mmp 0 -ub 4096 -ctk q8_0 -ctv q8_0`
- 模型位於 `nvme2n1`；file/SSD KV 檔位於 `nvme0n1`，用來隔離 KV I/O。
- 16K 快速比較為 `-r 1 --no-warmup`，單次 decode 抖動較大；穩定 page-cache 數據請看下方 r=3 表。

## 16K 同條件快速比較

| 模式 | Prefill `pp16384` | Decode `tg32` |
|---|---:|---:|
| RAM KV | 294.10 t/s | 37.52 t/s |
| 檔案 page-cache | 288.30 t/s（-2.0%） | 47.19 t/s（+25.8%，單次雜訊） |
| 強制 SSD `KV_SSD=1` | 270.73 t/s（-7.9%） | 15.78 t/s（-57.9%） |

原始輸出：

- `raw/16k-ram.txt`
- `raw/16k-file-pagecache.txt`
- `raw/16k-ssd-forced.txt`

## 穩定 r=3：page-cache vs RAM

| 測試 | RAM KV | MFlashKV file | delta |
|---|---:|---:|---:|
| pp16384 | 286.25 ± 9.05 t/s | 281.59 ± 16.10 t/s | -1.6% |
| tg128@pp16256（總 ctx=16384） | 40.98 ± 1.07 t/s | 39.83 ± 0.80 t/s | -2.8% |
| tg128@pp16384（總 ctx=16512） | 40.99 ± 0.47 t/s | 40.23 ± 0.58 t/s | -1.9% |

## 強制 SSD 的 I/O 證據

以 `LLAMA_KV_FILE=/tmp/opencode/kvssdio/kv`、`LLAMA_KV_FILE_SSD=1`、`-p 2048 -n 4` 執行，KV 檔在 `nvme0n1`，模型在 `nvme2n1`。

`/sys/block/<dev>/stat` 欄位為 `read_ios sectors_read write_ios sectors_written`：

| 裝置 | before | after | delta |
|---|---|---|---|
| nvme0n1（KV） | `223218982 7195550765 294936552 8352441874` | `223219142 7195573629 294937581 8352555474` | read 22,864 sectors（約 11.2 MiB）、write 113,600 sectors（約 55.5 MiB） |
| nvme2n1（模型） | `569069756 19747100986 25565050 4181639544` | `569069756 19747100986 25565068 4181639888` | read 0 sectors、write 344 sectors（約 0.17 MiB） |

這確認 `KV_SSD=1` 的 KV 讀寫確實落在 KV 檔所在的 NVMe，而不是只留在 page cache 或模型磁碟。完整輸出見 `raw/ssd-io-stats.txt`。

## 重現指令

```bash
MODEL=/mnt/disk3/work/21434/models/MiniCPM5-15B-A2.5B-IQ4_KS_R16-IMX.gguf

# RAM KV
env GGML_NUMA_INTERLEAVE=1 GGML_TINY_REPLICA=1 \
  taskset -c 0-39 ./build/bin/llama-bench \
  -m "$MODEL" -fa 1 -mmp 0 -t 40 -ub 4096 -ctk q8_0 -ctv q8_0 \
  -p 16384 -n 32 -r 1 --no-warmup

# 檔案 page-cache
env GGML_NUMA_INTERLEAVE=1 GGML_TINY_REPLICA=1 \
  LLAMA_KV_FILE=/tmp/opencode/kvcompare/file16k \
  taskset -c 0-39 ./build/bin/llama-bench \
  -m "$MODEL" -fa 1 -mmp 0 -t 40 -ub 4096 -ctk q8_0 -ctv q8_0 \
  -p 16384 -n 32 -r 1 --no-warmup

# 強制 SSD
env GGML_NUMA_INTERLEAVE=1 GGML_TINY_REPLICA=1 \
  LLAMA_KV_FILE=/tmp/opencode/kvcompare/ssd16k LLAMA_KV_FILE_SSD=1 \
  taskset -c 0-39 ./build/bin/llama-bench \
  -m "$MODEL" -fa 1 -mmp 0 -t 40 -ub 4096 -ctk q8_0 -ctv q8_0 \
  -p 16384 -n 32 -r 1 --no-warmup
```

## 結論

- Prefill 對 KV backend 不敏感：page-cache 約 -2%，強制 SSD 約 -8%。
- 正常 page-cache 模式的 decode 與 RAM 幾乎相同（r=3 約 -2～3%）。
- `KV_SSD=1` 會讓 decode 大幅變慢（本次約 -58%），適合驗證真正 SSD I/O 路徑，不適合一般推理。
