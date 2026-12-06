# Official Mooncake FAST '25 Public Traces

Thư mục `data/traces/` lưu trữ nguyên bản 3 bộ trace công khai chính thức từ kho lưu trữ tác giả bài báo gốc:

- **Nguồn**: [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces) (`FAST25-release/traces/`, nhánh `main`).
- **Trích dẫn**: Ruoyu Qin et al., *"Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot"*, USENIX FAST '25 (Best Paper Award).

## Schema dữ liệu (JSONL)

Mỗi dòng là một yêu cầu suy luận LLM đã ẩn danh nội dung văn bản:

```json
{"timestamp": 0, "input_length": 6758, "output_length": 500, "hash_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]}
```

- `timestamp` *(int, ms)*: thời điểm đến tương đối tính bằng mili-giây.
- `input_length` *(int, token)*: độ dài prompt đầu vào.
- `output_length` *(int, token)*: số token sinh ra ở pha Decode.
- `hash_ids` *(list[int])*: chuỗi mã băm các khối tiền tố (*prefix blocks*), kích thước mỗi khối cố định **512 token**. Hai yêu cầu có cùng chuỗi tiền tố đầu của `hash_ids` có thể tái sử dụng KVCache cho đúng số khối khớp liên tiếp đó.

## Thống kê kiểm chứng & SHA256 (`data/traces/MANIFEST.json`)

| Trace | Dung lượng | Số yêu cầu | Thời lượng (s) | RPS TB | Input (p50 / mean / p95 / max) | Output (p50 / mean / p95) | Block refs / Unique | Tỉ lệ hit tiền tố tối đa (∞-cache) | SHA256 (16 ký tự đầu) |
|---|---:|---:|---:|---:|---|---|---|---:|---|
| `conversation_trace.jsonl` | 3,029,533 B (2.89 MiB) | 12,031 | 3,537.0 | 3.40 | 6,909 / 12,035.1 / 39,550 / 126,195 | 350 / 342.6 / 698 | 288,500 / 182,790 | 36.64% | `b8cbb061a85206d7` |
| `toolagent_trace.jsonl` | 4,415,857 B (4.21 MiB) | 23,608 | 3,537.0 | 6.67 | 6,346 / 8,596.2 / 26,110 / 126,195 | 30 / 182.1 / 600 | 409,616 / 183,300 | 55.25% | `48a2db1a13d3bc05` |
| `synthetic_trace.jsonl` | 1,136,313 B (1.08 MiB) | 3,993 | 1,022.0 | 3.91 | 11,587 / 15,325.5 / 48,904 / 191,378 | 69 / 149.1 / 519 | 121,877 / 43,924 | 63.96% | `bd070915a98fc0ed` |

Tổng dung lượng cả 3 trace là **8.18 MiB (8.58 MB)** (`8,581,703` byte), được kiểm tra tính toàn vẹn đầy đủ và ghi chi tiết tại `data/traces/MANIFEST.json`.
