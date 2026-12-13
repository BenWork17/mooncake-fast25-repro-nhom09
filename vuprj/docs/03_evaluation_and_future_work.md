# Phân tích bài báo Mooncake — Phần 3: Thực nghiệm, Nghiên cứu liên quan & Hướng phát triển (§8–§11)

Tài liệu này tổng hợp thiết kế thực nghiệm, các kết quả định lượng chính (§8), bối cảnh nghiên cứu liên quan (§9) và định hướng tương lai (§10–§11) từ bài báo gốc `arXiv:2407.00079v5`.

---

## 1. Thiết lập Thực nghiệm (§8.1)

- **Mô hình thử nghiệm:** Mô hình giả lập (*dummy model*) có cùng kiến trúc với **LLaMA2-70B** (để bảo vệ bí mật thương mại của Kimi đồng thời đảm bảo tính tái lập).
- **Testbed phần cứng:**
  - Mỗi nút: **8 × NVIDIA A800-SXM4-80GB** kết nối qua **NVLINK**.
  - Mạng liên nút: card **RDMA** hỗ trợ băng thông lên tới **800 Gbps**.
  - Mỗi nút được khởi chạy ở chế độ Prefill instance hoặc Decoding instance tùy tham số.
- **Baseline:** **vLLM** (hỗ trợ *continuous batching* và *PagedAttention*, nhưng gộp chung prefill và decoding trên cùng nút).
- **Chỉ số đánh giá:** P90 của TTFT và TBT theo tốc độ gửi yêu cầu (RPS — Requests Per Second), chuẩn hóa theo ngưỡng SLO ($\text{TTFT}_{P90} = 10\times$, $\text{TBT}_{P90} = 5\times$ so với mức tải thấp nhất; ngưỡng chuẩn hóa = `1.0`).

### Các tập dữ liệu sử dụng (Table 2)

| Dataset | Avg Input Length | Avg Output Length | Cache Ratio | Arrival Pattern |
|---|---:|---:|---:|---|
| **ArXiv Summarization** [26] | 8,088 | 229 | ~0% | Poisson Process |
| **L-Eval** [27] | 19,019 | 72 | >80% | Poisson Process |
| **Simulated Data** | 16k, 32k, 64k, 128k | 512 | 50% | Poisson Process |
| **Real Data** (23,000 traces) | 7,955 | 194 | ~50% | Timestamp-based |

---

## 2. Kết quả Thực nghiệm Chính (§8.1 & §8.2)

### 2.1. Tập dữ liệu công khai (§8.1.1 — Figure 11)
So sánh cụm 4 nút: `vLLM-[4M]` vs `Mooncake-[3P+1D]` vs `Mooncake-[2P+2D]`:
- `Mooncake-[3P+1D]` đạt thông lượng cao hơn `vLLM-[4M]` **20%** trên *ArXiv Summarization* và **40%** trên *L-Eval* trong khi vẫn thỏa SLO.
- Trên *L-Eval* (cache ratio > 80%), lợi thế của Mooncake càng lớn nhờ **prefix caching** rút ngắn mạnh thời gian prefill.
- `Mooncake-[2P+2D]` có TBT rất thấp nhưng TTFT kém hơn `[3P+1D]` do mất cân bằng tỷ lệ P:D cho workload có input dài hơn nhiều so với output → bài báo chỉ ra tỷ lệ P:D cần được thiết lập phù hợp với đặc trưng workload.

### 2.2. Dữ liệu mô phỏng ngữ cảnh dài (§8.1.2 — Figure 12)
- Với chuỗi đầu vào 16k, 32k, 64k, 128k tokens (cache ratio 50%), các yêu cầu prefill dài làm gián đoạn nặng giai đoạn decoding của vLLM (buộc vLLM phải xử lý gần như từng yêu cầu riêng lẻ).
- Nhờ tách rời hai giai đoạn, Mooncake **không bao giờ vi phạm TBT SLO** và đạt mức tăng thông lượng từ **50% đến 525%** so với vLLM dưới cùng ràng buộc TTFT & TBT SLO.

### 2.3. Tải thực tế — Real Workload (§8.1.3 — Figure 13)
So sánh quy mô 20 nút: `Mooncake-[10P+10D]` vs `vLLM-[20M]`, ngưỡng cố định **TTFT ≤ 30s**, **TBT ≤ 0.1s/token**:
- Phân bố TTFT của hai hệ thống gần như tương đương (~100% thỏa TTFT SLO).
- Về TBT: **~100%** yêu cầu trên `Mooncake-[10P+10D]` đạt TBT SLO, trong khi chỉ **57%** yêu cầu trên `vLLM-[20M]` đạt (nhiều yêu cầu có TBT vọt lên > 2–3 giây/token).
- Tổng thể, Mooncake xử lý được nhiều hơn **~75% số yêu cầu** trong khi vẫn đảm bảo đầy đủ SLO.

### 2.4. Hiệu năng trong kịch bản Quá tải (§8.2 — Table 3)
Cụm **8P + 8D**, replay 23,000 yêu cầu thực tế với **tốc độ 2×** để tạo quá tải:

| Chiến lược | Số yêu cầu bị từ chối | Mức giảm so với Baseline |
|---|---:|---:|
| **Baseline** (từ chối sau khi có thể đã chạy Prefill) | 4,183 | — |
| **Early Rejection** (§7.2) | 3,771 | -412 (-9.85%) |
| **Early Rejection based on Prediction** (§7.4) | **3,589** | **-594 (-14.20%)** |

Kết quả khẳng định hai lợi ích cộng hưởng: (1) từ chối sớm tránh lãng phí tính toán prefill, và (2) dự đoán tải decoding làm mượt dao động ngược pha, nâng công suất thực tế của cụm.

---

## 3. So sánh với các Nghiên cứu Liên quan (§9)

- **Hệ thống suy luận hợp nhất:** FasterTransformer, TensorRT-LLM, DeepSpeed Inference, Orca (*iteration-level scheduling*), vLLM (*PagedAttention*), SARATHI (*chunked prefill*), FlexGen, FastServe. Mooncake kế thừa nhiều nền tảng từ cộng đồng vLLM nhưng giải quyết bài toán quy mô cụm và ngữ cảnh rất dài.
- **Tách rời Prefill/Decoding:**
  - *Splitwise* [7]: khai phá ý tưởng phase splitting.
  - *DistServe* [8]: tối ưu phân bổ tài nguyên và chiến lược song song cho từng giai đoạn để tối đa hóa goodput.
  - *TetriInfer* [9]: kết hợp chunked prefill, tách rời 2 giai đoạn và lập lịch dự đoán.
  - *Điểm khác biệt của Mooncake:* đặt **Distributed KVCache Pool** làm trung tâm của kiến trúc và giải quyết trực diện bài toán **quá tải thương mại (overload-oriented scheduling)**.
- **Prefix Caching & Prompt Scheduling:**
  - *Prompt Cache* [33], *SGLang / RadixAttention* [34] (LRU trong cây radix), *AttentionStore* [35] (cache phân cấp), *Preble* [36] (lập lịch theo prompt).
  - Mooncake tích hợp cả cơ chế lưu trữ/truyền tải KVCache hiệu quả (RDMA Messenger, Layer-wise Prefill) lẫn bộ lập lịch toàn cục kết hợp hot-spot migration và kiểm soát quá tải theo SLO.
  - Bài báo cũng nhấn mạnh độ tái sử dụng thực tế phụ thuộc mạnh vào ứng dụng: ~55% trên trace Kimi tổng quát, nhưng có thể lên tới **90%** ở dịch vụ chuyên biệt như chat-to-paper (`https://papers.cool/`).

---

## 4. Hướng phát triển tương lai (§10–§11)

1. **Bộ tăng tốc không đồng nhất (Heterogeneous Accelerators):** Tách phần *compute-bound* (Prefill / Linear layers) khỏi phần *memory-bandwidth-bound* (Decoding / Attention). Các công nghệ như **GDDR/LPDDR** (băng thông trên mỗi đô-la / watt cao hơn cả bậc độ lớn), **Process-in-Memory (PIM)** và **Hybrid Bonding / 3D DRAM** rất tiềm năng cho giai đoạn decoding.
2. **Tách rời toán tử Attention (Attention Offloading) & MLA:** Cường độ số học (*arithmetic intensity*) của Attention khi decode chỉ tỷ lệ với số attention head chia cho số KV head và không tăng theo batch size → có thể tách riêng Attention khỏi Linear, hoặc áp dụng **Multi-head Latent Attention (MLA)** như DeepSeek-v2 để nâng trực tiếp cường độ số học.
3. **Nén và giảm kích thước KVCache:** Lượng tử hóa (KIVI, ZipCache, IntactKV), cắt tỉa token quan trọng (H2O, SnapKV, PyramidKV), chia sẻ KV xuyên tầng (MLKV, YOCO), hoặc kiến trúc lai không dùng KVCache (Mamba, RWKV, Jamba) — đồng thời tăng batch size và tăng tỷ lệ trúng cache.
4. **Lập lịch nâng cao:** Hỗ trợ đa mức ưu tiên (priority-based scheduling) với nhiều mức TTFT/TBT SLO khác nhau, cân bằng động tỷ lệ nút Prefill/Decoding, và tận dụng tài nguyên nhàn rỗi (như VRAM dư ở cụm Prefill) cho các tác vụ *batch API* không yêu cầu TBT khắt khe.
