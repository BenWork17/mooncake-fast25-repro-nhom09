# Phân tích bài báo Mooncake — Phần 1: Động lực, Kiến trúc tách rời, Trace thực tế & Prefill Pool (§1–§5)

Tài liệu này tổng hợp và phân tích có hệ thống các mục **§1 đến §5** của bài báo gốc *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving* (`arXiv:2407.00079v5`).

---

## 1. Động lực và Định nghĩa bài toán (§1–§2)

### 1.1. Đặc trưng hai giai đoạn của suy luận LLM
Các mô hình LLM dạng decoder-only (GPT, LLaMA) xử lý mỗi yêu cầu theo hai giai đoạn có bản chất tính toán trái ngược nhau:

| Đặc điểm | Prefill Stage | Decoding Stage |
|---|---|---|
| Cách xử lý | Xử lý song song toàn bộ input tokens | Sinh từng token một cách tự hồi quy (autoregressive) |
| Nút cổ chai | **Compute-bound** (Attention $O(L^2)$, MLP $O(L)$ → tăng siêu tuyến tính theo độ dài input) | **Memory-bandwidth-bound** (độ trễ tăng dưới tuyến tính theo batch size) |
| Chỉ số SLO chính | **TTFT** (*Time to First Token*) | **TBT** (*Time Between Tokens*) |
| Mục tiêu tối ưu (Fig. 1) | `max Cache Reuse` s.t. TTFT SLO, Minimum MFU, `KVCache < DRAM` | `max Throughput` s.t. TBT SLO, `KVCache < VRAM` |

### 1.2. Bài toán tối ưu của nhà cung cấp MaaS (Kimi)
- Mục tiêu kinh doanh: **tối đa hóa thông lượng hiệu dụng (goodput)** dưới các ràng buộc SLO nghiêm ngặt về TTFT và TBT (ví dụ trong thực nghiệm §8.1: $\text{TTFT}_{P90} = 10\times$, $\text{TBT}_{P90} = 5\times$; trong triển khai thực tế dùng ngưỡng cố định như TTFT ≤ 30s, TBT ≤ 0.1s/token).
- **Khác biệt về định nghĩa Goodput:** Trong Mooncake, **chỉ những yêu cầu hoàn thành trọn vẹn** dưới SLO mới được tính vào goodput. Nếu một yêu cầu đã chạy xong prefill nhưng bị từ chối ở giai đoạn decoding (hoặc vi phạm SLO), toàn bộ tài nguyên đã tiêu thụ bị coi là **lãng phí**.
- **Xung đột cố hữu giữa thông lượng và độ trễ:**
  1. Tái sử dụng KVCache từ nút/tầng lưu trữ xa có thể kéo dài TTFT → vi phạm TTFT SLO.
  2. Tăng batch size ở giai đoạn decoding để nâng MFU (Model FLOPs Utilization) sẽ làm tăng TBT → vi phạm TBT SLO.

---

## 2. Tổng quan Kiến trúc tách rời của Mooncake (§3)

Mooncake không chỉ tách cụm **Prefill** khỏi cụm **Decoding** mà còn gom toàn bộ tài nguyên **CPU, DRAM, SSD và RDMA** vốn ít được khai thác trên các máy chủ GPU thành một **Distributed KVCache Pool**.

### 2.1. Các thành phần cốt lõi
1. **Conductor (Global Scheduler):** Bộ lập lịch trung tâm gồm 3 chức năng:
   - *Cache-aware Prefill Scheduler*: chọn nút Prefill tối ưu.
   - *KVCache Balance Scheduler*: theo dõi và điều phối nhân bản (replication) / hoán đổi (swapping) các khối KVCache.
   - *Load-balance Decoding Scheduler*: chọn nút Decoding cân bằng tải và thỏa TBT SLO.
2. **Distributed KVCache Pool (CPU DRAM / SSD):** Lưu KVCache dạng khối phân trang (*paged blocks*). Mỗi khối được gắn **mã băm chuỗi tiền tố** (Figure 3):
   - $A = \text{Hash}(a),\; B = \text{Hash}(A + b),\; C = \text{Hash}(B + c), \dots$
   - Nhờ mã băm phụ thuộc cả khối hiện tại lẫn toàn bộ tiền tố trước đó, hệ thống tự động chống trùng lặp (*deduplication*) và tái sử dụng prefix cache chính xác.
3. **Messenger:** Tiến trình độc lập chạy trên mỗi nút, chịu trách nhiệm truyền KVCache xuyên máy qua **(GPUDirect) RDMA** tốc độ cao (trong testbed đạt tới 800 Gbps), tách rời khỏi luồng tính toán suy luận.

### 2.2. Quy trình xử lý một yêu cầu (4 bước — Figure 4)
1. **KVCache Reuse (s1):** Nút Prefill được chọn nhận input thô, danh sách `block IDs` của prefix cache tái sử dụng được và `block IDs` của vùng nhớ đích, sau đó nạp prefix cache từ CPU DRAM (nội bộ hoặc từ xa) vào GPU VRAM.
2. **Incremental Prefill (s2):** Tính phần input chưa có trong cache và lưu KVCache mới sinh ra trở lại CPU DRAM. Nếu số token chưa có trong cache vượt ngưỡng `prefill_chunk` (thường > 1000 tokens để bão hòa GPU), quá trình prefill được chia thành nhiều chunk chạy kiểu đường ống (pipeline).
3. **KVCache Transfer (s3):** Messenger truyền bất đồng bộ (streaming theo từng tầng mô hình) KVCache sang CPU DRAM của nút Decoding đích, **chồng lấp (overlap)** với bước s2.
4. **Decoding (s4):** Nút Decoding nạp bất đồng bộ KVCache từ CPU DRAM lên GPU VRAM song song với quá trình decode hiện tại và đưa yêu cầu vào *continuous batching*. Bộ lập lịch cục bộ kiểm tra lại TBT SLO một lần nữa (nếu tải thực tế đã tăng so với lúc Conductor dự chọn, yêu cầu có thể bị từ chối → lãng phí prefill).

---

## 3. Phân tích tập Trace thực tế mã nguồn mở (§4)

Để phục vụ nghiên cứu tái lập mà vẫn bảo vệ quyền riêng tư người dùng, Moonshot AI công bố tập trace thu thập trong **1 giờ** từ hệ thống thực tế (ưu tiên giữ các yêu cầu trong cùng phiên để bảo toàn quan hệ cache):

- **Quy mô:** `23,608` yêu cầu.
- **Cấu trúc mỗi bản ghi (Listing 1):**
  - `timestamp`: thời điểm đến tương đối ($0 \dots 3,600,000$ ms).
  - `input_length`, `output_length`: số token đầu vào / đầu ra (không lưu văn bản thật).
  - `hash_ids`: danh sách ID toàn cục ánh xạ từ mã băm tiền tố với **kích thước khối = 512 tokens**. (Ví dụ: hai yêu cầu trùng 12 `hash_ids` đầu tiên nghĩa là tái sử dụng được $12 \times 512 = 6,144$ tokens).
- **Đặc trưng thống kê (§4.2, Figure 5):**
  - Độ dài input trung bình: **8,590 tokens**; output trung bình: **182 tokens**.
  - Tỷ lệ input/output trung bình: **~720** (đặc trưng mạnh của workload ngữ cảnh dài trên Kimi).

### 3.1. Phân tích chính sách thay thế Cache (Table 1 & Figure 6)

Giả sử có một bể cache toàn cục duy nhất:

| Chính sách \ Dung lượng (blocks) | Inf | 100,000 | 50,000 | 30,000 | 10,000 | 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| **LRUCache** | 0.55 | 0.55 | 0.55 | **0.54** | **0.46** | 0.34 |
| **LFUCache** | 0.55 | 0.55 | 0.55 | 0.50 | 0.40 | 0.34 |
| **LengthAwareCache** | 0.55 | 0.54 | 0.53 | 0.50 | 0.40 | 0.34 |

- **Nhận xét 1 (Giới hạn tái sử dụng):** Tăng dung lượng từ 1,000 lên 50,000 khối nâng tỷ lệ trúng cache từ **34% lên 55%**; trên 50,000 khối gần như bão hòa (trần lý thuyết của trace này là ~55%, nhưng trong thực tế quy mô lớn cần mở rộng dung lượng tỷ lệ thuận).
- **Nhận xét 2 (Ưu thế của LRU):** `LRUCache` vượt trội hơn `LFUCache` và `LengthAwareCache` (biến thể LFU ưu tiên các khối nằm sau trong request) nhờ tính cục bộ theo thời gian (*temporal proximity*) của các phiên hội thoại.
- **Nhận xét 3 (Mất cân bằng độ nóng — Figure 6):** Hơn **50%** số khối cache không bao giờ được truy cập lại, trong khi một số khối (như system prompts) được truy cập hàng chục nghìn lần → bắt buộc phải có cơ chế **nhân bản khối nóng (hot-spot replication)** để tránh nghẽn mạng khi đọc KVCache.

---

## 4. Triển khai Prefill Pool cho Ngữ cảnh dài (§5)

Bài báo đặt câu hỏi: *với Chunked Prefill (như SARATHI-Serve), liệu có còn cần tách rời Prefill Pool không?*
Mooncake quyết định **giữ kiến trúc tách rời** (chỉ gộp prefill vào decoding batch nếu có thể chạy không cần chia chunk và không ảnh hưởng TBT SLO) vì hai lý do kỹ thuật sâu sắc:

### 4.1. Multi-node Prefill với Chunked Pipeline Parallelism — CPP (§5.1)
- **Hạn chế của TP xuyên nút:** Mở rộng Tensor Parallelism vượt quá 1 nút 8×GPU đòi hỏi **2 phép all-reduce qua RDMA mỗi tầng** → tụt mạnh MFU.
- **Hạn chế của Sequence Parallelism (SP — Ring/Striped Attention, LoongServe):** Vẫn cần giao tiếp xuyên nút ít nhất 1 lần/tầng, MFU thấp hơn TP đơn nút, tranh chấp băng thông RDMA với việc truyền KVCache, và việc co giãn động (elastic SP) phức tạp hóa thiết kế của Conductor.
- **Giải pháp CPP của Mooncake:** Tận dụng tính nhân quả (*autoregressive*) của Transformer decoder-only, nhóm mỗi $X$ nút prefill thành một nhóm pipeline. Chuỗi input được chia thành các chunk không vượt quá `prefill_chunk` và chạy song song qua các tầng pipeline trên nhiều nút:
  1. Chỉ giao tiếp xuyên nút ở **ranh giới giữa các pipeline stage** → dễ chồng lấp với tính toán, MFU cao hơn, ít cạnh tranh mạng với KVCache transfer.
  2. Thích ứng tự nhiên với cả ngữ cảnh ngắn và dài mà không cần tái phân vùng nút động (*dynamic node partitioning*).

### 4.2. Layer-wise Prefill và Tiết kiệm VRAM (§5.2)
- Chi phí chiếm dụng VRAM của một yêu cầu tỷ lệ với $S \times T$ ($S$: kích thước KVCache, $T$: thời gian xử lý). Nếu chia chunk và chen vào batch decoding (như chunked prefill hợp nhất), $T$ tăng lên → chi phí chiếm dụng VRAM tăng vọt.
- Với **Layer-wise Prefill**, Mooncake thực hiện nạp và lưu KVCache **bất đồng bộ theo từng tầng** (`launch` / `wait`):
  - Trước khi tính attention tầng $i$: chờ nạp xong KVCache tầng $i$ và kích hoạt nạp trước tầng $i+1$.
  - Sau khi tính xong attention tầng $i$: kích hoạt lưu bất đồng bộ KVCache tầng $i$ ra CPU DRAM.
  - Nhờ chồng lấp hoàn toàn với tính toán compute-bound của prefill, độ trễ lưu KVCache giảm mạnh ở chuỗi dài (Figure 7: ở 128k tokens, Serialized ~0.88s giảm xuống Layer-wise ~0.10s).
- **Hệ quả quan trọng cho lập lịch:** Nút prefill chỉ cần đủ VRAM chứa **một yêu cầu tại một thời điểm**, nên Conductor khi lập lịch Prefill **không cần quan tâm dung lượng VRAM trống**, chỉ cần xét phân bố KVCache và **dung lượng DRAM trống**.
