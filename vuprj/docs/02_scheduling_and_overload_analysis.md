# Phân tích bài báo Mooncake — Phần 2: Lập lịch lấy KVCache làm trung tâm & Xử lý Quá tải (§6–§7)

Tài liệu này phân tích chi tiết hai cơ chế lập lịch cốt lõi trong bài báo gốc: **KVCache-centric Scheduling (§6, Algorithm 1)** và **Overload-oriented Scheduling (§7)**.

---

## 1. Lập lịch lấy KVCache làm trung tâm (§6)

### 1.1. Prefill Global Scheduling (§6.1)
Các hệ thống suy luận LLM truyền thống chỉ cân bằng tải theo số lượng yêu cầu đang gán cho mỗi nút. Trong Mooncake, việc chọn nút Prefill phải đồng thời cân nhắc ba mục tiêu:
1. Tái sử dụng nhiều prefix KVCache nhất có thể (`prefix_len`).
2. Cân bằng thời gian chờ hàng đợi (`T_queue`) giữa các nút Prefill.
3. Đảm bảo ràng buộc **TTFT SLO** (`TTFT <= TTFT_SLO`).

#### Cơ chế của Algorithm 1 (trang 10)
Với mỗi yêu cầu $R$, tập nút Prefill $P$, tập nút Decoding $D$, kích thước khối $B$:

1. **Tính mã băm tiền tố:** `block_keys <- PrefixHash(R.prompt_tokens, B)`.
2. **Tìm nút khớp dài nhất toàn cụm:** `(best_prefix_len, best_matched_instance) <- FindBestPrefixMatch(P, block_keys)`.
3. **Đánh giá từng nút `instance` trong $P$:**
   - Lấy `prefix_len` cục bộ của nút và ước lượng `T_queue <- EstimatePrefillQueueTime(instance)` (tổng thời gian prefill dự đoán của các yêu cầu đang chờ trong hàng đợi của nút; thời gian thực thi prefill được dự đoán từ mô hình hồi quy offline dựa trên độ dài prompt và độ dài prefix hit).
   - **Nhánh 1 — Cache-aware prefill scheduling:** Nếu $\frac{\text{best\_prefix\_len}}{\text{prefix\_len}} < \text{kvcache\_balancing\_threshold}$:
     - Không truyền cache từ xa (tự tính lại phần chênh lệch hiệu quả hơn).
     - $\text{TTFT}_{\text{cand}} = T_{\text{queue}} + \text{EstimatePrefillExecutionTime}(|R|, \text{prefix\_len})$.
   - **Nhánh 2 — Cache-aware and -balancing prefill scheduling:** Ngược lại:
     - Tính phần cache cần kéo từ `best_matched_instance`: `transfer_len = best_prefix_len - prefix_len`.
     - Ước lượng `T_transfer` và tính `T_prefill` với `best_prefix_len`.
     - $\text{TTFT}_{\text{cand}} = T_{\text{transfer}} + T_{\text{queue}} + T_{\text{prefill}}$.
   - Chọn nút $p$ cho $\text{TTFT}$ nhỏ nhất.
4. **Chọn nút Decoding:** `(d, TBT) <- SelectDecodingInstance(D)` theo hướng cân bằng tải.
5. **Kiểm tra SLO & Từ chối:** Nếu $\text{TTFT} > \text{TTFT\_SLO}$ hoặc $\text{TBT} > \text{TBT\_SLO}$, Conductor **từ chối $R$** và trả về mã **HTTP 429 Too Many Requests**.
6. **Di trú khối nóng (Hot-spot Migration):** Nếu nút $p$ được chọn thỏa $\frac{\text{best\_prefix\_len}}{p.\text{prefix\_len}} > \text{kvcache\_balancing\_threshold}$, kích hoạt `TransferKVCache(best_matched_instance, p)`.

### 1.2. Cân bằng tải Cache bằng Heuristic-based Automated Hot-spot Migration (§6.2)
- **Vì sao không dùng mô hình dự đoán tần suất truy cập toàn cục?** Workload thực tế của MaaS biến động rất nhanh theo người dùng mới; dự đoán chính xác độ nóng tương lai của từng khối là bất khả thi.
- **Cơ chế heuristic tự nhiên của Mooncake:**
  - Khi nút giữ cache dài nhất bị quá tải hàng đợi, Conductor định tuyến yêu cầu sang nút thay thế $p$ nếu thời gian kéo cache từ xa nhanh hơn thời gian tự tính lại phần chênh lệch (vượt ngưỡng `kvcache_balancing_threshold`).
  - Nút $p$ chủ động tải KVCache từ `best_matched_instance` và **lưu cục bộ** → các khối nóng (ví dụ system prompts) được **nhân bản tự động** ra nhiều máy mà không cần dự đoán tần suất tương lai.
- **Kết quả kiểm chứng (Figure 8 — cụm 8P+8D, replay 23,000 yêu cầu thực tế):**

| Thuật toán lập lịch Prefill | TTFT trung bình (s) | Nhận xét |
|---|---:|---|
| **KVCache-centric** (Cache-aware + Hot-spot Migration) | **6.26 s** | Thấp nhất, vượt trội về cả TTFT lẫn tỷ lệ đạt SLO |
| **Cache-aware** (§6.1 không có cache load balancing) | 14.36 s | Giảm mạnh so với load-balancing, nhưng vẫn bị nút nóng cục bộ |
| **Load-balancing** (chọn nút nhẹ tải nhất) | 60.41 s | Bỏ lỡ cơ hội tái sử dụng prefix cache |
| **Random** | 92.07 s | Kém nhất |

---

## 2. Lập lịch hướng Quá tải — Overload-oriented Scheduling (§7)

Các nghiên cứu trước đây (Splitwise, DistServe, TetriInfer) đều giả định cụm đủ tài nguyên xử lý mọi yêu cầu. Thực tế nguồn cung GPU có hạn nên hệ thống thương mại như Kimi thường xuyên rơi vào trạng thái **quá tải vào giờ cao điểm**.

### 2.1. Định nghĩa tải hệ thống theo SLO (§7.1)
Nhờ tách rời Prefill và Decoding, Mooncake không đo tải bằng tỷ lệ số request đơn thuần mà đo trực tiếp bằng **mức độ đáp ứng SLO** so với hai ngưỡng $l_{\text{ttft}}$ và $l_{\text{tbt}}$:
- Tải Prefill: so sánh TTFT cực đại dự đoán của nút với $l_{\text{ttft}}$.
- Tải Decoding: so sánh TBT cực đại dự đoán của nút với $l_{\text{tbt}}$.

### 2.2. Early Rejection (§7.2)
- **Vấn đề của Baseline:** Nếu chỉ kiểm tra tải Decoding **sau khi đã xong Prefill**, khi Decoding quá tải và từ chối yêu cầu, toàn bộ chi phí tính toán Prefill trước đó bị **lãng phí hoàn toàn**.
- **Giải pháp Early Rejection:** Đẩy bước đánh giá tải cụm Decoding lên **trước khi bắt đầu Prefill**. Ngay khi yêu cầu đến, Conductor kiểm tra tải lớn hơn giữa hai cụm Prefill và Decoding để quyết định nhận hay từ chối ngay từ đầu.

### 2.3. Hiện tượng Dao động tải ngược pha — Anti-phase Load Fluctuation (§7.3, Figures 9 & 10a)
Một phát hiện thực nghiệm rất đáng chú ý của bài báo: triển khai Early Rejection thuần túy dựa trên **tải Decoding tại thời điểm hiện tại** lại gây ra **dao động ngược pha nghiêm trọng** giữa cụm Prefill và cụm Decoding (đặc biệt rõ khi số nút Prefill ít và thời gian Prefill dài):

1. **Stage 1:** Tải cả Prefill và Decoding đều thấp → Conductor nhận ồ ạt yêu cầu cho đến khi Prefill đầy tải.
2. **Stage 2:** Các yêu cầu xong Prefill đổ sang Decoding làm tải Decoding tăng vọt → Conductor từ chối các yêu cầu mới → tải Prefill tụt xuống gần 0.
3. **Stage 3:** Không có yêu cầu mới vào Decoding → tải Decoding giảm xuống → Conductor lại nhận ồ ạt vào Prefill.
4. **Stage 4:** Lặp lại chu kỳ → hiệu suất khai thác tài nguyên toàn cụm bị giảm sút nghiêm trọng.

**Nguyên nhân gốc rễ:** Độ trễ thời gian (*time lag*) giữa thời điểm dự đoán tải Decoding (trước Prefill) và thời điểm yêu cầu thực sự bước vào giai đoạn Decoding (sau Prefill).

### 2.4. Early Rejection Based on Prediction (§7.4, Figure 10b)
Để triệt tiêu dao động ngược pha, Conductor cần dự đoán **tải Decoding tại thời điểm tương lai $t$ sau khi yêu cầu hoàn thành Prefill**. Bài báo phân tích 2 hướng:

1. **Request-level Prediction:** Dự đoán chính xác `output_length` của từng yêu cầu để tính thời điểm hoàn tất. Tuy nhiên cách này tốn chi phí tính toán hoặc độ chính xác thấp, nhất là khi quá tải. (Để dành cho *future work*).
2. **System-level Prediction (được triển khai trong Mooncake):** Không cố đoán từng request mà ước lượng tổng tải batch/TBT của cụm Decoding ở thời điểm $t$ bằng cách giả định mỗi yêu cầu có thời gian decode đồng nhất $t_d$:
   - Tại thời điểm tương lai $t$: **cộng thêm** các yêu cầu sẽ hoàn thành Prefill vào thời điểm $t$ vào cụm Decoding đồng nhất.
   - **Loại bỏ** các yêu cầu đang chạy Decoding sẽ kết thúc trước $t$ (tức thời gian đã chạy vượt $t_d$).
   - Tính **tỷ số TBT trung bình** của tất cả nút Decoding so với $l_{\text{tbt}}$ làm tải dự đoán để quyết định chấp nhận hay từ chối sớm.

Nhờ đó đường cong tải của cả Prefill và Decoding trở nên ổn định quanh ngưỡng mục tiêu (Figure 10b), tránh lãng phí công suất do dao động chu kỳ.
