# Kịch bản Bảo vệ, Demo Trực tiếp & Hỏi đáp (Q&A Defense Playbook) — Nhóm 09

- **Học phần**: Các Hệ Thống Thông Minh (K22) — Khoa CNTT, ĐH Bách khoa — ĐH Đà Nẵng (DUT)
- **Đề tài**: Tái lập Thực nghiệm & Hiệu chuẩn GPU cho Kiến trúc Mooncake (USENIX FAST '25)
- **Nhóm 09 (`22T_Nhat1`)**: **Phan Gia Bảo (`102220265`)** · **Đoàn Công Tuấn Vũ (`102220304`)**
- **Giảng viên hướng dẫn**: **TS. Ninh Khánh Duy**
- **Tổng quỹ thời gian bảo vệ**: **15 phút 00 giây** (`09:25` Slide + `02:30` Live Demo + `03:05` Q&A)

---

## Phần I. Phân bổ Thời gian & Phối hợp Chuyển lượt (50% / 50%)

| Khung giờ | Thời lượng | Người trình bày | Nội dung chính | Mốc chuyển lượt |
| :--- | :---: | :--- | :--- | :--- |
| `00:00–04:35` | `4:35` | **Phan Gia Bảo** (`SV1`) | Slide `S01–S05`: Đặt vấn đề & 3 RQ, Kiến trúc 2 tầng (video Manim), 3 công thức lõi & 3 trace FAST '25, Vi chuẩn GPU & hiệu chuẩn (`E1–E3b`). | *"Mời bạn Tuấn Vũ trình bày kết quả Tầng 2 và đối chiếu với bài báo gốc."* |
| `04:35–09:25` | `4:50` | **Đoàn Công Tuấn Vũ** (`SV2`) | Slide `S06–S11`: E2E `E6`, Bảng đối chiếu 7 thực nghiệm (nhấn 3 dòng trọng tâm `E4/E6/E7` + Δ `E2/E3`), `E7` & Ablation, 5 nguyên nhân Δ, Phân công 50/50. | *"Nhóm kết thúc phần slide trong 9 phút 25 giây, xin chuyển sang 2 phút 30 giây Demo trực tiếp."* |
| `09:25–10:25` | `1:00` | **Phan Gia Bảo** (`SV1`) | **Live Demo Phần 1**: Kho GitHub, lịch sử commit, 3 trace SHA-256, `gpu_profile.json` (`dry_run: false`) & Notebook GPU. | *"Mời Vũ mở trình diễn tương tác HTML để kiểm chứng trực tiếp các cơ chế."* |
| `10:25–11:55` | `1:30` | **Đoàn Công Tuấn Vũ** (`SV2`) | **Live Demo Phần 2**: `demo/Demo_Mooncake_Nhom09.html` ngoại tuyến (`Tab 1 → Tab 2 → Tab 4 → Tab 5`). | *"Nhóm đã hoàn tất phần Demo, kính mời Thầy đặt câu hỏi Q&A."* |
| `11:55–15:00` | `3:05` | **Bảo & Vũ** (luân phiên) | **Hỏi đáp (Q&A)**: Bảo trả lời Tầng 1 GPU, toán Công thức (1)–(4), kiến trúc/dấu vết; Vũ trả lời Tầng 2 mô phỏng, `E4–E7`, thống kê, Demo. | Trả lời thẳng trọng tâm trong **≤ 20 giây/câu**, đối chứng ngay trên mã/JSON/Demo. |

---

## Phần II. Kịch bản Demo Trực tiếp 2 Phút 30 Giây (Click-by-Click + Dự phòng Ngoại tuyến)

> **Chuẩn bị trước khi vào phòng thi (2 phút trước lượt)**:
> 1. Mở sẵn 3 cửa sổ trên màn hình: **(a)** PowerPoint ở chế độ trình chiếu (`Slide_Mooncake_IMRaD_Nhom09.pptx`), **(b)** Trình duyệt mở sẵn tab `github.com/BenWork17/mooncake-fast25-repro-nhom09` và tab `file:///.../demo/Demo_Mooncake_Nhom09.html`, **(c)** Terminal mở sẵn thư mục kho mã nguồn cục bộ (`Mooncake-CK-Nhom09`) đã chạy sẵn `pytest -v tests/`.

### 1. Phan Gia Bảo — Demo Mã nguồn, GitHub & Dữ liệu GPU Thực (`09:25–10:25`, 1:00)

1. **`0:00–0:20` — Trình duyệt Tab GitHub**:
   - Mở `https://github.com/BenWork17/mooncake-fast25-repro-nhom09`.
   - Chỉ nhanh `README.md` (nút **Open in Colab**, hướng dẫn CLI, phân công 50/50), thư mục `data/traces/` (3 tệp JSONL + `MANIFEST.json` SHA-256), và nhấp **Commits** chứng minh lịch sử commit thực tế của cả hai thành viên (và đã chia sẻ `ninhkhanhduy@gmail.com`).
2. **`0:20–0:45` — Kiểm chứng dữ liệu GPU thực (`dry_run: false`)**:
   - Mở nhanh `notebooks/01_mooncake_colab_experiments.ipynb` (hoặc `results/gpu_profile.json` trên máy cục bộ).
   - Chỉ đúng 3 trường: `metadata.dry_run: false`, `metadata.gpu_name`, `model_architecture` (kiến trúc GQA/SwiGLU thực) và `e3_calibration_replay` (`calibration_mape_pct`, `p95_abs_pct_err`, `max_abs_pct_err`).
3. **`0:45–1:00` — Kiểm chứng tự động (`pytest`)**:
   - Chuyển nhanh sang Terminal chạy sẵn `pytest -v tests/` cho thấy 100% test PASS (kiểm chứng Amdahl Eq. 4, SwiGLU Eq. 3, `LengthAwareCache` prefix-tree, `E6c`, `E7`, và strict guard).
4. **Phương án dự phòng khi mất Wi-Fi / Colab ngắt phiên**:
   - Không cố kết nối lại Colab! Chuyển ngay sang bản cục bộ: mở `results/gpu_profile.json` + `figures/fig1_gpu_profiling.png` trong thư mục máy và chạy `git log --stat -n 6` ngay trên Terminal (mất đúng 10 giây, không hề gián đoạn).

### 2. Đoàn Công Tuấn Vũ — Demo Trình diễn Tương tác HTML Ngoại tuyến (`10:25–11:55`, 1:30)

Mở tab trình duyệt chứa `demo/Demo_Mooncake_Nhom09.html` (chạy 100% ngoại tuyến `file://`, 0 CDN):

1. **`0:00–0:25` — Tab 1 (`1. GPU & Điều kiện B/G`)**:
   - Đổi dropdown cấu hình sang **`FAST '25 · 8×A800`** ở `n = 16.384`, `hit = 50%` (`p = 8.192`), chế độ **`Peak 100%`** → chỉ ngay con số **`B_min = 5,86 GB/s`** khớp đúng FAST '25; chuyển thử sang **`MFU 45%`** (`2,64 GB/s`) để chứng minh minh bạch.
   - Đổi lại về **`Thực đo`** (Live GPU), kéo `hit` về `0%` rồi `50%` để chứng minh đường cong tái sử dụng trùng khít ở `0%` và giảm mạnh ở `50%`.
   - Di chuột vào **1–2 điểm trên đồ thị E3b Scatter** phía dưới để hiển thị trực tiếp `Real TTFT`, `Pred TTFT`, `H2D`, `Assemble` và `% error` của từng yêu cầu thực.
2. **`0:25–0:45` — Tab 2 (`2. Sốc TBT & E2E`)**:
   - Nhấn **`▶ Chạy mô phỏng dòng Token`** → đợi 3 token trôi đều trên cả hai khung → nhấn **`⚡ Tiêm Prefill 8.192 token ngay`**.
   - Chỉ trực tiếp hiệu ứng **treo theo thời gian thực** (khối đỏ `⏸ STALL`) trên `vLLM-Coupled` trong khi `Mooncake Disaggregated` vẫn sinh token liên tục; chỉ nhanh 3 thanh Goodput & TBT SLO (`Mooncake-Full > vLLM-Chunked > vLLM-Coupled`) bên phải và thử bật qua hồ sơ `GPU-Calibrated`.
3. **`0:45–1:10` — Tab 4 (`4. Từ chối Sớm 2×`)**:
   - Giữ chế độ mặc định **`So sánh song song: Naive ER vs Prediction-Based ER`**.
   - Chỉ trực tiếp hai đồ thị cạnh nhau: bên trái `Naive ER` tạo **dao động ngược pha P/D** mạnh; bên phải `Prediction-Based ER` làm phẳng tải, giảm số yêu cầu bị từ chối và cắt sâu `GPU-giây Prefill lãng phí`.
4. **`1:10–1:30` — Tab 5 (`5. Đối chiếu & Ablation`)**:
   - Lướt nhanh Bảng 7 thực nghiệm tiếng Việt đầy đủ (không cắt chữ) và chỉ 2 biểu đồ cắt bỏ bên dưới (`P:D` cực đại và đổi dropdown băng thông giữa `TTFT TB` / `Goodput` cho thấy điểm uốn quanh ngưỡng Công thức 3). Kết thúc đúng `1:30`.

---

## Phần III. Top 15 Câu hỏi Bẫy Khó nhất từ Hội đồng & Câu trả lời Chuẩn (≤ 20 giây)

> **Quy tắc trả lời**: Nêu kết luận trực tiếp ở câu đầu (1 câu) → dẫn đúng công thức / số liệu / dòng mã (1–2 câu) → thừa nhận giới hạn nếu có (1 câu).

### Nhóm A — Toán học, Hiệu chuẩn GPU & Tính hợp lệ Ngoại suy (Chủ trì: Phan Gia Bảo)

1. **`[Bảo]` Công thức (3) ra `5,86 GB/s` (8×A800) và `18,57 GB/s` (8×H800) dùng Peak TFLOPS hay 45% MFU? Tại sao Qwen2.5 lại có `c₂ ≈ 36–37` thay vì `22`?**
   - **Trả lời**: Hai mốc `5,86` và `18,57 GB/s` của FAST '25 dùng **Peak BF16 TFLOPS** (`2.496` và `7.912` TFLOPS) với `c₁ = 4, c₂ = 22, s = 2, p = 8.192, g_qa = 8`; nếu nhân MFU 45% thì ngưỡng giảm còn `2,64` và `8,36 GB/s`. Với họ Qwen2.5 dùng FFN SwiGLU rộng (`d_ff / d ≈ 5,3–5,4`), hệ số tuyến tính chính xác là `c₂ = 4 + 4/g_qa + 6(d_ff/d) ≈ 36,3–37,1`, nên Bảng A.1 và Tab 1 Demo hiển thị tường minh cả hai cột Peak 100% và MFU 45% cùng giá trị `c₂` chính xác của từng mô hình.

2. **`[Bảo]` Nhóm chỉ đo trên 1 GPU đơn qua PCIe (`TP = 1`) với mô hình nhỏ, cơ sở nào để ngoại suy kết luận cho cụm 20 nút `LLaMA-70B` nối RDMA?**
   - **Trả lời**: Nhóm **không** ngoại suy thô từ 1 GPU lên 20 nút 70B. Chúng em tách bạch hai hồ sơ song song trong Tầng 2: hồ sơ `fast25_reference` giữ đúng tham số 8×A800/RDMA để kiểm chứng thuật toán gốc (`E4–E7`), còn hồ sơ `gpu_calibrated` nạp đường cong vật lý đo thật trên GPU đơn để chứng minh **tính bảo toàn xu hướng** khi đổi phần cứng và định lượng sai khác do `TP = 8` AllReduce và băng thông PCIe ở Mục 4.3.

3. **`[Bảo]` Trong E3b hiệu chuẩn phát lại dấu vết, sai số xấu nhất cho từng yêu cầu (`P95`, `Max Err`) là bao nhiêu? Tại sao MAPE thực đo cao hơn mô phỏng lý tưởng và có chọn thiên lệch không?**
   - **Trả lời**: Không chọn thiên lệch — `gpu_profiler.py` lấy đúng **100 yêu cầu liên tiếp đầu tiên theo thời gian thực** (`unbiased_chronological_first_100`) từ `conversation_trace.jsonl` và tách riêng `real_h2d_ms` (`2,39 ms`) với `real_assemble_ms` (`1,48 ms`). Trên **A100-SXM4-40GB** (`Qwen2.5-7B-Instruct BF16`, `MAPE = 31,62%`, `P95 = 51,43%`, `Max = 52,59%`), nguyên nhân định lượng đã được giải phẫu rõ: nhóm trúng tiền tố sâu (`hit ≥ 25%`, `n = 15`) cắt giảm TTFT tới **`6,74×`** (`482,3 ms → 71,6 ms`), còn nhóm chỉ trúng 1 khối nông (`p = 512`) chịu nhánh fallback mặt nạ 4D của HuggingFace SDPA khiến độ trễ thực cao hơn công thức lý tưởng ở vùng trúng nông. Toàn bộ 100 điểm đo từng yêu cầu hiển thị trực tiếp ở đồ thị scatter Tab 1 Demo.

4. **`[Bảo]` Tại sao hồi quy Decode (E1) trên A100-40GB lại có `R² = 0,5405` dù `MAPE = 2,14%`? Việc dùng `DynamicCache` `O(B·L)` hay `E3 Chunked-512` ảnh hưởng thế nào?**
   - **Trả lời**: Đây chính là **bằng chứng trực tiếp cho Hình 2 của Mooncake**! Trên A100-SXM4-40GB (`Qwen2.5-7B BF16`), pha decode bị giới hạn băng thông HBM2e (`1,56 TB/s`) nên độ trễ gần như **phẳng tuyệt đối** từ `31,42 ms` (`B = 1`) tới `30,51 ms` (`B = 64`, đạt **`2.098 tok/s`**) — sai số dự báo cực nhỏ (**`MAPE = 2,14%`**), còn `R² = 0,5405` chỉ là hệ quả toán học của mẫu số phương sai `SS_tot` siêu nhỏ trên đường cong phẳng. Đồng thời `DynamicCache` nối tensor `O(B·L)` và `E3 Chunked-512` (`97,1 ms`, `3,08×` so với `31,6 ms` phân tách) đều là cận trên bảo thủ được công bố tường minh trong `gpu_profile.json` và Mục 4.1/4.3.

5. **`[Bảo]` Tại sao hệ số giảm phụ phí Layer-wise Overlap (E2) không thể vượt quá số lớp `L_layer`, và kết quả thực đo trên A100-40GB đạt bao nhiêu?**
   - **Trả lời**: Theo định luật Amdahl trong Công thức (4), lượt truyền D2H của lớp cuối cùng (`T_xfer / L_layer`) không thể chồng lấp với phép tính nào kế tiếp nên mức giảm phụ phí bị chặn chặt bởi `≤ L_layer` (`28×` cho `Qwen2.5-7B` và `80×` cho `LLaMA-70B`). Trên **A100-SXM4-40GB** thực tế (`L=28`, Pinned PCIe `12,34 / 13,19 GB/s` — nhanh **`2,66×`** Pageable `4,65 / 4,99 GB/s`), phép đo đạt tín hiệu **SNR rất cao** (`std` prefill chỉ `0,25–0,61 ms` so với phụ phí tuần tự `8,8–70,8 ms`), ẩn hoàn toàn 27/28 lớp vào pha prefill Tensor Core và chạm cận dưới xả lớp cuối (`0,32–2,54 ms`, trung vị `0,95 ms`), đạt **`27,53×–28,00× ≤ 28` lớp** (mô phỏng giải tích `8×A800` ở 128k đạt `17,16× ≤ 80` lớp). Ở E3, phân tách cắt giảm đuôi TBT P99 **`19,99×`** (`631,0 ms → 31,6 ms`; Chunked-512 `97,1 ms`).

6. **`[Bảo]` Tại sao trong báo cáo luôn tách bạch `arXiv:2407.00079v5` (`B = 512`, `LLaMA2-70B`) với bản hội nghị FAST '25 (`B = 256`, `LLaMA3-70B`), và tại sao không băm lại trace theo `B = 256`?**
   - **Trả lời**: Vì ba tệp dấu vết công khai tại `kvcache-ai/Mooncake` [9] chỉ cung cấp mã băm `hash_ids` cố định kích thước khối `B_blk = 512` token và ẩn hoàn toàn văn bản gốc để bảo mật người dùng. Do đó mọi tái lập trực tiếp trên trace công khai phải đối chiếu chuẩn xác với mốc `B = 512` của `2407.00079v5` (LRU đạt `55,25% → 53,68% → 46,03% → 34,01%`, **`MAE = 0,15 đ%`** so với Bảng 1), còn đánh đổi kích thước khối `B_blk*` được mô hình hóa giải tích ở Công thức (A.3).

### Nhóm B — Mô phỏng, Thuật toán, Thống kê & Kiểm chứng Mã nguồn (Chủ trì: Đoàn Công Tuấn Vũ)

7. **`[Vũ]` Trong E7 Từ chối sớm dự đoán (§7.4), mô hình dự phóng thời lượng decode đồng nhất `t_d` và ngưỡng VRAM Công thức (6) khác gì `Naive ER`, và số liệu thực tế trên 23.608 yêu cầu đạt bao nhiêu?**
   - **Trả lời**: `Naive ER` chỉ nhìn tải tức thời nên nhận ồ ạt vào Prefill rồi gây tràn cụm Decode (và quá tải KV VRAM cục bộ trên A100-40GB). `Prediction-Based ER` dự phóng đồng thời tải Decode (Công thức 7, prior trung tính `128` token, Total-Time-on-Test) và ngân sách KV VRAM (Công thức 6). Trên đủ `23.608` yêu cầu `toolagent` 2×: Ref (`8P+8D`) giảm từ chối **`4.263 → 4.024 → 3.921 (-8,02%)`**, Goodput `10,94 → 11,07 → 11,13 req/s`, công lãng phí giảm **`64,79%`** (`3.590 → 1.264 GPU·s`), `σ(D): 0,0755 → 0,0749`; trên **A100-40GB (`38P+8D`)**, `Naive-ER` thoái hóa lên `2.400`, trong khi `Predictive-ER` đạt mức thấp nhất **`2.226 → 2.400 → 2.206`** (`-8,08%` vs Naive, `McNemar p < 0,001`), Goodput `53,20 → 52,77 → 53,25 req/s`, tiết kiệm **`17,88%`** công prefill (`3.993 → 3.279 GPU·s`).

8. **`[Vũ]` Trong E6, tại sao `vLLM-Chunked` phải nằm giữa `vLLM-Coupled` và `Mooncake-Full`? Thiết lập bộ đệm cục bộ cho vLLM có công bằng không?**
   - **Trả lời**: Trong `simulator.py`, `vLLM-Chunked` chia prefill theo đoạn `512` token (cả trên 8×A800 và A100-40GB để một đoạn ≤ 45% TBT SLO) với chi phí cộng thêm hợp nhất thực tế và cấp phát bộ đệm cục bộ bằng 50% VRAM KVCache vật lý mỗi nút. Kết quả đủ `23.608` yêu cầu (E6c): trên Ref, TBT SLO đạt **`55,9% < 79,8% < 100,0%`** và Goodput tăng **`+78,8%`** (`+25,4%` vs Chunked, `McNemar p < 0,001`); trên **A100-40GB** giữ nguyên thứ tự chặt **`79,3% < 89,6% < 100,0%`**, Goodput **`5,36 < 6,05 < 6,78 req/s`** (**`+26,5%`** vs Coupled, **`+12,2%`** vs Chunked). Toàn bộ 24/24 cặp hệ thống×tải ở E6a/E6b đều không bị cắt ngọn lưới tải.

9. **`[Vũ]` Biến thể mở rộng `KVCache-Adaptive` (Proposal C) giải quyết Chú thích 1 của bài báo gốc như thế nào? Nó có luôn thắng `KVCache-Centric` không?**
   - **Trả lời**: Hàm `should_migrate_hotspot()` chuẩn hóa độ nghẽn theo lợi ích tính toán ròng (`max(xfer_s, compute_savings_s)`) và tăng ngưỡng hiệu dụng `θ_eff = θ_0 (1 + λ · congestion)` khi liên kết nghẽn. Nhóm báo cáo rất trung thực: trên mạng RDMA `87 GB/s` ít nghẽn, bản thích nghi giữ tương đương ngưỡng cố định (`0,892 s ≈ 0,892 s`); nhưng trên **`conversation_trace` hiệu chuẩn A100-40GB (`12,3 GB/s`)** nó giảm TTFT **`2,48 → 2,44 s (-1,90%, p = 1,36×10⁻⁹)`**, và khi liên kết nghẽn **`5 GB/s < B_min = 5,86 GB/s`** (`congested_pcie`), nó giảm TTFT **`1,398 → 1,371 s (-1,88%, p = 7,77×10⁻⁵⁰)`**!

10. **`[Vũ]` Với `n = 5` hạt giống, mức ý nghĩa cực tiểu của kiểm định Wilcoxon hai phía là `2 / 2^5 = 0,0625 > 0,05` — sao nhóm vẫn khẳng định ý nghĩa thống kê ở `α = 0,05`?**
    - **Trả lời**: Chính xác ạ — trên `n = 5` hạt giống thì Wilcoxon hai phía không thể đạt `p < 0,05`. Vì vậy nhóm chạy **`n = 8` hạt giống độc lập** cho tải Poisson tổng hợp E6a/E6b (đạt chính xác `Wilcoxon p = 0,00781 < 0,05`), còn các dấu vết thời gian thực (`E5, E6c, E7`) dùng **Wilcoxon ghép cặp theo từng yêu cầu `req_id`** (`N = 12k–23,6k`), **block-bootstrap cửa sổ liên tục 60 giây** (CI 95% bảo toàn tự tương quan phiên) và **McNemar ghép cặp** (`p < 0,001`).

11. **`[Vũ]` Tại sao cài đặt ngây thơ của `LengthAwareCache` lại phá vỡ tính hợp lệ của KVCache tiền tố, và mốc 3 triệu token ở E4 tương ứng bao nhiêu khối?**
    - **Trả lời**: Đẩy khối đơn thuần bằng `freq × depth` sẽ đẩy khối gốc `depth = 1` trước khối sâu, tạo khối mồ côi khiến `prefix_hit << block_hit`. Sửa `LengthAwareCache` sang đẩy nút lá bảo toàn cây tiền tố cho `prefix_hit == block_hit` với **`MAE = 2,13 đ%`** (LRU `0,15 đ%`, LFU `0,26 đ%`). Tại `B_blk = 512`, đúng 3,00 triệu token bằng `5.859` khối — trên `conversation_trace`, hồ toàn cục nâng tỷ lệ trúng từ **`5,3%` lên `13,6%`** (`2,5×`).

12. **`[Vũ]` Quét băng thông liên kết (`1 → 190 GB/s`) cho thấy điều gì về điểm ngưỡng Công thức (3)?**
    - **Trả lời**: Trên hồ sơ `fast25_reference` (cấu hình đủ năng lực Decode `8P+16D`, ngưỡng Công thức 3 = `5,86 GB/s`), khi băng thông nằm dưới ngưỡng (`1–5 GB/s`), TTFT vọt lên **`838,77 → 165,68 → 18,41 s`** và Goodput chỉ `0,15 req/s`; ngay khi vượt ngưỡng sang `12,5 GB/s`, TTFT rơi mạnh xuống **`1,77 s`** còn Goodput nhảy vọt **58,8×** lên **`8,95 req/s`** và bão hòa ổn định ở **`1,13 s / 8,96 req/s`** (`190 GB/s`). Tương tự trên **A100-40GB** (`Qwen2.5-7B`, `B_min Peak = 1,10 GB/s`, `MFU-45% = 0,49 GB/s`), TTFT giảm mạnh đúng tại điểm uốn `1,0 → 2,5 → 12,5 GB/s` (`2,98 → 1,72 → 1,49 s`, bão hòa `1,48 s`), trong khi băng thông PCIe ghim thực đo **`12,34 GB/s`** vượt ngưỡng **`11,27×`** (Peak) và **`25,05×`** (MFU 45%)!

### Nhóm C — Phân công Đóng góp, Tái lập & Mở rộng (Chủ trì: Cả hai)

13. **`[Vũ]` Mở ngay `simulator.py` và `experiments.py` — giải thích vai trò trực tiếp của Tuấn Vũ trong mã nguồn và lịch sử commit GitHub?**
    - **Trả lời**: Em phụ trách toàn bộ Tầng 2: `paper_benchmarks.py` (8 công thức & mốc gốc), `simulator.py` (3 bộ đệm `LRU/LFU/LengthAware`, lập lịch `Conductor`, mô hình `Coupled/Chunked/Disagg`, và `Prediction-Based ER` §7.4), `experiments.py` (`E4–E7`, Ablations, kiểm định thống kê), cùng bộ biểu đồ `plot_figures.py`, kiểm thử `pytest` và Demo tương tác HTML — có commit ghi nhận trực tiếp dưới tài khoản GitHub của em trên nhánh `main`.

14. **`[Cả hai]` Làm sao hội đồng tin chắc các con số trong báo cáo và slide không phải dữ liệu giả (`dry-run` hay `fast_mode`)?**
    - **Trả lời**: Cả ba trình biên dịch (`build_imrad_report.py`, `build_imrad_slides.py`, `build_demo.py`) đều có cổng bảo vệ `--strict`: hệ thống **tự động báo lỗi và từ chối xuất tệp** nếu thiếu bất kỳ JSON kết quả nào, hoặc phát hiện `gpu_profile.metadata.dry_run == true`, `fast_mode == true`, `n_seeds < 5`, hay bất kỳ chuỗi `DRY-RUN` / `SMOKE` / `NaN` nào trong văn bản. Ngoài ra `pytest -v tests/` kiểm tra lại toàn bộ bất biến ngay tại chỗ.

15. **`[Cả hai]` Nếu triển khai thực tế tại doanh nghiệp với ngân sách GPU hạn chế (không có cụm RDMA 800 Gbps), khuyến nghị rút ra từ nghiên cứu là gì và hướng phát triển tiếp theo?**
    - **Trả lời**: Với bài toán chia sẻ tiền tố cao (tác nhân công cụ, RAG), hoàn toàn nên triển khai phân tách P/D kết hợp hồ KVCache ghim trên CPU-DRAM qua PCIe (`pin_memory=True, non_blocking=True` đạt `12,34 / 13,19 GB/s` trên A100-40GB — nhanh **`2,66×`** Pageable và vượt **`11,27×`** ngưỡng Công thức 3 ở năng lực đỉnh). Hướng phát triển tiếp theo của nhóm là triển khai cụm 2–4 máy chủ thật với vLLM/NCCL và tích hợp lượng tử hóa KVCache độ rộng bit thấp (như 2-bit KIVI `[11]`) để hạ sâu thêm ngưỡng băng thông Công thức (3).
