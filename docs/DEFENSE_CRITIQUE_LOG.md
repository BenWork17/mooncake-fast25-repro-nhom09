# Nhật ký Phản biện Thử Độc lập & Xử lý (2-Round Mock Defense Audit Log) — Nhóm 09

- **Đề tài**: Tái lập Thực nghiệm & Hiệu chuẩn GPU cho Kiến trúc Mooncake (USENIX FAST '25)
- **Nhóm 09 (`22T_Nhat1`)**: **Phan Gia Bảo (`102220265`)** · **Đoàn Công Tuấn Vũ (`102220304`)** — **GVHD**: **TS. Ninh Khánh Duy**
- **Quy trình kiểm định**: Ba phản biện viên độc lập (*Systems/ML-Infra Critic*, *Academic/IMRaD Critic*, *Defense/Demo Critic*) đánh giá toàn bộ mã nguồn, kết quả GPU thực, biểu đồ, báo cáo IMRaD, slide bảo vệ và trình diễn ngoại tuyến qua **2 vòng phản biện đầy đủ**.

---

## Tổng quan Kết quả Hai Vòng Phản biện

| Vòng phản biện | Systems / ML-Infra | Academic / IMRaD | Defense / Slides & Demo | Trạng thái tổng thể |
| :--- | :---: | :---: | :---: | :--- |
| **Vòng 1 (Initial Full Audit)** | 12 phát hiện (`S-C1..S-C12`) | 12 phát hiện (`A-C1..A-C12`) | 14 phát hiện (`D-C1..D-C14`) | Đã khắc phục 38/38 trong Wave 1–3 (`fbed10e`..`acf9cff`) |
| **Vòng 2 (Re-Defense Audit)** | 2 nghiêm trọng, 2 trung bình, 2 nhỏ (`S2-C1..S2-C6`) | 0 nghiêm trọng, 3 trung bình, 1 nhỏ (`A2-C1..A2-C4`) | **0 nghiêm trọng, 0 trung bình**, 4 nhỏ (`D2-C1..D2-C4`) — **APPROVED FOR DEFENSE** | Đã khắc phục toàn bộ 14/14 (`b70850c`, `dc0dc1a`, `0c01280`, `29cbb2a`) |
| **Vòng 3 & Nâng cấp A100-40GB** | **APPROVED FOR DEFENSE** + Nâng cấp A100 `7B+3B BF16` | **APPROVED FOR DEFENSE** + Kiểm duyệt lại 9 hình A100 | **APPROVED FOR DEFENSE** + Biên dịch `--strict` A100 | Hoàn tất nâng cấp Colab Pro+ **`NVIDIA A100-SXM4-40GB`** (`7819725`, `23648a3`, `6cd553c` + deliverables cuối) |

---

## Phần I. Vòng 1 — Khắc phục 38 Phát hiện (Commits `fbed10e` → `acf9cff`)

### 1.1. Systems & ML-Infra (`S-C1` – `S-C12`)

| Mã | Mức độ | Phát hiện chính | Biện pháp xử lý kỹ thuật | Commit xác thực |
| :--- | :---: | :--- | :--- | :---: |
| `S-C1` | Nghiêm trọng | Mô hình E7 Từ chối sớm ban đầu dùng ngưỡng giản lược chưa khớp dự phóng §7.4 | Cài đặt dự phóng thời lượng decode đồng nhất §7.4 (`Total-Time-on-Test`) + phân bổ water-filling | `7246f4e`, `ea63993` |
| `S-C2` | Nghiêm trọng | `vLLM-ChunkedPrefill` chưa mô hình hóa đầy đủ phân đoạn 512 token & cache cục bộ công bằng | Chuẩn hóa chia đoạn 512 tok (tự hiệu chỉnh 128 tok trên GTX 1650) + 50% VRAM KVCache cục bộ | `7246f4e`, `ea63993` |
| `S-C3` | Nghiêm trọng | `LengthAwareCache` đẩy theo `freq × depth` làm gãy cây tiền tố (`prefix_hit << block_hit`) | Viết lại cơ chế đẩy nút lá bảo toàn tính hợp lệ cây tiền tố (`prefix_tree_valid = True`, MAE `2,13 đ%`) | `7246f4e` |
| `S-C4` | Nghiêm trọng | Chồng lấp theo lớp (Eq. 4) chưa chặn trên theo định luật Amdahl `≤ L_layer` | Cưỡng bức chặn dưới lượt xả lớp cuối `T_xfer / L_layer` + kiểm thử tự động `pytest` | `7246f4e`, `5647745` |
| `S-C5` | Nghiêm trọng | Công thức (3) chưa phân biệt Peak 100% vs MFU 45% và hệ số SwiGLU `c₂` của Qwen2.5 | Tính chính xác `c₂ = 4 + 4/g_qa + 6 d_ff/d` và xuất song song cả hai mốc Peak 100% & MFU 45% | `7246f4e` |
| `S-C6` | Trung bình | Kiểm định Wilcoxon trên `n = 5` hạt giống có `p_min = 0,0625 > 0,05` | Nâng `n = 8` hạt giống Poisson (`p = 0,00781`); dùng Wilcoxon ghép cặp `req_id`, block-bootstrap 60 s & McNemar cho dấu vết thực | `7246f4e`, `a5d21da` |
| `S-C7` | Trung bình | Mốc 3 triệu token tại E4 dùng xấp xỉ `10.000` khối thay vì `5.859` khối (`B=512`) | Thêm chính xác mốc `5.859` khối (`3.000.000 / 512`) cho Global vs Local cache (`5,3% → 13,6%`) | `7246f4e`, `a5d21da` |
| `S-C8` | Nghiêm trọng | Đo GPU Tầng 1 cần đồng bộ luồng CUDA xen kẽ để loại trôi nhiệt ở E2b | Chạy xen kẽ `(prefill, serialized, layerwise)` trên cùng vòng lặp kèm `torch.cuda.Event` | `fbed10e`, `74023f8` |
| `S-C9` | Nghiêm trọng | GTX 1650 (Turing `sm_75` TU117) thiếu Tensor Core nên FP16 chậm gấp 10× FP32 | Bổ sung kiểm định GEMM `2048×2048` tự chọn FP32 SIMT (`2,96` vs `0,29 TFLOPS`) + bảng cấu hình `4–80 GB` VRAM | `fbed10e`, `74023f8` |
| `S-C10` | Trung bình | E5 cần kiểm chứng vùng tắc nghẽn PCIe cho biến thể `KVCache-Adaptive` (Chú thích 1) | Bổ sung kịch bản `congested_pcie` (`5 GB/s`) song song `fast25_reference` và `gpu_calibrated` | `7246f4e`, `ea63993` |
| `S-C11` | Trung bình | Bộ kiểm thử `pytest` cần khóa chặt bất biến vật lý, thứ tự hệ thống & cổng `--strict` | Nâng cấp 16 bài kiểm thử tự động trong `tests/test_mooncake_repro.py` (16/16 PASS) | `5647745` |
| `S-C12` | Nghiêm trọng | E3b phát lại cần lát cắt không thiên lệch và tách thời gian H2D với ghép tensor | Chuyển sang 100 yêu cầu đầu tiên theo thời gian thực (`unbiased_chronological_first_100`), ghi đủ `MAPE/P95/Max` | `fbed10e`, `74023f8` |

### 1.2. Academic & IMRaD (`A-C1` – `A-C12`)

| Mã | Mức độ | Phát hiện chính | Biện pháp xử lý | Commit xác thực |
| :--- | :---: | :--- | :--- | :---: |
| `A-C1` | Nghiêm trọng | Không được dựng sản phẩm cuối từ dữ liệu `dry_run` hoặc `fast_mode` | Cài cổng cứng `--strict` từ chối tuyệt đối `dry_run=True`, `fast_mode=True`, `n_seeds < 5` | `6ed260b` |
| `A-C2` | Nghiêm trọng | Phân biệt rõ `arXiv:2407.00079v5` (`LLaMA2-70B, B=512`) vs USENIX FAST '25 (`LLaMA3-70B, B=256`) | Chuẩn hóa Bảng 1, Mục 1 và Mục 4.1 (nguyên nhân #5) tách bạch hai phiên bản công bố | `6ed260b` |
| `A-C3` | Trung bình | Công thức trong Mục 2 phải nằm gọn trong [5, 10] và định dạng OMML chuẩn Word | Giữ đúng 8 công thức lõi trong Mục 2 + 4 công thức Phụ lục A = `12/12` native OMML | `6ed260b` |
| `A-C4` | Trung bình | Biểu đồ in báo cáo và biểu đồ slide cần phân biệt cỡ chữ và đạt 300 DPI | Tách 6 hình báo cáo (`fig1..fig6`) và 3 hình slide phông lớn (`slide_fig5/6/8`), 300 DPI | `5647745`, `a5d21da` |
| `A-C5..A-C10` | Trung bình | Chính xác tên GVHD (`TS. Ninh Khánh Duy`), lớp (`22T_Nhat1`), câu diễn đạt nhạy dấu (`sign_phrase`), tách trích dẫn Llama 3 `[7]` & Qwen2.5 `[8]`, bảng B.1–B.4 động 100% | Cập nhật toàn bộ trình sinh báo cáo `report/build_imrad_report.py` & `style_tokens.py` | `6ed260b` |
| `A-C11..A-C12` | Trung bình | Ngân sách trang chính phải chặt trong 12–15 trang, phụ lục ≤ 20 trang, không rò rỉ markdown/ASCII | Đạt đúng **13 trang chính + 4 trang Phụ lục = 18 trang** (đóng bìa mềm), `0` lỗi rò rỉ | `6ed260b` |

### 1.3. Defense, Slides & Demo (`D-C1` – `D-C14`)

| Mã | Mức độ | Phát hiện chính | Biện pháp xử lý | Commit xác thực |
| :--- | :---: | :--- | :--- | :---: |
| `D-C1..D-C5` | Nghiêm trọng–TB | Slide quá dày chữ, cần khớp slot 10 phút + 5 phút Demo/Q&A, chia đúng 50/50 Bảo–Vũ, xóa tệp nháp cũ | Hoàn thiện 11 slide (`81,2 từ/slide <= 85`, `9,42 phút` nói, Bảo S01–S05 / Vũ S06–S11), xóa `m3_*` | `c9ab023` |
| `D-C6..D-C9` | Trung bình | Demo HTML phải chạy 100% ngoại tuyến (0 CDN), thanh tab gọn 1 dòng ở 1280px, nút tương tác E3b/TBT/ER thực | Dựng `demo/Demo_Mooncake_Nhom09.html` single-file 0-CDN, kiểm tra cú pháp `node --check` PASS | `9350d4f` |
| `D-C10..D-C14` | Trung bình | Hoàn thiện `README.md`, kịch bản Demo 2:30 + Top 15 Q&A, thư mục nộp bài `09/` không chứa mã nguồn | Xuất `README.md`, `docs/QA_DEFENSE_PLAYBOOK.md`, đóng gói gọn thư mục `09/` | `acf9cff` |

---

## Phần II. Vòng 2 — Tinh chỉnh Tiền Bảo vệ (Round-2 Polish — Commits `b70850c`, `dc0dc1a` & Deliverables)

### 2.1. Systems & ML-Infra (`S2-C1` – `S2-C6`, xác thực tại `b70850c` & `dc0dc1a` — 16/16 `pytest` PASS)

| Mã | Mức độ | Phát hiện Vòng 2 | Biện pháp xử lý cuối cùng |
| :--- | :---: | :--- | :--- |
| `S2-C1` | Nghiêm trọng | Mô hình `vllm_chunked` trong E6a/E6b cần phản ánh đúng vật lý chia đoạn hợp nhất (như E6c) và mở rộng lưới tải tránh cắt ngọn | Hiệu chỉnh `simulator.py` & `experiments.py` hợp nhất vật lý `vllm_chunked`, mở lưới tải E6a/E6b (**24/24 cặp không cắt ngọn**), tách `coupled_isolate_long_context >= 65536` (`b70850c`, `dc0dc1a`) |
| `S2-C2` | Nghiêm trọng | Đường cong Goodput theo băng thông (Bảng B.4) có đoạn đảo chiều do cấu hình nút thiếu cân bằng pha Decode | Chuyển khảo sát băng thông sang `8P+16D` cho đường cong đơn điệu tuyệt đối: TTFT `838,77 → 1,77 → 1,13 s`, Goodput **`0,15 → 8,95 → 8,96 req/s`** (**58,8×** qua ngưỡng Eq. 3, `b70850c`, `dc0dc1a`) |
| `S2-C3` | Trung bình | Trường `pd_imbalance_std` thực chất đo độ lệch chuẩn tải cụm Decode `σ(D)`, và E7 cần prior trung tính `128` token + ghi chú cấu hình `29P+8D` sạch | Đổi toàn bộ nhãn hiển thị thành **`σ(D)`** (*độ lệch chuẩn tải cụm Decode*); chuẩn hóa prior trung tính `128` token & ước lượng TTT không thiên lệch (Ref `4.263 → 3.921 (-8,02%)`, lãng phí `-64,79%`; GTX 1650 `29P+8D`: `2.471 → 2.182 (-11,70%)`, thắng cả `Naive-ER`, `b70850c`, `dc0dc1a`) |
| `S2-C4` | Trung bình | Cần căn chỉnh quét độ nhạy `θ` và cổng ròng chống nghẽn của `KVCache-Adaptive` | Chuẩn hóa độ nghẽn theo lợi ích ròng `max(xfer_s, compute_savings_s)` & căn chỉnh `theta_sensitivity_sweep`: nghẽn `5 GB/s` giảm `1,398 → 1,371 s` (`p = 7,77×10⁻⁵⁰`), `theta_sweep` `1,732 s` vượt mặc định `θ = 2,0` (`1,736 s`) (`b70850c`, `dc0dc1a`) |
| `S2-C5` | Nhỏ | Trên GTX 1650 FP32 (`T_prefill ~ 0,9–6,4 s >> T_D2H ~ 4,5–36 ms`), giá trị thô E2b `layerwise_overhead_raw_ms ≤ 0 ms` nằm trong `< 1σ` nhiễu nền prefill | Công bố minh bạch giới hạn SNR thấp trên GTX 1650 tại Mục 3.1, Mục 4.1 và Playbook Q5 (không đo lại GPU), bổ sung đối chứng đường cong giải tích `8×A800` (`17,16× ≤ 80` lớp) |
| `S2-C6` | Nhỏ | Chú thích văn bản trong `notebooks/01_mooncake_colab_experiments.ipynb` còn ghi `5-Seed` và `6 biểu đồ` cũ | Đồng bộ `scripts/build_notebook.py` & notebook sang `Full 8-Seed`, `9 biểu đồ (6 hình báo cáo + 3 hình slide)` và chú thích GEMM `float16` vs `float32` SIMT |

### 2.2. Academic & IMRaD (`A2-C1` – `A2-C4`)

| Mã | Mức độ | Phát hiện Vòng 2 | Biện pháp xử lý cuối cùng |
| :--- | :---: | :--- | :--- |
| `A2-C1` | Trung bình | Chi tiết nhãn hình: `L=512` ở Hình 1b, `321,6` ở Hình 1e, `+8,2 đ.%` ở Hình 2b, vị trí chú giải Hình 4f/4c và `4×200G` ở Hình 6b | Cập nhật `src/mooncake_repro/plot_figures.py` và tái xuất toàn bộ 9 hình 300 DPI |
| `A2-C2` | Trung bình | Chú thích Hình 3 ghi *"hai hồ sơ"* dù hình có 3 ô; số liệu `congested_pcie` xuất hiện ở Mục 4.2 trước Mục 3.2; cần báo cáo thêm E7 `gpu_calibrated` và giải thích ngắn gọn E6a/E6b, Bảng B.4 & quá tải nhẹ ở Mục 4.1 | Bổ sung đầy đủ số liệu `gpu_calibrated` & `congested_pcie` vào Mục 3.2, E7 `gpu_calibrated` & lộ trình đầy đủ Bảng B.4 vào Mục 3.3, sửa chú thích Hình 3 thành **3 kịch bản**, và bổ sung lý giải định lượng vào Mục 4.1 |
| `A2-C3` | Trung bình | Không đồng nhất thuật ngữ *"cắt giảm"* vs *"cắt bỏ"* (Ablation), *"theo lớp"*, và cụm ba dấu ngoặc đóng `)))` trong Tóm tắt | Thống nhất 100% thuật ngữ **`cắt bỏ`** và **`theo lớp`** trên Báo cáo, Biểu đồ, Slide, Demo & Playbook; viết gọn câu Tóm tắt loại bỏ hoàn toàn ngoặc lồng và cụm thừa |
| `A2-C4` | Nhỏ | Ký hiệu `T_{q}(i)` vs `T_{queue}(i)` (Eq. 5 / Slide S04), khoảng mẫu `N = 12.031` vs `12.000–23.608`, và tránh công thức `(8)` / `(A.4)` mồ côi đầu trang | Đồng nhất `T_{queue}(i)` và `N = 12.000–23.608`; bật `keep_with_next=True` cho toàn bộ đoạn dẫn trước Công thức `(1)–(8)` và `(A.1)–(A.4)` |

### 2.3. Defense, Slides & Demo (`D2-C1` – `D2-C4` — Trạng thái: **APPROVED FOR DEFENSE**)

| Mã | Mức độ | Phát hiện Vòng 2 | Biện pháp xử lý cuối cùng |
| :--- | :---: | :--- | :--- |
| `D2-C1` | Nhỏ | Nhãn chú thích đường `y = x` trên đồ thị SVG Tab 1 E3b bị cắt nhẹ sát mép phải | Neo `text-anchor="end"` tại biên `W - padR` trong `demo/build_demo.py` |
| `D2-C2` | Nhỏ | Nhãn dropdown Tab 3 Demo ghi `10 GB/s` thay vì băng thông thực `5 GB/s` của hồ sơ `congested_pcie` | Gắn động `transfer_bw_gbps` từ `exp_e5_scheduling.json` vào nhãn dropdown (`5 GB/s`) |
| `D2-C3` | Nhỏ | Thư mục nộp bài `09/` cần có đủ bản `Slide_Mooncake_IMRaD_Nhom09.pdf` như mô tả trong `README.md` | Đóng gói đầy đủ 5 tệp chuẩn trong `09/` (`.docx`, `.pdf`, `.pptx`, `Slide_*.pdf`, `GitHub_Link_Nhom09.txt`, không chứa mã nguồn) |
| `D2-C4` | Nhỏ | Lệch làm tròn `0,1` đơn vị do quy tắc round-half-to-even của IEEE float (`147,3` vs `147,4%`) | Chuẩn hóa hàm làm tròn `ROUND_HALF_UP` (Python `Decimal` + JS `roundHalfUp`) thống nhất 100% giữa Báo cáo, Slide, Demo, `README.md` và `QA_DEFENSE_PLAYBOOK.md` (`0c01280`, `29cbb2a`) |

---

## Phần III. Vòng 3 Sign-Off & Nâng cấp Phần cứng Lên Google Colab Pro+ `NVIDIA A100-SXM4-40GB`

Sau khi cả ba phản biện viên độc lập (*Systems*, *Academic*, *Defense*) đồng thuận **`APPROVED FOR DEFENSE`** ở Vòng 3 trên bản nguyên mẫu cục bộ ban đầu (`GTX 1650 4 GB`, `Qwen2.5-0.5B`), nhóm đã nâng cấp toàn bộ Tầng 1 và Tầng 2 lên phần cứng máy chủ **Google Colab Pro+ `NVIDIA A100-SXM4-40GB`** (`39,49 GB` VRAM, Ampere `SM 8.0`, native `bfloat16` Tensor Cores, `83,47 GB` CPU RAM) nhằm loại bỏ hoàn toàn giới hạn VRAM 4 GB và độ phân giải SNR thấp ở E2b:

| Hạng mục nâng cấp A100-40GB | Chi tiết kỹ thuật & Kết quả xác thực (`9/9` directional matches, `16/16` `pytest` PASS) | Commit |
| :--- | :--- | :---: |
| **Tầng 1 GPU thật (`Qwen2.5-7B` + `3B` BF16)** | Đo trực tiếp `411,5 s` trên `NVIDIA A100-SXM4-40GB`: `0/30` OOM tới `L=16.384` cho cả 7B (`56,0 KiB/tok`, `L=28`) và 3B (`36,0 KiB/tok`, `L=36`); Decode phẳng `31,42 → 30,51 ms` (`2.098 tok/s` @ `B=64`, **`MAPE = 2,14%`**); Pinned PCIe **`12,34 / 13,19 GB/s`** (**`2,66×`** Pageable, `B_min = 1,10 GB/s`, headroom `11,27×`); Layer-wise SNR cao **`27,53–28,00× ≤ 28`** lớp (`ε_pipe = 0,95 ms`); TBT P99 **`631,0 → 31,6 ms`** (`19,99×`, Chunked-512 `97,1 ms`); E3b hit sâu ≥ 25% nhanh **`6,74×`** (`482,3 → 71,6 ms`). | `7819725` |
| **Cổng E1 Flat-Decode MAPE & E7 Eq. (6) VRAM-Aware** | Bổ sung cổng kiểm định `decode_mape_pct <= 10%` cho đường cong decode phẳng (giải thích đúng `R² = 0,5405` khi `SS_tot` siêu nhỏ trên A100) và tích hợp dự phóng ngân sách KV VRAM Công thức (6) vào `Predictive-ER` (`38P+8D`: **`2.226 → 2.400 → 2.206`**, vượt cả `Naive-ER` bị quá tải VRAM, tiết kiệm **`17,88%`** công prefill). | `23648a3` |
| **Tầng 2 Full 8-Seed & 9 Hình A100 (300 DPI)** | Chạy đầy đủ không `--fast` toàn bộ 3 dấu vết FAST '25 trên tham số A100-40GB (`E5 conversation` Proposal C thắng `2,48 → 2,44 s`, `p = 1,36×10⁻⁹`; `E6c A100` `79,3% < 89,6% < 100,0%`, `+26,5%`; `BW A100` điểm uốn `B_min = 1,10 GB/s`: `2,98 → 1,49 → 1,48 s`), tinh chỉnh nhãn 4 hình theo thang A100 (`fig1`, `fig3`, `fig4`, `fig5`/`slide_fig8`) và kiểm duyệt thị giác 9/9 hình sạch lỗi. | `6cd553c`, `4ee799d` |
| **Biên dịch `--strict` A100 & Đóng gói `09/`** | Tái biên dịch toàn bộ Báo cáo IMRaD (`.docx`/`.pdf`), 11 Slide (`.pptx`/`.pdf`), Demo HTML 0-CDN, `README.md`, `QA_DEFENSE_PLAYBOOK.md` và đồng bộ 5 tệp SHA-256 trong `09/` hoàn toàn từ dữ liệu thực A100-40GB. | Final A100 deliverables |

