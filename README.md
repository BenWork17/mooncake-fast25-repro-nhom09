# Mooncake (USENIX FAST '25) — Tái lập Thực nghiệm & Hiệu chuẩn GPU (Nhóm 09)

- **Notebook kết quả A100 + 6 Biểu đồ (đã chạy sẵn đầy đủ output):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BenWork17/mooncake-fast25-repro-nhom09/blob/main/notebooks/02_inspect_a100_results.ipynb) · [Xem trực tiếp trên GitHub (`02_inspect_a100_results.ipynb`)](notebooks/02_inspect_a100_results.ipynb)
- **Notebook chạy lại toàn bộ thực nghiệm từ đầu trên GPU Colab (H100/A100/L4/T4):** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BenWork17/mooncake-fast25-repro-nhom09/blob/main/notebooks/01_mooncake_colab_experiments.ipynb) · [Xem mã nguồn (`01_mooncake_colab_experiments.ipynb`)](notebooks/01_mooncake_colab_experiments.ipynb)

- **Tên học phần**: Các Hệ Thống Thông Minh — Khoa Công nghệ Thông tin, Trường Đại học Bách khoa, Đại học Đà Nẵng (DUT)
- **Lớp học phần (Lớp HP)**: `22Nh15`
- **Giảng viên hướng dẫn**: **TS. Ninh Khánh Duy** (Trưởng Bộ môn Trí tuệ nhân tạo, Khoa CNTT — DUT)
- **Tên đề tài (Bài báo nghiên cứu gốc)**: Tái lập Thực nghiệm & Hiệu chuẩn GPU Kiến trúc Mooncake — Ruoyu Qin et al., *"Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot"*, **USENIX FAST '25** (Best Paper Award, pp. 155–170; ACM TOS DOI: `10.1145/3773772`; `arXiv:2407.00079v5`)
- **Kho mã nguồn**: `https://github.com/BenWork17/mooncake-fast25-repro-nhom09`
- **Nơi lưu bộ dữ liệu (Dataset)**: Thư mục [`data/traces/`](data/traces/) trong repo (đủ 3 tập nhật ký công khai USENIX FAST '25, tổng `39.632` yêu cầu / `8,18 MiB`; nguồn gốc chính thức: [`kvcache-ai/Mooncake/FAST25-release/traces`](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces); chi tiết schema & mã SHA-256 tại [`data/README.md`](data/README.md))

### Danh sách thành viên Nhóm 09 (kèm GitHub ID để theo dõi đóng góp mã nguồn)

| STT | Họ và tên | MSSV | Lớp SH | GitHub ID | Vai trò chính |
| :---: | :--- | :---: | :---: | :--- | :--- |
| 1 | **Phan Gia Bảo** | `102220265` | `22T_Nhat1` | [`@BenWork17`](https://github.com/BenWork17) | Repo, Colab A100 GPU Profiler (E1–E3b), Trace Ingestion, Phương pháp & Hiệu chuẩn |
| 2 | **Đoàn Công Tuấn Vũ** | `102220304` | `22T_Nhat1` | [`@TuanVu219`](https://github.com/TuanVu219) | Bộ mô phỏng phân tách P/D (E4–E7), Ablations, Đối chiếu FAST '25 & Demo tương tác |

### Bộ dữ liệu thực nghiệm (Dataset — Lưu trực tiếp trong [`data/traces/`](data/traces/))

Toàn bộ dữ liệu thực nghiệm được lưu sẵn trong kho mã nguồn để tái lập ngoại tuyến không cần tải lại:

| Tập dữ liệu | Vị trí trong repo | Dung lượng | Số yêu cầu | Hit tối đa (∞-cache) | SHA-256 (16 ký tự đầu) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **ToolAgent** (Trợ lý công cụ) | [`data/traces/toolagent_trace.jsonl`](data/traces/toolagent_trace.jsonl) | `4,21 MiB` | `23.608` | `55,25%` | `48a2db1a13d3bc05` |
| **Conversation** (Hội thoại nhiều lượt) | [`data/traces/conversation_trace.jsonl`](data/traces/conversation_trace.jsonl) | `2,89 MiB` | `12.031` | `36,64%` | `b8cbb061a85206d7` |
| **Synthetic** (Ngữ cảnh rất dài) | [`data/traces/synthetic_trace.jsonl`](data/traces/synthetic_trace.jsonl) | `1,08 MiB` | `3.993` | `63,96%` | `bd070915a98fc0ed` |
| **Bảng kiểm chứng toàn vẹn** | [`data/traces/MANIFEST.json`](data/traces/MANIFEST.json) & [`data/README.md`](data/README.md) | — | Tổng `39.632` | `B_blk = 512` token | Đã xác thực SHA-256 |

- **Nguồn tải gốc:** [`https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces`](https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces) (phát hành kèm bài báo USENIX FAST '25).
- **Tải tổng hợp bổ sung (`ArXiv`, `L-Eval`, `16k–128k` cho E6a/E6b):** Sinh tự động có kiểm soát bằng hạt giống cố định trong [`src/mooncake_repro/trace_loader.py`](src/mooncake_repro/trace_loader.py) (`8` hạt giống Poisson độc lập).

---

## 1. Mục tiêu & Phương pháp Tái lập Hai tầng (IMRaD)

Kho mã nguồn thực hiện **tái lập thực nghiệm độc lập, hiệu chuẩn trực tiếp trên GPU CUDA thực và đối chiếu định lượng** bảy nhóm thí nghiệm cốt lõi của Mooncake (`E1–E7` + Ablation) theo quy trình hai tầng (*Two-Tier GPU-Calibrated Reproduction*):

1. **Tầng 1 — Đo vi chuẩn trực tiếp trên GPU CUDA thực (`E1–E3b`)**:
   - **Phần cứng chạy chính thức**: **Google Colab Pro+ `NVIDIA A100-SXM4-40GB`** (`39,49 GB` VRAM, Ampere `SM 8.0`, native `bfloat16` Tensor Cores, CUDA `13.0`, `83,47 GB` CPU RAM) với hai mô hình mã nguồn mở:
     - Mô hình chính: **`Qwen/Qwen2.5-7B-Instruct`** (`L=28, d=3.584, d_ff=18.944, H_q=28, H_kv=4, g_qa=7,0, c_2=36,29, 56,0 KiB/tok = 28,0 MiB/khối 512`, `0/30` OOM lên tới `L = 16.384`).
     - Mô hình kiểm chứng mở rộng: **`Qwen/Qwen2.5-3B-Instruct`** (`L=36, 36,0 KiB/tok`, `0/30` OOM lên tới `L = 16.384`).
   - Hỗ trợ tự động đa phân hạng VRAM (`--models auto` cho H100 80 GB, A100 40/80 GB, L4 24 GB, T4 16 GB).
   - Đo bằng sự kiện phần cứng CUDA (`torch.cuda.Event`): đường cong bất đối xứng **Prefill–Decode** (`E1`), băng thông **Pinned vs. Pageable PCIe H2D/D2H** & chồng lấp theo lớp tuân thủ chặn Amdahl `T_xfer / L_layer` (`E2`), nhiễu đuôi **TBT P99 Coupled / Chunked-512 vs. Disaggregated** (`E3`), và phát lại không thiên lệch 100 yêu cầu tuần tự từ `conversation_trace.jsonl` tách riêng thời gian H2D với ghép tensor (`E3b`).
2. **Tầng 2 — Mô phỏng Sự kiện Rời rạc Hiệu chuẩn trên 3 Dấu vết Công khai FAST '25 (`E4–E7` & Ablations)**:
   - Chạy trực tiếp trên cả 3 tập dấu vết sản xuất chính thức từ `kvcache-ai/Mooncake` (`conversation_trace.jsonl`, `toolagent_trace.jsonl`, `synthetic_trace.jsonl`, `B_blk = 512` token, xác thực SHA-256 trong `data/traces/MANIFEST.json`) dưới hai hồ sơ song song (`fast25_reference` và `gpu_calibrated`):
     - **E4 (Bảng 1 gốc)**: So sánh chính sách đẩy khối **`LRU`**, **`LFU`** và **`LengthAware`** (bảo toàn tính hợp lệ cây tiền tố) từ `1k` tới `∞` khối, bao gồm đúng mốc **3 triệu token = `5.859` khối** (`B_blk = 512`) cho so sánh Global vs. Local cache.
     - **E5 (Hình 8 gốc)**: Đối chiếu `Random`, `Load-Balancing`, `Cache-Aware`, `KVCache-Centric` và biến thể mở rộng **`KVCache-Adaptive`** (điều chỉnh ngưỡng di chuyển theo độ nghẽn mạng) kèm quét độ nhạy `θ ∈ {1,25; 1,5; 2,0; 3,0; 5,0}`.
     - **E6 (Hình 11–13 gốc)**: Đánh giá đầu–cuối 5 hệ thống (`vLLM-Coupled`, `vLLM-ChunkedPrefill` 512-token, `Disagg-LB`, `Mooncake-NoReject`, `Mooncake-Full`) trên ArXiv/L-Eval (`E6a`), ngữ cảnh dài `16k–128k` (`E6b`, `n = 8` hạt giống Poisson độc lập) và dấu vết thực 20 nút `10P+10D vs. 20M` (`E6c`).
     - **E7 (Bảng 3 & Hình 9 gốc)**: Kiểm soát quá tải 2× với `Baseline`, `Naive-ER` và **`Prediction-Based Early Rejection`** (§7.4 uniform elapsed-time projection) trên chuỗi thời gian 20 phút.
     - **Ablation & Kiểm định Thống kê**: Quét tỷ lệ `P:D` (`1P+7D` → `7P+1D`), quét băng thông `1 → 190 GB/s` qua điểm ngưỡng Công thức (3) (báo cáo tường minh cả **Peak 100%** và **MFU 45%** với hệ số SwiGLU chính xác), kiểm định Wilcoxon ghép cặp theo yêu cầu (`req_id`), *block-bootstrap* 60 giây (CI 95%) và McNemar/z-test.

---

## 2. Cấu trúc Thư mục

```text
Mooncake-CK-Nhom09/
├── data/
│   ├── README.md                         # Nguồn, schema và SHA-256 của 3 bộ trace FAST '25
│   └── traces/                           # conversation_trace, toolagent_trace, synthetic_trace (.jsonl) + MANIFEST.json
├── src/
│   └── mooncake_repro/
│       ├── paper_benchmarks.py           # Mốc số liệu gốc [1, 6] & 8 công thức giải tích (Peak/MFU45, SwiGLU, Amdahl)
│       ├── trace_loader.py               # Bộ nạp & xác thực SHA-256 dấu vết FAST '25
│       ├── gpu_profiler.py               # Tầng 1: Đo vi chuẩn GPU thực E1–E3b (H100/A100/L4/T4)
│       ├── simulator.py                  # Tầng 2: Bộ mô phỏng phân tách P/D, LRU/LFU/LengthAware, ER §7.4
│       ├── experiments.py                # Điều phối thực nghiệm E4–E7, Ablations, kiểm định thống kê & --resume
│       └── plot_figures.py               # Sinh 6 hình báo cáo + 3 hình slide large-font (300 DPI)
├── notebooks/
│   ├── 01_mooncake_colab_experiments.ipynb # Notebook chạy lại từ đầu trên Colab GPU (H100/A100/L4/T4)
│   └── 02_inspect_a100_results.ipynb       # Notebook đã chạy sẵn output: chứng thực A100, bảng E1–E7 & 6 biểu đồ inline
├── results/                              # Dữ liệu kết quả thực đo (.json) dùng cho chế độ --strict
├── figures/                              # 6 biểu đồ IMRaD (fig1..fig6.png) + 3 biểu đồ slide (slide_fig5/6/8.png)
├── report/                               # Trình dựng báo cáo IMRaD chuẩn Springer LNCS (splnproc2510, 15 trang chính) & DUT
├── slides/                               # Trình dựng slide thuyết trình 10 phút (11 slides, <= 82 từ/slide)
├── demo/                                 # Trình dựng Demo tương tác HTML ngoại tuyến (0-CDN, 5 tabs)
├── docs/
│   ├── QA_DEFENSE_PLAYBOOK.md            # Kịch bản Demo 2:30 từng cú nhấp chuột & 15 câu hỏi Q&A bảo vệ
│   └── DEFENSE_CRITIQUE_LOG.md           # Nhật ký phản biện độc lập 2 vòng (Systems, Academic, Defense) & đối chiếu xử lý
├── tests/
│   └── test_mooncake_repro.py            # Bộ kiểm thử tự động (pytest) ràng buộc vật lý & hệ thống
├── 09/                                   # Thư mục đóng gói nộp bài Nhóm 09 (CHỈ chứa báo cáo + slide + link GitHub)
├── requirements.txt
└── README.md
```

---

## 3. Hướng dẫn Cài đặt & Tái lập Đầy đủ (CLI & Colab)

### Cách A — Chạy 1-Click trên Google Colab (Khuyến nghị H100 / A100 / L4)

1. Nhấn nút **Open In Colab** ở dòng *"Notebook chạy lại toàn bộ thực nghiệm từ đầu"* để mở `notebooks/01_mooncake_colab_experiments.ipynb` (hoặc mở `notebooks/02_inspect_a100_results.ipynb` để xem ngay toàn bộ output A100 đã chạy sẵn).
2. Chọn **Runtime → Change runtime type → GPU** (`H100`, `A100`, `L4` hoặc `T4`).
3. Notebook tự nhận diện môi trường (`COLAB` → `KAGGLE` → `LOCAL`) và đồng bộ mã nguồn. Mặc định `USE_DRIVE = False` (lưu tại workspace cục bộ); bật `USE_DRIVE = True` ở ô cấu hình nếu muốn lưu checkpoint bền vững sang Google Drive.
4. Chạy tuần tự toàn bộ các ô (**Run all**): notebook có hỗ trợ `--ckpt-dir` cho Tầng 1 và `--resume` cho Tầng 2 để tiếp tục an toàn nếu ngắt kết nối.

### Cách B — Chạy cục bộ (CUDA GPU hoặc CPU cho Tầng 2 & Kiểm thử)

```bash
# 1. Sao chép kho mã nguồn và cài đặt phụ thuộc
git clone https://github.com/BenWork17/mooncake-fast25-repro-nhom09.git
cd mooncake-fast25-repro-nhom09
pip install -r requirements.txt

# 2. Tầng 1: Đo vi chuẩn GPU thực (tự động chọn model theo VRAM: H100/A100/L4/T4)
python -m src.mooncake_repro.gpu_profiler --out results/gpu_profile.json --ckpt-dir results/ckpt --models auto

# (Chỉ dùng để kiểm tra cú pháp nhanh trên máy không có GPU; chế độ --strict sẽ từ chối dry-run)
# python -m src.mooncake_repro.gpu_profiler --dry-run --out _tmp/dry_gpu_profile.json

# 3. Tầng 2: Chạy toàn bộ thực nghiệm E4–E7 + Ablations trên 3 dấu vết FAST '25 (hỗ trợ --resume)
python -m src.mooncake_repro.experiments --gpu-profile results/gpu_profile.json --out-dir results --resume

# 4. Sinh toàn bộ 6 hình báo cáo + 3 hình slide (300 DPI)
python -m src.mooncake_repro.plot_figures --results-dir results --fig-dir figures

# 5. Chạy bộ kiểm thử tự động (ràng buộc Amdahl, SwiGLU Eq.3, prefix-tree E4, E6c, E7, strict guard)
pytest -v tests/

# 6. Biên dịch 3 sản phẩm cuối cùng ở chế độ --strict (từ chối tuyệt đối dry_run hoặc fast_mode)
python report/build_lncs_report.py --results-dir results --fig-dir figures --out report/BaoCao_IMRaD_Mooncake_Nhom09_LNCS.docx --strict
python slides/build_imrad_slides.py --results-dir results --fig-dir figures --out slides/Slide_Mooncake_IMRaD_Nhom09.pptx --strict --export-pdf
python demo/build_demo.py --results-dir results --out demo/Demo_Mooncake_Nhom09.html --strict
```

---

## 4. Kết quả Tái lập Thực nghiệm vs. Bài báo gốc Mooncake (`dry_run=false`, `fast_mode=false`)

Toàn bộ kết quả dưới đây thu trực tiếp từ **Google Colab Pro+ `NVIDIA A100-SXM4-40GB` (`39,49 GB` VRAM, native `BF16`, `Qwen2.5-7B-Instruct` & `3B-Instruct`)** và chạy đầy đủ 3 tập dấu vết công khai FAST '25 (`23.608` toolagent + `12.031` conversation + `3.993` synthetic, `n = 8` hạt giống Poisson; **`all_directional_matches = True` (9/9)**, **`pytest`: 16/16 PASS**):

| Thực nghiệm | Mốc Bài báo gốc (`[1, 6]`) | Kết quả Tái lập Nhóm 09 (`results/`) | Sai khác / Kiểm định |
| :--- | :--- | :--- | :--- |
| **E1 — P/D Asymmetry** | §2, Hình 2 (`LLaMA2-70B`) | `Qwen2.5-7B-Instruct` (BF16, A100-40GB): Prefill **`R² = 0,9492`** (`16k`: `1.315,6→271,0 ms`, `4,86×` @90% hit); Decode phẳng **`MAPE = 2,14%`** (`31,42→30,51 ms` @ `B=1..64`, **`2.098 tok/s`**, `R² = 0,5405`) | Khớp định tính 100% Hình 2; `0/30` OOM tới `16k` cho cả `7B` & `3B` |
| **E2 — Layer-wise & Eq. (3)** | §5.2 Hình 7 (`8,6× @128k`); FAST '25 (`5,86 / 18,57 GB/s`) | Pinned PCIe **`12,34 / 13,19 GB/s`** vs Pageable `4,65 / 4,99 GB/s` (**`2,66×`**); `B_min Peak = 1,10 GB/s` (`11,27×` headroom), `MFU-45% = 0,49 GB/s` (`25,05×`); Layer-wise **`27,53–28,00× ≤ 28`** lớp (`ε_pipe = 0,95 ms`) | Tín hiệu SNR cao (`std 0,25–0,61 ms << D2H 8,8–70,8 ms`), chặn Amdahl `≤ L_layer`; Ref `17,16× ≤ 80` lớp |
| **E3 & E3b — TBT & Calib** | §8.1.3 Hình 13 (`vLLM` đuôi > 2–3 s) | TBT P99 A100: **`631,0 ms`** (Coupled-8k) vs **`97,1 ms`** (Chunked-512, `3,08×`) vs **`31,6 ms`** (Disagg, **giảm `19,99×`**); E3b 100 req tuần tự: `MAPE = 31,62%`, `R² = 0,4213` | Trúng sâu ≥ 25% (`n=15`) nhanh **`6,74×`** (`482,3→71,6 ms`); nông 1 khối chịu nhánh 4D-mask SDPA |
| **E4 — Cache Eviction** | §4.2 Bảng 1 (`LRU 55→54→46→34%`, `LFU 50% @30k`) | `LRU 55,25→53,68→46,03→34,01%` (**`MAE = 0,15 đ%`**); `LFU 50,3% @30k` (**`MAE = 0,26 đ%`**); `LengthAware` **`MAE = 2,13 đ%`** | `prefix_tree_valid = True`; Conv 3M (`5.859` khối): Global `13,6%` vs Local `5,3%` |
| **E5 — Prefill Scheduling** | §6.2 Hình 8 (`KVC 6,26 s` vs `LB 60,41 s` vs `Rnd 92,07 s`) | Ref: `Rnd 14,95 → LB 1,97 → CA 1,07 → KVC 0,89 ≈ Adp 0,89 s`; A100 `toolagent`: `44,69 → 1,43 s`; A100 `conversation`: **`2,48 → 2,44 s (-1,90%)`**; Nghẽn `5 GB/s`: **`1,398 → 1,371 s (-1,88%)`** | `KVCache-Adaptive` thắng rõ trên A100 `conversation` (`p = 1,36×10⁻⁹`) & nghẽn `5 GB/s` (`p = 7,77×10⁻⁵⁰`) |
| **E6 — End-to-End (E6a–c)** | §8.1 Hình 11–13 (`ArXiv +20%`, `L-Eval +40%`, `16k–128k +50–525%`, `Real +75%`) | E6a (`3P+1D` / tốt nhất `2P+2D`): `ArXiv +147,4%` (`+2,7%` vs Chunked), `L-Eval +693,3%` (`+9,8%` vs Chunked); E6b: `+55,7%..+135,0%` (`24/24` không cắt ngọn, `p = 0,00781`); E6c Ref TBT SLO: **`55,9% < 79,8% < 100,0%` (`+78,8%`)** | A100-40GB E6c: **`79,3% < 89,6% < 100,0%`**, Goodput **`+26,5%`** vs Coupled (`+12,2%` vs Chunked, `McNemar p < 0,001`) |
| **E7 — Early Rejection 2×** | §7–8.2 Bảng 3 (`4.183 → 3.771 → 3.589`, `-14,20%`) | Ref (`8P+8D`): **`4.263 → 4.024 → 3.921 (-8,02%)`**, Goodput `10,94 → 11,07 → 11,13 req/s`, lãng phí **`3.590 → 1.264 GPU·s (-64,79%)`**, `σ(D): 0,0755 → 0,0749` | A100-40GB (`38P+8D`, Eq. 6 VRAM-aware): **`2.226 → 2.400 → 2.206 (-0,90% vs Base, -8,08% vs Naive)`**, tiết kiệm **`17,88%`** công prefill (`3.993→3.279 GPU·s`) |
| **Ablations (P:D & BW)** | Điểm cân bằng P:D & ngưỡng Công thức (3) | P:D tối ưu **`4P+4D`** (`4,04 req/s`); BW Ref (`8P+16D`): TTFT **`838,77 → 1,77 (@12,5) → 1,13 s`**, Goodput **`0,15 → 8,95 → 8,96 req/s`** (`58,8×`) | BW A100-40GB (`B_min = 1,10 GB/s`): TTFT **`2,98 (@1,0) → 1,49 (@12,5) → 1,48 s (@190 GB/s)`**, Goodput ổn định `5,78 → 5,80 req/s` |

> Toàn bộ dữ liệu gốc kiểm chứng nằm trong `results/gpu_profile.json`, `results/exp_*.json`, `results/comparison_vs_paper.json` và `results/summary_all.json`.

---

## 5. Phân công Nhiệm vụ & Đóng góp Cá nhân (Nhóm 09 — Lớp HP `22Nh15` — 50% / 50%)

| Thành viên (MSSV · Lớp · GitHub) | Phụ trách Mã nguồn & Thực nghiệm | Phụ trách Báo cáo, Slide & Bảo vệ | Tỷ lệ |
| :--- | :--- | :--- | :---: |
| **Phan Gia Bảo**<br>`102220265` · `22T_Nhat1`<br>[`@BenWork17`](https://github.com/BenWork17) | Khởi tạo kho GitHub, tích hợp 3 dấu vết FAST '25 & SHA-256; lập trình Tầng 1 `gpu_profiler.py` (`E1–E3b` trên GPU CUDA) và notebook `01_mooncake_colab_experiments.ipynb`; xây dựng trình dựng báo cáo IMRaD OMML (`report/*`). | Viết Mục 1 (Giới thiệu), Mục 2 (Phương pháp & 8 công thức OMML), Mục 3.1 (Vi chuẩn GPU) và Phụ lục C; trình bày **S01–S05 (`00:00–04:35`)** & Demo GitHub/Colab (`1:00`). | **50%** |
| **Đoàn Công Tuấn Vũ**<br>`102220304` · `22T_Nhat1`<br>[`@TuanVu219`](https://github.com/TuanVu219) | Lập trình Tầng 2 (`paper_benchmarks.py`, `trace_loader.py`, `simulator.py`, `experiments.py` cho `E4–E7` & Ablations); xây dựng `plot_figures.py` (9 hình 300 DPI), bộ kiểm thử `tests/test_mooncake_repro.py` và Demo tương tác ngoại tuyến `demo/build_demo.py`. | Viết Mục 3.2–3.4 (Kết quả `E4–E7` & Bảng đối chiếu bài báo gốc), Mục 4 (Thảo luận & lý giải 5 nguyên nhân Δ), Phụ lục A–B; trình bày **S06–S11 (`04:35–09:25`)** & Demo HTML (`1:30`). | **50%** |

---

## 6. Checklist Chia sẻ Giảng viên & Nộp bài Cuối kỳ (Hạn `20:00 13/12`)

- [ ] **Chia sẻ kho GitHub TRƯỚC giờ nộp**: Đảm bảo kho công khai và đã mời cộng tác tài khoản giảng viên **`ninhkhanhduy@gmail.com`** (*Settings → Collaborators → Add people*).
- [ ] **Lịch sử commit minh bạch hai thành viên**: Xác nhận lịch sử commit trên nhánh `main` ghi nhận đóng góp thực tế của cả **Phan Gia Bảo** và **Đoàn Công Tuấn Vũ**.
- [ ] **Kiểm định `--strict` & `pytest`**: Chạy `pytest -v tests/` (100% PASS) và biên dịch đủ Báo cáo, Slide, Demo từ dữ liệu thực (`dry_run=false`, `fast_mode=false`).
- [ ] **Thư mục nộp bài `09/`** (tải lên trong khung 5 phút lúc `20:00 13/12` — **KHÔNG** đưa mã nguồn vào thư mục `09/`):
  - `BaoCao_IMRaD_Mooncake_Nhom09_LNCS.pdf` (và `.docx`, chuẩn Springer LNCS `splnproc2510`, 15 trang chính + 4 trang phụ lục)
  - `Slide_Mooncake_IMRaD_Nhom09.pptx` (và `.pdf`)
  - `GitHub_Link_Nhom09.txt` (chứa đường dẫn `https://github.com/BenWork17/mooncake-fast25-repro-nhom09`)
- [ ] **Bản cứng (Hard-copy)**: Vì tổng số trang (báo cáo chính + phụ lục) > 15 trang → **đóng bìa mềm** theo đúng quy định của giảng viên.
