# Mooncake (USENIX FAST '25) — Reproduction & GPU-Calibrated Evaluation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BenWork17/mooncake-fast25-repro-nhom09/blob/main/notebooks/01_mooncake_colab_experiments.ipynb)

Đồ án cuối kỳ học phần **Các Hệ Thống Thông Minh (K22)** — Khoa Công nghệ Thông tin, Trường Đại học Bách Khoa, Đại học Đà Nẵng (DUT).

- **Bài báo nghiên cứu gốc**: Ruoyu Qin et al., *"Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot"*, **USENIX FAST '25** (Best Paper Award), `arXiv:2407.00079v5`.
- **Nhóm thực hiện**: **Nhóm 09**
  - Phan Gia Bảo — `102220265`
  - Đoàn Công Tuấn Vũ — `102220304`
- **Giảng viên hướng dẫn**: ThS. Ninh Khánh Duy

---

## Mục tiêu & Phương pháp tái lập

Kho mã nguồn này tái lập độc lập kiến trúc phục vụ LLM tách biệt Prefill–Decode lấy KVCache làm trung tâm (**Mooncake**) theo quy trình lai 2 tầng (*Two-Tier GPU-Calibrated Reproduction*):

1. **Tầng 1 — Đo đạc thực nghiệm GPU thực tế trên Google Colab Pro+ (A100 / L4)**:
   - Chạy mô hình ngôn ngữ mã nguồn mở kiến trúc GQA (`Qwen2.5-7B-Instruct` / `Qwen2.5-3B-Instruct`, PyTorch + HuggingFace `DynamicCache` / SDPA) để đo trực tiếp độ trễ **Prefill** theo độ dài ngữ cảnh & tỉ lệ khớp tiền tố (*prefix hit ratio*), độ trễ **Decode** theo batch size, băng thông truyền tải **GPU VRAM ↔ Pinned CPU-DRAM KVCache Pool**, nhiễu **Coupled vs. Disaggregated TBT**, và kiểm chứng đối chiếu trên lát cắt thực của trace FAST '25.
2. **Tầng 2 — Mô phỏng dựa trên Trace chính thức Mooncake FAST '25**:
   - Chạy trên toàn bộ 3 bộ trace công khai chính thức từ `kvcache-ai/Mooncake` (`conversation_trace.jsonl`, `toolagent_trace.jsonl`, `synthetic_trace.jsonl`, block size 512 token) với cả bộ tham số **hiệu chỉnh từ GPU thực tế** và **quy mô bài báo gốc** để so sánh trực tiếp, phân tích sai khác và kiểm định thống kê đa seed:
     - `vLLM-Coupled` vs. `vLLM-ChunkedPrefill` vs. `Disagg-LB` vs. `Mooncake-NoReject` vs. `Mooncake-Full (+Early Rejection)`.
     - Các thí nghiệm cắt bỏ (*ablation*): dung lượng KVCache Pool, tỉ lệ nút Prefill:Decode, băng thông mạng, chính sách thay thế (`LRU` vs. `GDSF`), và ngưỡng Early Rejection.

---

## Cấu trúc thư mục

```text
Mooncake-CK-Nhom09/
├── data/
│   ├── README.md                 # Nguồn, schema và SHA256 của 3 bộ trace FAST '25
│   └── traces/                   # conversation_trace, toolagent_trace, synthetic_trace (.jsonl)
├── src/
│   └── mooncake_repro/           # Thư viện Python: profiler GPU, loader trace, simulator, thực nghiệm
├── notebooks/                    # Notebook chạy trên Google Colab Pro+ (có fallback Kaggle)
├── results/                      # Kết quả thực nghiệm (.json, .csv) dùng trực tiếp cho báo cáo
├── figures/                      # Biểu đồ chuẩn học thuật (.png) trích vào báo cáo IMRaD & slide
├── report/                       # Mã nguồn dựng báo cáo chuẩn IMRaD (.docx)
├── slides/                       # Mã nguồn dựng slide thuyết trình 10 phút (.pptx)
├── demo/                         # Demo tương tác phục vụ phần trình bày & Q&A (5 phút)
├── tests/                        # Kiểm thử đơn vị (pytest) cho simulator, cache & parser trace
├── 09/                           # Thư mục đóng gói nộp bài Nhóm 09 (báo cáo, slide, link GitHub)
├── requirements.txt
└── README.md
```

---

## Hướng dẫn chạy nhanh (Quickstart)

### 1. Chạy cục bộ (kiểm thử & mô phỏng trên trace FAST '25)

```bash
git clone https://github.com/BenWork17/mooncake-fast25-repro-nhom09.git
cd mooncake-fast25-repro-nhom09
pip install -r requirements.txt
pytest tests/
```

### 2. Chạy thực nghiệm GPU đầy đủ trên Google Colab Pro+ (hoặc Kaggle GPU)

1. Mở notebook `notebooks/01_mooncake_colab_experiments.ipynb` bằng nút **Open in Colab** ở đầu trang (chọn Runtime **A100** hoặc **L4**).
2. Notebook tự động nhận diện môi trường (`COLAB` → `KAGGLE` → `LOCAL`), mount Google Drive để lưu checkpoint an toàn, đọc 3 bộ trace trong `data/traces/` (tự tải từ `kvcache-ai/Mooncake` nếu thiếu), chạy Tier 1 (GPU LLM profiling) và Tier 2 (trace-driven evaluation), sau đó xuất `results/` và `figures/`.

*(Hướng dẫn dòng lệnh chi tiết cho từng module sẽ được cập nhật đầy đủ khi các thành phần hoàn thiện.)*
