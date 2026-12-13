# vuprj — Nghiên cứu bài báo gốc Mooncake (arXiv:2407.00079v5)

Thư mục này là không gian nghiên cứu độc lập (`vuprj/`) phân tích chi tiết bài báo gốc **Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving** (Moonshot AI & Tsinghua University, arXiv:2407.00079v5), **không thay đổi bất kỳ tệp nào của dự án chính**.

## Thông tin bài báo gốc

- **Tiêu đề:** *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*
- **Tác giả:** Ruoyu Qin, Zheming Li, Weiran He, Mingxing Zhang, Yongwei Wu, Weimin Zheng, Xinran Xu
- **Đơn vị:** Moonshot AI (Kimi) & Tsinghua University (MadSys)
- **Bản thảo:** `arXiv:2407.00079v5 [cs.DC]`
- **Trace mã nguồn mở:** `https://github.com/kvcache-ai/Mooncake`

## Cấu trúc thư mục `vuprj/`

```text
vuprj/
├── README.md
├── docs/
│   ├── 01_paper_summary_and_architecture.md   # §1–§5: Động lực, Kiến trúc tách rời, Trace thực tế, Prefill Pool (CPP & Layer-wise)
│   ├── 02_scheduling_and_overload_analysis.md # §6–§7: Thuật toán 1 (KVCache-centric Scheduling), Hot-spot Migration, Overload & Early Rejection
│   └── 03_evaluation_and_future_work.md       # §8–§11: Thực nghiệm (Public, Simulated, Real, Overload), Related Work & Future Work
├── sim/
│   ├── __init__.py
│   ├── kvcache_policies.py                    # Cài đặt tham khảo PrefixHash (Fig. 3) & LRU / LFU / LengthAwareCache (§4.2)
│   └── conductor_scheduler.py                 # Cài đặt tham khảo Algorithm 1 (§6) & Overload Rejection (§7)
└── tests/
    └── test_mooncake_concepts.py              # Bộ unit test (chỉ dùng Python stdlib) kiểm chứng các cơ chế cốt lõi
```

## Tóm tắt nhanh các đóng góp chính của bài báo

1. **Kiến trúc tách rời lấy KVCache làm trung tâm (KVCache-centric Disaggregated Architecture):** Tách biệt cụm Prefill và cụm Decoding, đồng thời tận dụng tài nguyên CPU, DRAM, SSD và RDMA chưa dùng hết của cụm GPU để xây dựng **Distributed KVCache Pool**.
2. **Thiết kế Prefill Pool cho ngữ cảnh dài (§5):** Kết hợp **Chunked Pipeline Parallelism (CPP)** (giảm chi phí giao tiếp liên nút so với Sequence Parallelism) và **Layer-wise Prefill** (chồng lấp truyền/lưu KVCache với tính toán theo từng tầng, giảm chi phí chiếm dụng VRAM $S \times T$).
3. **Lập lịch lấy KVCache làm trung tâm (§6 — Algorithm 1):** Bộ lập lịch toàn cục **Conductor** cân bằng giữa độ dài khớp prefix cache, thời gian chờ hàng đợi (`T_queue`), thời gian tính prefill (`T_prefill`) và thời gian truyền cache (`T_transfer`), kết hợp nhân bản tự động các khối nóng (**heuristic-based hot-spot migration**).
4. **Lập lịch hướng quá tải (§7 — Overload-oriented Scheduling):** Phát hiện hiện tượng dao động tải ngược pha (*anti-phase load fluctuation*) khi dùng Early Rejection thuần túy và khắc phục bằng **Early Rejection Based on Prediction** ở mức hệ thống (giả định thời gian decode đồng nhất $t_d$).
5. **Kết quả nổi bật (§8):** Trên tập mô phỏng ngữ cảnh dài đạt tăng thông lượng tới **525%** so với vLLM trong khi vẫn thỏa SLO; trên tải thực tế của Kimi xử lý nhiều hơn **75%** số yêu cầu; trong kịch bản quá tải 2× giảm số yêu cầu bị từ chối từ **4,183** (Baseline) xuống **3,589** (Prediction-based Early Rejection).

## Chạy kiểm thử tham khảo

Chỉ sử dụng thư viện chuẩn của Python 3 (không cần cài thêm gói ngoài):

```bash
python -m unittest discover -s vuprj/tests -v
```
