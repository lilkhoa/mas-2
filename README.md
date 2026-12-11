# `mas2` — Clean Multi-Agent System for Cost-Aware ML Training Supervision

`mas2` là bản thiết kế lại hoàn toàn độc lập, gọn gàng và nhất quán với thiết kế hệ thống đa tác tử (MAS) trong báo cáo đồ án — loại bỏ các luật ngưỡng cứng chắp vá và khắc phục triệt để 4 hạn chế kiến trúc phát hiện từ thực nghiệm trước đó.

## Kiến trúc tổng thể

```
Training Worker (PyTorch, fixed unsmoothed val_loss)
       │  (mỗi T epoch hoặc ngay khi NUMERICAL_ERROR)
       ▼
1. Analysis Agent (2 bước: Detection -> Diagnosis)
       │  (không ép ngưỡng cứng; đọc SharedMemory vòng kín)
       ▼
2. Planner Agent (1–3 phương án patch tối thiểu + horizon H)
       │
       ▼
3. Cost-Aware Controller
   - BudgetLedger + EMA epoch estimator (không bị kẹt trần cũ)
   - Xoay vòng họ cơ chế sau REJECT (giữ max_trials=1 tiết kiệm)
   - Co ngắn horizon H linh hoạt vừa ngân sách còn lại
       │
       ▼
4. Paired Verification (Control vs Trial từ cùng checkpoint)
       │
       ▼
5. Hybrid 2-Tier Evaluator
   - Tầng 0: Numerical Recovery (cứu NaN/Inf)
   - Tầng 1: Fast-Path PROMOTE / KEEP_MAIN (có lọc tiến bộ nội tại chống bẫy random-init)
   - Tầng 2: Gray-Zone Evaluating Agent (LLM đọc toàn bộ đường cong loss/acc khi vùng xám)
       │
       ▼
6. Closed-Loop SharedMemory (SQLite)
   - Lưu đầy đủ quỹ đạo loss/acc của từng trial cho các vòng sau
   - Exponential backoff cooldown khi KEEP_MAIN liên tiếp
```

## Cấu trúc thư mục

- `src/mas2/schemas.py` — Hợp đồng dữ liệu Pydantic, `config_hash`, `apply_changes`, `patch_family`.
- `src/mas2/llm.py` — Client vLLM chuẩn OpenAI-compatible + XGrammar JSON Schema.
- `src/mas2/memory.py` — `SharedMemory` SQLite vòng kín (lưu quỹ đạo đầy đủ + cooldown + xoay vòng họ cơ chế).
- `src/mas2/controller.py` — `BudgetLedger`, ước lượng EMA, xoay vòng họ cơ chế và co horizon theo ngân sách.
- `src/mas2/agents/analysis.py` — Analysis Agent 2 bước (`detection.txt`, `diagnosis.txt`).
- `src/mas2/agents/planner.py` — Planner Agent + trình biên dịch kiểm định kế hoạch (`planner.txt`).
- `src/mas2/agents/evaluator.py` — Hybrid 2-Tier Evaluator (`evaluator.txt` cho vùng xám).
- `src/mas2/orchestrator.py` — Vòng lặp điều phối chính gọn gàng, hỗ trợ durability & resume.
- `src/mas2/training/` — Dataset loaders (`blobs`, `circle`, `mnist`, `cifar10`, `synthetic`), model builders (`SequentialSpecModel`, `SmallCNN`), và PyTorch worker.
- `scripts/` — `import_autotrainer.py`, `run_benchmark.py`, `run_kaggle.sh`.
- `benchmarks/autotrainer_50/` — Bộ 50 ca AUTOTRAINER phân tầng tự chứa.
- `tests/test_mas2.py` — Bộ kiểm thử đơn vị và tích hợp đầu-cuối.

## Cài đặt & Kiểm thử nhanh

```bash
pip install -e ".[dev]"
pytest -q
```
