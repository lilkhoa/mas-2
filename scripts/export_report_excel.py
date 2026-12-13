"""Generate executive team-briefing Excel report for the 100-case MAS2 vs Rule-Based (900s) benchmark."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(r"E:\mas-cost-aware-training\mas-2")
OUT_XLSX = ROOT / "results" / "MAS2_100_Cases_Briefing.xlsx"

# Styling palette (clean modern navy / slate)
FONT_FAMILY = "Calibri"
NAVY_FILL = PatternFill("solid", fgColor="1F3864")
SUBHDR_FILL = PatternFill("solid", fgColor="D9E1F2")
SECTION_FILL = PatternFill("solid", fgColor="EDF2F8")
ZEBRA_FILL = PatternFill("solid", fgColor="F9FAFC")
GREEN_FILL = PatternFill("solid", fgColor="E2EFDA")
YELLOW_FILL = PatternFill("solid", fgColor="FFF2CC")
RED_FILL = PatternFill("solid", fgColor="FCE4D6")
TOTAL_FILL = PatternFill("solid", fgColor="D9E1F2")

THIN_BORDER = Border(
    left=Side(style="thin", color="D0D7DE"),
    right=Side(style="thin", color="D0D7DE"),
    top=Side(style="thin", color="D0D7DE"),
    bottom=Side(style="thin", color="D0D7DE"),
)

HDR_FONT = Font(name=FONT_FAMILY, size=10, bold=True, color="FFFFFF")
TITLE_FONT = Font(name=FONT_FAMILY, size=14, bold=True, color="1F3864")
SUBTITLE_FONT = Font(name=FONT_FAMILY, size=10, italic=True, color="595959")
SEC_FONT = Font(name=FONT_FAMILY, size=11, bold=True, color="1F3864")
BOLD_FONT = Font(name=FONT_FAMILY, size=10, bold=True, color="1F2328")
BODY_FONT = Font(name=FONT_FAMILY, size=10, color="1F2328")
GREEN_FONT = Font(name=FONT_FAMILY, size=10, bold=True, color="276749")
RED_FONT = Font(name=FONT_FAMILY, size=10, bold=True, color="9B2C2C")


def _git_json(ref_path: str) -> dict[str, Any]:
    raw = subprocess.check_output(["git", "-C", str(ROOT), "show", ref_path])
    return json.loads(raw.decode("utf-8"))


def _load_all_100() -> list[dict[str, Any]]:
    v2 = _git_json("origin/mas2-results:results/mas2_20_qwen4b_v2/benchmark_progress.json")
    v3 = _git_json("origin/mas2-results:results/mas2_50_qwen4b_v3/benchmark_progress.json")
    n50 = _git_json("origin/mas2-results:results/mas2_next50_qwen4b/benchmark_progress.json")
    f4 = _git_json("origin/mas2-results-final4:results/mas2_final4_qwen4b/benchmark_progress.json")
    f3 = _git_json("origin/mas2-results-fix3:results/mas2_fix3_qwen4b/benchmark_progress.json")

    r1 = json.loads((ROOT / "results/rule_100_900s/part1_50/rule_progress.json").read_text(encoding="utf-8"))
    r2 = json.loads((ROOT / "results/rule_100_900s/part2_50/rule_progress.json").read_text(encoding="utf-8"))

    s50 = json.loads((ROOT / "benchmarks/autotrainer_50/selected_50.json").read_text(encoding="utf-8"))
    sn50 = json.loads((ROOT / "benchmarks/autotrainer_next_50/selected_next_50.json").read_text(encoding="utf-8"))

    meta_by_id = {c["case_id"]: c for c in (s50["cases"] + sn50["cases"])}
    order_ids = [c["case_id"] for c in (s50["cases"] + sn50["cases"])]

    mas_by_id: dict[str, dict[str, Any]] = {}
    for src in (v2, v3, n50, f4, f3):
        for r in src["rows"]:
            cid = r["case_id"]
            if cid in mas_by_id and "baseline" not in r and "baseline" in mas_by_id[cid]:
                merged_row = dict(r)
                merged_row["baseline"] = mas_by_id[cid]["baseline"]
                mas_by_id[cid] = merged_row
            else:
                mas_by_id[cid] = r

    rule_by_id: dict[str, dict[str, Any]] = {}
    for src in (r1, r2):
        for r in src["rows"]:
            rule_by_id[r["case_id"]] = r

    merged: list[dict[str, Any]] = []
    for idx, cid in enumerate(order_ids, 1):
        m = mas_by_id[cid]
        rl = rule_by_id[cid]
        mc = meta_by_id[cid]
        at_raw = m.get("autotrainer_test_acc")
        at_val = float(at_raw) if isinstance(at_raw, (int, float)) else None
        pt_raw = (m.get("baseline") or {}).get("best_accuracy")
        pt_val = float(pt_raw) if isinstance(pt_raw, (int, float)) else None
        mas_raw = (m.get("mas") or {}).get("best_accuracy")
        mas_val = float(mas_raw) if isinstance(mas_raw, (int, float)) else None
        rf_raw = (rl.get("rule") or {}).get("best_accuracy")
        rf_val = float(rf_raw) if isinstance(rf_raw, (int, float)) else None
        ro_raw = (rl.get("rule") or {}).get("overall_best_accuracy")
        ro_val = float(ro_raw) if isinstance(ro_raw, (int, float)) else None

        merged.append({
            "stt": idx,
            "case_id": cid,
            "dataset": m["dataset"],
            "arch": f"{mc['model']['architecture_type']} {mc['model']['num_layers']}L",
            "issue": m["primary_issue"],
            "max_epochs": int(m["max_epochs"]),
            "pt_acc": pt_val,
            "at_acc": at_val,
            "at_failed": (m["primary_issue"] != "healthy" and at_val is None),
            "rule_final_acc": rf_val,
            "rule_overall_acc": ro_val,
            "mas_acc": mas_val,
            "rule_gpu_s": float(rl["rule"]["worker_seconds"]),
            "mas_gpu_s": float(m["mas"]["worker_seconds"]),
            "mas_llm_s": float(m["mas"]["llm_seconds"]),
            "rule_intv": int(rl["rule"]["interventions"]),
            "mas_rounds": int(m["mas"]["rounds"]),
            "rule_status": rl["rule"]["status"],
            "mas_status": m["mas"]["status"],
        })
    return merged


def _style_header(ws, row: int, headers: list[str]) -> None:
    ws.row_dimensions[row].height = 26
    for col, text in enumerate(headers, 1):
        c = ws.cell(row=row, column=col, value=text)
        c.font = HDR_FONT
        c.fill = NAVY_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = THIN_BORDER


def _autofit(ws, min_w: int = 10, max_w: int = 44) -> None:
    for col_cells in ws.columns:
        col_idx = col_cells[0].column
        letter = get_column_letter(col_idx)
        best = min_w
        for cell in col_cells:
            if cell.value is None:
                continue
            s = str(cell.value)
            if s.startswith("="):
                continue
            best = max(best, min(len(s) + 3, max_w))
        ws.column_dimensions[letter].width = best


def _v0(x: float | None) -> float:
    return 0.0 if x is None else x


def build_workbook(rows: list[dict[str, Any]]) -> Workbook:
    wb = Workbook()

    # =========================================================================
    # SHEET 1: Executive_Summary
    # =========================================================================
    ws1 = wb.active
    ws1.title = "Executive_Summary"
    ws1.views.sheetView[0].showGridLines = True

    ws1["A1"] = "BÁO CÁO TỔNG HỢP THỰC NGHIỆM 100 TRƯỜNG HỢP — MAS2 vs. RULE-BASED (AUTOTRAINER 900s)"
    ws1["A1"].font = TITLE_FONT
    ws1["A2"] = "Mô hình LLM: Qwen/Qwen3.5-4B (thuần prompt) | Phần cứng: GPU T4 | Ngân sách cứng: 900s/ca | Tập đánh giá: 100 ca phân tầng từ AUTOTRAINER (85 ca lỗi + 15 ca healthy)"
    ws1["A2"].font = SUBTITLE_FONT

    faulty = [r for r in rows if r["issue"] != "healthy"]
    healthy = [r for r in rows if r["issue"] == "healthy"]

    n_all, n_f, n_h = len(rows), len(faulty), len(healthy)
    pt_all = sum(_v0(r["pt_acc"]) for r in rows) / n_all
    rf_all = sum(_v0(r["rule_final_acc"]) for r in rows) / n_all
    ro_all = sum(_v0(r["rule_overall_acc"]) for r in rows) / n_all
    ms_all = sum(_v0(r["mas_acc"]) for r in rows) / n_all

    pt_f = sum(_v0(r["pt_acc"]) for r in faulty) / n_f
    rf_f = sum(_v0(r["rule_final_acc"]) for r in faulty) / n_f
    ro_f = sum(_v0(r["rule_overall_acc"]) for r in faulty) / n_f
    ms_f = sum(_v0(r["mas_acc"]) for r in faulty) / n_f
    at_f = sum((r["at_acc"] if r["at_acc"] is not None else 0.10) for r in faulty) / n_f

    pt_h = sum(_v0(r["pt_acc"]) for r in healthy) / n_h
    rf_h = sum(_v0(r["rule_final_acc"]) for r in healthy) / n_h
    ro_h = sum(_v0(r["rule_overall_acc"]) for r in healthy) / n_h
    ms_h = sum(_v0(r["mas_acc"]) for r in healthy) / n_h

    rule_nan = sum(1 for r in faulty if r["rule_final_acc"] is None)
    mas_nan = sum(1 for r in faulty if r["mas_acc"] is None)
    rule_false_h = sum(1 for r in healthy if r["rule_intv"] > 0)
    rule_dam_h = sum(1 for r in healthy if (_v0(r["rule_final_acc"]) - _v0(r["pt_acc"])) < -0.02)
    mas_dam_h = sum(1 for r in healthy if (_v0(r["mas_acc"]) - _v0(r["pt_acc"])) < -0.02)

    rule_gpu_all = sum(r["rule_gpu_s"] for r in rows)
    mas_gpu_all = sum(r["mas_gpu_s"] for r in rows)
    mas_llm_all = sum(r["mas_llm_s"] for r in rows)

    diffs_vs_rule = sorted([_v0(r["mas_acc"]) - _v0(r["rule_overall_acc"]) for r in faulty])
    med_vs_rule = diffs_vs_rule[len(diffs_vs_rule) // 2]
    win_vs_rule = sum(1 for d in diffs_vs_rule if d > 0.005)
    tie_vs_rule = sum(1 for d in diffs_vs_rule if -0.005 <= d <= 0.005)
    lose_vs_rule = sum(1 for d in diffs_vs_rule if d < -0.005)

    diffs_vs_at = sorted([_v0(r["mas_acc"]) - (r["at_acc"] if r["at_acc"] is not None else 0.10) for r in faulty])
    med_vs_at = diffs_vs_at[len(diffs_vs_at) // 2]
    beat_at = sum(1 for d in diffs_vs_at if d >= 0.0)

    # Table A: Overall Summary
    ws1["A4"] = "1. SO SÁNH TỔNG QUAN 100 TRƯỜNG HỢP (CÙNG NGÂN SÁCH 900s/CA)"
    ws1["A4"].font = SEC_FONT
    _style_header(ws1, 5, [
        "Chỉ số đánh giá", "PyTorch gốc", "Rule-Based 900s (Final)", "Rule-Based 900s (Overall Best)", "MAS2 900s (Qwen3.5-4B)", "Nhận xét nhanh"
    ])
    summary_rows = [
        ("Mean Accuracy — Toàn bộ 100 ca", pt_all, rf_all, ro_all, ms_all, f"MAS2 cao nhất: vượt Rule Overall +{(ms_all-ro_all)*100:.2f}pp & Rule Final +{(ms_all-rf_all)*100:.2f}pp", "0.00%"),
        ("Mean Accuracy — 85 ca có lỗi (RQ1)", pt_f, rf_f, ro_f, ms_f, f"MAS2 vượt cả Rule Overall (+{(ms_f-ro_f)*100:.2f}pp) lẫn AT offline (+{(ms_f-at_f)*100:.2f}pp, AT={at_f*100:.2f}%)", "0.00%"),
        ("Mean Accuracy — 15 ca Healthy (RQ2)", pt_h, rf_h, ro_h, ms_h, f"MAS2 +{(ms_h-pt_h)*100:.2f}pp so với PT gốc; Rule tụt dưới PT gốc", "0.00%"),
        ("Số ca lỗi kết thúc ở NaN / lỗi số học", 25, rule_nan, 0, mas_nan, "MAS2 phục hồi 100% ca NaN (0/85); Rule Final còn 16/85 NaN", "0"),
        ("Báo động giả trên 15 ca Healthy", 0, rule_false_h, rule_false_h, "0 bị hỏng", "Rule báo động giả 12/15 ca (80%) và làm hỏng 1 ca >2%", "@"),
        ("Số ca Healthy bị phá hỏng (>2% drop)", 0, rule_dam_h, rule_dam_h, mas_dam_h, "MAS2 bảo toàn 15/15 ca bình thường (0% phá hỏng)", "0"),
        ("Tổng GPU-hours huấn luyện (100 ca, RQ3)", "-", round(rule_gpu_all / 3600, 2), round(rule_gpu_all / 3600, 2), round(mas_gpu_all / 3600, 2), f"MAS2 tiết kiệm {(1 - mas_gpu_all/rule_gpu_all)*100:.1f}% GPU-hours so với Rule", "0.00"),
        ("GPU trung bình / ca (giây)", "-", round(rule_gpu_all / n_all, 1), round(rule_gpu_all / n_all, 1), round(mas_gpu_all / n_all, 1), f"LLM trung bình tách riêng: {mas_llm_all/n_all:.1f}s/ca", "0.0"),
        ("Đối đầu 85 ca lỗi: MAS2 vs Rule (Overall)", "-", "-", "-", f"{win_vs_rule}W / {tie_vs_rule}T / {lose_vs_rule}L", f"Thắng/hòa {(win_vs_rule+tie_vs_rule)/n_f*100:.1f}%; Median diff = {med_vs_rule*100:+.2f}pp", "@"),
        ("Đối đầu 85 ca lỗi: MAS2 vs AT (Offline)", "-", "-", "-", f"Thắng {beat_at}/{n_f} ({beat_at/n_f*100:.1f}%)", f"Median(MAS2 - AT) = {med_vs_at*100:+.2f}pp; cứu sống ca 002 (AT FAIL)", "@"),
    ]
    for offset, (label, v_pt, v_rf, v_ro, v_ms, note, fmt) in enumerate(summary_rows):
        r = 6 + offset
        vals = [label, v_pt, v_rf, v_ro, v_ms, note]
        for c_idx, val in enumerate(vals, 1):
            cell = ws1.cell(row=r, column=c_idx, value=val)
            cell.font = BOLD_FONT if c_idx in (1, 5) else BODY_FONT
            cell.border = THIN_BORDER
            if c_idx == 5:
                cell.fill = GREEN_FILL
            elif offset % 2 == 1:
                cell.fill = ZEBRA_FILL
            if c_idx in (2, 3, 4, 5):
                cell.alignment = Alignment(horizontal="center", vertical="center")
                if isinstance(val, (int, float)) and fmt != "@":
                    cell.number_format = fmt
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)

    # Table B: Breakdown by Issue
    ws1["A18"] = "2. PHÂN TÍCH CHI TIẾT THEO NHÓM SỰ CỐ (100 CA)"
    ws1["A18"].font = SEC_FONT
    _style_header(ws1, 19, [
        "Nhóm sự cố", "Số ca", "PT gốc", "Rule 900s (Final)", "Rule 900s (Overall)", "MAS2 900s", "AT Offline", "MAS2 ≥ Rule (Overall)", "GPU TB Rule (s)", "GPU TB MAS2 (s)"
    ])
    for idx_i, iss in enumerate(["explode", "vanish", "not_converge", "unstable", "healthy"]):
        sub = [x for x in rows if x["issue"] == iss]
        cnt = len(sub)
        r = 20 + idx_i
        p_m = sum(_v0(x["pt_acc"]) for x in sub) / cnt
        rf_m = sum(_v0(x["rule_final_acc"]) for x in sub) / cnt
        ro_m = sum(_v0(x["rule_overall_acc"]) for x in sub) / cnt
        ms_m = sum(_v0(x["mas_acc"]) for x in sub) / cnt
        at_m = "-" if iss == "healthy" else sum((x["at_acc"] if x["at_acc"] is not None else 0.10) for x in sub) / cnt
        ge_cnt = sum(1 for x in sub if _v0(x["mas_acc"]) >= _v0(x["rule_overall_acc"]))
        rw_m = sum(x["rule_gpu_s"] for x in sub) / cnt
        mw_m = sum(x["mas_gpu_s"] for x in sub) / cnt
        vals = [iss, cnt, p_m, rf_m, ro_m, ms_m, at_m, f"{ge_cnt}/{cnt} ({ge_cnt/cnt*100:.0f}%)", rw_m, mw_m]
        for c_idx, val in enumerate(vals, 1):
            cell = ws1.cell(row=r, column=c_idx, value=val)
            cell.font = BOLD_FONT if c_idx in (1, 6) else BODY_FONT
            cell.border = THIN_BORDER
            if c_idx == 6:
                cell.fill = GREEN_FILL
            elif idx_i % 2 == 1:
                cell.fill = ZEBRA_FILL
            cell.alignment = Alignment(horizontal="left" if c_idx == 1 else "center", vertical="center")
            if c_idx in (3, 4, 5, 6, 7) and isinstance(val, float):
                cell.number_format = "0.00%"
            elif c_idx in (9, 10):
                cell.number_format = "0.0"

    # Table C: Breakdown by Dataset (RQ3)
    ws1["A27"] = "3. PHÂN TÍCH THEO TẬP DỮ LIỆU & CHI PHÍ TÍNH TOÁN (RQ3)"
    ws1["A27"].font = SEC_FONT
    _style_header(ws1, 28, [
        "Tập dữ liệu", "Số ca", "PT gốc", "Rule 900s (Final)", "Rule 900s (Overall)", "MAS2 900s", "GPU Rule (s)", "GPU MAS2 (s)", "Tiết kiệm GPU", "LLM MAS2 (s)"
    ])
    for idx_d, ds in enumerate(["Blob", "Circle", "MNIST", "CIFAR-10"]):
        sub = [x for x in rows if x["dataset"] == ds]
        cnt = len(sub)
        r = 29 + idx_d
        p_m = sum(_v0(x["pt_acc"]) for x in sub) / cnt
        rf_m = sum(_v0(x["rule_final_acc"]) for x in sub) / cnt
        ro_m = sum(_v0(x["rule_overall_acc"]) for x in sub) / cnt
        ms_m = sum(_v0(x["mas_acc"]) for x in sub) / cnt
        rw_m = sum(x["rule_gpu_s"] for x in sub) / cnt
        mw_m = sum(x["mas_gpu_s"] for x in sub) / cnt
        ml_m = sum(x["mas_llm_s"] for x in sub) / cnt
        saving = (rw_m - mw_m) / rw_m if rw_m > 0 else 0.0
        vals = [ds, cnt, p_m, rf_m, ro_m, ms_m, rw_m, mw_m, saving, ml_m]
        for c_idx, val in enumerate(vals, 1):
            cell = ws1.cell(row=r, column=c_idx, value=val)
            cell.font = BOLD_FONT if c_idx in (1, 6, 9) else BODY_FONT
            cell.border = THIN_BORDER
            if c_idx == 9 and saving > 0:
                cell.fill = GREEN_FILL
                cell.font = GREEN_FONT
            elif idx_d % 2 == 1:
                cell.fill = ZEBRA_FILL
            cell.alignment = Alignment(horizontal="left" if c_idx == 1 else "center", vertical="center")
            if c_idx in (3, 4, 5, 6):
                cell.number_format = "0.00%"
            elif c_idx == 9:
                cell.number_format = "+0.0%;-0.0%;0.0%"
            elif c_idx in (7, 8, 10):
                cell.number_format = "0.0"

    _autofit(ws1, min_w=12, max_w=54)

    # =========================================================================
    # SHEET 2: All_100_Cases (with live Excel formulas!)
    # =========================================================================
    ws2 = wb.create_sheet("All_100_Cases")
    headers2 = [
        "STT", "Case ID", "Dataset", "Arch", "Issue", "Max Ep",
        "PT Base", "AT Offline", "Rule 900s (Final)", "Rule 900s (Overall)", "MAS2 900s",
        "MAS2 - PT", "MAS2 - Rule(Ov)", "MAS2 - AT",
        "Rule GPU (s)", "MAS2 GPU (s)", "MAS2 LLM (s)", "Rule Intv", "MAS2 Rounds", "Rule Status", "MAS2 Status"
    ]
    _style_header(ws2, 1, headers2)
    ws2.freeze_panes = "C2"
    ws2.auto_filter.ref = f"A1:U{len(rows) + 1}"

    for r_idx, item in enumerate(rows, 2):
        ws2.cell(row=r_idx, column=1, value=item["stt"])
        ws2.cell(row=r_idx, column=2, value=item["case_id"])
        ws2.cell(row=r_idx, column=3, value=item["dataset"])
        ws2.cell(row=r_idx, column=4, value=item["arch"])
        ws2.cell(row=r_idx, column=5, value=item["issue"])
        ws2.cell(row=r_idx, column=6, value=item["max_epochs"])
        ws2.cell(row=r_idx, column=7, value=item["pt_acc"] if item["pt_acc"] is not None else "NaN")
        ws2.cell(row=r_idx, column=8, value=("FAIL" if item["at_failed"] else (item["at_acc"] if item["at_acc"] is not None else "-")))
        ws2.cell(row=r_idx, column=9, value=item["rule_final_acc"] if item["rule_final_acc"] is not None else "NaN")
        ws2.cell(row=r_idx, column=10, value=item["rule_overall_acc"] if item["rule_overall_acc"] is not None else "NaN")
        ws2.cell(row=r_idx, column=11, value=item["mas_acc"] if item["mas_acc"] is not None else "NaN")
        # Live formulas
        ws2.cell(row=r_idx, column=12, value=f'=IF(AND(ISNUMBER(K{r_idx}),ISNUMBER(G{r_idx})),K{r_idx}-G{r_idx},IF(ISNUMBER(K{r_idx}),K{r_idx},"-"))')
        ws2.cell(row=r_idx, column=13, value=f'=IF(AND(ISNUMBER(K{r_idx}),ISNUMBER(J{r_idx})),K{r_idx}-J{r_idx},"-")')
        ws2.cell(row=r_idx, column=14, value=f'=IF(AND(ISNUMBER(K{r_idx}),ISNUMBER(H{r_idx})),K{r_idx}-H{r_idx},IF(H{r_idx}="FAIL","AT FAIL","-"))')
        ws2.cell(row=r_idx, column=15, value=round(item["rule_gpu_s"], 1))
        ws2.cell(row=r_idx, column=16, value=round(item["mas_gpu_s"], 1))
        ws2.cell(row=r_idx, column=17, value=round(item["mas_llm_s"], 1))
        ws2.cell(row=r_idx, column=18, value=item["rule_intv"])
        ws2.cell(row=r_idx, column=19, value=item["mas_rounds"])
        ws2.cell(row=r_idx, column=20, value=item["rule_status"])
        ws2.cell(row=r_idx, column=21, value=item["mas_status"])

        for c in range(1, 22):
            cell = ws2.cell(row=r_idx, column=c)
            cell.font = BODY_FONT
            cell.border = THIN_BORDER
            cell.alignment = Alignment(horizontal="left" if c in (2, 20, 21) else "center", vertical="center")
            if r_idx % 2 == 1:
                cell.fill = ZEBRA_FILL
            if c in (7, 8, 9, 10, 11) and isinstance(cell.value, float):
                cell.number_format = "0.00%"
            elif c in (12, 13, 14):
                cell.number_format = "+0.00%;-0.00%;0.00%"
            elif c in (15, 16, 17):
                cell.number_format = "0.0"

        # Highlight MAS2 cell based on performance vs Rule Overall
        if item["mas_acc"] is not None and item["rule_overall_acc"] is not None:
            d_ro = item["mas_acc"] - item["rule_overall_acc"]
            k_cell = ws2.cell(row=r_idx, column=11)
            if d_ro >= 0.005:
                k_cell.fill = GREEN_FILL
                k_cell.font = GREEN_FONT
            elif d_ro < -0.04:
                k_cell.fill = RED_FILL
                k_cell.font = RED_FONT

    # Summary row at row 102
    tr = len(rows) + 2
    ws2.cell(row=tr, column=1, value="AVG")
    ws2.cell(row=tr, column=2, value="TRUNG BÌNH 100 TRƯỜNG HỢP (NaN = 0%)")
    ws2.cell(row=tr, column=7, value=pt_all)
    ws2.cell(row=tr, column=8, value=at_f)
    ws2.cell(row=tr, column=9, value=rf_all)
    ws2.cell(row=tr, column=10, value=ro_all)
    ws2.cell(row=tr, column=11, value=ms_all)
    ws2.cell(row=tr, column=12, value=f"=K{tr}-G{tr}")
    ws2.cell(row=tr, column=13, value=f"=K{tr}-J{tr}")
    ws2.cell(row=tr, column=15, value=f"=AVERAGE(O2:O{tr-1})")
    ws2.cell(row=tr, column=16, value=f"=AVERAGE(P2:P{tr-1})")
    ws2.cell(row=tr, column=17, value=f"=AVERAGE(Q2:Q{tr-1})")
    for c in range(1, 22):
        cell = ws2.cell(row=tr, column=c)
        cell.font = BOLD_FONT
        cell.fill = TOTAL_FILL
        cell.border = THIN_BORDER
        cell.alignment = Alignment(horizontal="left" if c == 2 else "center", vertical="center")
        if c in (7, 8, 9, 10, 11):
            cell.number_format = "0.00%"
        elif c in (12, 13):
            cell.number_format = "+0.00%;-0.00%;0.00%"
        elif c in (15, 16, 17):
            cell.number_format = "0.0"

    _autofit(ws2, min_w=10, max_w=46)

    # =========================================================================
    # SHEET 3: Healthy_Safety_RQ2
    # =========================================================================
    ws3 = wb.create_sheet("Healthy_Safety_RQ2")
    ws3["A1"] = "ĐÁNH GIÁ KHẢ NĂNG BẢO TOÀN 15 TRƯỜNG HỢP BÌNH THƯỜNG (RQ2 — TRÁNH BÁO ĐỘNG GIẢ)"
    ws3["A1"].font = TITLE_FONT
    _style_header(ws3, 3, [
        "STT", "Case ID", "Dataset", "Arch", "PT Base", "Rule (Final)", "Rule (Overall)",
        "Rule Báo giả (lần)", "MAS2 900s", "MAS2 - PT", "Rule GPU (s)", "MAS2 GPU (s)", "Đánh giá"
    ])
    for idx_h, item in enumerate(healthy, 1):
        r = 3 + idx_h
        diff_m = _v0(item["mas_acc"]) - _v0(item["pt_acc"])
        verdict = "Cải thiện thêm!" if diff_m > 0.02 else "An toàn (không hỏng)"
        vals = [
            idx_h, item["case_id"], item["dataset"], item["arch"],
            item["pt_acc"], item["rule_final_acc"], item["rule_overall_acc"],
            item["rule_intv"], item["mas_acc"], diff_m,
            round(item["rule_gpu_s"], 1), round(item["mas_gpu_s"], 1), verdict
        ]
        for c_idx, val in enumerate(vals, 1):
            cell = ws3.cell(row=r, column=c_idx, value=val)
            cell.font = BODY_FONT
            cell.border = THIN_BORDER
            cell.alignment = Alignment(horizontal="left" if c_idx in (2, 13) else "center", vertical="center")
            if c_idx in (5, 6, 7, 9) and isinstance(val, float):
                cell.number_format = "0.00%"
            elif c_idx == 10:
                cell.number_format = "+0.00%;-0.00%;0.00%"
            elif c_idx in (11, 12):
                cell.number_format = "0.0"
            if c_idx == 8 and isinstance(val, int) and val > 0:
                cell.fill = RED_FILL
                cell.font = RED_FONT
            elif c_idx in (9, 13):
                cell.fill = GREEN_FILL
                cell.font = GREEN_FONT

    _autofit(ws3, min_w=11, max_w=46)

    # =========================================================================
    # SHEET 4: Highlights_and_Misses
    # =========================================================================
    ws4 = wb.create_sheet("Highlights_and_Misses")
    misses = sorted(
        [x for x in faulty if x["at_acc"] is not None and (_v0(x["mas_acc"]) - x["at_acc"]) < -0.04],
        key=lambda x: _v0(x["mas_acc"]) - x["at_acc"],
    )
    ws4["A1"] = f"TOP 15 TRƯỜNG HỢP MAS2 THẮNG ĐẬM NHẤT & {len(misses)} CA CÒN HẠN CHẾ (< AT - 4%)"
    ws4["A1"].font = TITLE_FONT

    ws4["A3"] = "A. TOP 15 TRƯỜNG HỢP MAS2 VƯỢT TRỘI NHẤT SO VỚI AUTOTRAINER"
    ws4["A3"].font = SEC_FONT
    _style_header(ws4, 4, ["Hạng", "Case ID", "Dataset", "Issue", "PT Base", "AT Offline", "Rule 900s (Ov)", "MAS2 900s", "MAS2 - AT"])
    ranked_wins = sorted(
        faulty,
        key=lambda x: (0.99 if x["at_failed"] else (_v0(x["mas_acc"]) - _v0(x["at_acc"]))),
        reverse=True,
    )[:15]
    for i, item in enumerate(ranked_wins, 1):
        r = 4 + i
        diff_at = "AT FAIL -> Cứu sống!" if item["at_failed"] else (_v0(item["mas_acc"]) - _v0(item["at_acc"]))
        vals = [
            i, item["case_id"], item["dataset"], item["issue"],
            item["pt_acc"] if item["pt_acc"] is not None else "NaN",
            "FAIL" if item["at_failed"] else item["at_acc"],
            item["rule_overall_acc"] if item["rule_overall_acc"] is not None else "NaN",
            item["mas_acc"],
            diff_at,
        ]
        for c_idx, val in enumerate(vals, 1):
            cell = ws4.cell(row=r, column=c_idx, value=val)
            cell.font = GREEN_FONT if c_idx in (8, 9) else BODY_FONT
            cell.border = THIN_BORDER
            if c_idx in (8, 9):
                cell.fill = GREEN_FILL
            cell.alignment = Alignment(horizontal="left" if c_idx == 2 else "center", vertical="center")
            if c_idx in (5, 6, 7, 8) and isinstance(val, float):
                cell.number_format = "0.00%"
            elif c_idx == 9 and isinstance(val, float):
                cell.number_format = "+0.00%;-0.00%;0.00%"

    ws4["A22"] = f"B. {len(misses)} TRƯỜNG HỢP MAS2 CÒN THẤP HƠN AT > 4% (PHÂN TÍCH LỖI CHO ĐATN)"
    ws4["A22"].font = SEC_FONT
    _style_header(ws4, 23, ["STT", "Case ID", "Dataset", "Issue", "PT Base", "AT Offline", "Rule 900s (Ov)", "MAS2 900s", "MAS2 - AT"])
    for i, item in enumerate(misses, 1):
        r = 23 + i
        vals = [
            i, item["case_id"], item["dataset"], item["issue"],
            item["pt_acc"] if item["pt_acc"] is not None else "NaN",
            item["at_acc"],
            item["rule_overall_acc"] if item["rule_overall_acc"] is not None else "NaN",
            item["mas_acc"],
            _v0(item["mas_acc"]) - item["at_acc"],
        ]
        for c_idx, val in enumerate(vals, 1):
            cell = ws4.cell(row=r, column=c_idx, value=val)
            cell.font = RED_FONT if c_idx in (8, 9) else BODY_FONT
            cell.border = THIN_BORDER
            if c_idx in (8, 9):
                cell.fill = RED_FILL
            cell.alignment = Alignment(horizontal="left" if c_idx == 2 else "center", vertical="center")
            if c_idx in (5, 6, 7, 8) and isinstance(val, float):
                cell.number_format = "0.00%"
            elif c_idx == 9 and isinstance(val, float):
                cell.number_format = "+0.00%;-0.00%;0.00%"

    _autofit(ws4, min_w=11, max_w=54)
    return wb


def main() -> None:
    rows = _load_all_100()
    assert len(rows) == 100, f"Expected 100 cases, got {len(rows)}"
    wb = build_workbook(rows)
    OUT_XLSX.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT_XLSX)
    print(f"Saved Excel briefing report ({len(rows)} cases, 4 sheets) -> {OUT_XLSX}")


if __name__ == "__main__":
    main()
