#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_pipeline.py
===============
Điều phối viên tổng thể (Master Pipeline Orchestrator) cho thư mục `preprocessing mri dynamic`:
  Tự động chạy tuần tự 5 mô-đun chuẩn hóa Tiền xử lý, Tái tuyển chọn Lâm sàng & Tuyển chọn đặc trưng MRI:
    1. 01_prepare_cohort.py
    2. 00_reselect_clean_clinical_core.py
    3. 02_split_nested_folds.py
    4. 03_nested_survival_feature_selection.py
    5. 04_verify_pipeline.py
"""

import sys
import subprocess
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

BASE_DIR = Path(__file__).resolve().parent

MODULES = [
    "01_prepare_cohort.py",
    "00_reselect_clean_clinical_core.py",
    "02_split_nested_folds.py",
    "03_nested_survival_feature_selection.py",
    "04_verify_pipeline.py",
]


def run_all():
    print("=" * 80, flush=True)
    print("KHỞI CHẠY PIPELINE PREPROCESSING & FEATURE SELECTION MRI DYNAMIC", flush=True)
    print(f"Thư mục làm việc: {BASE_DIR}", flush=True)
    print("=" * 80, flush=True)

    recompute_flag = "--recompute" in sys.argv

    for mod in MODULES:
        mod_path = BASE_DIR / mod
        print(f"\n>>> Đang chạy: {mod}...", flush=True)
        cmd = [sys.executable, "-u", str(mod_path)]
        if mod == "03_nested_survival_feature_selection.py" and recompute_flag:
            cmd.append("--recompute")
            print("    [Cờ thực thi] Truyền tham số --recompute xuống Mô-đun 03", flush=True)

        res = subprocess.run(cmd, cwd=str(BASE_DIR))
        if res.returncode != 0:
            print(f"\n[LỖI DỪNG] Mô-đun {mod} thất bại với mã lỗi {res.returncode}!")
            sys.exit(res.returncode)

    print("\n" + "=" * 80)
    print("TẤT CẢ CÁC MÔ-ĐUN PREPROCESSING & FEATURE SELECTION ĐÃ CHẠY THÀNH CÔNG VÀ ĐẠT CHUẨN!")
    print("=" * 80)


if __name__ == "__main__":
    run_all()
