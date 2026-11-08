#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_split_nested_folds.py
========================
Mô-đun 2 trong thư mục `preprocessing mri dynamic`:
  1. Phân chia tập thuần chủng NACC (70% DEV / 15% VAL / 15% TEST):
     - Phân tầng ở cấp bệnh nhân duy nhất (Subject-Level Stratified Partition) dựa trên biến cố sa sút trí tuệ (`event`).
     - Bảo đảm gom nhóm toàn bộ các lượt khám của cùng một bệnh nhân vào cùng một tập để cách ly tuyệt đối 100%.
     - DEV (447 BN, 509 lượt khám), VAL (96 BN, 107 lượt khám), TEST (96 BN, 108 lượt khám) có 0% trùng lặp (Disjoint).
  2. Tạo 2 tập Holdout Độc lập Cố định (Tập Val Lớn & Test Lớn):
     - `holdouts/dynamic_mri_val.csv`
     - `holdouts/dynamic_mri_test.csv` (Niêm phong kín cho đánh giá chính thức)
  3. Phân chia 5 Outer Folds x 4 Inner Folds bên trong tập DEV (447 BN):
     - Gom nhóm theo `NACCID`, bảo đảm mọi lượt khám lặp lại của cùng 1 người nằm trọn trong Train hoặc Val.
     - Duy trì tỷ lệ biến cố sa sút trí tuệ (event = 0 vs 1) tương đương giữa Train và Val ở cấp bệnh nhân.
     - 0% rò rỉ bệnh nhân giữa Train và Val trên cả Outer và Inner.
  4. Cấu trúc thư mục xuất ra chuẩn hóa gồm đúng 52 tệp CSV (50 fold files + 2 holdouts):
     `data/nested_folds_dynamic_mri/`
       ├── holdouts/
       │   ├── dynamic_mri_val.csv
       │   └── dynamic_mri_test.csv
       ├── outer_fold_1/
       │   ├── outer_train.csv
       │   ├── outer_val.csv
       │   ├── inner_fold_1_train.csv
       │   ├── inner_fold_1_val.csv
       ...
       └── outer_fold_5/
"""

import sys
import os
import shutil
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
DATA_V2_DIR = PROJECT_ROOT / "data_v2-20261024T083809Z-1-001" / "data_v2"

# Tái sử dụng kiểm định mục tiêu sống còn
sys.path.insert(0, str(DATA_V2_DIR))
from cog_harmonization import validate_survival_targets

INPUT_CLEAN_CSV = BASE_DIR / "data" / "dynamic_mri_cohort_clean.csv"
OUTPUT_FOLDS_DIR = BASE_DIR / "data" / "nested_folds_dynamic_mri"
AUDIT_CSV = BASE_DIR / "audit" / "mri_folds_audit.csv"

OUTER_SPLITS = 5
INNER_SPLITS = 4
RANDOM_STATE = 42


def split_mri_patient_nested_folds():
    print("=" * 80)
    print("MÔ-ĐUN 2: PHÂN CHIA 70% DEV / 15% VAL / 15% TEST & 5 OUTER x 4 INNER FOLDS")
    print("=" * 80)

    if not INPUT_CLEAN_CSV.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp dữ liệu sạch: {INPUT_CLEAN_CSV}. Vui lòng chạy 01_prepare_cohort.py trước!")

    df = pd.read_csv(INPUT_CLEAN_CSV, low_memory=False)
    print(f"[Nạp dữ liệu] {INPUT_CLEAN_CSV.name}: {df.shape[0]} dòng x {df.shape[1]} cột")

    # 1. Kiểm định tính bất biến của nhãn biến cố (event) theo từng bệnh nhân (L03)
    n_conflicting = df.groupby("NACCID")["event"].nunique().gt(1).sum()
    if n_conflicting > 0:
        raise ValueError(
            f"[LỖI CRITICAL L03] Có {n_conflicting} bệnh nhân có nhãn event mâu thuẫn giữa các lần khám landmark!"
        )

    # Tạo bảng danh mục bệnh nhân duy nhất (Subject Master Table)
    subj_master = df[["NACCID", "event"]].drop_duplicates(subset=["NACCID"]).reset_index(drop=True)
    n_patients = len(subj_master)
    n_events = int(subj_master["event"].sum())
    print(f"  [Subject Master] Tổng số bệnh nhân duy nhất: {n_patients} (Biến cố: {n_events}/{n_patients} ~ {n_events/n_patients*100:.2f}%)")
    lm_counts = df.groupby("NACCID").size()
    lm_dist = lm_counts.value_counts().sort_index().to_dict()
    print(f"  [Subject Master] Phân bố số lượt khám landmark/BN: {lm_dist}")

    # 2. Phân chia 70% DEV và 30% Holdout (15% VAL + 15% TEST)
    # Đồng bộ 100% với kiến trúc 3-way split của NACC
    sss_dev = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=RANDOM_STATE)
    dev_idx, holdout_idx = next(sss_dev.split(subj_master, subj_master["event"]))

    dev_sub = subj_master.iloc[dev_idx].reset_index(drop=True)
    holdout_sub = subj_master.iloc[holdout_idx].reset_index(drop=True)

    sss_hold = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=RANDOM_STATE)
    val_sub_idx, test_sub_idx = next(sss_hold.split(holdout_sub, holdout_sub["event"]))

    val_sub = holdout_sub.iloc[val_sub_idx].reset_index(drop=True)
    test_sub = holdout_sub.iloc[test_sub_idx].reset_index(drop=True)

    dev_ids = set(dev_sub["NACCID"])
    val_ids = set(val_sub["NACCID"])
    test_ids = set(test_sub["NACCID"])

    # Ràng buộc cách ly tuyệt đối 100% (Zero Patient Overlap) — Fail-safe khi chạy ở mọi chế độ kể cả python -O (L06)
    if not dev_ids.isdisjoint(val_ids):
        raise ValueError("[LỖI CRITICAL] Trùng lặp bệnh nhân giữa DEV và VAL!")
    if not dev_ids.isdisjoint(test_ids):
        raise ValueError("[LỖI CRITICAL] Trùng lặp bệnh nhân giữa DEV và TEST!")
    if not val_ids.isdisjoint(test_ids):
        raise ValueError("[LỖI CRITICAL] Trùng lặp bệnh nhân giữa VAL và TEST!")

    print("\n[BƯỚC 1: PHÂN HOẠCH 3-WAY CHUẨN NACC]")
    print(f"  - DEV Cohort  : {len(dev_ids)} BN (Biến cố: {dev_sub['event'].sum()}/{len(dev_ids)} ~ {dev_sub['event'].mean()*100:.2f}%)")
    print(f"  - VAL Holdout : {len(val_ids)} BN (Biến cố: {val_sub['event'].sum()}/{len(val_ids)} ~ {val_sub['event'].mean()*100:.2f}%)")
    print(f"  - TEST Holdout: {len(test_ids)} BN (Biến cố: {test_sub['event'].sum()}/{len(test_ids)} ~ {test_sub['event'].mean()*100:.2f}%)")

    # Ánh xạ về các lần khám
    dev_df = df[df["NACCID"].isin(dev_ids)].sort_values(["NACCID", "LANDMARK_DATE"]).reset_index(drop=True)
    val_df = df[df["NACCID"].isin(val_ids)].sort_values(["NACCID", "LANDMARK_DATE"]).reset_index(drop=True)
    test_df = df[df["NACCID"].isin(test_ids)].sort_values(["NACCID", "LANDMARK_DATE"]).reset_index(drop=True)

    print(f"  -> DEV visits : {len(dev_df)} dòng")
    print(f"  -> VAL visits : {len(val_df)} dòng")
    print(f"  -> TEST visits: {len(test_df)} dòng (Tổng cộng = {len(dev_df)+len(val_df)+len(test_df)} dòng)")

    # Kiểm định ràng buộc sống còn AFT trên Holdout
    validate_survival_targets(val_df, label="VAL Holdout")
    validate_survival_targets(test_df, label="TEST Holdout")

    # Định nghĩa danh sách 52 tệp CSV đầu ra chuẩn hóa (2 holdouts + 5 outer x 10 files)
    canonical_output_files = {
        Path("holdouts") / "dynamic_mri_val.csv",
        Path("holdouts") / "dynamic_mri_test.csv"
    }
    for o in range(1, OUTER_SPLITS + 1):
        canonical_output_files.add(Path(f"outer_fold_{o}") / "outer_train.csv")
        canonical_output_files.add(Path(f"outer_fold_{o}") / "outer_val.csv")
        for i in range(1, INNER_SPLITS + 1):
            canonical_output_files.add(Path(f"outer_fold_{o}") / f"inner_fold_{i}_train.csv")
            canonical_output_files.add(Path(f"outer_fold_{o}") / f"inner_fold_{i}_val.csv")

    # Tạo thư mục xuất dữ liệu và dọn dẹp các tệp alias/dư thừa từ phiên bản cũ
    OUTPUT_FOLDS_DIR.mkdir(parents=True, exist_ok=True)
    for existing_csv in OUTPUT_FOLDS_DIR.rglob("*.csv"):
        rel_p = existing_csv.relative_to(OUTPUT_FOLDS_DIR)
        if rel_p not in canonical_output_files:
            try:
                existing_csv.unlink()
                print(f"  [Dọn dẹp tệp thừa] Đã xóa tệp thừa/alias cũ không thuộc 52 files chuẩn: {rel_p}")
            except Exception as e:
                print(f"  [Cảnh báo dọn dẹp] Không thể xóa {rel_p}: {e}")

    holdouts_dir = OUTPUT_FOLDS_DIR / "holdouts"
    holdouts_dir.mkdir(parents=True, exist_ok=True)

    # Lưu duy nhất 1 tập Val lớn và 1 tập Test lớn trong holdouts/
    val_df.to_csv(holdouts_dir / "dynamic_mri_val.csv", index=False)
    test_df.to_csv(holdouts_dir / "dynamic_mri_test.csv", index=False)

    print("  [OK] Đã lưu 1 tập Val lớn và 1 tập Test lớn tại: holdouts/")

    # 3. Phân chia 5 Outer Folds bên trong DEV Cohort
    print("\n[BƯỚC 2: PHÂN CHIA 5 OUTER x 4 INNER FOLDS BÊN TRONG DEV COHORT]")
    skf_outer = StratifiedKFold(n_splits=OUTER_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    audit_records = []

    for outer_idx, (o_tr_subj_idx, o_va_subj_idx) in enumerate(skf_outer.split(dev_sub, dev_sub["event"]), 1):
        outer_dir = OUTPUT_FOLDS_DIR / f"outer_fold_{outer_idx}"
        outer_dir.mkdir(parents=True, exist_ok=True)

        outer_train_sub = dev_sub.iloc[o_tr_subj_idx].reset_index(drop=True)
        outer_val_sub = dev_sub.iloc[o_va_subj_idx].reset_index(drop=True)

        outer_train_ids = set(outer_train_sub["NACCID"])
        outer_val_ids = set(outer_val_sub["NACCID"])

        # Kiểm định rò rỉ bệnh nhân ở Outer Fold (L06)
        overlap_outer = outer_train_ids.intersection(outer_val_ids)
        if len(overlap_outer) != 0:
            raise ValueError(f"[LỖI CRITICAL] Rò rỉ {len(overlap_outer)} bệnh nhân tại Outer Fold {outer_idx}!")

        # Ánh xạ về visit rows từ dev_df
        outer_train_df = dev_df[dev_df["NACCID"].isin(outer_train_ids)].sort_values(["NACCID", "LANDMARK_DATE"]).reset_index(drop=True)
        outer_val_df = dev_df[dev_df["NACCID"].isin(outer_val_ids)].sort_values(["NACCID", "LANDMARK_DATE"]).reset_index(drop=True)

        # Kiểm định mục tiêu sống còn
        validate_survival_targets(outer_train_df, label=f"Outer Fold {outer_idx} Train")
        validate_survival_targets(outer_val_df, label=f"Outer Fold {outer_idx} Val")

        # Lưu file outer
        outer_train_df.to_csv(outer_dir / "outer_train.csv", index=False)
        outer_val_df.to_csv(outer_dir / "outer_val.csv", index=False)

        print(
            f">>> [OUTER FOLD {outer_idx}] Train = {len(outer_train_df)} dòng ({len(outer_train_ids)} BN, ev={outer_train_df['event'].mean():.3f}) | "
            f"Val = {len(outer_val_df)} dòng ({len(outer_val_ids)} BN, ev={outer_val_df['event'].mean():.3f}) | Overlap = 0"
        )

        # 4. Phân chia 4 Inner Folds bên trong Outer Train (dành cho Feature Selection & HPO)
        skf_inner = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=RANDOM_STATE)

        for inner_idx, (in_tr_sub_idx, in_va_sub_idx) in enumerate(skf_inner.split(outer_train_sub, outer_train_sub["event"]), 1):
            inner_train_sub = outer_train_sub.iloc[in_tr_sub_idx].reset_index(drop=True)
            inner_val_sub = outer_train_sub.iloc[in_va_sub_idx].reset_index(drop=True)

            inner_train_ids = set(inner_train_sub["NACCID"])
            inner_val_ids = set(inner_val_sub["NACCID"])

            # Kiểm định rò rỉ bệnh nhân ở Inner Fold (L06)
            overlap_inner = inner_train_ids.intersection(inner_val_ids)
            if len(overlap_inner) != 0:
                raise ValueError(f"[LỖI CRITICAL] Rò rỉ {len(overlap_inner)} bệnh nhân tại Inner Fold {inner_idx}!")

            # Ánh xạ về visit rows từ outer_train_df
            inner_train_df = outer_train_df[outer_train_df["NACCID"].isin(inner_train_ids)].sort_values(["NACCID", "LANDMARK_DATE"]).reset_index(drop=True)
            inner_val_df = outer_train_df[outer_train_df["NACCID"].isin(inner_val_ids)].sort_values(["NACCID", "LANDMARK_DATE"]).reset_index(drop=True)

            # Ràng buộc bảo toàn dòng: len(inner_train) + len(inner_val) == len(outer_train) (L06)
            if len(inner_train_df) + len(inner_val_df) != len(outer_train_df):
                raise ValueError(f"[LỖI CRITICAL] Không bảo toàn số dòng tại O{outer_idx} I{inner_idx}!")

            # Kiểm định sống còn
            validate_survival_targets(inner_train_df, label=f"O{outer_idx} I{inner_idx} Train")
            validate_survival_targets(inner_val_df, label=f"O{outer_idx} I{inner_idx} Val")

            # Lưu file inner
            inner_train_df.to_csv(outer_dir / f"inner_fold_{inner_idx}_train.csv", index=False)
            inner_val_df.to_csv(outer_dir / f"inner_fold_{inner_idx}_val.csv", index=False)

            audit_records.append({
                "outer_fold": outer_idx,
                "inner_fold": inner_idx,
                "outer_train_rows": len(outer_train_df),
                "outer_val_rows": len(outer_val_df),
                "inner_train_rows": len(inner_train_df),
                "inner_val_rows": len(inner_val_df),
                "inner_train_patients": len(inner_train_ids),
                "inner_val_patients": len(inner_val_ids),
                "inner_patient_overlap": len(overlap_inner),
                "outer_patient_overlap": len(overlap_outer),
                "verdict": "PASS",
            })

    # Lưu báo cáo audit
    AUDIT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit_records).to_csv(AUDIT_CSV, index=False)
    # Kiểm tra xác thực đầu ra: Đúng chuẩn 52 tệp CSV (không thừa không thiếu)
    all_output_csvs = list(OUTPUT_FOLDS_DIR.rglob("*.csv"))
    if len(all_output_csvs) != 52:
        extra = [str(f.relative_to(OUTPUT_FOLDS_DIR)) for f in all_output_csvs if f.relative_to(OUTPUT_FOLDS_DIR) not in canonical_output_files]
        missing = [str(f) for f in canonical_output_files if not (OUTPUT_FOLDS_DIR / f).exists()]
        raise RuntimeError(
            f"LỖI PHÂN HOẠCH: Số tệp CSV trong {OUTPUT_FOLDS_DIR.name} không đúng 52 ({len(all_output_csvs)} files). "
            f"Thừa: {extra}, Thiếu: {missing}"
        )

    print(f"\n[Hoàn thành] Đã xuất chính xác 52/52 tệp CSV chuẩn hóa (50 Fold files + 2 Holdout files) vào: {OUTPUT_FOLDS_DIR.resolve()}")
    print(f"             Báo cáo audit đã lưu vào: {AUDIT_CSV.name}\n")


if __name__ == "__main__":
    split_mri_patient_nested_folds()
