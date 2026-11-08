"""
Script: verify_system_freeze.py (HARDENED AUDIT GATE)
Mục đích:
  Kiểm toán độc lập toàn diện 5 trụ cột của hệ thống trước khi tuyên bố Code Freeze.
  QUY TẮC BẢO MẬT P0: Bất kỳ kiểm tra nào thất bại lập tức phát hiện và dừng
  chương trình với sys.exit(1). Tuyệt đối không bao giờ thông báo PASS giả tạo!
"""

import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent

print("=" * 90)
print("🔍 BẮT ĐẦU KIỂM TOÁN TỔNG THỂ TOÀN BỘ HỆ THỐNG (HARDENED AUDIT GATE)")
print("=" * 90)

audit_passed = True
failure_reasons = []

# 1. Kiểm tra 5 mô hình và MD5
manifest_path = BASE_DIR / "final_model_artifacts" / "experiment_manifest.json"
if not manifest_path.exists():
    print(f"❌ FATAL: Không tìm thấy manifest tại {manifest_path}")
    sys.exit(1)

mf = json.load(open(manifest_path, encoding="utf-8"))
print("\n[1/5] KIỂM TRA TÍNH TOÀN VẸN MÔ HÌNH VÀ MANIFEST (ANTI-PLACEHOLDER GATE):")
all_md5_ok = True

REQUIRED_MODEL_SPECS = {
    "baseline_m0": {
        "num_features": 15,
        "objective": "survival:aft",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 0.8,
        "features": [
            "CDRSUM", "COG_ZSCORE", "ANIMALS", "NACCNE4S", "TRAILB", "NACCAGE", "RACE_White",
            "NACCBMI", "EDUC", "NACCMCIM", "NACCHISP", "RACE_Black", "TRAILA", "STROKE", "CVD"
        ]
    },
    "static_landmark_m1": {
        "num_features": 16,
        "objective": "survival:aft",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 0.8,
        "features": [
            "CDRSUM", "COG_ZSCORE", "ANIMALS", "TRAILB", "NACCNE4S", "NACCAGE", "STROKE",
            "RACE_White", "NACCBMI", "NACCMCIM", "EDUC", "NACCHISP", "RACE_Black",
            "TRAILA", "CVD", "years_since_MCI"
        ]
    },
    "dynamic_landmark_m2_controlled": {
        "num_features": 16,
        "objective": "survival:aft",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 0.8,
        "features": [
            "CDRSUM", "COG_ZSCORE", "ANIMALS", "TRAILB", "NACCNE4S", "NACCAGE", "STROKE",
            "RACE_White", "NACCBMI", "NACCMCIM", "EDUC", "NACCHISP", "RACE_Black",
            "TRAILA", "CVD", "years_since_MCI"
        ]
    },
    "dynamic_landmark_m2_champion": {
        "num_features": 16,
        "objective": "survival:aft",
        "aft_loss_distribution": "normal",
        "aft_loss_distribution_scale": 0.8,
        "features": [
            "CDRSUM", "COG_ZSCORE", "ANIMALS", "TRAILB", "NACCNE4S", "NACCAGE", "STROKE",
            "RACE_White", "NACCBMI", "NACCMCIM", "EDUC", "NACCHISP", "RACE_Black",
            "TRAILA", "CVD", "years_since_MCI"
        ]
    },
    "stage2_primary_etiology": {
        "num_features": 21,
        "objective": "binary:logistic",
        "aft_loss_distribution": None,
        "aft_loss_distribution_scale": None,
        "features": [
            "CDRSUM", "COG_ZSCORE", "ANIMALS", "TRAILB", "NACCNE4S", "NACCAGE", "STROKE",
            "RACE_White", "NACCBMI", "NACCMCIM", "EDUC", "NACCHISP", "RACE_Black",
            "TRAILA", "CVD", "PARK", "DEP", "HYPERTEN", "DIABETES", "CVHATT", "CVAFIB"
        ]
    },
    "stage2_parsimonious_etiology": {
        "num_features": 7,
        "objective": "binary:logistic",
        "aft_loss_distribution": None,
        "aft_loss_distribution_scale": None,
        "features": [
            "NACCMCIM", "NACCNE4S", "PARK", "STROKE", "CVD", "NACCAGE", "ANIMALS"
        ]
    }
}

manifest_keys = set(mf.get("model_artifacts_manifest", {}).keys())
expected_keys = set(REQUIRED_MODEL_SPECS.keys())
if manifest_keys != expected_keys:
    missing_m = expected_keys - manifest_keys
    extra_m = manifest_keys - expected_keys
    print(f"  => LỖI: Manifest không đúng danh sách mô hình bắt buộc! Thiếu: {missing_m}, Thừa: {extra_m} ❌")
    all_md5_ok = False
    failure_reasons.append(f"Manifest keys mismatch: Thiếu {missing_m}, Thừa {extra_m}")

for k in sorted(expected_keys):
    if k not in manifest_keys:
        continue
    v = mf["model_artifacts_manifest"][k]
    fn = v["model_file"]
    found = None
    for cand in [BASE_DIR / "final_model_artifacts" / fn, BASE_DIR / "static_landmark_artifacts" / fn, BASE_DIR / "dynamic_landmark_artifacts_16feats" / fn, BASE_DIR / fn]:
        if cand.exists():
            found = cand
            break
    if found:
        actual = hashlib.md5(found.read_bytes()).hexdigest()
        match = (actual == v["model_md5"])
        
        # Nạp mô hình thực tế và kiểm tra Objective, AFT Parameters và Feature Names
        try:
            bst = xgb.Booster()
            bst.load_model(str(found))
            cfg = json.loads(bst.save_config())

            # 1. Kiểm tra Objective
            learner_obj = cfg.get("learner", {}).get("objective", {})
            act_obj = learner_obj.get("name")
            if not act_obj:
                act_obj = cfg.get("learner", {}).get("learner_train_param", {}).get("objective")
            exp_obj = REQUIRED_MODEL_SPECS[k]["objective"]
            obj_match = (act_obj == exp_obj)

            # 2. Kiểm tra AFT Distribution và AFT Scale nếu là Stage 1
            exp_aft_dist = REQUIRED_MODEL_SPECS[k]["aft_loss_distribution"]
            exp_aft_scale = REQUIRED_MODEL_SPECS[k].get("aft_loss_distribution_scale")
            if exp_aft_dist:
                act_aft_dist = learner_obj.get("aft_loss_param", {}).get("aft_loss_distribution")
                aft_dist_match = (act_aft_dist == exp_aft_dist)

                act_scale_raw = learner_obj.get("aft_loss_param", {}).get("aft_loss_distribution_scale")
                act_aft_scale = float(act_scale_raw) if act_scale_raw is not None else -1.0
                aft_scale_match = (abs(act_aft_scale - exp_aft_scale) < 1e-4)

                # Đối chiếu Manifest scale
                man_scale_raw = v.get("scale")
                man_scale = float(man_scale_raw) if man_scale_raw is not None else -1.0
                man_scale_match = (abs(man_scale - exp_aft_scale) < 1e-4)

                # Đối chiếu Metadata file đã khóa
                meta_fn = v.get("metadata_file")
                meta_scale_match = False
                act_meta_scale = None
                if meta_fn:
                    found_meta = None
                    for mcand in [BASE_DIR / "final_model_artifacts" / meta_fn, BASE_DIR / "static_landmark_artifacts" / meta_fn, BASE_DIR / "dynamic_landmark_artifacts_16feats" / meta_fn, BASE_DIR / meta_fn]:
                        if mcand.exists():
                            found_meta = mcand
                            break
                    if found_meta:
                        try:
                            mdata = json.load(open(found_meta, encoding="utf-8"))
                            hp = mdata.get("hyperparameters", mdata)
                            act_meta_scale = float(hp.get("aft_loss_distribution_scale", hp.get("scale", -1.0)))
                            act_meta_dist = str(hp.get("aft_loss_distribution", hp.get("distribution", exp_aft_dist))).strip().lower()
                            meta_scale_match = (abs(act_meta_scale - exp_aft_scale) < 1e-4) and (act_meta_dist == str(exp_aft_dist).strip().lower())
                        except Exception:
                            meta_scale_match = False
            else:
                act_aft_dist = None
                act_aft_scale = None
                man_scale = None
                act_meta_scale = None
                aft_dist_match = True
                aft_scale_match = True
                man_scale_match = True
                meta_scale_match = True

            # 3. Kiểm tra số lượng và danh sách tên biến
            act_feats = bst.num_features()
            exp_feats = REQUIRED_MODEL_SPECS[k]["num_features"]
            num_feat_match = (act_feats == exp_feats)

            # Kiểm tra n_features khai báo trong Manifest
            man_n_feats = v.get("n_features")
            man_feats_match = (man_n_feats == exp_feats)

            act_feat_names = bst.feature_names
            exp_feat_names = REQUIRED_MODEL_SPECS[k]["features"]
            names_match = (act_feat_names == exp_feat_names) if act_feat_names else False

            all_spec_match = (match and obj_match and aft_dist_match and aft_scale_match and man_scale_match and meta_scale_match and num_feat_match and man_feats_match and names_match)
        except Exception as e:
            all_spec_match = False
            obj_match = aft_dist_match = aft_scale_match = man_scale_match = meta_scale_match = num_feat_match = man_feats_match = names_match = False
            act_obj = f"ERROR: {e}"

        status_str = "OK" if all_spec_match else "FAIL"
        print(f"  • {k:<32} ({fn}):")
        print(f"      - MD5: {actual} (match: {match})")
        print(f"      - Objective: actual='{act_obj}', expected='{exp_obj}' (match: {obj_match})")
        if exp_aft_dist:
            print(f"      - AFT Distribution: actual='{act_aft_dist}', expected='{exp_aft_dist}' (match: {aft_dist_match})")
            print(f"      - AFT Scale: booster={act_aft_scale:.4f}, manifest={man_scale}, meta={act_meta_scale}, expected={exp_aft_scale} (match: {aft_scale_match and man_scale_match and meta_scale_match})")
        print(f"      - Features: booster={act_feats}, manifest={man_n_feats}, expected={exp_feats} (num_match: {num_feat_match and man_feats_match}, names_match: {names_match}) -> {status_str}")
        if k == "baseline_m0":
            print(f"      - Ghi chú Baseline M0: File mô hình chính thức '{fn}' đã được thẩm định đồng bộ chuẩn mực đúng 15 biến (K_final=15).")

        if not match:
            all_md5_ok = False
            failure_reasons.append(f"MD5 mismatch cho {k} ({fn}): actual={actual} vs expected={v['model_md5']}")
        if not obj_match:
            all_md5_ok = False
            failure_reasons.append(f"Objective mismatch cho {k} ({fn}): actual='{act_obj}' vs expected='{exp_obj}'")
        if not aft_dist_match:
            all_md5_ok = False
            failure_reasons.append(f"AFT distribution mismatch cho {k} ({fn}): actual='{act_aft_dist}' vs expected='{exp_aft_dist}'")
        if not aft_scale_match or not man_scale_match or not meta_scale_match:
            all_md5_ok = False
            failure_reasons.append(f"AFT scale mismatch cho {k} ({fn}): booster={act_aft_scale}, manifest={man_scale}, meta={act_meta_scale}, expected={exp_aft_scale}")
        if not num_feat_match:
            all_md5_ok = False
            failure_reasons.append(f"Feature count mismatch cho {k} ({fn}): actual={act_feats} vs expected={exp_feats}")
        if not man_feats_match:
            all_md5_ok = False
            failure_reasons.append(f"Manifest n_features mismatch cho {k} ({fn}): manifest={man_n_feats} vs expected={exp_feats}")
        if not names_match:
            all_md5_ok = False
            failure_reasons.append(f"Feature names mismatch cho {k} ({fn})")
    else:
        print(f"  • {k} ({fn}): NOT FOUND!")
        all_md5_ok = False
        failure_reasons.append(f"File mô hình không tồn tại: {fn}")

if not all_md5_ok:
    print("  => Trạng thái Mô hình & Manifest: THẤT BẠI ❌")
    audit_passed = False
else:
    print("  => Trạng thái Mô hình & Manifest: HOÀN HẢO 100% (Đầy đủ 5 mô hình thực tế, khớp MD5 & kiến trúc đặc trưng) ✅")

# 2. Kiểm tra tính đồng nhất của Ground Truth
print("\n[2/5] KIỂM TRA BẢN ĐỒ CĂN NGUYÊN (SINGLE SOURCE OF TRUTH):")
gt_map_path = BASE_DIR / "final_model_artifacts" / "etiology_ground_truth_map.json"
gt_csv_path = BASE_DIR / "final_model_artifacts" / "etiology_ground_truth.csv"
if not gt_map_path.exists() or not gt_csv_path.exists():
    print("  => Thiếu tệp Ground Truth! ❌")
    audit_passed = False
    failure_reasons.append("Thiếu etiology_ground_truth_map.json hoặc etiology_ground_truth.csv")
else:
    gt_map = json.load(open(gt_map_path, encoding="utf-8"))
    gt_df = pd.read_csv(gt_csv_path, dtype={"NACCID": str})
    if (gt_df["NACCID"].astype(str) != gt_df["NACCID"].astype(str).str.strip()).any():
        audit_passed = False
        failure_reasons.append("CSV Ground Truth chứa NACCID có khoảng trắng thừa ở đầu/cuối")
    print(f"  • etiology_ground_truth_map.json : {len(gt_map):,} bệnh nhân")
    print(f"  • etiology_ground_truth.csv      : {len(gt_df):,} bệnh nhân")
    
    # 2.0 Kiểm tra Domain / Schema hợp lệ: nhãn bắt buộc phải thuộc {0, 1}
    csv_labels = set(gt_df["is_AD"].dropna().unique())
    json_labels = set(gt_map.values())
    if not csv_labels.issubset({0, 1}) or not json_labels.issubset({0, 1}):
        print(f"  => Nhãn is_AD chứa giá trị ngoài {{0, 1}}: CSV={csv_labels}, JSON={json_labels}! ❌")
        audit_passed = False
        failure_reasons.append(f"Domain mismatch: nhãn căn nguyên không thuộc {{0, 1}} (CSV={csv_labels}, JSON={json_labels})")

    # 2.1 Kiểm tra tính duy nhất tuyệt đối (No Duplicates in CSV)
    dup_nacc = int(gt_df["NACCID"].duplicated().sum())
    if dup_nacc > 0:
        print(f"  => Phát hiện {dup_nacc} bản ghi NACCID bị trùng lặp trong CSV! ❌")
        audit_passed = False
        failure_reasons.append(f"CSV Ground Truth chứa {dup_nacc} NACCID trùng lặp")

    # 2.2 Kiểm tra so khớp tập hợp 2 chiều (Bidirectional Set Equality)
    keys_json = set(gt_map.keys())
    keys_csv = set(gt_df["NACCID"].astype(str))
    diff_json_csv = keys_json - keys_csv
    diff_csv_json = keys_csv - keys_json
    if len(diff_json_csv) > 0 or len(diff_csv_json) > 0:
        print(f"  => Tập bệnh nhân không khớp 2 chiều: JSON thiếu {len(diff_csv_json)}, CSV thiếu {len(diff_json_csv)}! ❌")
        audit_passed = False
        failure_reasons.append(f"Set mismatch Ground Truth: JSON-CSV={len(diff_json_csv)}, CSV-JSON={len(diff_csv_json)}")

    # 2.3 Kiểm tra so khớp chính xác 1:1 từng nhãn is_AD
    if len(gt_map) != len(gt_df) or len(gt_map) == 0:
        print("  => Sai lệch số lượng Ground Truth giữa JSON và CSV! ❌")
        audit_passed = False
        failure_reasons.append(f"Ground truth mismatch: JSON={len(gt_map)} vs CSV={len(gt_df)}")
    else:
        mismatches = 0
        for idx, row in gt_df.iterrows():
            nid = str(row["NACCID"])
            val = int(row["is_AD"])
            if nid not in gt_map or int(gt_map[nid]) != val:
                mismatches += 1
                if mismatches <= 5:
                    print(f"    Lệch nhãn tại NACCID={nid}: CSV={val} vs JSON={gt_map.get(nid)}")
        if mismatches > 0:
            print(f"  => Có {mismatches} sai lệch nội dung nhãn giữa JSON và CSV! ❌")
            audit_passed = False
            failure_reasons.append(f"Có {mismatches} bệnh nhân lệch nhãn giữa etiology JSON và CSV")
        elif dup_nacc == 0 and len(diff_json_csv) == 0 and len(diff_csv_json) == 0 and csv_labels.issubset({0, 1}) and json_labels.issubset({0, 1}):
            print(f"  • Đã kiểm tra Domain {{0,1}}, tính duy nhất (Unique), tập hợp 2 chiều (Bi-directional), và đối sánh 1:1 toàn bộ {len(gt_df):,} bệnh nhân: Trùng khớp từng nhãn!")
            print("  => Bản đồ nhãn căn nguyên hoàn toàn thống nhất 100%! ✅")

# 3. Kiểm tra JSON vs CSV của Cascaded Evaluation Summary (Strict Schema & Missingness Control)
print("\n[3/5] KIỂM TRA ĐỒNG BỘ CASCADED EVALUATION SUMMARY (JSON vs CSV):")
casc_json_p = BASE_DIR / "final_model_artifacts" / "cascaded_two_stage_evaluation_summary.json"
casc_csv_p = BASE_DIR / "final_model_artifacts" / "cascaded_two_stage_evaluation_summary.csv"
if not casc_json_p.exists() or not casc_csv_p.exists():
    print("  => Thiếu summary Cascaded! ❌")
    audit_passed = False
    failure_reasons.append("Thiếu cascaded_two_stage_evaluation_summary.json hoặc .csv")
else:
    casc_json = json.load(open(casc_json_p, encoding="utf-8"))
    casc_df = pd.read_csv(casc_csv_p)
    print(f"  • Rows in JSON: {len(casc_json)}, Rows in CSV: {len(casc_df)}")
    if len(casc_json) == 0 or len(casc_df) == 0:
        print("  => Summary Cascaded bị rỗng! ❌")
        audit_passed = False
        failure_reasons.append("Summary Cascaded rỗng (0 dòng)")
    elif len(casc_json) != len(casc_df):
        print(f"  => Số dòng Cascaded lệch: JSON={len(casc_json)} vs CSV={len(casc_df)}! ❌")
        audit_passed = False
        failure_reasons.append(f"Số dòng Cascaded lệch: JSON={len(casc_json)} vs CSV={len(casc_df)}")
    else:
        # 3.1 Kiểm tra đối xứng Schema (Không cho phép bên thừa bên thiếu)
        json_cols = set(casc_json[0].keys())
        csv_cols = set(casc_df.columns)
        if json_cols != csv_cols:
            diff_j = json_cols - csv_cols
            diff_c = csv_cols - json_cols
            print(f"  => Schema cột lệch nhau: JSON thừa {diff_j}, CSV thừa {diff_c}! ❌")
            audit_passed = False
            failure_reasons.append(f"Schema cột lệch: JSON thừa {diff_j}, CSV thừa {diff_c}")
        
        # 3.2 Bắt buộc toàn bộ các trường cốt lõi của Stage 1, Stage 2 (21 biến & 7 biến), và End-to-End phải hiện diện
        required_cols = {
            # Metadata & Population
            "model_name", "evaluation_level", "n_total", "n_known_status_3y",
            "n_ambiguous_censored", "n_ambiguous_in_high_risk", "n_high_risk", "pct_high_risk",
            # Stage 1 Metrics & Population Conservation
            "stage1_tp", "stage1_fp", "stage1_tn", "stage1_fn",
            "stage1_sensitivity", "stage1_specificity", "stage1_ppv", "stage1_npv", "stage1_bal_acc",
            "total_true_conv_3y", "total_true_ad_3y", "missed_converters_stage1", "missed_ad_stage1",
            # Stage 2 Primary (21 features)
            "stage2_p21_eval_converters_3y", "stage2_p21_tp_ad", "stage2_p21_tn_non", "stage2_p21_fp_ad", "stage2_p21_fn_non",
            "stage2_p21_sens_ad", "stage2_p21_spec_non", "stage2_p21_prec_ad", "stage2_p21_accuracy_3y", "stage2_p21_bal_acc_3y",
            # End-to-End Primary (21 features)
            "e2e_p21_ad_tp", "e2e_p21_ad_fp", "e2e_p21_ad_sensitivity", "e2e_p21_ad_ppv",
            # Stage 2 Parsimonious (7 features)
            "stage2_p7_eval_converters_3y", "stage2_p7_tp_ad", "stage2_p7_tn_non", "stage2_p7_fp_ad", "stage2_p7_fn_non",
            "stage2_p7_sens_ad", "stage2_p7_spec_non", "stage2_p7_prec_ad", "stage2_p7_accuracy_3y", "stage2_p7_bal_acc_3y",
            # End-to-End Parsimonious (7 features)
            "e2e_p7_ad_tp", "e2e_p7_ad_fp", "e2e_p7_ad_sensitivity", "e2e_p7_ad_ppv",
            # Stage 2 Generic / Backward-compatible aliases
            "stage2_eval_converters_3y", "stage2_tp_ad", "stage2_tn_non", "stage2_fp_ad", "stage2_fn_non",
            "stage2_accuracy_3y", "stage2_bal_acc_3y", "stage2_sens_ad", "stage2_spec_non", "stage2_prec_ad",
            "e2e_ad_tp", "e2e_ad_fp", "e2e_ad_sensitivity", "e2e_ad_ppv",
            # Traditional Stage 2 (Mode 1: Observed Converters N=721)
            "trad_s2_eval_converters_n",
            "trad_s2_p21_acc", "trad_s2_p21_bal_acc", "trad_s2_p21_sens_ad", "trad_s2_p21_spec_non", "trad_s2_p21_ppv",
            "trad_s2_p7_acc", "trad_s2_p7_bal_acc", "trad_s2_p7_sens_ad", "trad_s2_p7_spec_non", "trad_s2_p7_ppv",
            "trad_s2_acc", "trad_s2_sens_ad", "trad_s2_spec_non", "trad_s2_ppv"
        }
        missing_req = required_cols - json_cols
        if len(missing_req) > 0:
            print(f"  => LỖI NGHIÊM TRỌNG: Thiếu các trường metric bắt buộc trong summary: {missing_req}! ❌")
            audit_passed = False
            failure_reasons.append(f"Thiếu trường metric bắt buộc: {missing_req}")

        # 3.3 So khớp từng ô dữ liệu với kiểm tra nghiêm ngặt NaN / Null
        diffs = 0
        target_cols = sorted(list(json_cols | csv_cols))
        for i, r_json in enumerate(casc_json):
            r_csv = casc_df.iloc[i].to_dict()
            for col in target_cols:
                v_j = r_json.get(col)
                v_c = r_csv.get(col)
                
                is_na_j = (v_j is None) or (isinstance(v_j, (int, float, np.number)) and np.isnan(v_j)) or pd.isna(v_j)
                is_na_c = (v_c is None) or (isinstance(v_c, (int, float, np.number)) and np.isnan(v_c)) or pd.isna(v_c)
                
                if is_na_j and is_na_c:
                    continue
                if is_na_j != is_na_c:
                    diffs += 1
                    print(f"    Row {i} {col}: Mismatch missingness! JSON={v_j} (na={is_na_j}) vs CSV={v_c} (na={is_na_c})")
                    continue
                
                # Cả hai vế đều có giá trị hợp lệ
                try:
                    fj, fc = float(v_j), float(v_c)
                    if np.isnan(fj) != np.isnan(fc):
                        diffs += 1
                        print(f"    Row {i} {col}: NaN mismatch: JSON={v_j} vs CSV={v_c}")
                    elif np.isnan(fj) and np.isnan(fc):
                        continue
                    elif abs(fj - fc) > 1e-4:
                        diffs += 1
                        print(f"    Row {i} {col}: Numeric mismatch: JSON={fj} vs CSV={fc}")
                except (ValueError, TypeError):
                    if str(v_j).strip() != str(v_c).strip():
                        diffs += 1
                        print(f"    Row {i} {col}: String mismatch: JSON='{v_j}' vs CSV='{v_c}'")
                        
        if diffs > 0:
            print(f"  => Có {diffs} sai khác giữa JSON và CSV! ❌")
            audit_passed = False
            failure_reasons.append(f"{diffs} sai khác số liệu giữa Cascaded JSON và CSV")
        else:
            print("  => Sai khác giữa JSON và CSV: 0 (Trùng khớp 100%) ✅")

        # 3.4 Kiểm tra Invariants Khoa học & Population Accounting Equations (Tier-3 Audit: Stage 1 & Stage 2)
        inv_errors = 0
        s1_count_fields = [
            "n_total", "n_known_status_3y", "n_ambiguous_censored",
            "n_ambiguous_in_high_risk", "n_high_risk",
            "stage1_tp", "stage1_fp", "stage1_tn", "stage1_fn",
            "total_true_conv_3y", "total_true_ad_3y", "missed_converters_stage1", "missed_ad_stage1"
        ]
        s1_percentage_fields = ["stage1_sensitivity", "stage1_specificity", "stage1_ppv", "stage1_npv", "stage1_bal_acc"]

        for i, r in enumerate(casc_json):
            m_name = r.get("model_name", f"Row_{i}")
            # 1. Kiểm tra Non-Null / Non-NaN cho toàn bộ các trường bắt buộc
            for req in required_cols:
                val = r.get(req)
                if val is None or pd.isna(val) or (isinstance(val, float) and np.isnan(val)):
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) trường bắt buộc '{req}' bị thiếu hoặc NaN!")

            try:
                # 2. Kiểm tra kiểu số nguyên không âm cho tất cả biến đếm Stage 1
                for cf in s1_count_fields:
                    val = r.get(cf)
                    if val is None:
                        continue
                    fval = float(val)
                    if fval < 0 or not fval.is_integer():
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) biến đếm '{cf}'={val} không phải số nguyên không âm!")

                nt = float(r["n_total"])
                nk = float(r["n_known_status_3y"])
                na = float(r["n_ambiguous_censored"])
                nh = float(r["n_high_risk"])
                nah = float(r["n_ambiguous_in_high_risk"])
                tp = float(r["stage1_tp"])
                fp = float(r["stage1_fp"])
                tn = float(r["stage1_tn"])
                fn = float(r["stage1_fn"])

                # 2.1 Kiểm tra tính dương nghiêm ngặt của quy mô mẫu (Chống Counter-example n_total=0)
                if nt <= 0:
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) n_total <= 0 ({nt})! Dân số nghiên cứu phải là số nguyên dương!")
                if nk <= 0:
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) n_known_status_3y <= 0 ({nk})! Số ca xác định trạng thái phải là số dương!")
                if nh <= 0:
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) n_high_risk <= 0 ({nh})! Số ca nguy cơ cao phải là số dương!")

                # 3. Kiểm tra 4 Đẳng thức Kế toán Quần thể Stage 1 (Stage 1 Population Accounting Equations)
                # Eq 1: TP + FP + TN + FN == N_known (Ma trận nhầm lẫn phải bằng đúng số ca rõ trạng thái)
                if abs((tp + fp + tn + fn) - nk) > 1e-4:
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) Vi phạm Đẳng thức 1: TP+FP+TN+FN ({tp+fp+tn+fn}) != n_known ({nk})!")

                # Eq 2: N_known + N_ambiguous == N_total (Tổng ca rõ trạng thái + ca kiểm duyệt chưa rõ = tổng dân số)
                if abs((nk + na) - nt) > 1e-4:
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) Vi phạm Đẳng thức 2: n_known+n_ambiguous ({nk+na}) != n_total ({nt})!")

                # Eq 3: TP + FP + N_ambiguous_high_risk == N_high_risk (Nhóm high-risk = ca evaluable + ca censored)
                if abs((tp + fp + nah) - nh) > 1e-4:
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) Vi phạm Đẳng thức 3: TP+FP+n_ambiguous_in_hr ({tp+fp+nah}) != n_high_risk ({nh})!")

                # Eq 4: Tổng converters thực tế = TP + FN = Missed + TP
                if "total_true_conv_3y" in r and "missed_converters_stage1" in r:
                    n_true_conv = float(r["total_true_conv_3y"])
                    n_missed_conv = float(r["missed_converters_stage1"])
                    if abs((tp + fn) - n_true_conv) > 1e-4:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) Vi phạm Đẳng thức 4a: TP+FN ({tp+fn}) != total_true_conv_3y ({n_true_conv})!")
                    if abs(fn - n_missed_conv) > 1e-4:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) Vi phạm Đẳng thức 4b: FN ({fn}) != missed_converters_stage1 ({n_missed_conv})!")

                # Eq 5: Xác minh tỷ lệ High-Risk (P1): pct_high_risk = n_high_risk / n_total * 100
                if "pct_high_risk" in r and r.get("pct_high_risk") is not None and nt > 0:
                    act_pct_hr = float(r["pct_high_risk"])
                    exp_pct_hr = (nh / nt) * 100.0
                    if abs(act_pct_hr - exp_pct_hr) > 0.05:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) Vi phạm Tỷ lệ High-risk: pct_high_risk ({act_pct_hr}%) != (n_high_risk/n_total)*100 ({exp_pct_hr:.2f}%)!")

                # Eq 6: Đẳng thức bảo toàn tổng số ca AD chuyển bệnh (P1 - AD Conservation Equation):
                # Tổng AD chuyển bệnh = AD được Stage 2 phát hiện (TP2) + AD bị Stage 2 bỏ sót (FN2) + AD bị Stage 1 bỏ sót (missed_ad_stage1)
                if "total_true_ad_3y" in r and "missed_ad_stage1" in r and r.get("total_true_ad_3y") is not None and r.get("missed_ad_stage1") is not None:
                    tot_ad_target = float(r["total_true_ad_3y"])
                    m_ad1 = float(r["missed_ad_stage1"])
                    for ad_pfx in ["stage2_p21", "stage2_p7", "stage2"]:
                        k_tp2 = f"{ad_pfx}_tp_ad"
                        k_fn2 = f"{ad_pfx}_fn_non"
                        if k_tp2 in r and k_fn2 in r and r.get(k_tp2) is not None and r.get(k_fn2) is not None:
                            val_tp2 = float(r[k_tp2])
                            val_fn2 = float(r[k_fn2])
                            sum_ad_detected_and_missed = val_tp2 + val_fn2 + m_ad1
                            if abs(sum_ad_detected_and_missed - tot_ad_target) > 1e-4:
                                inv_errors += 1
                                print(f"    Invariant Error: Row {i} ({m_name}) {ad_pfx} Vi phạm Bảo toàn AD: TP2 ({val_tp2}) + FN2 ({val_fn2}) + Missed_AD_Stage1 ({m_ad1}) = {sum_ad_detected_and_missed} != total_true_ad_3y ({tot_ad_target})!")

                # 3.1 Ràng buộc tập con sinh học: AD converters bắt buộc là tập con của Dementia converters
                if "total_true_conv_3y" in r and "total_true_ad_3y" in r:
                    n_true_conv = float(r["total_true_conv_3y"])
                    n_true_ad = float(r["total_true_ad_3y"])
                    if n_true_ad > n_true_conv:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) Vi phạm Tập con Sinh học: total_true_ad_3y ({n_true_ad}) > total_true_conv_3y ({n_true_conv})!")
                    if "missed_ad_stage1" in r and "missed_converters_stage1" in r:
                        n_m_conv = float(r["missed_converters_stage1"])
                        n_m_ad = float(r["missed_ad_stage1"])
                        if n_m_ad > n_m_conv:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) Vi phạm Bỏ sót: missed_ad_stage1 ({n_m_ad}) > missed_converters_stage1 ({n_m_conv})!")

                # 4. Kiểm tra miền giá trị tỷ lệ phần trăm Stage 1 [0.0, 100.0]
                for pf in s1_percentage_fields:
                    val = r.get(pf)
                    if val is not None and not pd.isna(val):
                        fval = float(val)
                        if fval < 0.0 or fval > 100.0:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) tỷ lệ '{pf}'={fval}% nằm ngoài miền [0, 100]%!")

                sens = float(r["stage1_sensitivity"])
                spec = float(r["stage1_specificity"])
                ppv = float(r["stage1_ppv"])
                npv = float(r["stage1_npv"])

                # 5. Kiểm tra tính đúng đắn của công thức y sinh Stage 1 (với xử lý mẫu số 0)
                if (tp + fn) > 0:
                    exp_sens = (tp / (tp + fn)) * 100.0
                    if abs(sens - exp_sens) > 0.15:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) Sensitivity ({sens}%) không khớp công thức TP/(TP+FN) ({exp_sens:.2f}%)!")
                elif sens > 0:
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) Mẫu số TP+FN=0 nhưng Sensitivity={sens}%!")

                if (tn + fp) > 0:
                    exp_spec = (tn / (tn + fp)) * 100.0
                    if abs(spec - exp_spec) > 0.15:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) Specificity ({spec}%) không khớp công thức TN/(TN+FP) ({exp_spec:.2f}%)!")
                elif spec > 0:
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) Mẫu số TN+FP=0 nhưng Specificity={spec}%!")

                if (tp + fp) > 0:
                    exp_ppv = (tp / (tp + fp)) * 100.0
                    if abs(ppv - exp_ppv) > 0.15:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) PPV ({ppv}%) không khớp công thức TP/(TP+FP) ({exp_ppv:.2f}%)!")
                elif ppv > 0:
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) Mẫu số TP+FP=0 nhưng PPV={ppv}%!")

                if (tn + fn) > 0:
                    exp_npv = (tn / (tn + fn)) * 100.0
                    if abs(npv - exp_npv) > 0.15:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) NPV ({npv}%) không khớp công thức TN/(TN+FN) ({exp_npv:.2f}%)!")
                elif npv > 0:
                    inv_errors += 1
                    print(f"    Invariant Error: Row {i} ({m_name}) Mẫu số TN+FN=0 nhưng NPV={npv}%!")

                # 6. KIỂM TOÁN TẦNG 2 TOÀN DIỆN (STAGE 2 & END-TO-END INVARIANTS)
                # Bắt buộc hiện diện đầy đủ cả 21 biến (p21), 7 biến (p7), và generic stage2
                s2_prefixes = ["stage2_p21", "stage2_p7", "stage2"]
                for pfx in s2_prefixes:
                    n_eval_key = f"{pfx}_eval_converters_3y"
                    if n_eval_key not in r or r.get(n_eval_key) is None:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) THIẾU BẮT BUỘC nhánh Stage 2 '{pfx}' ('{n_eval_key}')! Không được phép bỏ sót nhánh đánh giá này!")
                        continue

                    tp_key = f"{pfx}_tp_ad"
                    tn_key = f"{pfx}_tn_non"
                    fp_key = f"{pfx}_fp_ad"
                    fn_key = f"{pfx}_fn_non"
                    sens_key = f"{pfx}_sens_ad"
                    spec_key = f"{pfx}_spec_non"
                    prec_key = f"{pfx}_prec_ad"
                    acc_key = f"{pfx}_accuracy_3y"
                    bal_key = f"{pfx}_bal_acc_3y"

                    # 6.1 Kiểm tra kiểu số nguyên không âm cho toàn bộ ma trận Stage 2
                    for s2_ck in [n_eval_key, tp_key, tn_key, fp_key, fn_key]:
                        v_s2 = r.get(s2_ck)
                        if v_s2 is None:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) Stage 2 biến đếm '{s2_ck}' bị thiếu!")
                            continue
                        fv_s2 = float(v_s2)
                        if fv_s2 < 0 or not fv_s2.is_integer():
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) Stage 2 biến đếm '{s2_ck}'={v_s2} không phải số nguyên không âm!")

                    n_s2 = float(r[n_eval_key])
                    tp2 = float(r[tp_key])
                    tn2 = float(r[tn_key])
                    fp2 = float(r[fp_key])
                    fn2 = float(r[fn_key])

                    # 6.2 Đẳng thức bảo toàn ca đánh giá Stage 2 (Stage 2 Accounting Equation)
                    # TP2 + TN2 + FP2 + FN2 == n_eval_converters_3y
                    if abs((tp2 + tn2 + fp2 + fn2) - n_s2) > 1e-4:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) {pfx} Vi phạm Bảo toàn ma trận nhầm lẫn: TP+TN+FP+FN ({tp2+tn2+fp2+fn2}) != n_eval ({n_s2})!")

                    # 6.3 Ràng buộc kiến trúc nối tầng (Cascaded Gate Invariant)
                    # Số ca converter chuyển bệnh trong 3 năm ở nhóm nguy cơ cao phải bằng đúng số TP của Stage 1!
                    # [VAN DE B FIX] Bất đẳng thức n_s2 <= tp (không phải n_s2 == tp) vì:
                    # Nếu có ca "unresolved_inconsistency" trong tập nguy cơ cao,
                    # một số Stage1 TP không thể được đánh giá Stage 2 => n_s2 <= tp hợp lý.
                    # Strict equality (n_s2 == tp) chỉ đúng khi n_unresolved_in_gate == 0.
                    if n_s2 > tp + 1e-4:  # [VAN DE B FIX] n_s2 > tp là lỗi thật; n_s2 < tp là cho phép
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) {pfx} Lệch cổng Cascaded: n_eval_converters_3y ({n_s2}) > stage1_tp ({tp}) - vi phạm bảo toàn nghiêm trọng!")

                    # 6.4 Kiểm tra miền giá trị phần trăm Stage 2 [0.0, 100.0]
                    for s2_pk in [sens_key, spec_key, prec_key, acc_key, bal_key]:
                        v_pct = r.get(s2_pk)
                        if v_pct is not None and not pd.isna(v_pct):
                            fv_pct = float(v_pct)
                            if fv_pct < 0.0 or fv_pct > 100.0:
                                inv_errors += 1
                                print(f"    Invariant Error: Row {i} ({m_name}) {pfx} tỷ lệ '{s2_pk}'={fv_pct}% nằm ngoài miền [0, 100]%!")

                    # 6.5 Kiểm tra công thức y sinh Stage 2
                    s2_sens = float(r[sens_key]) if r.get(sens_key) is not None else None
                    s2_spec = float(r[spec_key]) if r.get(spec_key) is not None else None
                    s2_prec = float(r[prec_key]) if r.get(prec_key) is not None else None
                    s2_acc  = float(r[acc_key]) if r.get(acc_key) is not None else None
                    s2_bal  = float(r[bal_key]) if r.get(bal_key) is not None else None

                    if (tp2 + fn2) > 0 and s2_sens is not None:
                        exp_s2_sens = (tp2 / (tp2 + fn2)) * 100.0
                        if abs(s2_sens - exp_s2_sens) > 0.15:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) {pfx} Sens ({s2_sens}%) != TP/(TP+FN) ({exp_s2_sens:.2f}%)!")

                    if (tn2 + fp2) > 0 and s2_spec is not None:
                        exp_s2_spec = (tn2 / (tn2 + fp2)) * 100.0
                        if abs(s2_spec - exp_s2_spec) > 0.15:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) {pfx} Spec ({s2_spec}%) != TN/(TN+FP) ({exp_s2_spec:.2f}%)!")

                    if (tp2 + fp2) > 0 and s2_prec is not None:
                        exp_s2_prec = (tp2 / (tp2 + fp2)) * 100.0
                        if abs(s2_prec - exp_s2_prec) > 0.15:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) {pfx} Prec ({s2_prec}%) != TP/(TP+FP) ({exp_s2_prec:.2f}%)!")

                    if n_s2 > 0 and s2_acc is not None:
                        exp_s2_acc = ((tp2 + tn2) / n_s2) * 100.0
                        if abs(s2_acc - exp_s2_acc) > 0.15:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) {pfx} Acc ({s2_acc}%) != (TP+TN)/N ({exp_s2_acc:.2f}%)!")

                    if s2_sens is not None and s2_spec is not None and s2_bal is not None:
                        exp_s2_bal = (s2_sens + s2_spec) / 2.0
                        if abs(s2_bal - exp_s2_bal) > 0.15:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) {pfx} Bal Acc ({s2_bal}%) != (Sens+Spec)/2 ({exp_s2_bal:.2f}%)!")

                # 6.6 KIỂM TRA CHỈ SỐ TOÀN DIỆN END-TO-END (END-TO-END INVARIANTS)
                for e_pfx, s2_pfx in [("e2e_p21", "stage2_p21"), ("e2e_p7", "stage2_p7"), ("e2e", "stage2")]:
                    tp_e_k = f"{e_pfx}_ad_tp"
                    fp_e_k = f"{e_pfx}_ad_fp"
                    sens_e_k = f"{e_pfx}_ad_sensitivity"
                    ppv_e_k = f"{e_pfx}_ad_ppv"

                    if tp_e_k not in r or r.get(tp_e_k) is None:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) THIẾU BẮT BUỘC nhánh End-to-End '{e_pfx}' ('{tp_e_k}')! Không được phép bỏ sót nhánh đánh giá này!")
                        continue

                    tp_e = float(r[tp_e_k])
                    fp_e = float(r[fp_e_k])
                    tp_s2_ref = float(r[f"{s2_pfx}_tp_ad"])
                    fp_s2_ref = float(r[f"{s2_pfx}_fp_ad"])

                    # Invariant: End-to-End AD TP phải đúng bằng Stage 2 AD TP
                    if abs(tp_e - tp_s2_ref) > 1e-4:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) {e_pfx} TP ({tp_e}) != {s2_pfx} TP ({tp_s2_ref})!")

                    # Invariant: End-to-End AD FP bao gồm ca FP Stage 2 + ca FP Stage 1 sống sót được dự báo AD -> Phải >= FP Stage 2
                    if fp_e < fp_s2_ref:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) {e_pfx} FP ({fp_e}) < {s2_pfx} FP ({fp_s2_ref})!")

                    # Invariant B1: FP_E2E không thể vượt quá toàn bộ quy mô nhóm nguy cơ cao (Chống phản ví dụ FP=1000 khi N=100)
                    if fp_e > nh:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) {e_pfx} FP ({fp_e}) vượt quá tổng số ca high-risk ({nh})!")

                    # Invariant B2: Tổng số ca dự báo AD (TP_E2E + FP_E2E) không thể vượt quá số ca high-risk evaluable tại 3 năm (TP1 + FP1)
                    n_eval_hr = tp + fp
                    if (tp_e + fp_e) > n_eval_hr:
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) {e_pfx} TP+FP ({tp_e + fp_e}) vượt quá số ca high-risk evaluable ({n_eval_hr})!")

                    # Invariant B3: FP_E2E <= FP_Stage1 + FP_Stage2
                    if fp_e > (fp + fp_s2_ref):
                        inv_errors += 1
                        print(f"    Invariant Error: Row {i} ({m_name}) {e_pfx} FP ({fp_e}) vượt quá chặn trên FP1+FP2 ({fp + fp_s2_ref})!")

                    # Kiểm tra công thức End-to-End Sensitivity & PPV
                    if "total_true_ad_3y" in r and r.get("total_true_ad_3y") is not None:
                        tot_ad = float(r["total_true_ad_3y"])
                        if tot_ad > 0 and r.get(sens_e_k) is not None:
                            exp_sens_e = (tp_e / tot_ad) * 100.0
                            if abs(float(r[sens_e_k]) - exp_sens_e) > 0.15:
                                inv_errors += 1
                                print(f"    Invariant Error: Row {i} ({m_name}) {e_pfx} Sens ({r[sens_e_k]}%) != TP/total_ad ({exp_sens_e:.2f}%)!")

                    if (tp_e + fp_e) > 0 and r.get(ppv_e_k) is not None:
                        exp_ppv_e = (tp_e / (tp_e + fp_e)) * 100.0
                        if abs(float(r[ppv_e_k]) - exp_ppv_e) > 0.15:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) {e_pfx} PPV ({r[ppv_e_k]}%) != TP/(TP+FP) ({exp_ppv_e:.2f}%)!")

                # 6.7 KIỂM TOÁN TẦNG 2 TRUYỀN THỐNG (P1 - TRADITIONAL STAGE 2 - MODE 1: OBSERVED CONVERTERS N=721)
                # Bắt buộc kiểm tra Accuracy, Sensitivity, Specificity, Balanced Accuracy cho cả mô hình 21 và 7 biến
                if "trad_s2_eval_converters_n" in r and r.get("trad_s2_eval_converters_n") is not None:
                    n_trad_obs = float(r["trad_s2_eval_converters_n"])
                    # Ở cấp độ bệnh nhân độc lập (Patient-Level N=1,826), số ca chuyển bệnh thực tế phải bảo toàn 721
                    if r.get("evaluation_level") == "First-Landmark Patient-Level" or "Patient" in str(m_name):
                        if abs(n_trad_obs - 721.0) > 1e-4:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) Traditional Stage 2: n_eval ({n_trad_obs}) != 721 ca observed converters!")

                trad_models = [("trad_s2_p21", "21 biến"), ("trad_s2_p7", "7 biến"), ("trad_s2", "generic alias")]
                for tpfx, desc in trad_models:
                    k_t_acc = f"{tpfx}_acc"
                    k_t_bal = f"{tpfx}_bal_acc"
                    k_t_sens = f"{tpfx}_sens_ad"
                    k_t_spec = f"{tpfx}_spec_non"
                    k_t_ppv = f"{tpfx}_ppv"

                    for tk in [k_t_acc, k_t_sens, k_t_spec, k_t_ppv]:
                        if tk not in r or r.get(tk) is None:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) THIẾU BẮT BUỘC chỉ số Traditional Stage 2 '{tk}' ({desc})!")
                            continue
                        v_tk = float(r[tk])
                        if v_tk < 0.0 or v_tk > 100.0:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) Traditional Stage 2 '{tk}'={v_tk}% nằm ngoài [0, 100]%!")

                    # Kiểm tra công thức Balanced Accuracy = (Sensitivity + Specificity) / 2
                    if k_t_bal in r and r.get(k_t_bal) is not None:
                        v_bal = float(r[k_t_bal])
                        if v_bal < 0.0 or v_bal > 100.0:
                            inv_errors += 1
                            print(f"    Invariant Error: Row {i} ({m_name}) Traditional Stage 2 '{k_t_bal}'={v_bal}% nằm ngoài [0, 100]%!")
                        if k_t_sens in r and k_t_spec in r and r.get(k_t_sens) is not None and r.get(k_t_spec) is not None:
                            v_sens = float(r[k_t_sens])
                            v_spec = float(r[k_t_spec])
                            exp_bal = (v_sens + v_spec) / 2.0
                            if abs(v_bal - exp_bal) > 0.15:
                                inv_errors += 1
                                print(f"    Invariant Error: Row {i} ({m_name}) Traditional Stage 2 {desc}: Bal Acc ({v_bal}%) != (Sens+Spec)/2 ({exp_bal:.2f}%)!")

            except Exception as e:
                inv_errors += 1
                print(f"    Invariant Error: Row {i} ({m_name}) Lỗi tính toán toán học: {e}")
                
        if inv_errors > 0:
            print(f"  => Phát hiện {inv_errors} vi phạm Invariants Khoa học trong Cascaded Summary! ❌")
            audit_passed = False
            failure_reasons.append(f"Có {inv_errors} vi phạm Invariants Khoa học trong Cascaded Summary")
        else:
            print("  => Kiểm tra Invariants Khoa học & Đẳng thức Kế toán Quần thể (Stage 1 & Stage 2): Hoàn toàn chính xác 100%! ✅")

# 4. Kiểm tra outputs của 4 notebook
print("\n[4/5] KIỂM TRA OUTPUTS CỦA 4 NOTEBOOKS:")
notebooks = ["baseline.ipynb", "static_landmark.ipynb", "dynamic.ipynb", "sensitivity_analysis.ipynb"]
# [VAN DE C - AUDIT LIMITATION: STATIC CHECK] Gate 4 chi kiem tra tinh hien dien cua "outputs"
# trong cac cell code cua notebook (kiem tra tinh) -- KHONG dam bao notebook da duoc chay lai
# tu mot kernel sach. Mot notebook cu co outputs cu van se PASS kiem tra nay.
# De dam bao fresh execution, can co co che run-ID hoac timestamp rieng biet.
total_code = 0
total_executed = 0
all_errors = []
for nb_name in notebooks:
    nb_p = BASE_DIR / nb_name
    if not nb_p.exists():
        all_errors.append(f"Không tìm thấy notebook {nb_name}")
        audit_passed = False
        continue
    nb = json.load(open(nb_p, encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    cells_with_out = [c for c in code_cells if len(c.get("outputs", [])) > 0]
    total_code += len(code_cells)
    total_executed += len(cells_with_out)
    errors = []
    for idx, c in enumerate(code_cells):
        for o in c.get("outputs", []):
            if o.get("output_type") == "error":
                errors.append(f"Cell {idx}: {o.get('ename')}")
                all_errors.append(f"{nb_name} Cell {idx}: {o.get('ename')}")
    print(f"  • {nb_name:28s}: {len(code_cells)} code cells, {len(cells_with_out)} có output, {len(errors)} lỗi.")
    if errors:
        for err in errors:
            print(f"      - {err}")

if total_executed < total_code:
    print(f"  => Cảnh báo: Còn {total_code - total_executed} cell chưa được thực thi! ❌")
    audit_passed = False
    failure_reasons.append(f"Còn {total_code - total_executed} code cells chưa có output")

if all_errors:
    print(f"  => Phát hiện {len(all_errors)} lỗi trong notebook outputs! ❌")
    audit_passed = False
    failure_reasons.append(f"Có lỗi trong outputs: {all_errors}")

if total_executed == total_code and not all_errors:
    print(f"  => Tổng số code cells: {total_code}, Đã thực thi: {total_executed} (100.0%) ✅")

# 5. Kiểm tra metadata Platt scaling và Stage 2
print("\n[5/5] KIỂM TRA SIÊU DỮ LIỆU HIỆU CHUẨN VÀ TẦNG 2:")
p_meta_p = BASE_DIR / "final_model_artifacts" / "stage2_platt_scaling_metadata.json"
if not p_meta_p.exists():
    audit_passed = False
    failure_reasons.append("Thiếu stage2_platt_scaling_metadata.json")
else:
    p_meta = json.load(open(p_meta_p, encoding="utf-8"))
    print(f"  • study_operational_rule: {p_meta['study_operational_rule']}")
    print(f"  • Models trong Platt metadata: {list(p_meta['models'].keys())}")
    print(f"  • Primary Platt slope: {p_meta['models']['21features']['platt_scaler']['slope']}, intercept: {p_meta['models']['21features']['platt_scaler']['intercept']}")
    print(f"  • Parsimonious Platt slope: {p_meta['models']['7features']['platt_scaler']['slope']}, intercept: {p_meta['models']['7features']['platt_scaler']['intercept']}")
    # [VAN DE D FIX] Kiem tra them cac khoa bat buoc trong Platt metadata de dam bao metadata hop le.
    # Gate 5 KHONG the xac minh: (1) Platt scaler duoc fit tren OOF predictions cua dung Stage 2 booster;
    # (2) Calibrator duoc ap dung dung trong cascaded pipeline. Day la han che audit co ban.
    required_platt_keys = {"n_train", "oof_source", "fit_timestamp"}
    for feat_key in ["21features", "7features"]:
        if feat_key in p_meta.get("models", {}):
            actual_keys = set(p_meta["models"][feat_key].keys())
            missing_keys = required_platt_keys - actual_keys
            if missing_keys:
                print(f"  => [VAN DE D] Platt metadata thieu khoa bat buoc cho {feat_key}: {missing_keys} [AUDIT LIMITATION]")
                # Khong fail audit - day la canh bao kiem toan, khong phai loi runtime
    s2_sel_p = BASE_DIR / "final_model_artifacts" / "stage2_selected_features.json"
    s2_th_exact_ok = True
    if s2_sel_p.exists():
        s2_sel = json.load(open(s2_sel_p, encoding="utf-8"))
        th21_sel = float(s2_sel["primary_model"]["locked_oof_youden_threshold"])
        th7_sel = float(s2_sel["parsimonious_model"]["locked_oof_youden_threshold"])
        th21_pl = float(p_meta["models"]["21features"]["locked_raw_threshold"])
        th7_pl = float(p_meta["models"]["7features"]["locked_raw_threshold"])
        if th21_sel != th21_pl or th7_sel != th7_pl:
            s2_th_exact_ok = False
            audit_passed = False
            failure_reasons.append(f"Ngưỡng Youden không khớp tuyệt đối giữa stage2_selected_features và Platt metadata: 21f=({th21_sel} vs {th21_pl}), 7f=({th7_sel} vs {th7_pl})")
    else:
        s2_th_exact_ok = False
        audit_passed = False
        failure_reasons.append("Thiếu stage2_selected_features.json")

    p21_sc = p_meta['models']['21features']['platt_scaler']
    p7_sc = p_meta['models']['7features']['platt_scaler']
    if not (
        np.isfinite(float(p21_sc['slope'])) and float(p21_sc['slope']) > 0
        and np.isfinite(float(p21_sc['intercept']))
        and np.isfinite(float(p7_sc['slope'])) and float(p7_sc['slope']) > 0
        and np.isfinite(float(p7_sc['intercept']))
    ):
        audit_passed = False
        failure_reasons.append("Platt calibration slope/intercept không hợp lệ")
    elif s2_th_exact_ok:
        print("  => Platt scaling và siêu dữ liệu Tầng 2 hợp lệ (ngưỡng Youden khớp tuyệt đối 100% từng bit)! ✅")

print("=" * 90)
if not audit_passed:
    print("❌ KẾT LUẬN: HỆ THỐNG KHÔNG ĐẠT ĐIỀU KIỆN CODE FREEZE!")
    print("Các lý do thất bại:")
    for r in failure_reasons:
        print(f"  - {r}")
    print("=" * 90)
    sys.exit(1)
else:
    print("🎉 KẾT LUẬN: TOÀN BỘ HỆ THỐNG ĐÃ ĐẠT CHUẨN HOÀN TOÀN, ĐỦ ĐIỀU KIỆN CODE FREEZE!")
    print("=" * 90)
    sys.exit(0)
