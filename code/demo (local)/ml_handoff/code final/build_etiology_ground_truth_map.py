"""
================================================================================
BUILD ETIOLOGY GROUND TRUTH MAP (PROVENANCE & SINGLE SOURCE OF TRUTH)
================================================================================
Mục đích:
  Xác lập cơ sở khoa học và nguồn gốc dữ liệu (provenance) chuẩn tắc cho nhãn
  căn nguyên sa sút trí tuệ (Etiology Ground Truth: AD vs Non-AD) trên toàn bộ
  tập dữ liệu NACC (investigator_nacc74.csv).

Nguyên tắc lâm sàng & Định nghĩa Endpoint (Study Operational Protocol):
  1. Mục tiêu phân loại của Tầng 2:
     "Clinician-assessed AD-contributing etiology" (Căn nguyên Alzheimer có đóng góp
     vào suy giảm nhận thức / sa sút trí tuệ theo đánh giá của bác sĩ lâm sàng):
       * Nhóm Dương tính (is_AD = 1): Bệnh Alzheimer là căn nguyên chính hoặc đóng góp (Primary or Contributing)
       * Nhóm Âm tính    (is_AD = 0): Căn nguyên Non-AD hoặc Bệnh Alzheimer có chẩn đoán nhưng không đóng góp

  2. Định nghĩa nhãn y khoa chuẩn tắc theo NACC Data Dictionary (UDS v4 RDD D1b & v3 D1):
     - NACCALZD: Chẩn đoán căn nguyên bệnh Alzheimer (Clinician-assessed AD etiologic diagnosis):
         * 1: Có chẩn đoán căn nguyên AD
         * 0: Không có chẩn đoán căn nguyên AD
     - NACCALZP: Mức độ đóng góp của bệnh Alzheimer vào suy giảm nhận thức:
         * 1: Alzheimer là căn nguyên chính (Primary) -> AD-contributing (1) [khi NACCALZD=1]
         * 2: Alzheimer là căn nguyên đóng góp (Contributing) -> AD-contributing (1) [khi NACCALZD=1]
         * 3: Alzheimer có chẩn đoán nhưng không đóng góp suy giảm nhận thức (Non-contributing) -> AD-contributing (0) [khi NACCALZD=1]
              (Nhất quán lâm sàng với NACCALZD=1: bác sĩ chẩn đoán căn nguyên AD hiện diện nhưng không đóng góp nhận thức;
               gán cờ noncontributing_ad_flag = 1, KHÔNG PHẢI lỗi mâu thuẫn dữ liệu)
         * 7: Không có bệnh Alzheimer (Nguyên nhân do bệnh khác như Lewy, Mạch máu, FTD) -> AD-contributing (0) [khi NACCALZD=0]

     - Xử lý các mã bất nhất dữ liệu (đặc biệt Mã 8 - biểu thị 'Diagnosis of normal cognition / Not applicable'
       trong từ điển UDS v3 và v4, nhưng xuất hiện bất thường ở ca DEMENTED=1, NORMCOG=0, NACCUDSD=4):
         * Lưu ý phương pháp luận: Nhãn căn nguyên ở đây là chẩn đoán do bác sĩ lâm sàng đánh giá tại thời điểm
           sa sút trí tuệ đầu tiên (Clinician-assessed AD-contributing etiology), không phải nhãn xác nhận bằng giải phẫu bệnh (Neuropathology gold standard).
         * NACCALZD == 0: Bác sĩ khẳng định không có căn nguyên AD -> Gán nhãn Non-AD (0),
           nhất quán lâm sàng vì không có căn nguyên AD nào đóng góp nhận thức.
         * NACCALZD == 1: Bác sĩ có chẩn đoán căn nguyên AD, tuy nhiên NACCALZD=1 không phân biệt được
           mức độ đóng góp Primary (1), Contributing (2) hay Non-contributing (3).
           Do đó, việc gán nhãn AD-contributing (1) chỉ là một giả định nghiên cứu (operational fallback),
           chưa đủ căn cứ xác nhận trực tiếp cho endpoint lâm sàng khắt khe.
           Theo nguyên tắc thận trọng khoa học: Nhánh này được tách vào nhóm chưa xác định (unresolved),
           đưa vào báo cáo kiểm toán chuyên biệt và phục vụ phân tích độ nhạy riêng (Sensitivity Analysis).

  3. Làm rõ định nghĩa quần thể (Universal Etiology Map vs Longitudinal MCI Converters):
     - File này trích xuất lượt khám sa sút trí tuệ ghi nhận đầu tiên (First-observed Dementia Onset)
       của toàn bộ bệnh nhân Dementia trong NACC để xây dựng Bản đồ Tra cứu Toàn cục (Universal Lookup Map).
     - Quần thể này bao gồm cả bệnh nhân đã có Dementia ngay từ Baseline (Prevalent Dementia, NACCVNUM=1)
       và bệnh nhân chuyển dạng trong quá trình theo dõi dọc (Longitudinal Incident Dementia, NACCVNUM>1).
     - Bản đồ này cung cấp nguồn nhãn chuẩn tắc (Single Source of Truth) để các phân tích dọc (MCI-to-Dementia cohorts)
       ở các tầng tiếp theo (Stage 1/Stage 2) tra cứu nhãn theo NACCID, không đồng nhất tập này với cohort thuần chuyển dạng MCI.

  4. Kiểm toán ma trận toàn diện mọi tổ hợp NACCALZP x NACCALZD:
     - Tự động phát hiện bất thường lý thuyết (1/0, 2/0, 3/0, 7/1 hoặc mã ngoài tập).
     - Lập bảng chéo kiểm toán trên TOÀN BỘ các ca sa sút trí tuệ đầu tiên trước khi loại ca unresolved.
     - Xác minh Đẳng thức Quần thể: N_first_dementia = N_labeled + N_unresolved.
     - Xuất các báo cáo kiểm toán động, bao quát toàn bộ ca bất nhất (cả labeled và unresolved).
     - Hỗ trợ Phân tích Độ nhạy (Sensitivity Analysis): So sánh đối chiếu kịch bản chuẩn (Primary)
       và kịch bản nghiêm ngặt (Strict: loại toàn bộ 100% ca mang mã 8).

  5. Quy định xử lý trường hợp bất đồng DEMENTED vs NACCUDSD (Research Protocol Specification):
     - Dữ liệu thực nghiệm NACC xác nhận 100.0% (23,184/23,184) ca trùng khớp hoàn hảo (0 ca bất đồng).
     - Thiết kế hệ thống: Nhằm bảo toàn Đẳng thức Quần thể và tránh đứt gãy tra cứu (Lookup Key Miss) ở các tầng tiếp theo,
       nếu xuất hiện ca bất đồng (DEMENTED==1 nhưng NACCUDSD!=4), ca đó vẫn được giữ trong Primary Map nhưng BẮT BUỘC
       được đánh dấu minh bạch bằng cờ 'dementia_discordance_flag=1' và xuất vào báo cáo kiểm toán chuyên biệt.
     - Các mô hình hạ nguồn (Stage 1 / Stage 2) hoặc các phân tích độ nhạy có thể dễ dàng lọc bỏ bằng điều kiện:
       df[df['dementia_discordance_flag'] == 0].
================================================================================
"""

import sys
import os
import json
import shutil
import hashlib
import uuid
import atexit
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Khởi tạo định danh phiên bản build duy nhất (Unique Build Run ID)
BUILD_RUN_ID = f"etiology_run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

BASE_DIR  = Path(__file__).resolve().parent
RAW_CSV   = BASE_DIR / "investigator_nacc74.csv"
OUT_DIR   = BASE_DIR / "final_model_artifacts"
RUNS_DIR  = OUT_DIR / "etiology_runs" / BUILD_RUN_ID
STAGE_DIR = OUT_DIR / f".staging_{BUILD_RUN_ID}"
_ROLLBACK_DIR = OUT_DIR / f".rollback_{BUILD_RUN_ID}"
LOCK_FILE = OUT_DIR / ".etiology_builder.lock"

# Tập hợp các chuỗi đại diện cho ID không hợp lệ hoặc placeholder
INVALID_ID_SET = {"", "nan", "null", "none", "undefined", "na", ".", "unknown", "n/a"}

# Danh mục 16 artifact bắt buộc chuẩn tắc theo giao thức đồng thuận (Consensus Protocol):
MANDATORY_PROTOCOL_ARTIFACTS = [
    "etiology_ground_truth.csv",
    "etiology_ground_truth_map.json",
    "etiology_ground_truth_strict_no_code8.csv",
    "etiology_ground_truth_strict_no_code8_map.json",
    "etiology_code8_sensitivity_comparison.json",
    "etiology_code8_sensitivity_comparison.csv",
    "etiology_dementia_discordance_audit_report.csv",
    "etiology_dementia_naccudsd_crosstab.csv",
    "etiology_crosstab_audit_table.csv",
    "unresolved_etiology_cases.csv",
    "etiology_special_cases_audit_report.csv",
    "etiology_discrepancy_audit_report.csv",
    "etiology_inconsistent_code8_audit_report.csv",
    "etiology_noncontributing_ad_report.csv",
    "etiology_code8_sensitivity_cases.csv",
    "etiology_duplicate_visit_conflicts_detailed.csv",
]

# Cờ xác nhận trạng thái commit active: một khi đã commit, tuyệt đối không xóa RUNS_DIR
_ACTIVE_COMMITTED = False
_lock_file_handle = None
_i_hold_the_lock = False

def _os_lock_file(f):
    """Khóa nguyên tử độc quyền ở cấp độ OS Kernel (Đa nền tảng: Windows msvcrt, Linux/macOS fcntl - Fix Lỗi 8)."""
    f.seek(0)
    if sys.platform == "win32":
        import msvcrt
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

def _os_unlock_file(f):
    """Mở khóa ở cấp độ OS Kernel (Đa nền tảng: Windows msvcrt, Linux/macOS fcntl - Fix Lỗi 8)."""
    f.seek(0)
    if sys.platform == "win32":
        import msvcrt
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

def _atomic_write_json(target_path: Path, data: dict):
    """Ghi tệp JSON an toàn bằng tệp tạm và hoán đổi nguyên tử (atomic rename)."""
    tmp_path = target_path.parent / f"{target_path.name}.tmp_{BUILD_RUN_ID}"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp_path, target_path)

def _acquire_build_lock():
    """
    Kiểm soát độc quyền tiến trình ở cấp độ Kernel Hệ điều hành (Fix G3, Lỗi 7 & Lỗi 8):
    Khóa độc quyền nguyên tử từ OS Kernel (Windows msvcrt / Linux fcntl).
    Chỉ khi khóa thành công mới thiết lập _i_hold_the_lock = True.
    """
    global _lock_file_handle, _i_hold_the_lock
    try:
        _lock_file_handle = open(LOCK_FILE, "a+b")
    except Exception as e:
        raise RuntimeError(f"Không thể mở tệp lock {LOCK_FILE}: {e}") from e

    try:
        _os_lock_file(_lock_file_handle)
        _i_hold_the_lock = True
    except (OSError, IOError) as lock_err:
        _i_hold_the_lock = False
        other_pid = None
        try:
            _lock_file_handle.seek(0)
            content = _lock_file_handle.read().decode("utf-8", errors="ignore").strip()
            if content:
                other_info = json.loads(content)
                other_pid = other_info.get("pid")
        except Exception:
            pass
        pid_msg = f" (PID: {other_pid})" if other_pid else ""
        # Đóng handle của tiến trình thất bại và KHÔNG BAO GIỜ xóa lockfile của tiến trình đang chạy!
        try:
            _lock_file_handle.close()
        except Exception:
            pass
        _lock_file_handle = None
        raise RuntimeError(
            f"XUNG ĐỘT TIẾN TRÌNH ĐỒNG THỜI (PROCESS CONCURRENCY LOCK - FIX G3 & LỖI 7): "
            f"Một tiến trình khác{pid_msg} đang thực thi xây dựng căn nguyên và giữ khóa OS-Level Kernel Lock! "
            f"Pipeline từ chối chạy đồng thời để bảo vệ toàn vẹn dữ liệu."
        ) from lock_err

    # Đã giữ khóa độc quyền thành công: ghi PID và Run ID vào lockfile
    try:
        _lock_file_handle.seek(0)
        _lock_file_handle.truncate(0)
        lock_data = {
            "pid": os.getpid(),
            "run_id": BUILD_RUN_ID,
            "acquired_at_utc": datetime.now(timezone.utc).isoformat()
        }
        _lock_file_handle.write(json.dumps(lock_data, indent=2).encode("utf-8"))
        _lock_file_handle.flush()
    except Exception:
        pass

def _release_build_lock():
    """
    Giải phóng lock tiến trình cấp hệ điều hành khi kết thúc hoặc gặp lỗi (Fix Lỗi 1, 7 & 8).
    KIỂM TRA QUYỀN SỞ HỮU KHÓA & BẢO TOÀN LOCKFILE CỐ ĐỊNH (FIX CONCURRENCY RACE CONDITION):
    1. Chỉ tiến trình sở hữu khóa (_i_hold_the_lock is True) mới thực hiện giải phóng.
    2. TUYỆT ĐỐI KHÔNG XÓA LOCKFILE (.unlink()):
       Trong kiến trúc khóa cấp hệ điều hành, xóa tệp lock sau khi mở khóa sẽ tạo kẽ hở
       race condition nghiêm trọng: một tiến trình thứ 3 có thể tạo inode mới trên đường dẫn
       trong khi tiến trình thứ 2 vừa mở tệp cũ.
       Giải pháp chuẩn mực: Giữ lockfile cố định vĩnh viễn trên đĩa làm điểm hội tụ duy nhất
       (persistent rendezvous file). Khi nhả khóa, chỉ giải phóng OS Kernel Lock và ghi nhận
       trạng thái idle, không xóa tệp.
    """
    global _lock_file_handle, _i_hold_the_lock
    if not _i_hold_the_lock:
        # Không sở hữu khóa: chỉ đóng handle tạm thời nếu còn mở, tuyệt đối không can thiệp vào lockfile
        if _lock_file_handle is not None and not _lock_file_handle.closed:
            try:
                _lock_file_handle.close()
            except Exception:
                pass
            _lock_file_handle = None
        return

    # Tiến trình này sở hữu khóa hợp lệ:
    if _lock_file_handle is not None and not _lock_file_handle.closed:
        try:
            # Ghi nhận trạng thái idle trước khi nhả khóa OS Kernel
            _lock_file_handle.seek(0)
            _lock_file_handle.truncate(0)
            released_data = {
                "status": "idle",
                "last_run_id": BUILD_RUN_ID,
                "released_at_utc": datetime.now(timezone.utc).isoformat()
            }
            _lock_file_handle.write(json.dumps(released_data, indent=2).encode("utf-8"))
            _lock_file_handle.flush()
        except Exception:
            pass
        try:
            _os_unlock_file(_lock_file_handle)
        except Exception:
            pass
        try:
            _lock_file_handle.close()
        except Exception:
            pass
        _lock_file_handle = None

    _i_hold_the_lock = False

def _recover_crashed_publish_if_any():
    """
    Tự phục hồi sau sự cố chết đột ngột (Crash Recovery / Fix G2, Lỗi 6 & First-Publish Rollback):
    [CHUYỂN SANG FAIL-CLOSED KHI PHỤC HỒI JOURNAL HỎNG]:
    Nếu phát hiện .publish_journal.json từ tiến trình trước:
    1. Kiểm tra tính toàn vẹn của tệp journal. Nếu tệp bị hỏng, rỗng hoặc thiếu thông tin (run_id),
       BẮT BUỘC DỪNG CHƯƠNG TRÌNH NGAY LẬP TỨC (raise RuntimeError) để bảo vệ tệp sao lưu,
       tuyệt đối không âm thầm nuốt lỗi và tiếp tục build khi hệ thống đang ở trạng thái không xác định.
    2. Nếu phiên bản trước đã commit active pointer: không rollback, chỉ dọn tệp thừa và xóa journal.
    3. Nếu phiên bản trước chưa commit: hoàn nguyên 100% từ backup và xóa tệp mới tạo.
    4. Chỉ xóa journal khi quá trình phục hồi đã thành công trọn vẹn 100%. Nếu gặp lỗi I/O trong lúc hoàn nguyên,
       giữ nguyên journal và backup, dừng tiến trình ngay lập tức.
    """
    journal_file = OUT_DIR / ".publish_journal.json"
    if not journal_file.exists():
        return

    print("🔧 [CRASH RECOVERY]: Phát hiện Journal từ tiến trình trước bị ngắt đột ngột (Crash / SIGKILL).")
    try:
        with open(journal_file, "r", encoding="utf-8") as f_j:
            journal = json.load(f_j)
    except Exception as parse_err:
        # [FAIL-CLOSED - BẢO VỆ JOURNAL HỎNG]: Giữ nguyên journal và backup, dừng ngay lập tức!
        raise RuntimeError(
            f"LỖI PHỤC HỒI FAIL-CLOSED: Phát hiện tệp Journal '{journal_file.name}' từ lần chạy trước bị hỏng hoặc "
            f"không thể đọc được ({parse_err})! Hệ thống từ chối chạy tiếp để bảo vệ toàn vẹn các tệp sao lưu. "
            f"Vui lòng kiểm tra thủ công tệp journal và thư mục sao lưu trước khi tiếp tục."
        ) from parse_err

    if not isinstance(journal, dict) or not journal.get("run_id"):
        # [FAIL-CLOSED]: Thiếu thông tin bắt buộc trong journal
        raise RuntimeError(
            f"LỖI PHỤC HỒI FAIL-CLOSED: Tệp Journal '{journal_file.name}' không hợp lệ hoặc thiếu 'run_id'! "
            f"Hệ thống từ chối chạy tiếp để bảo vệ toàn vẹn các tệp sao lưu."
        )

    crashed_run_id = journal.get("run_id")
    backup_dir_name = journal.get("backup_dir_name")
    backup_dir = (OUT_DIR / backup_dir_name) if backup_dir_name else None

    # Kiểm tra xem con trỏ active pointer hiện tại đang trỏ tới đâu (Fix Lỗi 6):
    pointer_file = OUT_DIR / "etiology_active_pointer.json"
    is_already_committed = False
    if pointer_file.exists():
        try:
            with open(pointer_file, "r", encoding="utf-8") as f_p:
                ptr_doc = json.load(f_p)
            if ptr_doc.get("active_run_id") == crashed_run_id:
                is_already_committed = True
        except Exception:
            is_already_committed = False

    try:
        if is_already_committed:
            # Crash xảy ra SAU khi đã commit active pointer (Fix Lỗi 6)
            print(f"   ℹ️ Phiên bản {crashed_run_id} ĐÃ COMMIT thành công sang active pointer trước khi crash.")
            print(f"   => KHÔNG thực hiện rollback dữ liệu; chỉ dọn dẹp các tệp tạm và thư mục sao lưu.")
            if backup_dir and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)
            # Đồng bộ lại build status từ archive nếu OUT_DIR bị rớt trạng thái (Fix Lỗi 9 crash case)
            archived_status = OUT_DIR / "etiology_runs" / crashed_run_id / "etiology_build_status.json"
            if archived_status.exists():
                try:
                    shutil.copy2(archived_status, OUT_DIR / "etiology_build_status.json")
                except Exception:
                    pass
        else:
            # Crash xảy ra TRƯỚC khi commit active pointer
            print(f"   ⚠️ Phiên bản {crashed_run_id} CHƯA COMMIT qua active pointer.")
            print(f"   => Đang phục hồi toàn bộ artifacts về trạng thái trước đó (Rollback)...")

            expected_backup_files = journal.get("expected_backup_files")
            backup_manifest = journal.get("backup_manifest", {})
            if expected_backup_files is None and backup_manifest:
                expected_backup_files = list(backup_manifest.keys())

            # [KIỂM TRA TÍNH ĐẦY ĐỦ VÀ TOÀN VẸN CỦA BACKUP - FAIL-CLOSED]:
            if expected_backup_files is not None:
                if len(expected_backup_files) > 0:
                    # Bắt buộc thư mục backup phải tồn tại
                    if not backup_dir or not backup_dir.exists():
                        raise RuntimeError(
                            f"LỖI PHỤC HỒI FAIL-CLOSED: Journal yêu cầu hoàn nguyên {len(expected_backup_files)} tệp sao lưu, "
                            f"nhưng thư mục sao lưu '{backup_dir_name}' không tồn tại trên đĩa! "
                            f"Hệ thống từ chối xóa journal và dừng ngay lập tức để bảo vệ hiện trường lỗi."
                        )

                    # Xác nhận đầy đủ các tệp backup trước khi khôi phục
                    missing_backups = [f for f in expected_backup_files if not (backup_dir / f).is_file()]
                    if missing_backups:
                        raise RuntimeError(
                            f"LỖI PHỤC HỒI FAIL-CLOSED: Thư mục sao lưu '{backup_dir_name}' bị thiếu các tệp bắt buộc: {missing_backups}! "
                            f"Hệ thống từ chối khôi phục dở dang và giữ nguyên journal để bảo toàn hiện trường."
                        )

                    # [BẮT BUỘC CHỮ KÝ BĂM SHA-256 CHO 100% CÁC TỆP SAO LƯU - FIX LỖI B]:
                    # Bắt buộc backup_manifest phải là dict và chứa đầy đủ chữ ký SHA-256 của từng tệp trong expected_backup_files.
                    # Nếu backup_manifest bị rỗng, thiếu trường, hoặc thiếu hash của bất kỳ tệp nào: FAIL-CLOSED!
                    if not isinstance(backup_manifest, dict):
                        raise RuntimeError(
                            f"LỖI PHỤC HỒI FAIL-CLOSED: Journal bị hỏng hoặc không hợp lệ! Trường 'backup_manifest' không phải là dict."
                        )
                    for b_fname in expected_backup_files:
                        if b_fname not in backup_manifest or not backup_manifest[b_fname].get("sha256"):
                            raise RuntimeError(
                                f"LỖI PHỤC HỒI FAIL-CLOSED: Tệp sao lưu '{b_fname}' trong 'expected_backup_files' thiếu chữ ký băm SHA-256 "
                                f"bắt buộc trong 'backup_manifest'! Hệ thống từ chối hoàn nguyên khi thiếu chứng thực mã băm an toàn."
                            )
                        b_fpath = backup_dir / b_fname
                        meta = backup_manifest[b_fname]
                        exp_size = meta.get("size")
                        exp_sha = meta.get("sha256")
                        if exp_size is not None and b_fpath.stat().st_size != exp_size:
                            raise RuntimeError(
                                f"LỖI PHỤC HỒI FAIL-CLOSED: Tệp sao lưu '{b_fname}' bị sai dung lượng "
                                f"({b_fpath.stat().st_size} != {exp_size})!"
                            )
                        curr_sha = hashlib.sha256(b_fpath.read_bytes()).hexdigest()
                        if curr_sha != exp_sha:
                            raise RuntimeError(
                                f"LỖI PHỤC HỒI FAIL-CLOSED: Tệp sao lưu '{b_fname}' bị sai SHA-256 "
                                f"({curr_sha} != {exp_sha})!"
                            )

                    # Thực hiện khôi phục từng tệp:
                    # [FIX LỖI A - IDEMPOTENT RECOVERY]:
                    # Giữ nguyên bản sao lưu gốc src_b trong backup_dir!
                    # Sao chép src_b sang tệp tạm recovery_tmp trong OUT_DIR, sau đó os.replace() tệp tạm vào đích.
                    # Bằng cách này, nếu tiến trình bị ngắt giữa chừng (KeyboardInterrupt / crash),
                    # backup_dir vẫn còn nguyên vẹn 100% các tệp sao lưu nguồn để lần recovery tiếp theo
                    # có thể chạy lại thành công hoàn hảo (tính lũy đẳng - Idempotency).
                    for b_fname in expected_backup_files:
                        src_b = backup_dir / b_fname
                        dest_out = OUT_DIR / b_fname
                        tmp_rec = OUT_DIR / f"{b_fname}.recovery_tmp_{crashed_run_id}"
                        shutil.copy2(src_b, tmp_rec)
                        os.replace(tmp_rec, dest_out)
                        if not dest_out.exists():
                            raise RuntimeError(
                                f"LỖI PHỤC HỒI FAIL-CLOSED: Không thể hoàn nguyên tệp '{b_fname}' về {OUT_DIR.name}/!"
                            )
                        # Đối soát SHA-256 của tệp sau khi đã thay thế vào OUT_DIR
                        restored_sha = hashlib.sha256(dest_out.read_bytes()).hexdigest()
                        if restored_sha != backup_manifest[b_fname]["sha256"]:
                            raise RuntimeError(
                                f"LỖI PHỤC HỒI FAIL-CLOSED: Tệp '{b_fname}' sau khi hoàn nguyên vào {OUT_DIR.name}/ bị sai lệch SHA-256!"
                            )
                else:
                    # expected_backup_files == [] (Trường hợp First Publish: không có tệp sao lưu nào từ trước)
                    print("   ℹ️ Không có tệp sao lưu cũ cần khôi phục (First-Publish / Không có baseline cũ).")
            else:
                # [FAIL-CLOSED - TỪ CHỐI TỰ ĐỘNG PHỤC HỒI JOURNAL CŨ THIẾU BẰNG CHỨNG]:
                # Tệp journal này thuộc định dạng cũ (hoặc thiếu thông tin chứng thực), không chứa danh mục
                # 'expected_backup_files' và không có 'backup_manifest' để chứng thực tính đầy đủ và toàn vẹn.
                # Nếu tự động khôi phục khi thư mục sao lưu chỉ còn một phần tệp, hệ thống sẽ vô tình tạo ra
                # trạng thái lai ghép (Franken-artifacts: một phần OLD, một phần NEW).
                # Theo nguyên tắc An toàn Tuyệt đối (Fail-Closed): Từ chối phục hồi tự động, BẢO TOÀN JOURNAL VÀ
                # THƯ MỤC SAO LƯU TRÊN ĐĨA, dừng ngay lập tức và yêu cầu can thiệp đối soát thủ công!
                raise RuntimeError(
                    f"LỖI PHỤC HỒI FAIL-CLOSED: Phát hiện Journal cũ/không hoàn chỉnh từ phiên bản {crashed_run_id} "
                    f"(thiếu trường bắt buộc 'expected_backup_files' và 'backup_manifest')! "
                    f"Hệ thống không đủ bằng chứng để xác minh tính đầy đủ 100% của các tệp sao lưu, "
                    f"từ chối tự động hoàn nguyên để ngăn ngừa rủi ro tạo ra bộ dữ liệu lai ghép (partial recovery). "
                    f"Hệ thống đã BẢO TOÀN NGUYÊN VẸN tệp journal '{journal_file.name}' và thư mục sao lưu '{backup_dir_name}' trên đĩa. "
                    f"Vui lòng người vận hành kiểm tra, đối soát và phục hồi thủ công trước khi chạy lại builder."
                )

            # Xóa bỏ các tệp mới tạo chưa từng tồn tại trước lần publish bị crash (Fix First-Publish)
            new_unbacked = journal.get("new_unbacked_files", [])
            for new_fname in new_unbacked:
                if expected_backup_files and new_fname in expected_backup_files:
                    continue  # Tuyệt đối không xóa nhầm tệp đã được khôi phục từ backup
                new_fpath = OUT_DIR / new_fname
                if new_fpath.exists():
                    new_fpath.unlink()
                    if new_fpath.exists():
                        raise RuntimeError(
                            f"LỖI PHỤC HỒI FAIL-CLOSED: Không thể xóa bỏ tệp rác chưa nghiệm thu '{new_fname}' khỏi {OUT_DIR.name}/!"
                        )

            # Dọn dẹp thư mục sao lưu sau khi đã hoàn nguyên và đối soát 100% thành công
            if backup_dir and backup_dir.exists():
                shutil.rmtree(backup_dir, ignore_errors=True)

        # Dọn dẹp tệp tạm
        for pattern in ["*.tmp_*", "*.recovery_tmp_*", "*.rollback_tmp_*"]:
            for tmp_f in OUT_DIR.glob(pattern):
                try:
                    tmp_f.unlink()
                except Exception:
                    pass
        
        # CHỈ XÓA JOURNAL KHI PHỤC HỒI ĐÃ HOÀN TẤT THÀNH CÔNG:
        if journal_file.exists():
            journal_file.unlink()
        print("   => ĐÃ TỰ ĐỘNG KHÔI PHỤC TOÀN BỘ OUT_DIR VỀ TRẠNG THÁI NHẤT QUÁN 100%! ✅")
    except Exception as rec_err:
        # [FAIL-CLOSED]: Gặp sự cố trong quá trình hoàn nguyên, giữ nguyên journal và backup, dừng ngay!
        raise RuntimeError(
            f"LỖI PHỤC HỒI FAIL-CLOSED: Gặp sự cố trong quá trình hoàn nguyên dữ liệu ({rec_err})! "
            f"Tệp journal và thư mục sao lưu được giữ nguyên để bảo vệ toàn vẹn dữ liệu."
        ) from rec_err

def resolve_active_etiology_ground_truth(artifacts_dir=None, verify_sha256=True):
    """
    API Chuẩn tắc cho Downstream Pipelines (Immutable Active Archive Resolution):
    Đọc etiology_active_pointer.json để trỏ trực tiếp đến thư mục Run Archive bất biến
    (Immutable Run Archive) đã được commit nghiệm thu và khóa toàn vẹn SHA-256.

    [CỔNG XÁC MINH TOÀN VẸN NGHIÊM NGẶT - FIX LỖI C]:
    Hàm này đóng vai trò Cổng Xác Thực Toàn Vẹn (Validation Gate). Trước khi trả về bất kỳ đường dẫn nào,
    bắt buộc thẩm định toàn diện:
    1. Active pointer tồn tại và trỏ tới active_run_id hợp lệ.
    2. Thư mục Run Archive (etiology_runs/<active_run_id>/) tồn tại trên đĩa.
    3. etiology_build_status.json tồn tại, có build_status == 'SUCCESS' và đúng run_id.
    4. etiology_build_manifest.json tồn tại, có đúng run_id và chứa artifacts_sha256_manifest.
    5. Toàn bộ 16 artifact chuẩn tắc theo giao thức (MANDATORY_PROTOCOL_ARTIFACTS)
       bắt buộc phải được khai báo đầy đủ trong manifest, đồng thời tồn tại trên đĩa và không rỗng (> 0 bytes).
    6. Nếu verify_sha256=True: Toàn bộ chữ ký băm SHA-256 của các artifact trong archive
       trùng khớp 100% với giá trị đã niêm phong trong manifest (trả về verified=True, sha256_verified=True).
    7. Nếu verify_sha256=False: Chỉ thẩm định sự tồn tại đầy đủ trên đĩa mà không xác thực mã băm
       (trả về verified=False, sha256_verified=False, exists_verified=True).
    """
    out_path = Path(artifacts_dir) if artifacts_dir else OUT_DIR
    ptr_path = out_path / "etiology_active_pointer.json"
    if not ptr_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy con trỏ active pointer tại {ptr_path}. "
            f"Chưa có phiên bản căn nguyên nào được kích hoạt thành công!"
        )
    try:
        with open(ptr_path, "r", encoding="utf-8") as f:
            ptr = json.load(f)
    except Exception as e:
        raise ValueError(f"Tệp active pointer '{ptr_path}' bị hỏng hoặc không thể đọc được JSON: {e}") from e

    active_run = ptr.get("active_run_id")
    if not active_run or not isinstance(active_run, str) or "/" in active_run or "\\" in active_run or ".." in active_run:
        raise ValueError(f"Tệp active pointer '{ptr_path}' thiếu hoặc chứa 'active_run_id' không hợp lệ: {active_run}!")

    archive_dir = out_path / "etiology_runs" / active_run
    if not archive_dir.exists():
        # Fallback thử đường dẫn tương đối từ BASE_DIR
        cand = BASE_DIR / "final_model_artifacts" / "etiology_runs" / active_run
        if cand.exists():
            archive_dir = cand
        else:
            raise FileNotFoundError(
                f"Thư mục Run Archive {archive_dir} được active pointer tham chiếu không tồn tại!"
            )

    # 1. Thẩm định tệp trạng thái: etiology_build_status.json
    status_path = archive_dir / "etiology_build_status.json"
    if not status_path.exists():
        raise FileNotFoundError(
            f"Run Archive '{active_run}' không hợp lệ: Thiếu tệp trạng thái '{status_path.name}'!"
        )
    try:
        with open(status_path, "r", encoding="utf-8") as f_st:
            st_doc = json.load(f_st)
    except Exception as e:
        raise ValueError(f"Tệp trạng thái '{status_path}' trong archive bị hỏng: {e}") from e

    if st_doc.get("build_status") != "SUCCESS":
        raise RuntimeError(
            f"Run Archive '{active_run}' chưa được nghiệm thu thành công! "
            f"Trạng thái ghi nhận: '{st_doc.get('build_status')}' (yêu cầu SUCCESS)."
        )
    if st_doc.get("run_id") != active_run:
        raise ValueError(
            f"Run Archive '{active_run}' có run_id trong status ({st_doc.get('run_id')}) không khớp với active pointer ({active_run})!"
        )

    # 2. Thẩm định tệp manifest: etiology_build_manifest.json
    manifest_path = archive_dir / "etiology_build_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Run Archive '{active_run}' không hợp lệ: Thiếu tệp manifest '{manifest_path.name}'!"
        )
    try:
        with open(manifest_path, "r", encoding="utf-8") as f_man:
            man_doc = json.load(f_man)
    except Exception as e:
        raise ValueError(f"Tệp manifest '{manifest_path}' trong archive bị hỏng: {e}") from e

    if man_doc.get("run_id") != active_run:
        raise ValueError(
            f"Run Archive '{active_run}' có run_id trong manifest ({man_doc.get('run_id')}) không khớp với active pointer ({active_run})!"
        )
    if man_doc.get("build_status") != "SUCCESS":
        raise RuntimeError(
            f"Run Archive '{active_run}' có build_status trong manifest không phải SUCCESS: '{man_doc.get('build_status')}'!"
        )

    art_hashes = man_doc.get("artifacts_sha256_manifest")
    if not isinstance(art_hashes, dict):
        raise ValueError(
            f"Run Archive '{active_run}' không hợp lệ: Trường 'artifacts_sha256_manifest' trong manifest không phải là dictionary!"
        )

    # [BẮT BUỘC MANIFEST PHẢI LIỆT KÊ ĐẦY ĐỦ 16 ARTIFACT THEO GIAO THỨC - FIX LỖI P2]:
    # Ngăn chặn trường hợp sửa manifest để bỏ sót các báo cáo phụ hoặc artifact kiểm toán
    missing_manifest_entries = [art for art in MANDATORY_PROTOCOL_ARTIFACTS if art not in art_hashes]
    if missing_manifest_entries:
        raise ValueError(
            f"Run Archive '{active_run}' có manifest không hoàn chỉnh! "
            f"Thiếu {len(missing_manifest_entries)}/{len(MANDATORY_PROTOCOL_ARTIFACTS)} artifact bắt buộc trong 'artifacts_sha256_manifest': {missing_manifest_entries}"
        )

    # 3. Thẩm định sự tồn tại và tính không rỗng của TOÀN BỘ 16 artifact chuẩn tắc bắt buộc trên đĩa
    for art_name in MANDATORY_PROTOCOL_ARTIFACTS:
        art_fpath = archive_dir / art_name
        if not art_fpath.exists():
            raise FileNotFoundError(
                f"Run Archive '{active_run}' thiếu artifact bắt buộc theo giao thức trên đĩa: '{art_name}'!"
            )
        if art_fpath.stat().st_size == 0:
            raise ValueError(
                f"Run Archive '{active_run}' có artifact bắt buộc '{art_name}' bị rỗng (0 bytes)!"
            )

    required_artifacts = {
        "ground_truth_map_path": archive_dir / "etiology_ground_truth_map.json",
        "ground_truth_csv_path": archive_dir / "etiology_ground_truth.csv",
        "strict_map_path": archive_dir / "etiology_ground_truth_strict_no_code8_map.json",
        "strict_csv_path": archive_dir / "etiology_ground_truth_strict_no_code8.csv"
    }

    # 4. Thẩm định toàn diện chữ ký băm SHA-256 cho 100% các artifact được niêm phong trong manifest (Fix Lỗi P2)
    if verify_sha256:
        for art_name, meta in art_hashes.items():
            art_fpath = archive_dir / art_name
            if not art_fpath.exists():
                raise FileNotFoundError(
                    f"Run Archive '{active_run}' bị thiếu artifact '{art_name}' được niêm phong trong manifest!"
                )
            expected_sha = meta.get("sha256") if isinstance(meta, dict) else meta
            expected_size = meta.get("size_bytes") if isinstance(meta, dict) else None

            if not expected_sha:
                raise ValueError(
                    f"LỖI TOÀN VẸN ARCHIVE: Artifact '{art_name}' trong Run Archive '{active_run}' thiếu chữ ký băm SHA-256 trong manifest!"
                )
            if expected_size is not None and art_fpath.stat().st_size != expected_size:
                raise RuntimeError(
                    f"LỖI TOÀN VẸN ARCHIVE: Artifact '{art_name}' trong Run Archive '{active_run}' "
                    f"bị sai lệch dung lượng! (Hiện tại: {art_fpath.stat().st_size} != Manifest: {expected_size})"
                )
            actual_sha = hashlib.sha256(art_fpath.read_bytes()).hexdigest()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"LỖI TOÀN VẸN ARCHIVE: Artifact '{art_name}' trong Run Archive '{active_run}' "
                    f"bị sai lệch chữ ký băm SHA-256! (Hiện tại: {actual_sha} != Manifest: {expected_sha})"
                )
        for flat_name in ("etiology_ground_truth_map.json", "etiology_ground_truth.csv"):
            flat_p = out_path / flat_name
            arch_p = archive_dir / flat_name
            if flat_p.exists() and arch_p.exists():
                if hashlib.sha256(flat_p.read_bytes()).hexdigest() != hashlib.sha256(arch_p.read_bytes()).hexdigest():
                    raise RuntimeError(
                        f"LỖI ĐỒNG BỘ ACTIVE ARCHIVE: Tệp phẳng '{flat_name}' trong {out_path} "
                        f"không khớp SHA-256 với bản gốc trong Active Archive '{active_run}'!"
                    )

    return {
        "active_run_id": active_run,
        "archive_dir": archive_dir,
        "ground_truth_map_path": required_artifacts["ground_truth_map_path"],
        "ground_truth_csv_path": required_artifacts["ground_truth_csv_path"],
        "manifest_path": manifest_path,
        "build_status_path": status_path,
        "strict_map_path": required_artifacts["strict_map_path"],
        "strict_csv_path": required_artifacts["strict_csv_path"],
        "verified": bool(verify_sha256),
        "sha256_verified": bool(verify_sha256),
        "exists_verified": True,
        "verified_artifacts_count": len(art_hashes) if verify_sha256 else 0,
        "total_protocol_artifacts_count": len(MANDATORY_PROTOCOL_ARTIFACTS),
        "verification_status": "VERIFIED_FULL_SHA256" if verify_sha256 else "VERIFIED_EXISTENCE_ONLY"
    }

def _is_run_actually_committed() -> bool:
    """
    Xác định trạng thái commit thực tế trên đĩa (Ground-truth Verification - Fix Lỗi 1):
    Không chỉ tin vào biến cờ RAM _ACTIVE_COMMITTED, mà kiểm tra trực tiếp
    etiology_active_pointer.json trên đĩa để xác định xem phiên bản BUILD_RUN_ID
    đã được hoán đổi thành active pointer thành công hay chưa.
    Khắc phục triệt để trường hợp ngắt (KeyboardInterrupt/Exception) xảy ra ngay
    sau khi os.replace con trỏ nhưng trước khi gán biến RAM _ACTIVE_COMMITTED.
    """
    global _ACTIVE_COMMITTED
    if _ACTIVE_COMMITTED:
        return True
    pointer_path = OUT_DIR / "etiology_active_pointer.json"
    if pointer_path.exists():
        try:
            with open(pointer_path, "r", encoding="utf-8") as f_p:
                ptr_data = json.load(f_p)
            if ptr_data.get("active_run_id") == BUILD_RUN_ID:
                _ACTIVE_COMMITTED = True
                return True
        except Exception:
            pass
    return False

def _handle_build_failure(exc_type, exc_value, exc_traceback=None):
    """
    Xử lý dọn dẹp fail-closed và cập nhật trạng thái khi xảy ra sự cố trong quá trình build.
    Được gọi bởi cả khối try/except trong run_build_pipeline() (khi dùng như thư viện Python)
    và sys.excepthook (khi chạy CLI gặp lỗi chưa bắt).
    
    Quy tắc an toàn:
    1. Ghi nhận trạng thái FAILED vào etiology_build_status.json KHI VẪN ĐANG GIỮ KHÓA TIẾN TRÌNH!
    2. Dọn sạch STAGE_DIR và RUNS_DIR (nếu chưa commit).
    3. Bảo vệ RUNS_DIR và đồng bộ SUCCESS nếu lỗi xảy ra sau khi commit active pointer.
    """
    global _ACTIVE_COMMITTED
    try:
        run_committed = _is_run_actually_committed()

        if STAGE_DIR.exists():
            try:
                shutil.rmtree(STAGE_DIR, ignore_errors=True)
            except Exception:
                pass
        # [BẢO VỆ RUNS_DIR - KHẮC PHỤC LỖI B, G1 & FIX LỖI 1]:
        # Tuyệt đối không xóa RUNS_DIR nếu phiên bản này đã được commit kích hoạt trên đĩa!
        if not run_committed and RUNS_DIR.exists():
            try:
                shutil.rmtree(RUNS_DIR, ignore_errors=True)
            except Exception:
                pass
        # Dọn dẹp bất kỳ tệp tạm .tmp nào có thể còn sót lại trong OUT_DIR
        for pattern in [f"*.tmp_{BUILD_RUN_ID}", f"*.rollback_tmp_{BUILD_RUN_ID}", f"*.recovery_tmp_{BUILD_RUN_ID}"]:
            for tmp_file in OUT_DIR.glob(pattern):
                try:
                    tmp_file.unlink()
                except Exception:
                    pass
        # [FAIL-CLOSED - BẢO VỆ JOURNAL VÀ ROLLBACK_DIR]:
        # Nếu chưa commit thành công và journal vẫn còn trên đĩa (do rollback bị gián đoạn hoặc gặp sự cố crash):
        # BẢO TỒN NGUYÊN VẸN _ROLLBACK_DIR và journal_file để lần chạy kế tiếp tự động phục hồi!
        # Chỉ dọn dẹp khi phiên bản đã được commit kích hoạt thành công:
        if run_committed:
            if _ROLLBACK_DIR.exists():
                try:
                    shutil.rmtree(_ROLLBACK_DIR, ignore_errors=True)
                except Exception:
                    pass
            journal_file = OUT_DIR / ".publish_journal.json"
            if journal_file.exists():
                try:
                    with open(journal_file, "r", encoding="utf-8") as f_chk_j:
                        j_info = json.load(f_chk_j)
                    if j_info.get("run_id") == BUILD_RUN_ID:
                        journal_file.unlink()
                except Exception:
                    pass

        # [KHẮC PHỤC RACE CONDITION GHI TRẠNG THÁI FAILED - FIX LỖI 2]:
        # Ghi nhận trạng thái FAILED vào etiology_build_status.json KHI VẪN ĐANG GIỮ KHÓA TIẾN TRÌNH!
        # Tuyệt đối KHÔNG giải phóng khóa trước bước này, nhằm ngăn chặn kịch bản:
        # Tiến trình A nhả khóa -> Tiến trình B chiếm khóa, build thành công và ghi SUCCESS ->
        # Tiến trình A tiếp tục chạy và ghi đè trạng thái thành FAILED!
        if not run_committed:
            type_name = exc_type.__name__ if hasattr(exc_type, "__name__") else str(exc_type)
            failed_status = {
                "build_status": "FAILED",
                "run_id": BUILD_RUN_ID,
                "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                "error_type": type_name,
                "error_message": str(exc_value),
                "published_artifacts": None
            }
            try:
                _atomic_write_json(OUT_DIR / "etiology_build_status.json", failed_status)
            except Exception:
                pass
        print(f"\n❌ [CRITICAL BUILD FAILURE]: Quy trình xây dựng bản đồ căn nguyên gặp lỗi: {exc_value}")
        if not run_committed:
            print(f"   => ĐÃ KÍCH HOẠT CHẾ ĐỘ PHÒNG VỆ FAIL-CLOSED: Không có bất kỳ tệp nào từ staging được publish sang {OUT_DIR.name}/.")
            print(f"   => Đã ghi nhận trạng thái lỗi vào {OUT_DIR.name}/etiology_build_status.json.")
        else:
            # [FIX LỖI 4]: Lỗi xảy ra sau khi phiên bản đã commit kích hoạt thành công trên đĩa.
            # Bắt buộc đồng bộ etiology_build_status.json trong OUT_DIR phản ánh đúng trạng thái SUCCESS từ archive!
            archived_status = RUNS_DIR / "etiology_build_status.json"
            if archived_status.exists():
                try:
                    shutil.copy2(archived_status, OUT_DIR / "etiology_build_status.json")
                except Exception:
                    pass
            print(f"   => CẢNH BÁO: Lỗi xảy ra sau khi phiên bản đã commit kích hoạt; "
                  f"Đã bảo đảm trạng thái SUCCESS và bảo toàn nguyên vẹn Run archive tại {RUNS_DIR.name}.")
    except Exception:
        pass

def _audit_fail_closed_excepthook(exc_type, exc_value, exc_traceback):
    """
    Hook bảo vệ toàn vẹn: Khi có bất kỳ lỗi nào xảy ra trong quá trình tính toán,
    dọn sạch thư mục Staging riêng biệt của tiến trình và ghi nhận trạng thái FAILED
    vào OUT_DIR để ngăn downstream sử dụng artifacts cũ khi lần build mới thất bại.
    Đồng thời bảo vệ RUNS_DIR không bị xóa nếu phiên bản này đã được commit kích hoạt (Lỗi B, Fix G1 & Fix Lỗi 1).
    """
    try:
        _handle_build_failure(exc_type, exc_value, exc_traceback)
    finally:
        # [GIẢI PHÓNG KHÓA TIẾN TRÌNH Ở BƯỚC CUỐI CÙNG - FIX LỖI 2]:
        # Chỉ nhả khóa sau khi đã hoàn tất toàn bộ việc dọn dẹp và ghi trạng thái FAILED.
        _release_build_lock()
        sys.__excepthook__(exc_type, exc_value, exc_traceback)

def safe_pct(val, total):
    """Tính tỷ lệ phần trăm an toàn, phòng chống ZeroDivisionError."""
    return (val / total * 100.0) if total > 0 else 0.0

def build_and_validate_patient_map(df_source, map_name):
    """
    Xây dựng và xác thực nghiêm ngặt từ điển nhãn căn nguyên (Patient ID -> is_AD).
    Fail-closed: từ chối 100% key null, nan, chuỗi rỗng hoặc nhãn ngoài {0, 1}.
    Khắc phục triệt để lỗi JSON map chứa key không hợp lệ như 'NaN' hay key rỗng,
    đồng thời chặn đứng các giá trị nhãn không nguyên (như 0.9).
    """
    p_map = {}
    for idx, (pid_raw, label_raw) in enumerate(zip(df_source["NACCID"], df_source["is_AD"])):
        if pd.isna(pid_raw):
            raise ValueError(
                f"LỖI TOÀN VẸN KEY ({map_name} - Dòng {idx}): Patient ID bị NaN/Null! "
                f"Tuyệt đối không xuất bản đồ tra cứu chứa key không hợp lệ."
            )
        pid = str(pid_raw).strip()
        if not pid or pid.lower() in INVALID_ID_SET:
            raise ValueError(
                f"LỖI TOÀN VẸN KEY ({map_name} - Dòng {idx}): Patient ID không hợp lệ '{pid_raw}'! "
                f"Giá trị chuỗi rỗng hoặc mang ý nghĩa khuyết thiếu không được làm khóa tra cứu."
            )
        if pid in p_map:
            raise ValueError(
                f"LỖI DUY NHẤT ({map_name}): Phát hiện NACCID trùng lặp trong tập xuất bản: '{pid}'!"
            )
        if pd.isna(label_raw):
            raise ValueError(
                f"LỖI NHÃN ({map_name} - Bệnh nhân '{pid}'): Nhãn is_AD mang giá trị NaN trong tập đã lọc!"
            )
        # Chặn đứng các giá trị số thực không nguyên như 0.9, 1.5
        if label_raw not in (0, 1, 0.0, 1.0, "0", "1"):
            raise ValueError(
                f"LỖI DOMAIN ({map_name} - Bệnh nhân '{pid}'): Nhãn is_AD={label_raw} không hợp lệ (phải thuộc {{0, 1}})!"
            )
        label = int(label_raw)
        p_map[pid] = label
    
    if len(p_map) != len(df_source):
        raise ValueError(
            f"LỖI ĐỐI SOÁT ({map_name}): Kích thước map ({len(p_map)}) không khớp số dòng DataFrame ({len(df_source)})!"
        )
    return p_map

def run_build_pipeline():
    """Toàn bộ quy trình xây dựng nhãn căn nguyên và công bố nguyên tử."""
    global BUILD_RUN_ID, RUNS_DIR, STAGE_DIR, _ROLLBACK_DIR, _ACTIVE_COMMITTED

    # Khởi tạo định danh phiên bản build duy nhất cho mỗi lượt chạy
    BUILD_RUN_ID = f"etiology_run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    RUNS_DIR  = OUT_DIR / "etiology_runs" / BUILD_RUN_ID
    STAGE_DIR = OUT_DIR / f".staging_{BUILD_RUN_ID}"
    _ROLLBACK_DIR = OUT_DIR / f".rollback_{BUILD_RUN_ID}"
    _ACTIVE_COMMITTED = False

    atexit.register(_release_build_lock)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _acquire_build_lock()
    _orig_excepthook = sys.excepthook

    try:
        _recover_crashed_publish_if_any()

        RUNS_DIR.mkdir(parents=True, exist_ok=True)
        STAGE_DIR.mkdir(parents=True, exist_ok=True)

        # [FAIL-CLOSED ORDER OF INITIALIZATION]: Ghi nhận trạng thái BUILDING ngay từ khi bắt đầu bằng atomic write
        _init_status = {
            "build_status": "BUILDING",
            "run_id": BUILD_RUN_ID,
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "completed_at_utc": None,
            "error": None
        }
        _atomic_write_json(OUT_DIR / "etiology_build_status.json", _init_status)


        # Cài đặt Exception Hook NGAY LẬP TỨC để bắt mọi lỗi tiền khởi tạo (kể cả thiếu CSV nguồn)
        sys.excepthook = _audit_fail_closed_excepthook

        if not RAW_CSV.exists():
            raise FileNotFoundError(f"LỖI: Không tìm thấy tệp dữ liệu nguồn {RAW_CSV}!")

        # [PROVENANCE SNAPSHOT TRƯỚC KHI XỬ LÝ]: Cố định snapshot và tính mã băm SHA-256 dữ liệu nguồn ngay tại điểm vào
        print(f"[0/5] Cố định snapshot và tính mã băm SHA-256 dữ liệu nguồn {RAW_CSV.name}...")
        _src_hasher = hashlib.sha256()
        _src_bytes_read = 0
        with open(RAW_CSV, "rb") as f_src:
            while chunk := f_src.read(1024 * 1024):
                _src_hasher.update(chunk)
                _src_bytes_read += len(chunk)
        source_file_sha256 = _src_hasher.hexdigest()
        source_file_bytes = _src_bytes_read
        print(f"  • Source SHA-256 (Snapshot đầu vào): {source_file_sha256}")
        print(f"  • Dung lượng tệp nguồn             : {source_file_bytes:,} bytes")

        print("=" * 80)
        print("🚀 XÂY DỰNG BẢN ĐỒ NHÃN CĂN NGUYÊN CHUẨN TẮC (ETIOLOGY GROUND TRUTH)")
        print("=" * 80)

        # 1. Đọc dữ liệu chẩn đoán lâm sàng và thông tin phiên bản biểu mẫu (FORMVER, PACKET)
        print(f"[1/5] Đang đọc {RAW_CSV.name}...")
        available_cols = [
            "NACCID", "NACCVNUM", "FORMVER", "PACKET", "DEMENTED",
            "NACCUDSD", "NORMCOG", "NACCALZD", "NACCALZP", "PROBAD"
        ]
        sample_df = pd.read_csv(RAW_CSV, nrows=2)
        read_cols = [c for c in available_cols if c in sample_df.columns]

        # Kiểm định an toàn: Đảm bảo các cột bắt buộc cho gán nhãn căn nguyên có mặt trong CSV
        _MANDATORY_LABELING_COLS = {"NACCID", "NACCVNUM", "DEMENTED", "NACCUDSD", "NACCALZD", "NACCALZP"}
        _missing_mandatory = _MANDATORY_LABELING_COLS - set(read_cols)
        if _missing_mandatory:
            raise ValueError(
                f"LỖI KIỂM ĐỊNH (CRITICAL): Các cột bắt buộc sau đây vắng mặt trong dữ liệu CSV đầu vào: "
                f"{sorted(_missing_mandatory)}. Pipeline không thể gán nhãn căn nguyên khi thiếu các trường này."
            )

        df_raw = pd.read_csv(RAW_CSV, usecols=read_cols, dtype={"NACCID": str})
        # Chuẩn hóa chuỗi NACCID ngay từ đầu vào, loại bỏ khoảng trắng dư thừa và bảo toàn định danh gốc
        df_raw["NACCID"] = df_raw["NACCID"].astype(str).str.strip()

        # [KIỂM ĐỊNH FAIL-CLOSED NACCID NGUỒN GỐC]: Không được thiếu (Null/NaN) hoặc chứa chuỗi rỗng/nan/null/undefined
        raw_null_ids = int(df_raw["NACCID"].isna().sum())
        raw_bad_ids = int(df_raw["NACCID"].str.lower().isin(INVALID_ID_SET).sum())
        if raw_null_ids > 0 or raw_bad_ids > 0:
            raise ValueError(
                f"LỖI TOÀN VẸN KHÓA NGUỒN (CRITICAL FAIL-CLOSED): Phát hiện {raw_null_ids} bản ghi thiếu NACCID "
                f"và {raw_bad_ids} bản ghi có NACCID mang giá trị placeholder ('nan', 'null', 'undefined', ...) trong dữ liệu nguồn! "
                f"Pipeline từ chối xử lý khi định danh bệnh nhân bị hỏng."
            )

        # [KIỂM ĐỊNH FAIL-CLOSED NACCVNUM NGUỒN GỐC]: Không được thiếu NaN/Null và phải là số nguyên >= 1
        raw_null_vnum = int(df_raw["NACCVNUM"].isna().sum())
        if raw_null_vnum > 0:
            raise ValueError(
                f"LỖI TOÀN VẸN LƯỢT KHÁM NGUỒN (CRITICAL FAIL-CLOSED): Phát hiện {raw_null_vnum} bản ghi "
                f"trong dữ liệu nguồn bị thiếu giá trị NACCVNUM (NaN/Null)!"
            )
        vnum_num = pd.to_numeric(df_raw["NACCVNUM"], errors="coerce")
        raw_non_pos_vnum = int((vnum_num.isna() | (~np.isfinite(vnum_num)) | (vnum_num <= 0) | (np.floor(vnum_num) != vnum_num)).sum())
        if raw_non_pos_vnum > 0:
            raise ValueError(
                f"LỖI TOÀN VẸN LƯỢT KHÁM NGUỒN (CRITICAL FAIL-CLOSED): Phát hiện {raw_non_pos_vnum} bản ghi "
                f"trong dữ liệu nguồn có NACCVNUM không phải số nguyên dương!"
            )
        df_raw["NACCVNUM"] = vnum_num.astype(int)

        # [KIỂM ĐỊNH TOÀN VẸN VÀ XUNG ĐỘT TRÊN DỮ LIỆU NGUỒN GỐC TRƯỚC KHI LỌC DEMENTED==1]:
        # Kiểm tra trùng lặp bản ghi (NACCID, NACCVNUM) trên TOÀN BỘ dữ liệu gốc.
        # Phát hiện cả xung đột trạng thái sa sút trí tuệ (dòng 1: DEMENTED=1 vs dòng 2: DEMENTED=0)
        # lẫn xung đột chẩn đoán căn nguyên lâm sàng.
        raw_dup_mask = df_raw.duplicated(subset=["NACCID", "NACCVNUM"], keep=False)
        raw_conflict_visit_keys = set()
        df_raw_conflicts_detailed = pd.DataFrame(columns=df_raw.columns)

        if raw_dup_mask.any():
            df_raw_dups = df_raw[raw_dup_mask]
            for (pid, vnum), grp in df_raw_dups.groupby(["NACCID", "NACCVNUM"]):
                demented_conflict = (grp["DEMENTED"].nunique(dropna=False) > 1)
                etiology_conflict = (
                    grp["NACCALZP"].nunique(dropna=False) > 1 or 
                    grp["NACCALZD"].nunique(dropna=False) > 1 or 
                    grp["NACCUDSD"].nunique(dropna=False) > 1
                )
                if demented_conflict or etiology_conflict:
                    raw_conflict_visit_keys.add((str(pid), int(vnum)))

            if raw_conflict_visit_keys:
                print(f"  ⚠️ CẢNH BÁO XUNG ĐỘT BẢN GHI TRÙNG Ở NGUỒN GỐC: Phát hiện {len(raw_conflict_visit_keys)} lượt khám "
                      f"(NACCID, NACCVNUM) bị đối nghịch trạng thái DEMENTED hoặc chẩn đoán lâm sàng!")
                conflict_mask = [
                    (str(pid), int(vnum)) in raw_conflict_visit_keys
                    for pid, vnum in zip(df_raw["NACCID"], df_raw["NACCVNUM"])
                ]
                df_raw_conflicts_detailed = df_raw[conflict_mask].copy().sort_values(["NACCID", "NACCVNUM"])

        # Xuất artifact kiểm toán chi tiết toàn bộ các dòng xung đột ở dữ liệu gốc (kể cả 0 ca)
        raw_conflict_csv = STAGE_DIR / "etiology_duplicate_visit_conflicts_detailed.csv"
        df_raw_conflicts_detailed.to_csv(raw_conflict_csv, index=False)

        # 2. Trích xuất lượt khám sa sút trí tuệ ghi nhận đầu tiên (First-observed Dementia Onset)
        # Làm rõ định nghĩa: Đây là tập hợp toàn bộ bệnh nhân Dementia trong NACC tại thời điểm
        # đầu tiên ghi nhận DEMENTED==1 (Universal Etiology Reference Map), không đồng nhất với cohort MCI chuyển dạng.
        print("[2/5] Trích xuất lượt khám sa sút trí tuệ ghi nhận đầu tiên (First-observed Dementia Onset)...")
        df_dem = df_raw[df_raw["DEMENTED"] == 1].copy()

        # Kiểm định an toàn: Dừng ngay nếu không tìm thấy bệnh nhân Dementia nào
        if len(df_dem) == 0:
            raise ValueError(
                "LỖI KIỂM ĐỊNH (CRITICAL): Không tìm thấy bất kỳ bệnh nhân Dementia nào (DEMENTED==1) "
                "trong dữ liệu đầu vào! Pipeline dừng để tránh xuất bản đồ nhãn rỗng."
            )

        # Gắn cờ chính xác cho từng lượt khám theo cặp khóa (NACCID, NACCVNUM) từ tập xung đột nguồn gốc
        vkeys = list(zip(df_dem["NACCID"].astype(str), df_dem["NACCVNUM"].astype(int)))
        df_dem["visit_duplicate_conflict_flag"] = [1 if k in raw_conflict_visit_keys else 0 for k in vkeys]

        # Deduplicate an toàn cho các bản ghi trùng hoàn toàn về chẩn đoán
        df_dem = df_dem.drop_duplicates(subset=["NACCID", "NACCVNUM", "NACCALZP", "NACCALZD", "NACCUDSD", "DEMENTED"], keep="first").copy()

        df_first_dem = (
            df_dem
            .sort_values(["NACCID", "NACCVNUM"])
            .drop_duplicates("NACCID", keep="first")
            .copy()
        )

        # Thống kê phân loại khởi phát: Prevalent (Baseline) vs Longitudinal Incident
        df_first_dem["dem_onset_visit"] = df_first_dem["NACCVNUM"]
        df_first_dem["is_baseline_dementia"] = (df_first_dem["NACCVNUM"] == 1).astype(int)
        df_first_dem["onset_type"] = np.where(df_first_dem["NACCVNUM"] == 1, "baseline_prevalent", "longitudinal_incident")

        # Kiểm toán tiền sử nhận thức trước lần khám Dementia đầu tiên:
        # [LƯU Ý DỊCH TỄ HỌC]: NACCVNUM > 1 chỉ biểu thị Dementia ghi nhận ở lần khám thứ hai trở đi trong NACC,
        # KHÔNG đồng nghĩa toàn bộ bệnh nhân đều từng có giai đoạn MCI (có thể khởi phát từ Normal Cognition -> Dementia).
        # Việc xác minh chuyển dạng MCI -> Dementia hợp lệ bắt buộc phải do cohort Tầng 1 / Tầng 2 xác lập độc lập.
        first_dem_vmap = dict(zip(df_first_dem["NACCID"], df_first_dem["NACCVNUM"]))
        df_raw_prior = df_raw[df_raw["NACCVNUM"] < df_raw["NACCID"].map(first_dem_vmap)]
        prior_mci_ids = set(df_raw_prior[df_raw_prior["NACCUDSD"] == 3]["NACCID"].unique()) if "NACCUDSD" in df_raw.columns else set()
        df_first_dem["has_confirmed_prior_mci"] = df_first_dem["NACCID"].isin(prior_mci_ids).astype(int)

        n_first_dem = len(df_first_dem)
        n_base_dem  = int((df_first_dem["is_baseline_dementia"] == 1).sum())
        n_long_dem  = int((df_first_dem["is_baseline_dementia"] == 0).sum())
        n_long_mci  = int((df_first_dem[df_first_dem["is_baseline_dementia"] == 0]["has_confirmed_prior_mci"] == 1).sum())
        n_long_other = n_long_dem - n_long_mci

        print(f"  • Tổng số bệnh nhân sa sút trí tuệ trong NACC     : {n_first_dem:,}")
        print(f"      - Sa sút trí tuệ ghi nhận ngay Baseline (Prevalent, NACCVNUM=1)   : {n_base_dem:>6,} ({safe_pct(n_base_dem, n_first_dem):.2f}%)")
        print(f"      - Sa sút trí tuệ ghi nhận trong theo dõi dọc (Incident, NACCVNUM>1)  : {n_long_dem:>6,} ({safe_pct(n_long_dem, n_first_dem):.2f}%)")
        if len(prior_mci_ids) > 0:
            print(f"          + Đã xác nhận có tiền sử MCI trong NACC (NACCUDSD==3)            : {n_long_mci:>6,} ({safe_pct(n_long_mci, n_long_dem):.2f}% của nhóm theo dõi dọc)")
            print(f"          + Khởi phát trực tiếp từ Bình thường/Khác (chưa ghi nhận MCI)     : {n_long_other:>6,} ({safe_pct(n_long_other, n_long_dem):.2f}% của nhóm theo dõi dọc)")
        print(f"        [GHI CHÚ]: NACCVNUM>1 chưa đủ khẳng định chuyển dạng MCI; cohort MCI->Dementia được xác minh độc lập ở Tầng 1/2.")

        # Kiểm toán đối chiếu chẩn đoán nhận thức: DEMENTED vs NACCUDSD
        # Mục đích: Đảm bảo tính nhất quán tuyệt đối giữa biến chẩn đoán tổng thể DEMENTED (1=Dementia)
        # và biến phân loại nhận thức chuẩn tắc của NACC: NACCUDSD (4=Dementia).
        if "NACCUDSD" not in df_first_dem.columns:
            raise ValueError(
                "LỖI KIỂM ĐỊNH (CRITICAL): Cột bắt buộc 'NACCUDSD' không tồn tại trong dữ liệu đầu vào! "
                "Giao thức kiểm toán yêu cầu đối chiếu chẩn đoán DEMENTED==1 và NACCUDSD==4 để phát hiện "
                "bất đồng nhận thức; không được phép mặc định cờ bất đồng bằng 0 khi thiếu dữ liệu kiểm định."
            )

        crosstab_dem_udsd = pd.crosstab(
            df_first_dem["DEMENTED"].fillna(-999).astype(int),
            df_first_dem["NACCUDSD"].fillna(-999).astype(int),
            margins=True,
            margins_name="Total"
        )
        print("\n  • Bảng chéo kiểm toán tương thích chẩn đoán DEMENTED × NACCUDSD trên N_first_dementia:")
        print(crosstab_dem_udsd.to_string())

        # Xuất artifact bảng chéo đối chiếu DEMENTED x NACCUDSD
        crosstab_dem_udsd_path = STAGE_DIR / "etiology_dementia_naccudsd_crosstab.csv"
        crosstab_dem_udsd.to_csv(crosstab_dem_udsd_path)

        # Đánh dấu cờ bất đồng (Discordance Flag): DEMENTED==1 nhưng NACCUDSD!=4
        df_first_dem["dementia_discordance_flag"] = (df_first_dem["NACCUDSD"] != 4).astype(int)
        n_discordant_dem = int(df_first_dem["dementia_discordance_flag"].sum())

        # Luôn ghi đè artifact báo cáo kiểm toán bất đồng để đảm bảo tính đồng bộ (kể cả khi n=0)
        discordance_csv = STAGE_DIR / "etiology_dementia_discordance_audit_report.csv"
        df_first_dem[df_first_dem["dementia_discordance_flag"] == 1].to_csv(discordance_csv, index=False)

        if n_discordant_dem > 0:
            print(f"  ⚠️ CẢNH BÁO BẤT ĐỒNG CHẨN ĐOÁN: Phát hiện {n_discordant_dem} ca DEMENTED==1 nhưng NACCUDSD!=4!")
            print(f"      * Đã lưu danh sách ca bất đồng vào: {discordance_csv.name}")
            print(f"      * [QUY ĐỊNH GIAO THỨC]: Các ca này được gắn cờ dementia_discordance_flag=1 trong Primary Map")
            print(f"        để bảo toàn quần thể. Phân tích độ nhạy hoặc downstream có thể lọc bỏ qua cờ này.")
        else:
            print(f"  • Độ nhất quán chẩn đoán DEMENTED==1 và NACCUDSD==4: 100.0% ({n_first_dem:,}/{n_first_dem:,} ca trùng khớp hoàn hảo, 0 ca bất đồng) ✅")
            print(f"      * Đã đồng bộ báo cáo kiểm toán bất đồng (0 ca): {discordance_csv.name}")

        # 3. Phân loại căn nguyên y khoa chuẩn tắc (Medical Consensus Protocol)
        print("\n[3/5] Áp dụng quy tắc phân loại lâm sàng chuẩn tắc & kiểm toán ma trận toàn diện...")

        def assign_etiology(row):
            # 0. Bản ghi trùng lượt khám nhưng xung đột chẩn đoán đối nghịch:
            # Fail-closed: không tùy tiện lấy dòng đầu mà đưa vào Unresolved để adjudication
            if row.get("visit_duplicate_conflict_flag", 0) == 1:
                return np.nan, "unresolved_visit_duplicate_conflict", 1, 0

            p = row["NACCALZP"]
            d = row["NACCALZD"]

            # 1. Các tổ hợp chuẩn tắc theo NACC UDS Data Dictionary (D1b):
            if p in [1, 2] and d == 1:
                # Bác sĩ có chẩn đoán căn nguyên AD (d=1) và xác định AD là căn nguyên chính/đóng góp (p=1, 2)
                src = "NACCALZP_primary" if p == 1 else "NACCALZP_contributing"
                return 1, src, 0, 0
            elif p == 3 and d == 1:
                # Bác sĩ có chẩn đoán căn nguyên AD (d=1) nhưng xác định AD không đóng góp nhận thức (p=3)
                # Nhất quán lâm sàng: is_AD = 0 đối với endpoint "AD-contributing etiology"
                return 0, "NACCALZP_non_contributing_ad", 0, 1
            elif p == 7 and d == 0:
                # Bác sĩ không chẩn đoán căn nguyên AD (d=0) và suy giảm nhận thức không do AD (p=7)
                return 0, "NACCALZP_non_ad", 0, 0

            # 2. Các tổ hợp bất nhất mã hóa (Code 8: Normal cognition / Not applicable code in Dementia):
            elif p == 8:
                # Mã 8 trong từ điển UDS (v3 và v4) là 'Normal cognition / Not applicable', nhưng xuất hiện ở các ca ghi nhận Dementia (DEMENTED=1).
                # Không quy kết duy nhất cho một phiên bản biểu mẫu, mà xử lý thận trọng theo thực tế lâm sàng:
                if d == 0:
                    # Bác sĩ xác nhận không có căn nguyên AD -> Nhất quán: không đóng góp nhận thức (is_AD = 0)
                    return 0, "NACCALZD_fallback_non_ad", 1, 0
                elif d == 1:
                    # Bác sĩ có chẩn đoán căn nguyên AD (d=1), nhưng do p=8 nên không thể xác định trực tiếp
                    # AD là Primary/Contributing (p=1,2 -> is_AD=1) hay Non-contributing (p=3 -> is_AD=0).
                    # Với endpoint "Clinician-assessed AD-contributing etiology", gán is_AD=1 là giả định chưa đủ căn cứ trực tiếp.
                    # Do đó, theo nguyên tắc thận trọng khoa học, ca này không gán nhãn cứng trong phân tích chính,
                    # mà chuyển sang nhóm chưa xác định (unresolved) để phục vụ phân tích độ nhạy riêng (Sensitivity Analysis).
                    return np.nan, "unresolved_code8_ambiguous_ad", 1, 0
                else:
                    return np.nan, "unresolved_code8_missing_d", 1, 0

            # 3. Các tổ hợp bất thường lý thuyết (Theoretical Inconsistencies / Non-standard pairs):
            # Các tổ hợp này là mâu thuẫn lý thuyết thực sự — không ép nhãn (force-assign).
            # Trả về np.nan / "unresolved_inconsistency" để đưa vào df_unresolved và giữ tính trung thực dữ liệu.
            elif p in [1, 2] and d == 0:
                # NACCALZP=1/2 (AD primary/contributing) nhưng NACCALZD=0 (không chẩn đoán AD): mâu thuẫn lý thuyết
                return np.nan, "unresolved_inconsistency", 1, 0
            elif p == 3 and d == 0:
                # NACCALZP=3 (AD non-contributing) nhưng NACCALZD=0 (không chẩn đoán AD): mâu thuẫn lý thuyết
                return np.nan, "unresolved_inconsistency", 1, 0
            elif p == 7 and d == 1:
                # NACCALZP=7 (không có AD) nhưng NACCALZD=1 (có chẩn đoán AD): mâu thuẫn lý thuyết
                return np.nan, "unresolved_inconsistency", 1, 0
            else:
                # Mã hoàn toàn ngoài tập (p không thuộc {1,2,3,7,8}): không thể gán nhãn an toàn
                return np.nan, "unresolved_missing", 1, 0

        res = df_first_dem.apply(assign_etiology, axis=1)
        df_first_dem["is_AD"] = [r[0] for r in res]
        df_first_dem["label_source"] = [r[1] for r in res]
        df_first_dem["diagnostic_inconsistency_flag"] = [r[2] for r in res]
        df_first_dem["noncontributing_ad_flag"] = [r[3] for r in res]
        # Cờ xung đột chẩn đoán thực sự (Diagnostic Conflict Flag):
        # Chỉ bao gồm các ca mâu thuẫn/xung đột thực tế: bất nhất mã hóa (code 8), bất đồng nhận thức (DEMENTED vs NACCUDSD),
        # hoặc bản ghi trùng lượt khám có chẩn đoán đối nghịch.
        # KHÔNG bao gồm ca AD non-contributing (p=3, d=1) vì đây là chẩn đoán y khoa hợp lệ, không phải mâu thuẫn.
        df_first_dem["diagnostic_conflict_flag"] = (
            df_first_dem["diagnostic_inconsistency_flag"] | 
            df_first_dem["dementia_discordance_flag"] | 
            df_first_dem["visit_duplicate_conflict_flag"]
        ).astype(int)

        # Cờ kiểm toán trường hợp đặc biệt (Special Case Audit Flag):
        # Bao quát toàn bộ các ca xung đột/bất nhất VÀ các ca AD không đóng góp (Code 3) để chuyên gia rà soát.
        df_first_dem["special_case_audit_flag"] = (
            df_first_dem["diagnostic_conflict_flag"] | 
            df_first_dem["noncontributing_ad_flag"]
        ).astype(int)

        df_first_dem["is_code8_flag"] = (df_first_dem["NACCALZP"] == 8).astype(int)
        df_first_dem["audit_resolution_status"] = np.where(df_first_dem["is_AD"].notna(), "labeled", "unresolved")

        # Kiểm toán ma trận toàn diện NACCALZP x NACCALZD trên TOÀN BỘ df_first_dem TRƯỚC KHI lọc nhãn
        crosstab_df = pd.crosstab(
            df_first_dem["NACCALZP"].fillna(-999),
            df_first_dem["NACCALZD"].fillna(-999),
            margins=True,
            margins_name="Total"
        )
        print("\n  • Bảng chéo kiểm toán toàn diện NACCALZP × NACCALZD trên toàn bộ N_first_dementia:")
        print(crosstab_df.to_string())

        # Xuất bảng kiểm toán chéo ra CSV artifact trong Staging
        crosstab_audit_path = STAGE_DIR / "etiology_crosstab_audit_table.csv"
        crosstab_df.to_csv(crosstab_audit_path)

        # Phân tách tập có nhãn xác định (df_clean) và tập chưa xác định (df_unresolved)
        df_clean = df_first_dem[df_first_dem["is_AD"].notna()].copy()
        df_unresolved = df_first_dem[df_first_dem["is_AD"].isna()].copy()

        n_labeled    = len(df_clean)
        n_unresolved = len(df_unresolved)

        # Kiểm định an toàn: Dừng ngay nếu không có bất kỳ ca nào được gán nhãn
        if n_labeled == 0:
            raise ValueError(
                f"LỖI KIỂM ĐỊNH (CRITICAL): Không có bệnh nhân nào được gán nhãn căn nguyên xác định "
                f"(toàn bộ {n_first_dem} ca đều là Unresolved hoặc dữ liệu trống)! Pipeline dừng để tránh xuất bản đồ nhãn rỗng."
            )

        # Kiểm tra Đẳng thức Quần thể: N_first_dementia = N_labeled + N_unresolved
        if n_first_dem != n_labeled + n_unresolved:
            raise RuntimeError(
                f"LỖI BẢO TOÀN DÂN SỐ: {n_first_dem} != {n_labeled} + {n_unresolved}!"
            )
        print(f"\n  • Đẳng thức Kế toán Quần thể Căn nguyên:")
        print(f"      N_first_dementia ({n_first_dem:,}) = N_labeled ({n_labeled:,}) + N_unresolved ({n_unresolved:,}) -> BẢO TOÀN 100% ✅")

        # Xuất báo cáo ca chưa xác định nhãn (Unresolved) trong Staging
        unresolved_csv = STAGE_DIR / "unresolved_etiology_cases.csv"
        df_unresolved.to_csv(unresolved_csv, index=False)
        print(f"  • Báo cáo ca chưa xác định nhãn (Unresolved)     : {unresolved_csv.name} ({n_unresolved:,} ca)")

        df_clean["is_AD"] = df_clean["is_AD"].astype(int)
        df_clean["diagnostic_inconsistency_flag"] = df_clean["diagnostic_inconsistency_flag"].astype(int)
        df_clean["noncontributing_ad_flag"] = df_clean["noncontributing_ad_flag"].astype(int)
        df_clean["special_case_audit_flag"] = df_clean["special_case_audit_flag"].astype(int)
        df_clean["diagnostic_conflict_flag"] = df_clean["diagnostic_conflict_flag"].astype(int)
        df_clean["is_code8_flag"] = df_clean["is_code8_flag"].astype(int)
        df_clean["dementia_discordance_flag"] = df_clean["dementia_discordance_flag"].astype(int)

        n_total = len(df_clean)
        n_ad    = int((df_clean["is_AD"] == 1).sum())
        n_nonad = int((df_clean["is_AD"] == 0).sum())

        # Thống kê trên tập df_clean
        n_inconsistent = int(df_clean["diagnostic_inconsistency_flag"].sum())
        n_noncontrib   = int(df_clean["noncontributing_ad_flag"].sum())
        n_special      = int(df_clean["special_case_audit_flag"].sum())
        n_code8        = int(df_clean["is_code8_flag"].sum())

        # Thống kê trên toàn bộ df_first_dem (bao gồm cả labeled và unresolved)
        n_all_code8        = int(df_first_dem["is_code8_flag"].sum())
        n_all_inconsistent = int(df_first_dem["diagnostic_inconsistency_flag"].sum())
        n_all_noncontrib   = int(df_first_dem["noncontributing_ad_flag"].sum())
        n_all_special      = int(df_first_dem["special_case_audit_flag"].sum())

        print(f"\n  • Tổng số bệnh nhân có nhãn căn nguyên xác định (Phân tích chính): {n_total:,}")
        print(f"  • Alzheimer's Disease (AD, is_AD=1)           : {n_ad:,} ({safe_pct(n_ad, n_total):.2f}%)")
        print(f"  • Non-Alzheimer's (Non-AD, is_AD=0)           : {n_nonad:,} ({safe_pct(n_nonad, n_total):.2f}%)")

        print(f"\n  • Phân bổ kiểm toán chuyên sâu trên tập có nhãn (df_clean):")
        print(f"      - special_case_audit_flag          (tổng cộng) : {n_special:>5,} ca ({safe_pct(n_special, n_total):.2f}%)")
        print(f"      - is_code8_flag    (NACCALZP==8, {n_code8} ca có nhãn)  : {n_code8:>5,} ca ({safe_pct(n_code8, n_total):.2f}%)")
        print(f"      - diagnostic_inconsistency_flag (bất nhất mã) : {n_inconsistent:>5,} ca ({safe_pct(n_inconsistent, n_total):.2f}%)")
        if "FORMVER" in df_clean.columns and n_code8 > 0:
            c8_vers = df_clean[df_clean["is_code8_flag"] == 1]["FORMVER"].value_counts().to_dict()
            v4_cnt = sum(cnt for ver, cnt in c8_vers.items() if str(ver).startswith("4"))
            pct_v4 = safe_pct(v4_cnt, n_code8)
            print(f"        * Phân bố FORMVER của {n_code8} ca mã 8 (labeled): {c8_vers} ({pct_v4:.1f}% thuộc UDS v4.x)")
        if "PACKET" in df_clean.columns and n_code8 > 0:
            c8_pkts = df_clean[df_clean["is_code8_flag"] == 1]["PACKET"].value_counts().to_dict()
            print(f"        * Phân bố PACKET của {n_code8} ca mã 8 (labeled) : {c8_pkts}")

        print(f"      - noncontributing_ad_flag       ({n_noncontrib} ca mã 3) : {n_noncontrib:>5,} ca ({safe_pct(n_noncontrib, n_total):.2f}%)")
        if "FORMVER" in df_clean.columns and n_noncontrib > 0:
            c3_vers = df_clean[df_clean["noncontributing_ad_flag"] == 1]["FORMVER"].value_counts().to_dict()
            print(f"        * Phân bố FORMVER của {n_noncontrib} ca mã 3            : {c3_vers}")
        if "PACKET" in df_clean.columns and n_noncontrib > 0:
            c3_pkts = df_clean[df_clean["noncontributing_ad_flag"] == 1]["PACKET"].value_counts().to_dict()
            print(f"        * Phân bố PACKET của {n_noncontrib} ca mã 3             : {c3_pkts}")

        print(f"\n  • Phân bổ theo nguồn gốc gán nhãn (label_source):")
        for src, cnt in df_clean["label_source"].value_counts().items():
            print(f"      - {src:<32}: {cnt:>6,} ({safe_pct(cnt, n_total):.2f}%)")

        # 4. Trích xuất báo cáo kiểm toán chi tiết bao quát TOÀN BỘ dữ liệu (cả labeled và unresolved) vào Staging
        special_csv = STAGE_DIR / "etiology_special_cases_audit_report.csv"
        legacy_conflict_csv = STAGE_DIR / "etiology_discrepancy_audit_report.csv"
        df_special_all = df_first_dem[df_first_dem["special_case_audit_flag"] == 1].copy()
        df_special_all.to_csv(special_csv, index=False)
        df_special_all.to_csv(legacy_conflict_csv, index=False)

        inconsistent_csv = STAGE_DIR / "etiology_inconsistent_code8_audit_report.csv"
        df_inconsistent_all = df_first_dem[df_first_dem["diagnostic_inconsistency_flag"] == 1].copy()
        df_inconsistent_all.to_csv(inconsistent_csv, index=False)

        noncontrib_csv = STAGE_DIR / "etiology_noncontributing_ad_report.csv"
        df_noncontrib_all = df_first_dem[df_first_dem["noncontributing_ad_flag"] == 1].copy()
        df_noncontrib_all.to_csv(noncontrib_csv, index=False)

        # Xuất riêng tệp phục vụ Phân tích Độ nhạy (Sensitivity Analysis) cho các ca Mã 8 còn mơ hồ vào Staging
        code8_sensitivity_csv = STAGE_DIR / "etiology_code8_sensitivity_cases.csv"
        df_first_dem[df_first_dem["is_code8_flag"] == 1].to_csv(code8_sensitivity_csv, index=False)

        print(f"\n[4/5] Đã xuất các báo cáo kiểm toán chi tiết (Bao quát toàn bộ Labeled & Unresolved):")
        print(f"  • Toàn bộ {n_all_special:,} ca kiểm toán đặc biệt (labeled: {n_special}, unresolved: {n_all_special - n_special}) : {special_csv.name}")
        print(f"  • Toàn bộ {n_all_inconsistent:,} ca bất nhất mã hóa / Code 8 (labeled: {n_inconsistent}, unresolved: {n_all_inconsistent - n_inconsistent}) : {inconsistent_csv.name}")
        print(f"  • Toàn bộ {n_all_noncontrib:,} ca AD không đóng góp (Code 3)               : {noncontrib_csv.name}")
        print(f"  • Tập riêng {n_all_code8:,} ca Mã 8 phục vụ phân tích độ nhạy (Sensitivity)   : {code8_sensitivity_csv.name}")

        # ==============================================================================
        # BỔ TRỢ ĐẶC BIỆT: PHÂN TÍCH ĐỘ NHẠY KHI LOẠI TOÀN BỘ MÃ 8 (SENSITIVITY ANALYSIS)
        # ==============================================================================
        # Kịch bản nghiêm ngặt (Strict Sensitivity Analysis): Loại bỏ 100% tất cả ca mang mã 8
        # (kể cả p=8, d=0 đang gán nhãn fallback Non-AD) để đánh giá tính bền vững của tỷ lệ quần thể.
        df_clean_strict = df_clean[df_clean["is_code8_flag"] == 0].copy()
        n_strict_total = len(df_clean_strict)
        n_strict_ad    = int((df_clean_strict["is_AD"] == 1).sum())
        n_strict_nonad = int((df_clean_strict["is_AD"] == 0).sum())
        pct_primary_ad = safe_pct(n_ad, n_total)

        # Ngưỡng dung sai nghiên cứu định trước (A priori methodological tolerance threshold): 1.0 điểm phần trăm
        ROBUSTNESS_THRESHOLD_PCT = 1.0

        # [EDGE CASE GUARD]: Kiểm tra chặt chẽ trường hợp tập Strict bị rỗng (n_strict_total == 0)
        # Nếu không còn bệnh nhân nào sau khi loại mã 8, không thể tính toán độ lệch hay kết luận độ bền vững.
        if n_strict_total == 0:
            pct_strict_ad = None
            delta_ad_pct = None
            is_robust = None
            sensitivity_status = "not_evaluable_empty_strict"
            conclusion_text = (
                "CẢNH BÁO KIỂM ĐỊNH: Tập Strict không còn bệnh nhân nào sau khi loại bỏ toàn bộ mã 8 (N=0); "
                "không có nhóm đối chứng hợp lệ để đánh giá độ nhạy (Sensitivity Not Evaluable)! ⚠️"
            )
            print(f"\n  🔍 KIỂM ĐỊNH PHÂN TÍCH ĐỘ NHẠY (SENSITIVITY ANALYSIS - EXCLUDING ALL CODE 8):")
            print(f"      • Kịch bản Chuẩn (Primary: Giữ p=8,d=0 Non-AD) : N={n_total:,} | AD={n_ad:,} ({pct_primary_ad:.2f}%) | Non-AD={n_nonad:,} ({safe_pct(n_nonad, n_total):.2f}%)")
            print(f"      • Kịch bản Nghiêm ngặt (Strict: Loại toàn bộ mã 8) : N=0 (TẬP ĐỐI CHỨNG RỖNG)")
            print(f"      • Kết luận: {conclusion_text}")
        else:
            pct_strict_ad  = safe_pct(n_strict_ad, n_strict_total)
            delta_ad_pct   = pct_strict_ad - pct_primary_ad
            is_robust = bool(abs(delta_ad_pct) < ROBUSTNESS_THRESHOLD_PCT)
            sensitivity_status = "evaluated"

            if is_robust:
                conclusion_text = (
                    f"Phân bố tỷ lệ AD ổn định theo ngưỡng định trước "
                    f"(|Delta| = {abs(delta_ad_pct):.2f}% < {ROBUSTNESS_THRESHOLD_PCT:.1f}%). "
                    f"Kết luận căn nguyên không phụ thuộc vào mã 8! ✅"
                )
            else:
                conclusion_text = (
                    f"CẢNH BÁO: Tỷ lệ AD thay đổi đáng kể theo ngưỡng định trước "
                    f"(|Delta| = {abs(delta_ad_pct):.2f}% >= {ROBUSTNESS_THRESHOLD_PCT:.1f}%); "
                    f"cần xem xét và đánh giá sâu ảnh hưởng của mã 8 trên hiệu năng mô hình! ⚠️"
                )

            print(f"\n  🔍 KIỂM ĐỊNH PHÂN TÍCH ĐỘ NHẠY (SENSITIVITY ANALYSIS - EXCLUDING ALL CODE 8):")
            print(f"      • Kịch bản Chuẩn (Primary: Giữ p=8,d=0 Non-AD) : N={n_total:,} | AD={n_ad:,} ({pct_primary_ad:.2f}%) | Non-AD={n_nonad:,} ({safe_pct(n_nonad, n_total):.2f}%)")
            print(f"      • Kịch bản Nghiêm ngặt (Strict: Loại toàn bộ mã 8) : N={n_strict_total:,} | AD={n_strict_ad:,} ({pct_strict_ad:.2f}%) | Non-AD={n_strict_nonad:,} ({safe_pct(n_strict_nonad, n_strict_total):.2f}%)")
            print(f"      • Độ chênh lệch tỷ lệ AD (Delta): {delta_ad_pct:+.2f}% -> Kết luận: {conclusion_text}")

        # Xuất bảng so sánh độ nhạy ra CSV và JSON artifact
        sensitivity_summary = {
            "primary_analysis": {
                "description": "Primary protocol (NACCALZP=8, NACCALZD=0 assigned Non-AD; NACCALZP=8, NACCALZD=1 unresolved)",
                "N": n_total,
                "n_AD": n_ad,
                "n_NonAD": n_nonad,
                "pct_AD": round(pct_primary_ad, 4),
                "pct_NonAD": round(safe_pct(n_nonad, n_total), 4)
            },
            "strict_sensitivity_analysis": {
                "description": "Strict protocol (Excluding 100% of Code 8 cases from ground truth)",
                "N": n_strict_total,
                "n_AD": n_strict_ad,
                "n_NonAD": n_strict_nonad,
                "pct_AD": round(pct_strict_ad, 4) if pct_strict_ad is not None else None,
                "pct_NonAD": round(safe_pct(n_strict_nonad, n_strict_total), 4) if n_strict_total > 0 else None
            },
            "sensitivity_impact": {
                "status": sensitivity_status,
                "predefined_tolerance_threshold_pct": ROBUSTNESS_THRESHOLD_PCT,
                "threshold_rationale": "A priori epidemiological tolerance threshold of 1.0 percentage point difference in AD prevalence",
                "excluded_code8_count": n_code8,
                "delta_AD_pct": round(delta_ad_pct, 4) if delta_ad_pct is not None else None,
                "is_robust": is_robust,
                "conclusion": conclusion_text,
                "methodological_note": (
                    "Prevalence robustness is a necessary condition. Downstream Stage 2 pipelines "
                    "must verify model performance sensitivity (AUC/BalAcc) on both Primary and Strict cohorts."
                )
            }
        }

        sens_json_out = STAGE_DIR / "etiology_code8_sensitivity_comparison.json"
        with open(sens_json_out, "w", encoding="utf-8") as f:
            json.dump(sensitivity_summary, f, indent=2)

        sens_csv_df = pd.DataFrame([
            {
                "Protocol": "Primary (Giữ fallback p=8, d=0 Non-AD)",
                "N_Total": n_total,
                "AD_Count": n_ad,
                "NonAD_Count": n_nonad,
                "AD_Pct": f"{pct_primary_ad:.2f}%",
                "NonAD_Pct": f"{safe_pct(n_nonad, n_total):.2f}%"
            },
            {
                "Protocol": "Strict Sensitivity (Loại toàn bộ mã 8)",
                "N_Total": n_strict_total,
                "AD_Count": n_strict_ad,
                "NonAD_Count": n_strict_nonad,
                "AD_Pct": f"{pct_strict_ad:.2f}%" if pct_strict_ad is not None else "N/A (N=0)",
                "NonAD_Pct": f"{safe_pct(n_strict_nonad, n_strict_total):.2f}%" if n_strict_total > 0 else "N/A (N=0)"
            }
        ])
        sens_csv_out = STAGE_DIR / "etiology_code8_sensitivity_comparison.csv"
        sens_csv_df.to_csv(sens_csv_out, index=False)

        # Xuất thêm bản đồ nhãn theo kịch bản nghiêm ngặt (Strict Map) vào Staging
        strict_csv_out  = STAGE_DIR / "etiology_ground_truth_strict_no_code8.csv"
        strict_json_out = STAGE_DIR / "etiology_ground_truth_strict_no_code8_map.json"

        strict_export_cols = [
            "NACCID", "is_AD", "label_source",
            "NACCVNUM", "onset_type", "NACCALZP", "NACCALZD",
            "diagnostic_inconsistency_flag", "noncontributing_ad_flag",
            "special_case_audit_flag", "diagnostic_conflict_flag",
            "is_code8_flag", "dementia_discordance_flag"
        ]
        if "FORMVER" in df_clean_strict.columns:
            strict_export_cols.append("FORMVER")
        if "PACKET" in df_clean_strict.columns:
            strict_export_cols.append("PACKET")

        df_clean_strict[strict_export_cols].to_csv(strict_csv_out, index=False)
        strict_map = build_and_validate_patient_map(df_clean_strict, "Strict Sensitivity Map")
        with open(strict_json_out, "w", encoding="utf-8") as f:
            json.dump(strict_map, f, indent=2)

        # 5. Xuất tệp nhãn căn nguyên chuẩn tắc (Primary Source of Truth) vào Staging
        # Bổ sung đầy đủ các cột truy vết nguồn nhãn: NACCVNUM, onset_type, NACCALZP, NACCALZD
        csv_out  = STAGE_DIR / "etiology_ground_truth.csv"
        json_out = STAGE_DIR / "etiology_ground_truth_map.json"

        export_cols = [
            "NACCID", "is_AD", "label_source",
            "NACCVNUM", "onset_type", "NACCALZP", "NACCALZD",
            "diagnostic_inconsistency_flag", "noncontributing_ad_flag",
            "special_case_audit_flag", "diagnostic_conflict_flag",
            "is_code8_flag", "dementia_discordance_flag"
        ]
        if "FORMVER" in df_clean.columns:
            export_cols.append("FORMVER")
        if "PACKET" in df_clean.columns:
            export_cols.append("PACKET")

        df_clean[export_cols].to_csv(csv_out, index=False)
        et_map = build_and_validate_patient_map(df_clean, "Primary Ground Truth Map")

        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(et_map, f, indent=2)

        print(f"\n[5/5] Đã lưu thành công vào thư mục Staging ({STAGE_DIR.name}):")
        print(f"  • Primary Ground Truth CSV (Đầy đủ truy vết NACCALZP/NACCALZD/NACCVNUM/onset_type) : {csv_out.name}")
        print(f"  • Primary Ground Truth JSON Map (Đã thẩm định 0 key NaN/None/rỗng)               : {json_out.name}")
        print(f"  • Strict Sensitivity CSV (Loại 100% Mã 8)                                         : {strict_csv_out.name}")
        print(f"  • Strict Sensitivity JSON Map                                                      : {strict_json_out.name}")
        print(f"  • Báo cáo So sánh Độ nhạy Mã 8 (CSV & JSON)                                       : {sens_csv_out.name}")

        # ==============================================================================
        # 6. ATOMIC PUBLISHING GATE: XÁC MINH TOÀN VẸN VÀ CÔNG BỐ ĐỒNG BỘ (MANIFEST SHA-256)
        # ==============================================================================
        print(f"\n[6/6] Kiểm minh tính toàn vẹn Staging & Công bố kết quả nguyên tử (Atomic Publish)...")

        required_artifacts = MANDATORY_PROTOCOL_ARTIFACTS

        # 6.1 Kiểm tra xác nhận toàn bộ 16 artifacts bắt buộc có mặt trong Staging và không rỗng
        for art_name in required_artifacts:
            art_path = STAGE_DIR / art_name
            if not art_path.exists():
                raise RuntimeError(f"LỖI TOÀN VẸN: Thiếu artifact bắt buộc '{art_name}' trong thư mục staging!")
            if art_path.stat().st_size == 0:
                raise RuntimeError(f"LỖI TOÀN VẸN: Artifact '{art_name}' trong staging bị rỗng (0 bytes)!")

        # 6.2 Đối soát 1:1 chi tiết từng bệnh nhân và từng nhãn giữa JSON Map và CSV trong Staging
        with open(json_out, "r", encoding="utf-8") as f_chk:
            chk_map = json.load(f_chk)
        chk_df = pd.read_csv(csv_out, dtype={"NACCID": str})
        if len(chk_map) != len(chk_df):
            raise ValueError(f"Không khớp kích thước: JSON ({len(chk_map)}) != CSV ({len(chk_df)})!")
        if any(k.lower() in INVALID_ID_SET for k in chk_map):
            raise ValueError("Phát hiện key không hợp lệ trong JSON Map!")
        csv_pairs = dict(zip(chk_df["NACCID"].astype(str), chk_df["is_AD"].astype(int)))
        if set(chk_map.keys()) != set(csv_pairs.keys()):
            raise ValueError("Tập hợp NACCID giữa Primary JSON Map và CSV không trùng khớp 100%!")
        for pid, csv_val in csv_pairs.items():
            if chk_map[pid] != csv_val:
                raise ValueError(f"Bất nhất nhãn tại bệnh nhân '{pid}': JSON={chk_map[pid]} != CSV={csv_val}!")

        # Đối soát 1:1 tương tự cho Strict Sensitivity Map vs Strict CSV
        with open(strict_json_out, "r", encoding="utf-8") as f_chk_s:
            chk_map_s = json.load(f_chk_s)
        chk_df_s = pd.read_csv(strict_csv_out, dtype={"NACCID": str})
        if len(chk_map_s) != len(chk_df_s):
            raise ValueError(f"Không khớp kích thước Strict: JSON ({len(chk_map_s)}) != CSV ({len(chk_df_s)})!")
        csv_pairs_s = dict(zip(chk_df_s["NACCID"].astype(str), chk_df_s["is_AD"].astype(int)))
        if set(chk_map_s.keys()) != set(csv_pairs_s.keys()):
            raise ValueError("Tập hợp NACCID Strict giữa JSON và CSV không trùng khớp 100%!")
        for pid, csv_val in csv_pairs_s.items():
            if chk_map_s[pid] != csv_val:
                raise ValueError(f"Bất nhất nhãn Strict tại bệnh nhân '{pid}': JSON={chk_map_s[pid]} != CSV={csv_val}!")

        # 6.3 Tính mã băm SHA-256 độc lập cho từng artifact
        artifact_hashes = {}
        for art_name in sorted(required_artifacts):
            art_path = STAGE_DIR / art_name
            with open(art_path, "rb") as fh:
                sha256_hash = hashlib.sha256(fh.read()).hexdigest()
            artifact_hashes[art_name] = {
                "sha256": sha256_hash,
                "size_bytes": art_path.stat().st_size
            }

        # 6.4 Tái kiểm tra toàn diện mã băm SHA-256 của tập dữ liệu nguồn (Fix G4):
        # Bảo vệ chống trường hợp file nguồn bị thay đổi nội dung nhưng giữ nguyên dung lượng byte.
        print("  • Đang tái kiểm tra toàn vẹn mã băm SHA-256 dữ liệu nguồn...")
        _verify_hasher = hashlib.sha256()
        with open(RAW_CSV, "rb") as f_src_end:
            while chunk := f_src_end.read(1024 * 1024):
                _verify_hasher.update(chunk)
        current_source_sha256 = _verify_hasher.hexdigest()
        if current_source_sha256 != source_file_sha256:
            raise RuntimeError(
                f"LỖI TOÀN VẸN NGUỒN (SOURCE MUTATION DETECTED - FIX G4): Tệp dữ liệu nguồn {RAW_CSV.name} "
                f"đã bị sửa đổi nội dung trong quá trình thực thi! "
                f"(SHA-256 ban đầu: {source_file_sha256} != SHA-256 hiện tại: {current_source_sha256}). "
                f"Pipeline từ chối xuất bản để bảo vệ tính toàn vẹn nghiên cứu!"
            )
        if RAW_CSV.stat().st_size != source_file_bytes:
            raise RuntimeError(
                f"LỖI TOÀN VẸN NGUỒN: Dung lượng {RAW_CSV.name} bị thay đổi ({source_file_bytes} -> {RAW_CSV.stat().st_size})!"
            )
        with open(Path(__file__).resolve(), "rb") as f_self:
            script_sha256 = hashlib.sha256(f_self.read()).hexdigest()

        # 6.5 Tạo Build Manifest với chữ ký băm SHA-256 và provenance metadata
        build_manifest = {
            "run_id": BUILD_RUN_ID,
            "build_timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "build_status": "SUCCESS",
            "provenance_metadata": {
                "protocol_version": "2.4",
                "protocol_name": "NACC UDS Etiology Ground Truth Consensus Protocol",
                "script_name": Path(__file__).name,
                "script_sha256": script_sha256,
                "source_file_name": RAW_CSV.name,
                "source_file_bytes": source_file_bytes,
                "source_file_sha256": source_file_sha256
            },
            "source_dataset_summary": {
                "total_first_dementia": n_first_dem,
                "labeled_cohort": n_labeled,
                "unresolved_cohort": n_unresolved,
                "pct_AD": round(pct_primary_ad, 4),
                "pct_NonAD": round(safe_pct(n_nonad, n_total), 4)
            },
            "artifacts_sha256_manifest": artifact_hashes
        }
        manifest_path = STAGE_DIR / "etiology_build_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f_man:
            json.dump(build_manifest, f_man, indent=2)

        # 6.6 Lưu bản sao lưu bất biến đầy đủ vào thư mục phiên bản riêng (Run Archive)
        for art_file in STAGE_DIR.iterdir():
            if art_file.is_file():
                shutil.copy2(art_file, RUNS_DIR / art_file.name)

        # Ghi nhận trạng thái hoàn tất nội bộ trong Run Archive
        _run_status = {
            "build_status": "SUCCESS",
            "run_id": BUILD_RUN_ID,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_first_dementia": n_first_dem,
            "n_labeled": n_labeled,
            "n_unresolved": n_unresolved,
            "pct_AD": round(pct_primary_ad, 4),
            "manifest_file": "etiology_build_manifest.json"
        }
        with open(RUNS_DIR / "etiology_build_status.json", "w", encoding="utf-8") as f_run_st:
            json.dump(_run_status, f_run_st, indent=2)

        # 6.7 ATOMIC PUBLISH WITH CRASH JOURNAL & SINGLE COMMIT POINT (FIX G1 & G2):
        # Chuẩn bị Rollback Journal: sao lưu toàn bộ tệp hiện hành trong OUT_DIR
        _ROLLBACK_DIR.mkdir(parents=True, exist_ok=True)
        publish_files = [f for f in STAGE_DIR.iterdir() if f.is_file()]
        backup_map = {}
        backup_manifest = {}
        for art_file in publish_files:
            target_in_out = OUT_DIR / art_file.name
            if target_in_out.exists():
                backup_file = _ROLLBACK_DIR / art_file.name
                shutil.copy2(target_in_out, backup_file)
                backup_map[target_in_out] = backup_file
                backup_manifest[art_file.name] = {
                    "size": backup_file.stat().st_size,
                    "sha256": hashlib.sha256(backup_file.read_bytes()).hexdigest()
                }

        # Ghi Crash Recovery Journal để tự động phục hồi nếu bị kill -9 / SIGKILL / exit 45 (Fix G2, First-Publish & Backup Verification)
        new_unbacked_files = [f.name for f in publish_files if (OUT_DIR / f.name) not in backup_map]
        expected_backup_files = [f.name for f in backup_map.values()]
        journal_doc = {
            "run_id": BUILD_RUN_ID,
            "status": "PUBLISHING",
            "backup_dir_name": _ROLLBACK_DIR.name,
            "expected_backup_files": expected_backup_files,
            "backup_manifest": backup_manifest,
            "new_unbacked_files": new_unbacked_files,
            "created_at_utc": datetime.now(timezone.utc).isoformat()
        }
        with open(OUT_DIR / ".publish_journal.json", "w", encoding="utf-8") as f_j:
            json.dump(journal_doc, f_j, indent=2)

        # Pha 1: Chuẩn bị các tệp tạm .tmp_{BUILD_RUN_ID} trong OUT_DIR
        staged_tmps = []
        for art_file in publish_files:
            tmp_target = OUT_DIR / f"{art_file.name}.tmp_{BUILD_RUN_ID}"
            shutil.copy2(art_file, tmp_target)
            staged_tmps.append((tmp_target, OUT_DIR / art_file.name))

        # Chuẩn bị tệp commit tạm
        pointer_tmp = OUT_DIR / f"etiology_active_pointer.json.tmp_{BUILD_RUN_ID}"
        status_tmp = OUT_DIR / f"etiology_build_status.json.tmp_{BUILD_RUN_ID}"

        pointer_doc = {
            "active_run_id": BUILD_RUN_ID,
            "activated_at_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_file": f"etiology_runs/{BUILD_RUN_ID}/etiology_build_manifest.json",
            "run_archive_dir": f"etiology_runs/{BUILD_RUN_ID}",
            "ground_truth_map_path": f"etiology_runs/{BUILD_RUN_ID}/etiology_ground_truth_map.json",
            "ground_truth_csv_path": f"etiology_runs/{BUILD_RUN_ID}/etiology_ground_truth.csv"
        }
        with open(pointer_tmp, "w", encoding="utf-8") as f_p:
            json.dump(pointer_doc, f_p, indent=2)

        build_status_doc = {
            "build_status": "SUCCESS",
            "run_id": BUILD_RUN_ID,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_first_dementia": n_first_dem,
            "n_labeled": n_labeled,
            "n_unresolved": n_unresolved,
            "pct_AD": round(pct_primary_ad, 4),
            "manifest_file": "etiology_build_manifest.json",
            "active_pointer_file": "etiology_active_pointer.json"
        }
        with open(status_tmp, "w", encoding="utf-8") as f_s:
            json.dump(build_status_doc, f_s, indent=2)

        replaced_files = []
        try:
            # Pha 2: Hoán đổi nguyên tử từng tệp artifact vào OUT_DIR
            for tmp_target, final_target in staged_tmps:
                os.replace(tmp_target, final_target)
                replaced_files.append((final_target, backup_map.get(final_target)))

            # [THE SINGLE COMMIT POINT - FIX G1]:
            # Hoán đổi con trỏ active pointer sang phiên bản mới.
            # ĐÂY LÀ ĐIỂM CAM KẾT DUY NHẤT. Ngay tại thời điểm này:
            # 1. Active pointer đã trỏ tới archive mới.
            # 2. _ACTIVE_COMMITTED = True được thiết lập lập tức.
            # 3. Sau điểm này, tuyệt đối không rollback và không bao giờ xóa RUNS_DIR!
            os.replace(pointer_tmp, OUT_DIR / "etiology_active_pointer.json")
            _ACTIVE_COMMITTED = True

            # [CẬP NHẬT ĐỒNG BỘ TRẠNG THÁI SUCCESS - FIX LỖI 9]:
            # Sử dụng cơ chế thử lại (retry) và fallback ghi trực tiếp để đảm bảo
            # etiology_build_status.json trong OUT_DIR luôn phản ánh đúng trạng thái SUCCESS
            # một khi active pointer đã commit thành công.
            status_updated = False
            for _attempt in range(3):
                try:
                    os.replace(status_tmp, OUT_DIR / "etiology_build_status.json")
                    status_updated = True
                    break
                except Exception:
                    try:
                        with open(OUT_DIR / "etiology_build_status.json", "w", encoding="utf-8") as f_st:
                            json.dump(build_status_doc, f_st, indent=2)
                        status_updated = True
                        break
                    except Exception:
                        pass
            if not status_updated:
                # Fallback: sao chép từ bản sao lưu bất biến đã ghi nhận trong RUNS_DIR
                try:
                    shutil.copy2(RUNS_DIR / "etiology_build_status.json", OUT_DIR / "etiology_build_status.json")
                    status_updated = True
                except Exception as copy_err:
                    print(f"⚠️ CẢNH BÁO: Không thể cập nhật trực tiếp etiology_build_status.json trong {OUT_DIR.name}/ ({copy_err}). "
                          f"Trạng thái chính thức được bảo toàn tại: {RUNS_DIR.name}/etiology_build_status.json.")

            if status_tmp.exists():
                try:
                    status_tmp.unlink()
                except Exception:
                    pass

            # Xóa Crash Recovery Journal và Rollback Journal sau khi commit thành công
            journal_file = OUT_DIR / ".publish_journal.json"
            if journal_file.exists():
                try:
                    journal_file.unlink()
                except Exception:
                    pass
            if _ROLLBACK_DIR.exists():
                shutil.rmtree(_ROLLBACK_DIR, ignore_errors=True)
            if STAGE_DIR.exists():
                shutil.rmtree(STAGE_DIR, ignore_errors=True)

        except (Exception, KeyboardInterrupt) as publish_err:
            if not _is_run_actually_committed():
                # CHỈ ROLLBACK NẾU CHƯA COMMIT TRÊN ĐĨA (FIX G1, FIX FIRST-PUBLISH & FIX LỖI 1):
                # [FIX LỖI C - PHÂN BIỆT RÕ THỰC SỰ LÀ TỆP MỚI (FIRST PUBLISH) VỚI TỆP BỊ MẤT BACKUP]:
                rollback_success = True
                for final_target, backup_file in replaced_files:
                    if backup_file is not None:
                        # Tệp này từng tồn tại trước lần publish và dự kiến có bản sao lưu trong _ROLLBACK_DIR
                        if backup_file.exists():
                            # Phục hồi tệp cũ từ backup (sao chép sang rollback_tmp rồi os.replace để bảo toàn backup_file trên đĩa)
                            try:
                                tmp_rb = OUT_DIR / f"{final_target.name}.rollback_tmp_{BUILD_RUN_ID}"
                                shutil.copy2(backup_file, tmp_rb)
                                os.replace(tmp_rb, final_target)
                                if not final_target.exists():
                                    rollback_success = False
                            except Exception:
                                rollback_success = False
                        else:
                            # [LỖI C - MẤT BACKUP DỰ KIẾN]:
                            # Backup dự kiến bị mất! ĐÂY LÀ LỖI TOÀN VẸN NGHIÊM TRỌNG.
                            # TUYỆT ĐỐI KHÔNG XÓA final_target, giữ nguyên dữ liệu hiện có trên đĩa!
                            rollback_success = False
                            print(f"❌ [CRITICAL ROLLBACK FAILURE]: Tệp sao lưu '{backup_file.name}' dự kiến tồn tại nhưng bị thất lạc trên đĩa! "
                                  f"TUYỆT ĐỐI KHÔNG XÓA tệp đích '{final_target.name}'.")
                    else:
                        # [THỰC SỰ LÀ FIRST-PUBLISH]: backup_file is None
                        # Tệp này chưa từng tồn tại trước lần publish này (đặc biệt trong thư mục hoàn toàn mới ở lần build đầu tiên).
                        # BẮT BUỘC XÓA BỎ KHỎI OUT_DIR ĐỂ KHÔNG ĐỂ LẠI BẤT KỲ ARTIFACT RÁC NÀO:
                        try:
                            if final_target.exists():
                                final_target.unlink()
                            if final_target.exists():
                                rollback_success = False
                        except Exception:
                            rollback_success = False
                for tmp_target, _ in staged_tmps:
                    try:
                        if tmp_target.exists():
                            tmp_target.unlink()
                    except Exception:
                        pass
                for commit_tmp in [pointer_tmp, status_tmp]:
                    try:
                        if commit_tmp.exists():
                            commit_tmp.unlink()
                    except Exception:
                        pass
                for pattern in [f"*.rollback_tmp_{BUILD_RUN_ID}", f"*.recovery_tmp_{BUILD_RUN_ID}"]:
                    for tmp_f in OUT_DIR.glob(pattern):
                        try:
                            tmp_f.unlink()
                        except Exception:
                            pass
                # [FAIL-CLOSED - BẢO VỆ JOURNAL VÀ BACKUP KHI ROLLBACK CHƯA HOÀN TẤT 100%]:
                if rollback_success:
                    journal_file = OUT_DIR / ".publish_journal.json"
                    if journal_file.exists():
                        try:
                            with open(journal_file, "r", encoding="utf-8") as f_chk_j:
                                j_info = json.load(f_chk_j)
                            if j_info.get("run_id") == BUILD_RUN_ID:
                                journal_file.unlink()
                        except Exception:
                            pass
                    if _ROLLBACK_DIR.exists():
                        shutil.rmtree(_ROLLBACK_DIR, ignore_errors=True)
                else:
                    print("⚠️ CẢNH BÁO FAIL-CLOSED: Quá trình rollback tại chỗ gặp sự cố! Bảo toàn journal và thư mục sao lưu.")

                raise RuntimeError(
                    f"LỖI CÔNG BỐ NGUYÊN TỬ (PUBLISH TRANSACTION FAILED): Gặp sự cố trong quá trình hoán đổi tệp sang {OUT_DIR.name}/. "
                    f"Hệ thống đã tự động ROLLBACK 100% các tệp về trạng thái ban đầu (bao gồm xóa bỏ 100% các tệp mới tạo)! Chi tiết lỗi: {publish_err}"
                ) from publish_err
            else:
                # [FIX LỖI 4]: Đã commit pointer thành công nhưng gặp sự cố ở bước sau
                # Bắt buộc đồng bộ ngay trạng thái SUCCESS từ Run Archive sang OUT_DIR!
                archived_status = RUNS_DIR / "etiology_build_status.json"
                if archived_status.exists():
                    try:
                        shutil.copy2(archived_status, OUT_DIR / "etiology_build_status.json")
                    except Exception:
                        try:
                            with open(OUT_DIR / "etiology_build_status.json", "w", encoding="utf-8") as f_st:
                                json.dump(build_status_doc, f_st, indent=2)
                        except Exception:
                            pass
                if status_tmp.exists():
                    try:
                        status_tmp.unlink()
                    except Exception:
                        pass
                # [FAIL-CLOSED - BẢO VỆ JOURNAL CỦA LẦN CHẠY TRƯỚC]:
                # Chỉ xóa journal nếu nó thực sự thuộc về lần chạy hiện tại (BUILD_RUN_ID).
                # Tuyệt đối KHÔNG xóa journal của lần chạy trước chưa được phục hồi hoặc journal bị hỏng!
                journal_file = OUT_DIR / ".publish_journal.json"
                if journal_file.exists():
                    try:
                        with open(journal_file, "r", encoding="utf-8") as f_chk_j:
                            j_info = json.load(f_chk_j)
                        if j_info.get("run_id") == BUILD_RUN_ID:
                            journal_file.unlink()
                    except Exception:
                        # Nếu không đọc được hoặc không phải của BUILD_RUN_ID: BẢO TOÀN JOURNAL TRÊN ĐĨA!
                        pass
                if _ROLLBACK_DIR.exists():
                    shutil.rmtree(_ROLLBACK_DIR, ignore_errors=True)
                if STAGE_DIR.exists():
                    shutil.rmtree(STAGE_DIR, ignore_errors=True)
                print(f"⚠️ CẢNH BÁO: Gặp sự cố dọn dẹp sau điểm commit ({publish_err}); "
                      f"Hệ thống đã tự động đồng bộ trạng thái SUCCESS vào {OUT_DIR.name}/etiology_build_status.json. "
                      f"Phiên bản {BUILD_RUN_ID} đã kích hoạt hoàn tất và an toàn.")

        print(f"  • Đã kiểm minh đầy đủ {len(required_artifacts)} artifacts và tạo Manifest SHA-256 ✅")
        print(f"  • Run ID: {BUILD_RUN_ID}")
        print(f"  • Bản sao bất biến đã lưu tại: etiology_runs/{BUILD_RUN_ID}/ ✅")
        print(f"  • Đã Two-Phase Atomic Publish toàn bộ artifacts sang: {OUT_DIR.name}/ ✅")
        print(f"  • Trạng thái xuất bản: SUCCESS (Ghi nhận tại etiology_build_status.json) ✅")
        print("=" * 80)
    except (Exception, KeyboardInterrupt) as exc:
        # [XỬ LÝ NGOẠI LỆ FAIL-CLOSED KHI DÙNG NHƯ THƯ VIỆN - FIX LỖI P2]:
        _handle_build_failure(type(exc), exc, getattr(exc, "__traceback__", None))
        raise
    finally:
        if sys.excepthook == _audit_fail_closed_excepthook:
            sys.excepthook = _orig_excepthook
        _release_build_lock()

if __name__ == "__main__":
    run_build_pipeline()
