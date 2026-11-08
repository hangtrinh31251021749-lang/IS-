"""Stage 06.1: small NIfTI-1 structural upload validator for SYNTHETIC demo data.

This is not a medical-image quality validator or a replacement for a NIfTI
reference parser (e.g. nibabel) in subsequent MRI visualization stages.

Security boundary: upload is authenticated/role-restricted, stored with a
random server-side name under an unserved directory, and bounded on both
compressed and uncompressed sizes. The stored file is NOT accessible via HTTP.
"""

from datetime import datetime, timezone
import gzip
import hashlib
import math
import os
from pathlib import Path
import struct
import zlib
import tempfile
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from .database import get_db
from .models import MRIExam, MRIUploadedFile, User

MAX_UPLOAD_BYTES = 32 * 1024 * 1024   # compressed / uncompressed raw source
MAX_UNPACKED_BYTES = 128 * 1024 * 1024  # gzip bomb limit, demo-only
CHUNK_BYTES = 1024 * 1024
NIFTI1_DATATYPES = {2: 8, 4: 16, 8: 32, 16: 32, 64: 64, 256: 8,
                    512: 16, 768: 32, 1024: 64, 1280: 64}


def reject(message: str, code: int = 422):
    raise HTTPException(status_code=code, detail=message)


def check_nifti_header(header: bytes, unpacked_size: int) -> dict:
    if len(header) < 352:
        reject("Incomplete NIfTI-1 header (need at least 352 bytes)")
    first_le = struct.unpack_from("<i", header, 0)[0]
    first_be = struct.unpack_from(">i", header, 0)[0]
    if 540 in (first_le, first_be):
        reject("NIfTI-2 is not supported by the Stage 06.1 NIfTI-1 validator")
    if first_le == 348:
        endian = "<"
        endian_name = "little"
    elif first_be == 348:
        endian = ">"
        endian_name = "big"
    else:
        reject("Invalid NIfTI-1 sizeof_hdr")
    if header[344:348] != b"n+1\x00":
        reject("Not a single-file NIfTI-1 image (n+1 magic required)")
    dims = struct.unpack_from(endian + "8h", header, 40)
    if dims[0] != 3 or any(d <= 0 or d > 2048 for d in dims[1:4]):
        reject("Only nonempty 3D NIfTI-1 volumes are supported in Stage 06.1")
    if any(d != 1 for d in dims[4:8]):
        reject("Unexpected non-singleton higher dimensions")
    shape = list(dims[1:4])
    datatype, bitpix = struct.unpack_from(endian + "hh", header, 70)
    if datatype not in NIFTI1_DATATYPES or bitpix != NIFTI1_DATATYPES[datatype]:
        reject("Unsupported or inconsistent NIfTI datatype/bitpix")
    pixdim = struct.unpack_from(endian + "8f", header, 76)
    if any(not math.isfinite(p) or p <= 0 for p in pixdim[1:4]):
        reject("Invalid voxel spacing in pixdim[1:4]")
    vox_offset = struct.unpack_from(endian + "f", header, 108)[0]
    if not math.isfinite(vox_offset) or vox_offset < 352 or not vox_offset.is_integer():
        reject("Invalid NIfTI vox_offset")
    offset = int(vox_offset)
    expected = offset + math.prod(shape) * (bitpix // 8)
    if expected > MAX_UNPACKED_BYTES:
        reject("NIfTI volume exceeds Stage 06.1 unpacked size limit", 413)
    if unpacked_size < expected:
        reject("NIfTI volume is truncated: voxel payload missing")
    qform_code, sform_code = struct.unpack_from(endian + "hh", header, 252)
    if qform_code < 0 or sform_code < 0:
        reject("Invalid negative spatial transform code")
    warning = None
    if sform_code > 0:
        rows = [struct.unpack_from(endian + "4f", header, x) for x in (280, 296, 312)]
        if not all(math.isfinite(v) for r in rows for v in r):
            reject("Invalid non-finite sform affine")
        a, b, c = [r[:3] for r in rows]
        det = (a[0] * (b[1] * c[2] - b[2] * c[1])
               - a[1] * (b[0] * c[2] - b[2] * c[0])
               + a[2] * (b[0] * c[1] - b[1] * c[0]))
        if not math.isfinite(det) or abs(det) < 1e-8:
            reject("Invalid singular sform affine")
    if qform_code > 0:
        quat = struct.unpack_from(endian + "6f", header, 256)
        if not all(math.isfinite(v) for v in quat):
            reject("Invalid non-finite qform values")
    if qform_code == 0 and sform_code == 0:
        warning = "Neither qform nor sform is set; spatial orientation is not established"
    return {"shape": shape, "dtype_code": datatype, "bitpix": bitpix,
            "voxel_spacing_mm": [round(float(v), 6) for v in pixdim[1:4]],
            "vox_offset": offset, "qform_code": qform_code,
            "sform_code": sform_code, "byte_order": endian_name,
            "orientation_warning": warning}


def inspect_file(path: Path, compressed: bool) -> dict:
    head = bytearray()
    count = 0
    try:
        open_file = gzip.open if compressed else open
        with open_file(path, "rb") as stream:
            while True:
                chunk = stream.read(CHUNK_BYTES)
                if not chunk:
                    break
                count += len(chunk)
                if count > MAX_UNPACKED_BYTES:
                    reject("Decompressed NIfTI exceeds the 128 MiB safety limit", 413)
                if len(head) < 352:
                    head.extend(chunk[:352 - len(head)])
    except (gzip.BadGzipFile, EOFError, OSError, zlib.error):
        reject("Invalid or truncated NIfTI gzip stream")
    return check_nifti_header(bytes(head), count)


class MRIUploadOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    mri_exam_id: str
    file_name: str
    file_size_bytes: int
    sha256: str
    shape: list[int]
    voxel_spacing_mm: list[float]
    dtype_code: int
    bitpix: int
    byte_order: str
    qform_code: int
    sform_code: int
    orientation_warning: str | None
    status: str
    uploaded_by_id: int
    uploaded_at: datetime


def model_result(record: MRIUploadedFile) -> MRIUploadOut:
    return MRIUploadOut(
        id=record.id, mri_exam_id=record.mri_exam_id,
        file_name=record.original_filename, file_size_bytes=record.file_size_bytes,
        sha256=record.sha256, shape=record.shape,
        voxel_spacing_mm=record.voxel_spacing_mm,
        dtype_code=record.dtype_code, bitpix=record.bitpix,
        byte_order=record.byte_order, qform_code=record.qform_code,
        sform_code=record.sform_code, orientation_warning=record.orientation_warning,
        status=record.status, uploaded_by_id=record.uploaded_by_id,
        uploaded_at=record.uploaded_at,
    )


def attach_nifti_upload_routes(app, allow, audit, patient_or_404):
    router = APIRouter(prefix="/api/v1", tags=["Stage 06.1 — NIfTI Upload & Validation"])
    staff = allow("clinical_staff")
    clinical_read = allow("clinical_staff", "neurologist")

    def exam_or_404(db: Session, exam_id: str, actor: User) -> MRIExam:
        exam = db.get(MRIExam, exam_id)
        if not exam or exam.status == "Archived":
            reject("MRI metadata record not found", 404)
        patient_or_404(db, exam.patient_id, actor)
        return exam

    @router.post("/mri-scans/{exam_id}/upload", response_model=MRIUploadOut, status_code=201)
    def upload_nifti(exam_id: str, db: Annotated[Session, Depends(get_db)],
                     actor: Annotated[User, Depends(clinical_read)],
                     file: Annotated[UploadFile, File(description="Synthetic .nii or .nii.gz; Stage 06.1 supports 3D NIfTI-1 only")]):
        exam_or_404(db, exam_id, actor)
        if db.scalar(select(MRIUploadedFile).where(MRIUploadedFile.mri_exam_id == exam_id)):
            reject("An MRI image was already uploaded for this exam", 409)
        name = (file.filename or "").replace("\\", "/").split("/")[-1]
        if not name or len(name) > 200 or any(ord(ch) < 32 for ch in name):
            reject("Invalid NIfTI filename")
        lower = name.lower()
        if lower.endswith(".nii.gz"):
            ext = ".nii.gz"
        elif lower.endswith(".nii"):
            ext = ".nii"
        else:
            reject("Only .nii and .nii.gz uploads are allowed")
        root = Path(os.getenv("MCI_MRI_UPLOAD_DIR", "./mri_uploads")).resolve()
        root.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            root.chmod(0o700)
        digest = hashlib.sha256()
        size = 0
        fd, temp_filename = tempfile.mkstemp(prefix=".upload-", suffix=".part", dir=str(root))
        tmp = Path(temp_filename)
        target = root / (uuid4().hex + ext)
        try:
            with os.fdopen(fd, "wb") as out:
                while True:
                    chunk = file.file.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        reject("MRI upload exceeds 32 MiB Stage 06.1 limit", 413)
                    digest.update(chunk)
                    out.write(chunk)
            if size < 352 and ext == ".nii":
                reject("MRI upload is too small to contain a NIfTI-1 image")
            hdr = inspect_file(tmp, compressed=(ext == ".nii.gz"))
            record = MRIUploadedFile(
                id="MRIF-" + uuid4().hex[:20], mri_exam_id=exam_id,
                original_filename=name, stored_filename=target.name,
                file_size_bytes=size, sha256=digest.hexdigest(),
                shape=hdr["shape"], voxel_spacing_mm=hdr["voxel_spacing_mm"],
                dtype_code=hdr["dtype_code"], bitpix=hdr["bitpix"],
                byte_order=hdr["byte_order"], qform_code=hdr["qform_code"],
                sform_code=hdr["sform_code"], orientation_warning=hdr["orientation_warning"],
                status="Validated", uploaded_by_id=actor.id,
                uploaded_at=datetime.now(timezone.utc),
            )
            # Atomic move on same directory; keep existing metadata unchanged.
            os.replace(tmp, target)
            db.add(record)
            try:
                db.flush()
                audit(db, actor, "MRI NIfTI File Uploaded", f"MRI {exam_id}",
                      "3D NIfTI-1 structure validated; no image analysis executed")
                db.commit()
            except IntegrityError:
                db.rollback()
                reject("An MRI image was already uploaded for this exam", 409)
            except Exception:
                db.rollback()
                raise
            return model_result(record)
        except Exception:
            tmp.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
            raise
        finally:
            file.file.close()

    @router.get("/mri-scans/{exam_id}/upload", response_model=MRIUploadOut)
    def get_uploaded_nifti(exam_id: str, db: Annotated[Session, Depends(get_db)],
                           actor: Annotated[User, Depends(clinical_read)]):
        exam_or_404(db, exam_id, actor)
        record = db.scalar(select(MRIUploadedFile).where(MRIUploadedFile.mri_exam_id == exam_id))
        if record is None:
            reject("No NIfTI file uploaded for this MRI exam", 404)
        return model_result(record)

    app.include_router(router)
