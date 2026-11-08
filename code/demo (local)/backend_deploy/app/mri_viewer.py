"""Stage 06.2: authenticated 3-plane NIfTI-1 research viewer (synthetic/public data only).

Bounded 3D volume -> independently contrast-scaled, 8-bit PNG slices. The viewer
uses RAS+ directions only for *near axis-aligned* sform affines; otherwise planes
are labeled voxel-axis approximations. There is no segmentation/diagnosis.
No direct file download or static media directory is exposed.
"""

from io import BytesIO
import gzip
import hashlib
import math
import os
from pathlib import Path
import re
import struct
from typing import Annotated, Literal

import numpy as np
from PIL import Image
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from .database import get_db
from .models import MRIExam, MRIUploadedFile, User
from .nifti_upload import MAX_UNPACKED_BYTES, NIFTI1_DATATYPES, inspect_file

DTYPES = {2:'u1', 4:'i2', 8:'i4', 16:'f4', 64:'f8', 256:'i1',
          512:'u2', 768:'u4', 1024:'i8', 1280:'u8'}
PLANES = {'sagittal':0, 'coronal':1, 'axial':2}
# Allow only a server-generated basename; this never accepts a client path.
SERVER_FILE = re.compile(r'^[0-9a-f]{32}\.nii(?:\.gz)?$')
HEADERS = {'Cache-Control':'private, no-store, max-age=0',
           'X-Content-Type-Options':'nosniff', 'Referrer-Policy':'no-referrer'}

# In-memory volume cache for rapid slice scrubbing: {sha256: (oriented_array, hdr, orientation, warning)}
_CACHE = {}
_CACHE_ORDER = []
_MAX_CACHE = 8


def _err(code, msg):
    raise HTTPException(status_code=code, detail=msg)


def _file_for_exam(db: Session, exam_id: str):
    exam = db.get(MRIExam, exam_id)
    if not exam or exam.status == 'Archived':
        _err(404, 'MRI exam not found')
    record = db.scalar(select(MRIUploadedFile).where(MRIUploadedFile.mri_exam_id==exam_id))
    if not record or record.status != 'Validated':
        _err(404, 'No validated NIfTI upload for this MRI exam')
    if not SERVER_FILE.fullmatch(record.stored_filename):
        _err(409, 'Invalid stored MRI filename')
    root = Path(os.getenv('MCI_MRI_UPLOAD_DIR','./mri_uploads')).resolve()
    path = (root / record.stored_filename).resolve()
    if path.parent != root or not path.is_file():
        _err(409, 'Uploaded MRI binary is missing from private storage')
    if path.stat().st_size != record.file_size_bytes or path.stat().st_size > 32*1024*1024:
        _err(409, 'Uploaded MRI binary changed since validation')
    # Checksum verification
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    if h.hexdigest() != record.sha256:
        _err(409, 'Uploaded MRI binary failed checksum verification')
    return record, path


def _open_volume(path: Path):
    try:
        with (gzip.open(path,'rb') if path.suffix == '.gz' else path.open('rb')) as f:
            raw=f.read(MAX_UNPACKED_BYTES + 1)
        if len(raw)>MAX_UNPACKED_BYTES:
            _err(413, 'NIfTI exceeds viewer unpacked limit')
        hdr=inspect_file(path,compressed=path.suffix=='.gz')
        endian='<' if hdr['byte_order']=='little' else '>'
        dtype=np.dtype(endian+DTYPES[hdr['dtype_code']])
        shape=tuple(hdr['shape']); start=hdr['vox_offset']
        end=start+math.prod(shape)*dtype.itemsize
        a=np.frombuffer(raw[start:end],dtype=dtype).reshape(shape,order='F')
        slope,inter=struct.unpack_from(endian+'ff',raw,112)
        if math.isfinite(slope) and slope!=0 and math.isfinite(inter):
            a = a.astype(np.float32)*slope + inter
        return a,raw,hdr,endian
    except HTTPException:
        raise
    except Exception:
        _err(422, 'Stored NIfTI cannot be decoded for visualization')


def _orient(a,raw,hdr,endian):
    """Reorder only near-axis-aligned sform to RAS+; no oblique resampling."""
    if hdr['sform_code'] == 0:
        return a,'Voxel-axis views',('NIfTI sform is unavailable; axial/coronal/sagittal labels are nominal voxel planes. '
                                     'No anatomical orientation is established.')
    matrix = np.array([struct.unpack_from(endian+'4f',raw,pos)[:3] for pos in (280,296,312)],dtype=float)
    lengths=np.linalg.norm(matrix,axis=0)
    if np.any(lengths<1e-7) or not np.all(np.isfinite(lengths)):
        _err(422,'Invalid spatial transform')
    axes=np.argmax(np.abs(matrix),axis=0)
    ratios=np.abs(matrix[axes,np.arange(3)])/lengths
    if len(set(int(x) for x in axes))!=3 or float(np.min(ratios))<0.98:
        return a,'Voxel-axis views',('Oblique/non-orthogonal sform detected. Views are voxel-aligned; '
                                     'anatomical labels are approximate (no resampling).')
    order=[int(np.flatnonzero(axes==j)[0]) for j in range(3)]
    oriented=np.transpose(a,tuple(order))
    for world,vox in enumerate(order):
        if matrix[world,vox]<0:oriented=np.flip(oriented,axis=world)
    return oriented,'RAS+ axis-aligned',None


def _get_cached_volume(record, path):
    key = record.sha256
    if key in _CACHE:
        return _CACHE[key]
    a, raw, hdr, endian = _open_volume(path)
    oriented, orientation, warning = _orient(a, raw, hdr, endian)
    if len(_CACHE_ORDER) >= _MAX_CACHE:
        oldest = _CACHE_ORDER.pop(0)
        _CACHE.pop(oldest, None)
    _CACHE[key] = (oriented, hdr, orientation, warning)
    _CACHE_ORDER.append(key)
    return _CACHE[key]


def _slice_png(a,plane,index):
    axis=PLANES[plane]
    if not 0<=index<a.shape[axis]:
        _err(422,'Slice index out of range')
    if axis==0: section=a[index,:,:]
    elif axis==1: section=a[:,index,:]
    else: section=a[:,:,index]
    section=np.flipud(section.T.astype(np.float64,copy=False))
    valid=section[np.isfinite(section)]
    if valid.size:
        lo,hi=np.percentile(valid,(1,99))
        if hi<=lo:lo,hi=float(valid.min()),float(valid.max())
        if hi>lo:
            section=np.clip((np.nan_to_num(section,nan=lo,posinf=hi,neginf=lo)-lo)/(hi-lo)*255,0,255)
        else:
            section=np.zeros_like(section)
    else:section=np.zeros_like(section)
    img=Image.fromarray(section.astype(np.uint8))
    # Resizing: maintain aspect ratio
    w,h=img.size
    factor=min(512/max(w,1),512/max(h,1))
    if factor>1:
        img=img.resize((max(1,int(w*factor)),max(1,int(h*factor))),Image.Resampling.BILINEAR)
    stream=BytesIO();img.save(stream,format='PNG')
    return stream.getvalue()


def attach_mri_viewer_routes(app, allow, patient_or_404):
    router=APIRouter(prefix='/api/v1',tags=['Stage 06.2 — Three-plane MRI Viewer'])
    # Explicit imaging research view permission for Clinical Staff, Neurologist, and Data Analyst (read-only de-identified)
    viewer_roles = allow('clinical_staff', 'neurologist', 'data_analyst')

    def load(db, exam_id, actor):
        exam = db.get(MRIExam, exam_id)
        if not exam or exam.status == 'Archived':
            _err(404, 'MRI exam not found')
        if actor.role in ('clinical_staff', 'neurologist'):
            patient_or_404(db, exam.patient_id, actor)
        elif actor.role == 'data_analyst':
            if not actor.active:
                _err(403, 'Account is inactive; access denied by administrator')
            # Research read-only view authorized for de-identified MRI scans
        else:
            _err(403, 'Unauthorized role for MRI viewer')
        record, path = _file_for_exam(db, exam_id)
        oriented, hdr, orientation, warning = _get_cached_volume(record, path)
        return record, oriented, hdr, orientation, warning, exam

    @router.get('/mri-scans/{exam_id}/viewer/info')
    def viewer_info(exam_id:str,db:Annotated[Session,Depends(get_db)],
                    actor:Annotated[User,Depends(viewer_roles)]):
        record,a,hdr,orientation,warning,exam = load(db,exam_id,actor)
        display_patient = f"RES-{exam.patient_id[-5:]}" if actor.role == 'data_analyst' else exam.patient_id
        return {
            'exam_id': exam_id,
            'patient_id': display_patient,
            'sequence': exam.sequence,
            'file_id': record.id,
            'file_name': record.original_filename,
            'file_size_bytes': record.file_size_bytes,
            'sha256': record.sha256,
            'shape': list(a.shape),
            'voxel_spacing_mm': hdr['voxel_spacing_mm'],
            'orientation': orientation,
            'orientation_warning': warning,
            'planes': {k: {'count': int(a.shape[v]), 'initial': int(a.shape[v]//2)} for k, v in PLANES.items()},
            'provenance': 'DEMO ASSIGNMENT: De-identified ADNI research volume assigned for synthetic patient simulation. Not patient acquired scan.',
            'display_note': 'Per-slice grayscale auto-contrast; for synthetic research demonstration only. Not diagnostic.'
        }

    @router.get('/mri-scans/{exam_id}/viewer/slice',responses={200:{'content':{'image/png':{}}}})
    def viewer_slice(exam_id:str,plane:Literal['axial','coronal','sagittal'],
                     index:Annotated[int,Query(ge=0)],db:Annotated[Session,Depends(get_db)],
                     actor:Annotated[User,Depends(viewer_roles)]):
        _,a,_,_,_,_ = load(db,exam_id,actor)
        return Response(content=_slice_png(a,plane,index),media_type='image/png',headers=HEADERS)

    app.include_router(router)
