"""Authenticated illustrative preview references. No scan decoding or processing."""
from pathlib import Path
from typing import Annotated,Literal
import hashlib,json
from fastapi import APIRouter,Depends,HTTPException,Response
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session
from .database import get_db
from .models import MRIExam,MRIPreviewImage,MRIPreviewFrame,User
ASSETS=Path(__file__).resolve().parents[1]/'preview_assets'
PLANES=('axial','coronal','sagittal')
LABEL='SYNTHETIC illustrative brain phantom; not acquired patient MRI, not official NACC data, not diagnostic or segmentation output.'
class FrameOut(BaseModel):
 slice_index:int
 url:str
 sha256:str

class PreviewOut(BaseModel):
 id:str
 plane:Literal['axial','coronal','sagittal']
 url:str
 sha256:str
 width_px:int
 height_px:int
 source_kind:Literal['synthetic_phantom']='synthetic_phantom'
 frames:list[FrameOut]=[]
 frame_count:int=1
class PreviewList(BaseModel):
 mri_exam_id:str
 status:Literal['available','empty']
 synthetic:Literal[True]=True
 clinical_use:Literal[False]=False
 label:str=LABEL
 images:list[PreviewOut]

def checked_asset(row):
 if row.plane not in PLANES or row.source_kind!='synthetic_phantom' or row.asset_key!='phantom_'+row.plane+'_v1.png':raise HTTPException(503,'Illustrative preview reference unavailable')
 try:
  manifest=json.loads((ASSETS/'manifest.json').read_text());entry=manifest[row.asset_key];data=(ASSETS/row.asset_key).read_bytes()
  if entry['sha256']!=row.sha256 or hashlib.sha256(data).hexdigest()!=row.sha256 or not data.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('Asset integrity mismatch')
  return entry,data
 except (OSError,KeyError,ValueError):raise HTTPException(503,'Illustrative preview asset unavailable; no replacement image fabricated')

def checked_frame(frame,parent):
 if Path(frame.asset_key).name!=frame.asset_key or frame.slice_index not in range(5):raise HTTPException(503,'Invalid schematic frame reference')
 try:
  entry=json.loads((ASSETS/'manifest.json').read_text())[frame.asset_key]
  data=(ASSETS/frame.asset_key).read_bytes()
  if entry['plane']!=parent.plane or entry.get('slice_index',0)!=frame.slice_index or entry['sha256']!=frame.sha256 or hashlib.sha256(data).hexdigest()!=frame.sha256:raise ValueError('Frame integrity mismatch')
  return data
 except (OSError,KeyError,ValueError):raise HTTPException(503,'Schematic frame unavailable; no replacement fabricated')

def attach_preview_routes(app,allow,patient_or_404):
 router=APIRouter(prefix='/api/v1',tags=['Synthetic illustrative MRI previews only'])
 clinical=allow('clinical_staff','neurologist')
 def exam_checked(db,exam_id,actor):
  exam=db.get(MRIExam,exam_id)
  if not exam or exam.status!='Registered':raise HTTPException(404,'MRI metadata record not found')
  patient_or_404(db,exam.patient_id,actor)
  return exam
 @router.get('/mri-scans/{exam_id}/previews',response_model=PreviewList)
 def references(exam_id:str,response:Response,db:Annotated[Session,Depends(get_db)],actor:Annotated[User,Depends(clinical)]):
  exam_checked(db,exam_id,actor)
  rows=db.scalars(select(MRIPreviewImage).where(MRIPreviewImage.mri_exam_id==exam_id).order_by(MRIPreviewImage.plane)).all()
  if len(rows)>3:raise HTTPException(503,'Unexpected preview set')
  images=[]
  for row in rows:
   entry,_=checked_asset(row)
   rows_frames=db.scalars(select(MRIPreviewFrame).where(MRIPreviewFrame.preview_id==row.id).order_by(MRIPreviewFrame.slice_index)).all()
   if rows_frames and [f.slice_index for f in rows_frames]!=list(range(len(rows_frames))):raise HTTPException(503,'Non-contiguous schematic frame sequence')
   frames=[]
   for frame in rows_frames:
    checked_frame(frame,row);frames.append(FrameOut(slice_index=frame.slice_index,url=f'/api/v1/mri-scans/{exam_id}/previews/{row.id}/frames/{frame.slice_index}/image',sha256=frame.sha256))
   if not frames:frames=[FrameOut(slice_index=0,url=f'/api/v1/mri-scans/{exam_id}/previews/{row.id}/image',sha256=row.sha256)]
   images.append(PreviewOut(frames=frames,frame_count=len(frames),id=row.id,plane=row.plane,url=f'/api/v1/mri-scans/{exam_id}/previews/{row.id}/image',sha256=row.sha256,width_px=entry['width_px'],height_px=entry['height_px']))
  response.headers['Cache-Control']='no-store, private';return PreviewList(mri_exam_id=exam_id,status='available'if images else'empty',images=images)
 @router.get('/mri-scans/{exam_id}/previews/{preview_id}/image',response_class=Response)
 def image(exam_id:str,preview_id:str,db:Annotated[Session,Depends(get_db)],actor:Annotated[User,Depends(clinical)]):
  exam_checked(db,exam_id,actor)
  row=db.scalar(select(MRIPreviewImage).where(MRIPreviewImage.id==preview_id,MRIPreviewImage.mri_exam_id==exam_id))
  if not row:raise HTTPException(404,'Preview reference not found for selected exam')
  _,data=checked_asset(row)
  return Response(content=data,media_type='image/png',headers={'Cache-Control':'no-store, private','X-Content-Type-Options':'nosniff','X-MCI-Preview-Kind':'synthetic_phantom'})
 @router.get('/mri-scans/{exam_id}/previews/{preview_id}/frames/{slice_index}/image',response_class=Response)
 def frame_image(exam_id:str,preview_id:str,slice_index:int,db:Annotated[Session,Depends(get_db)],actor:Annotated[User,Depends(clinical)]):
  exam_checked(db,exam_id,actor)
  parent=db.scalar(select(MRIPreviewImage).where(MRIPreviewImage.id==preview_id,MRIPreviewImage.mri_exam_id==exam_id))
  if not parent:raise HTTPException(404,'Preview not associated with selected exam')
  frame=db.scalar(select(MRIPreviewFrame).where(MRIPreviewFrame.preview_id==parent.id,MRIPreviewFrame.slice_index==slice_index))
  if not frame:raise HTTPException(404,'Schematic frame not found')
  return Response(content=checked_frame(frame,parent),media_type='image/png',headers={'Cache-Control':'no-store, private','X-MCI-Preview-Kind':'synthetic_phantom','X-Content-Type-Options':'nosniff'})
 app.include_router(router)
