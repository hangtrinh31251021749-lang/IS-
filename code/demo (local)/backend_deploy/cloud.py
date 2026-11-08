"""Cloud ASGI factory. No initialization, seeds, model or processing execution."""
import os,sqlite3
from fastapi.responses import JSONResponse
from deploy_config import configuration,readonly,verify

def create_app():
 target=configuration()
 from deployment_lock import acquire
 acquire(target.parent)
 with readonly(target)as c:verify(c)
 origin=os.environ.get('MCI_FRONTEND_ORIGIN','')
 if os.environ['MCI_DEPLOYMENT_MODE']=='cloud':
  from urllib.parse import urlsplit
  u=urlsplit(origin)
  if u.scheme!='https'or not u.hostname or u.path or u.query or u.fragment:raise RuntimeError('Exact HTTPS frontend origin required')
 if os.environ.get('MCI_ML_PREPARATION_ENABLED','').lower()=='true':raise RuntimeError('ML preparation must remain disabled')
 os.environ['MCI_CORS_ORIGINS']=origin
 from app.main import app,allow,patient_or_404
 from app.database import engine
 from app.patient_access import ensure_grant_schema
 from sqlalchemy.orm import Session
 with Session(engine)as db:ensure_grant_schema(db)
 from app.workspace_snapshot import attach_workspace_snapshot
 from app.dataset_catalog import attach_dataset_catalog
 attach_workspace_snapshot(app,allow)
 from app.mri_previews import attach_preview_routes
 attach_preview_routes(app,allow,patient_or_404)
 def synthetic_guard():
  with readonly(target)as c:verify(c)
 attach_dataset_catalog(app,allow,synthetic_guard)
 @app.get('/readyz',include_in_schema=False)
 def readiness():
  try:
   with readonly(target)as c:
    identity=verify(c)
   return {'status':'ready','schema_version':identity['version'],'research_only':True,'synthetic_dataset':'NACC-inspired teaching scenarios; not official NACC data','preview_kind':'nifti_real_slices','binary_storage_enabled':True,'inference_enabled':False,'segmentation_enabled':False,'bert_execution_status':'UNKNOWN / NOT VERIFIED'}
  except (sqlite3.Error,RuntimeError):return JSONResponse({'status':'not_ready'},status_code=503)
 @app.middleware('http')
 async def boundaries(request,call_next):
  path=request.url.path
  ml_ok = os.environ.get('MCI_ML_INFERENCE_ENABLED','').lower() == 'true'
  if 'processing-jobs'in path or ('predict'in path and not (ml_ok and 'ml-predict' in path)):
   response=JSONResponse({'detail':'Inference and FreeSurfer execution disabled'},status_code=403)
  else:response=await call_next(request)
  response.headers['Cache-Control']='no-store, private'
  response.headers['Pragma']='no-cache'
  response.headers['Vary']='Authorization, Origin'
  response.headers['X-Content-Type-Options']='nosniff'
  response.headers['Referrer-Policy']='no-referrer'
  return response
 return app
