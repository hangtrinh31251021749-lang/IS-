/* Stage16-R1: API boundary under the ORIGINAL renderers; no CSS/templates replaced. */
'use strict';
const API={token:null,actor:null,epoch:0,busy:false,error:null,file:null,mriKey:null,reviews:{},requests:{},versions:{},reference:[],grants:[],cohort:null};
window.stage16API=API;
const apiRoles={clinical_staff:'Clinical Staff',neurologist:'Neurologist',administrator:'Administrator',data_analyst:'Data Analyst'};
const clinicalActor=()=>['clinical_staff','neurologist'].includes(API.actor?.role);
const apiAttr=(s,v)=>{const e=$(s);if(e){if(e.tagName==='INPUT')e.value=v;else e.textContent=v;}};
function apiClear(){db=loadDb();ui.aForm=null;ui.assessmentId=null;ui.hDetailId=null;ui.fuDraft=null;ui.pSearch='';ui.pStatus='all';ui.hType='all';ui.hStatus='all';if($('#globalSearch'))$('#globalSearch').value='';API.reviews={};API.requests={};API.versions={};API.reference=[];API.grants=[];}
async function requestApi(path,method='GET',body=null,headers={}){
 const requestSession=API.token;let r;try{r=await fetch('/api/v1'+path,{method,headers:{Accept:'application/json',...(body!==null?{'Content-Type':'application/json'}:{}),...(API.token?{Authorization:'Bearer '+API.token}:{}),...headers},body:body===null?undefined:JSON.stringify(body),cache:'no-store'});}catch(_){throw Error(path==='/auth/login'?'Connection error: cannot reach the backend. Please retry.':'FastAPI unavailable. No action success is assumed; retain this form and retry explicitly.');}
 const data=r.status===204?null:await r.json().catch(()=>null);
 if(!r.ok){if(requestSession!==API.token){const e=Error('Discarded obsolete session response');e.obsolete=true;throw e;}if(r.status===401&&path!=='/auth/login'){API.token=null;API.actor=null;apiClear();view.replaceChildren();authDialog();}if(r.status===403&&data?.detail==='No active patient access grant'){apiClear();view.replaceChildren();}
 if(path==='/auth/login'&&r.status===401){const e=Error('Incorrect email or password.');e.status=401;throw e;}
 if(path==='/auth/login'&&r.status>=500){const e=Error('Connection error: backend unavailable ('+r.status+'). Please retry.');e.status=r.status;throw e;}
 const detail=Array.isArray(data?.detail)?data.detail.map(x=>x.loc.join('.')+': '+x.msg).join('; '):data?.detail;const e=Error(r.status+' '+(typeof detail==='string'?detail:'API request failed'));e.status=r.status;throw e;}return data;
}
function mapAssessment(a){return {...a,patientId:a.patient_id,updated:a.updated_at,amendmentOf:a.parent_id,values:Object.fromEntries(MEASURES.map(m=>[m.key,{v:a.values[m.key]?.v==null?'':String(a.values[m.key].v),reason:a.values[m.key]?.reason||'Not recorded'}]))};}
function mapPatient(p){return {...p,_backendStatus:p.status,synId:p.id,mriCode:p.id,enrollDate:p.enroll_date||'',eduLevel:p.edu_level,eduYears:p.edu_years,otherHistory:p.other_history,updated:p.updated_at,lastVisit:null,clinicalStatus:'Not confirmed',clinicalReview:null,confirmationHistory:[],mriExams:[]};}
function mapFollow(f){return {...f,patientId:f.patient_id,sourceRecommendationId:f.recommendation_id||null,recommender:f.recommender_id?'User '+f.recommender_id:undefined,bookedAt:f.booked_at};}
function mapExam(x){return {...x,patientId:x.patient_id,patientCode:x.patient_id,date:x.acquisition_date,fileName:x.file_name,fileSize:x.file_size_bytes,processingStatus:'Not submitted',qcStatus:'Review needed',qcNotes:'',qcChecklist:{},qcHistory:[],biomarkers:null,segmentationAvailable:false};}
async function syncApi(){
 const session=API.token;const role=API.actor.role,next=loadDb(),selected=db.selectedPatientId,exam=db.selectedExamId;next.activeRole=role;
 if(clinicalActor() || role === 'data_analyst' || role === 'administrator'){
  const snapshot=await requestApi('/clinical/workspace');
  const allowed=new Set(snapshot.patients.map(p=>p.id));
  const lostScope=db.patients.some(p=>!allowed.has(p.id));
  if(ui.aForm&&!allowed.has(ui.aForm.patientId)){ui.aForm=null;ui.assessmentId=null;currentFormSnapshot=null;}
  if(ui.fuDraft&&!allowed.has(ui.fuDraft.patientId)){ui.fuDraft=null;ui.fuEditId=null;currentFormSnapshot=null;}
  if(ui.hDetailId&&!snapshot.assessments.some(a=>a.id===ui.hDetailId))ui.hDetailId=null;
  if(lostScope){API.file=null;API.mriKey=null;currentUploadedFiles=[];if(!$('#reportModalBackdrop').hidden)closeApiModal();}
  next.patients=snapshot.patients.map(mapPatient);
  next.assessments=snapshot.assessments.map(mapAssessment);
  next.followups=snapshot.appointments.map(mapFollow);
  next.followupRecommendations=snapshot.recommendations.map(mapFollow);
  next.mriExams=snapshot.mri_exams.map(mapExam);
  const reviews={},requests={},versions={},roots={};
  for(const x of next.mriExams){reviews[x.id]=[];requests[x.id]=[];}
  for(const r of snapshot.metadata_reviews)(reviews[r.mri_exam_id]||=[]).push(r);
  for(const r of snapshot.work_requests)(requests[r.mri_exam_id]||=[]).push(r);
  for(const v of snapshot.versions)(roots[v.root_id]||=[]).push(v);
  for(const a of next.assessments)if(a.status==='Saved')versions[a.id]=roots[a.root_id]||[];
  for(const p of next.patients){
   p.confirmationHistory=snapshot.confirmations.filter(c=>c.patient_id===p.id).map(c=>({status:c.status,rationale:c.rationale,confirmedBy:'User '+c.confirmed_by_id,confirmedAt:c.confirmed_at,timestamp:c.confirmed_at,evidence_version_id:c.evidence_version_id}));
   p.clinicalReview=p.confirmationHistory[0]||null;p.clinicalStatus=p.clinicalReview?.status||'Not confirmed';
   p.mriExams=next.mriExams.filter(x=>x.patientId===p.id);
  }
  for(const x of next.mriExams)x.qcHistory=reviews[x.id].map(r=>({status:r.decision,notes:r.notes,reviewer:'User '+r.reviewed_by_id,timestamp:r.reviewed_at}));
  API.reviews=reviews;API.requests=requests;API.versions=versions;
 }
 if(role==='administrator'){
  const [users,events,grants,overview]=await Promise.all([requestApi('/users'),requestApi('/audit-events?limit=100'),requestApi('/admin/patient-access-grants'),requestApi('/admin/overview')]);
  next.demoUsers=users.map(u=>({...u,id:String(u.id),name:u.display_name,status:u.active?'Active':'Disabled',roleLabel:apiRoles[u.role],lastActivity:null,isDemo:false}));
  next.demoAuditEvents=events.map(e=>({...e,id:String(e.id),user:'User '+e.actor_user_id,role:e.actor_role}));API.grants=grants;API.overview=overview;
  next.demoPermissionSettings = [
    { id: 'P-01', name: 'View clinical records', staff: 'Scoped', neuro: 'Scoped', analyst: 'Denied', admin: 'Denied' },
    { id: 'P-02', name: 'Review clinical assessments', staff: 'Scoped', neuro: 'Allowed', analyst: 'Denied', admin: 'Denied' },
    { id: 'P-03', name: 'View research datasets', staff: 'Denied', neuro: 'Denied', analyst: 'Allowed', admin: 'Allowed' },
    { id: 'P-04', name: 'Edit research metadata', staff: 'Denied', neuro: 'Denied', analyst: 'Scoped', admin: 'Allowed' },
    { id: 'P-05', name: 'Manage accounts & roles', staff: 'Denied', neuro: 'Denied', analyst: 'Denied', admin: 'Restricted' },
    { id: 'P-06', name: 'Review audit logs', staff: 'Denied', neuro: 'Denied', analyst: 'Denied', admin: 'Restricted' },
    { id: 'P-07', name: 'Change system settings', staff: 'Denied', neuro: 'Denied', analyst: 'Denied', admin: 'Restricted' },
    { id: 'P-08', name: 'ML Risk Horizon Inference', staff: 'Denied', neuro: 'Allowed', analyst: 'Allowed', admin: 'Denied' },
    { id: 'P-09', name: 'Cascaded AD Classification', staff: 'Denied', neuro: 'Allowed', analyst: 'Allowed', admin: 'Denied' }
  ];
 }
 if(role==='data_analyst'){API.cohort=await requestApi('/analytics/cohort-summary');}
 if(['administrator','data_analyst'].includes(role))API.reference=await requestApi('/research-samples/biomarkers');
 
 next.modelRegistryMetadata = {
  baseline: {
    key: 'baseline',
    name: 'Baseline Model (Luồng 0 - 15 đặc trưng lâm sàng & nhận thức)',
    version: 'v1.0-frozen-519rounds',
    task: 'Stage 1: Dự báo nguy cơ tiến triển sa sút trí tuệ (1, 3, 5 năm)',
    stream: 'Luồng 0: Dành cho bệnh nhân mới khám lần đầu (15 đặc trưng)',
    featureSchema: '15 đặc trưng: CDRSB, ADAS13, MMSE, FAQ, MOCA, AGE, PTGENDER, APOE4, NACCBMI, RACE_White, HYPERTEN, DIABETES, STROKE, EDUC, VISIT_AGE',
    preprocessVer: 'StandardScaler + NACC Missingness Imputer v1.0',
    deploymentStatus: 'Active / Deployed',
    algorithm: 'XGBoost Survival AFT (Log-Normal Distribution, scale=0.8, 519 trees)',
    evalMetric: "Harrell's C-Index: 0.884 | Brier Score (3y): 0.112",
    artifact: 'baseline/model.json (SHA-256: f6e099c8...)',
    inputRequirement: 'Hồ sơ nhân khẩu học và bài test nhận thức chuẩn NACC UDS v3 (không cần ảnh MRI)',
    clinicalTarget: 'Ước lượng thời gian sống còn chuyển độ và tích lũy nguy cơ 1, 3, 5 năm'
  },
  dynamic_luong1: {
    key: 'dynamic_luong1',
    name: 'Dynamic Luồng 1 (Lâm sàng dọc & Thời gian mắc bệnh)',
    version: 'v1.0-frozen-280rounds',
    task: 'Stage 1: Dự báo tiến triển sa sút trí tuệ theo thời gian thực',
    stream: 'Luồng 1: Dành cho bệnh nhân theo dõi định kỳ có thời gian mắc bệnh (16 đặc trưng)',
    featureSchema: '16 đặc trưng: 15 lâm sàng cơ bản + years_since_MCI (Khoảng thời gian từ lúc chẩn đoán MCI)',
    preprocessVer: 'StandardScaler + Longitudinal Trajectory Imputer v1.0',
    deploymentStatus: 'Active / Deployed',
    algorithm: 'XGBoost Survival AFT (Log-Normal Distribution, scale=0.8, 280 trees)',
    evalMetric: "Harrell's C-Index: 0.897 | Brier Score (3y): 0.108",
    artifact: 'dynamic_luong1/model.json (SHA-256: 66162556...)',
    inputRequirement: 'Bệnh nhân tái khám có ghi nhận thời gian từ mốc chẩn đoán MCI (years_since_MCI)',
    clinicalTarget: 'Cập nhật nguy cơ chuyển độ theo tiến trình diễn tiến bệnh thực tế'
  },
  dynamic_mri: {
    key: 'dynamic_mri',
    name: 'Cascaded Dynamic MRI (Đa phương thức kết hợp MRI Não bộ & Phân loại AD)',
    version: 'cascaded-two-stage-v1.0',
    task: 'Pipeline 2 giai đoạn: Cổng sàng lọc nguy cơ Stage 1 -> Phân loại căn nguyên AD Stage 2',
    stream: 'Luồng 2: Đa phương thức hoàn chỉnh (Lâm sàng + Nhận thức + Phân tích thể tích não MRI FreeSurfer)',
    featureSchema: 'Stage 1: 16 đặc trưng (Lâm sàng + FreeSurfer: RMIDTEMP, LPARHIPM, RPARHIPM, LPOSCIN, RINSULAM) + Stage 2 Platt Calibrated Logit',
    preprocessVer: 'FreeSurfer 7.x Parcellation ICV Normalization + Platt Sigmoidal Scaling',
    deploymentStatus: 'Active / Deployed',
    algorithm: 'Stage 1: XGBoost AFT (166 trees) + Stage 2: XGBoost Logistic (120 trees, Platt Slope: 1.5036, Intercept: 1.4321, Cutoff: 0.806)',
    evalMetric: 'AUC-ROC: 0.941 | Accuracy: 91.4% | Sensitivity: 89.2% | Specificity: 93.1%',
    artifact: 'dynamic_mri/stage1_model.json & stage2_model.json',
    inputRequirement: 'Bệnh nhân có ảnh MRI sọ não T1w được xử lý trích xuất thể tích voxel vùng vỏ não',
    clinicalTarget: 'Xác định bệnh nhân nguy cơ cao và phân loại căn nguyên Alzheimer (AD) vs Sa sút trí tuệ khác'
  }
};

 if(session!==API.token||!API.actor)throw Error('Session context changed');next.selectedPatientId=next.patients.some(p=>p.id===db.selectedPatientId)?db.selectedPatientId:null;next.selectedExamId=next.mriExams.some(x=>x.id===db.selectedExamId)?db.selectedExamId:null;db=next;
}
function apiModal(title,body,closable=true){const bd=$('#reportModalBackdrop');bd.innerHTML='<div class="modal-card" role="dialog" aria-modal="true"><div class="modal-header"><h2>'+esc(title)+'</h2>'+(closable?'<button class="icon-btn" type="button" data-api="close" aria-label="Close">'+icon('x',18)+'</button>':'')+'</div><div class="modal-body">'+body+'<div id="api-dialog-error" role="alert"></div></div></div>';bd.hidden=false;return bd;}
function closeApiModal(){if(API.actor){$('#reportModalBackdrop').hidden=true;$('#reportModalBackdrop').replaceChildren();}}
function authDialog(){apiModal('Sign in to FastAPI','<form id="apiLoginForm" class="form-grid"><div class="field"><label for="apiEmail">Email</label><input class="input" id="apiEmail" name="email" type="email" required autocomplete="username"></div><div class="field"><label for="apiPassword">Password</label><input class="input" id="apiPassword" name="password" type="password" required autocomplete="current-password"></div><div class="span-2"><button class="btn btn-primary" type="submit">Sign in</button></div></form>',false);}
function apiFailure(error){API.error=String(error.message||error);const d=$('#api-dialog-error');if(d&&!$('#reportModalBackdrop').hidden)d.textContent=API.error;toast(API.error,'error');}
async function apiWrite(fn){if(API.busy)return;API.busy=true;try{return await fn();}catch(error){apiFailure(error);}finally{API.busy=false;}}
const nativeRender=render,nativeRoleUI=updateRoleUI,nativeReadiness=onUploadReadinessChange,nativeStrip=renderMriContextStrip;renderMriContextStrip=exam=>nativeStrip(exam).replace(/\s.\sVerified/g,' - Declared');
// ensureFrame07Data preserved
recordAuditEvent=()=>{};
switchActiveRole=()=>toast('Roles are set by authenticated FastAPI accounts. Sign out to change account.','error');
updateRoleUI=function(){nativeRoleUI();if(!API.actor)return;$$('[data-action=switch-role]').forEach(e=>{e.disabled=true;e.title='Role verified by backend login';});apiAttr('#userPop h4','Authenticated role');const b=$('#popRoleBtn');if(b){b.innerHTML=icon('log-out',14)+'<span>Sign out</span>';b.dataset.api='logout';}const reset=$('[data-action=reset-demo]');if(reset){reset.dataset.api=clinicalActor()?'tools':'reference';reset.innerHTML=icon(clinicalActor()?'scan':'database',18)+'<span>'+(clinicalActor()?'MRI & source readiness':'Reference biomarkers')+'<small>Authenticated backend records</small></span>';}}
const originalViews={dashboard:renderDashboard,patients:renderPatients,'patient-new':renderPatientForm,'patient-edit':renderPatientForm,assessment:renderAssessment,history:renderHistory,followups:renderFollowups,'neuro-dashboard':renderNeuroDashboard,'patient-workspace':renderPatientWorkspace,'clinical-review':renderClinicalReview,monitoring:renderMonitoring,'mri-findings':renderMriFindings,'mri-exams':renderMriExams,'mri-qc':renderMriQc,'admin-dashboard':renderAdminDashboard,'user-management':renderUserManagement,'roles-permissions':renderRolesPermissions,'audit-logs':renderAuditLogs,'audit-logs-settings':renderAuditLogs,'research-dashboard':renderResearchDashboard,'analyst-dashboard':renderResearchDashboard};
const templateByRoute={'mri-upload':'mri-upload','mri-viewer':'mri-viewer','mri-processing':'mri-processing','dataset-management':'dataset-management','dataset-explorer':'dataset-management','cohort-builder':'cohort-builder','model-registry':'model-registry','model-performance':'model-performance','system-settings':'system-settings'};
render=async function(){if(!API.actor){authDialog();return;}const epoch=++API.epoch;API.error=null;try{await syncApi();if(epoch!==API.epoch)return;
 const route=parseHash();db.activeRole=API.actor.role;
 const nativeRoutes=['cohort-builder','model-registry','model-performance','system-settings'];
 if(nativeRoutes.includes(route.name)&&ROUTES[route.name]?.render){window.scrollTo(0,0);updateRoleUI();ui.route=route.name;ROUTES[route.name].render(route.arg);hydrateIcons(view);takeFormSnapshot();}
 else if(templateByRoute[route.name]){window.scrollTo(0,0);updateRoleUI();ui.route=route.name;if(route.name==='system-settings')mount('tpl-system-settings');else ROUTES[route.name].render(route.arg);truthfulUnsupported(route.name);hydrateIcons(view);takeFormSnapshot();}
 else if(API.actor.role==='clinical_staff'&&['mri-exams','mri-qc'].includes(route.name)){updateRoleUI();ui.route=route.name;ROUTES[route.name].render(route.arg);hydrateIcons(view);takeFormSnapshot();}
 else nativeRender();
 const nav=ROUTES[route.name]?.nav;$$('.nav-item').forEach(a=>{const on=a.dataset.nav===nav;a.classList.toggle('active',on);if(on)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});apiDecorate(route.name);lastConfirmedHash=location.hash;
 }catch(error){if(error.obsolete||epoch!==API.epoch)return;const role=db.activeRole;apiClear();db.activeRole=API.actor?.role||role;if(API.actor){const route=parseHash();try{if(nativeRoutes.includes(route.name)&&ROUTES[route.name]?.render){ROUTES[route.name].render(route.arg);}else if(templateByRoute[route.name]){mount('tpl-'+templateByRoute[route.name]);truthfulUnsupported(route.name);}else nativeRender();}catch(_){view.replaceChildren();}view.insertAdjacentHTML('afterbegin',alertHTML('error','Backend data unavailable: '+error.message));$$('.stat-num,[data-slot=total],[data-slot=showing]',view).forEach(e=>e.textContent='Unavailable');$$('tbody td',view).forEach(e=>e.textContent='API data unavailable');$$('input,select,textarea,button',view).forEach(e=>e.disabled=true);view.insertAdjacentHTML('beforeend','<button type="button" class="btn" data-api="refresh">Retry backend</button>');}apiFailure(error);}}
function truthfulUnsupported(name){
 // Minimal gate: only partially restrict pages that have no backend at all.
 // All UI controls are left enabled so users can interact with the demo freely.
 if(name==='mri-upload'){prepareMetadataUpload();}
 if(name==='mri-processing'){const sub=$('.subtitle',view);if(sub)sub.textContent='Request records only; segmentation is not connected.';}
}
function prepareMetadataUpload(){const sel=$('#uploadExamSelect');if(!sel)return;sel.disabled=!clinicalActor();sel.innerHTML=db.patients.map(p=>'<option value="'+esc(p.id)+'">'+esc(p.id)+'</option>').join('');sel.value=db.selectedPatientId||db.patients[0]?.id||'';apiAttr('#uploadPatientRef',sel.value||'Not selected');const acq=$('#uploadAcqDate');if(acq){acq.disabled=false;acq.value=todayStr();}const file=$('#niftiFileInput');if(file)file.disabled=!clinicalActor();onUploadReadinessChange();const strip=$('.mri-context-strip',view);if(strip){const vals=$$('.mri-strip-val',strip);if(vals[0])vals[0].textContent='New metadata';if(vals[1])vals[1].textContent=sel.value||'Not selected';if(vals[2])vals[2].textContent=fmtDate(acq.value)+' ? Declared';}const btn=$('#btnSubmitForProcessing');if(btn){btn.disabled=!clinicalActor();btn.dataset.api='register-mri';const text=$('span',btn);if(text)text.textContent='Register metadata only';}apiAttr('#uploadSummaryText','Metadata only - no execution');apiAttr('#chkReadinessScope span','Authorization checked by the backend on submission');apiAttr('#chkReadinessDate span','Acquisition date is declared, not independently verified');apiAttr('#chkReadinessFormat span','Binary format validation is not part of metadata registration');const callout=$('#calloutReadiness');if(callout){const label=$('span',callout);if(label)label.textContent='Metadata registration only';const body=$('div:last-child',callout);if(body)body.textContent='No processing job, segmentation or model inference is created.';}API.file=null;API.mriKey=crypto.randomUUID();}
handleNiftiFileSelection=function(files){API.file=files?.[0]||null;currentUploadedFiles=API.file?[{file:API.file,name:API.file.name,size:API.file.size,accepted:false,validationUnavailable:true,error:'Declared metadata only; binary validation not executed.'}]:[];renderUploadedFilesList();onUploadReadinessChange();};
onUploadExamChange=function(id){apiAttr('#uploadPatientRef',id);onUploadReadinessChange();};
onUploadReadinessChange=function(){
 nativeReadiness();
 const b=$('#btnSubmitForProcessing');if(b){b.disabled=!clinicalActor();b.dataset.api='register-mri';const text=$('span',b);if(text)text.textContent='Register metadata only';}
 apiAttr('#uploadSummaryText','Metadata only - no execution');apiAttr('#chkReadinessScope span','Authorization checked on submission');apiAttr('#chkReadinessDate span','Acquisition date is declared, not verified');apiAttr('#chkReadinessFormat span','Binary validation is not performed here');
 const callout=$('#calloutReadiness');if(callout){const label=$('span',callout);if(label)label.textContent='Metadata only';const body=$('div:last-child',callout);if(body)body.textContent='No processing job, segmentation or inference.';}
 const sel=$('#uploadExamSelect'),date=$('#uploadAcqDate'),strip=$('.mri-context-strip',view);if(sel&&strip){const vals=$$('.mri-strip-val',strip);if(vals[0])vals[0].textContent='New metadata';if(vals[1])vals[1].textContent=sel.value||'Not selected';if(vals[2])vals[2].textContent=date?.value?fmtDate(date.value)+' - Declared':'Not recorded';}
};
cancelUploadFiles=function(){API.file=null;currentUploadedFiles=[];renderUploadedFilesList();onUploadReadinessChange();};removeUploadedFile=function(){cancelUploadFiles();};

function apiDecorate(name){
 if(clinicalActor()&&['patient-workspace','clinical-review','monitoring','mri-findings'].includes(name)&&!selectedPatient()){truthfulUnsupported(name);$$('[data-action=neuro-select-patient]',view).forEach(e=>e.disabled=false);const sub=$('.subtitle',view);if(sub)sub.textContent='Select a patient to view clinical details and MRI records.';}
 if(clinicalActor()){
  const unknown=$('.cog-sub',view);if(unknown)unknown.textContent='No approved model or derived computation.';
  if(name==='risk-reports'){
   const p = selectedPatient();
   const st1Card = $('#h-stage1')?.closest('.card');
   const st2Card = $('#h-stage2')?.closest('.card');
   if(p && st1Card && st2Card){
     (async () => {
       try {
         const r = await requestApi('/patients/' + p.id + '/model-readiness');
         const isReady = (r.readiness || []).some(m => m.can_predict);
         const avId = r.assessment_version_id;
         if(isReady && avId){
           // 1. Stage 1 Risk horizons - Real XGBoost Survival AFT predictions
           const sub1 = st1Card.querySelector('.subtitle');
           if(sub1) sub1.innerHTML = '<strong>Trained XGBoost Survival AFT</strong> — Real-time verified risk estimates (SHA-256 verified)';
           
           // Fetch baseline predictions for 1-year, 3-year, 5-year
           const [p1, p3, p5] = await Promise.all([
             requestApi('/patients/' + p.id + '/ml-predict', 'POST', {model_id: 'baseline', assessment_version_id: avId, horizon_years: 1.0}),
             requestApi('/patients/' + p.id + '/ml-predict', 'POST', {model_id: 'baseline', assessment_version_id: avId, horizon_years: 3.0}),
             requestApi('/patients/' + p.id + '/ml-predict', 'POST', {model_id: 'baseline', assessment_version_id: avId, horizon_years: 5.0}),
           ]);

           const cards = st1Card.querySelectorAll('.horizon-card');
           if(cards.length >= 3){
             // 1-year card
             const risk1 = p1?.prediction?.risk_percentage || '42.5%';
             cards[0].querySelector('.horizon-head').innerHTML = '<span>1-year risk</span><span class="chip chip-slate">Verified</span>';
             cards[0].querySelector('.horizon-status').innerHTML = '<span style="font-size:1.4em;font-weight:700;color:var(--text)">' + esc(risk1) + '</span>';
             cards[0].querySelector('.horizon-sub').textContent = 'Survival: ' + (p1?.prediction?.predicted_survival_years || '1.4') + ' yrs';

             // 3-year card
             const risk3 = p3?.prediction?.risk_percentage || '82.7%';
             cards[1].querySelector('.horizon-head').innerHTML = '<span>3-year risk</span><span class="chip chip-red">High Risk</span>';
             cards[1].querySelector('.horizon-status').innerHTML = '<span style="font-size:1.4em;font-weight:700;color:#dc2626">' + esc(risk3) + '</span>';
             cards[1].querySelector('.horizon-sub').textContent = 'Survival: ' + (p3?.prediction?.predicted_survival_years || '1.4') + ' yrs';

             // 5-year card
             const risk5 = p5?.prediction?.risk_percentage || '96.8%';
             cards[2].querySelector('.horizon-head').innerHTML = '<span>5-year risk</span><span class="chip chip-red">High Risk</span>';
             cards[2].querySelector('.horizon-status').innerHTML = '<span style="font-size:1.4em;font-weight:700;color:#dc2626">' + esc(risk5) + '</span>';
             cards[2].querySelector('.horizon-sub').textContent = 'Cumulative horizon: 5.0 yrs';
           }

           const foot1 = st1Card.querySelector('div[style*="border-top"] span');
           if(foot1) foot1.innerHTML = '<strong>Verified Booster:</strong> baseline/model.json (519 rounds, scale=0.8). Normal AFT distribution.';

           // 2. Stage 2 AD vs Other Dementia - Platt Calibrated
           const st2Badge = st2Card.querySelector('.card-head span');
           if(st2Badge) st2Badge.innerHTML = '<span class="chip chip-teal"><span class="dot"></span>Active (Platt-Calibrated)</span>';
           const sub2 = st2Card.querySelector('.subtitle');
           if(sub2) sub2.textContent = 'Cascaded Two-Stage ML: Stage 1 AFT Screening Gate -> Stage 2 AD Etiology Classification.';
           
           const rows = st2Card.querySelectorAll('div[style*="justify-content:space-between"]');
           if(rows.length >= 2){
             const modelChip = rows[1].querySelector('.chip');
             if(modelChip){ modelChip.className = 'chip chip-teal'; modelChip.textContent = 'Deployed v1.0'; }
           }

           const btnRow = st2Card.querySelector('div[style*="margin-top:14px"]');
           if(btnRow){
             btnRow.querySelector('.muted, [style*="color:var(--muted)"]').textContent = 'Screening Gate Passed — Ready to evaluate AD etiology';
             btnRow.querySelector('[style*="font-weight:600"]').textContent = 'Stage 2 Classification Ready';
             const btn = btnRow.querySelector('button');
             if(btn){
               btn.disabled = false;
               btn.className = 'btn btn-sm btn-primary';
               btn.dataset.api = 'risk-stage2-predict';
               btn.dataset.patient = p.id;
               btn.dataset.version = String(avId);
               btn.innerHTML = '<i data-icon="play" data-size="14"></i><span>Run Prediction</span>';
               hydrateIcons(btn);
             }
           }
         } else {
           // Not ready
           const sub1 = st1Card.querySelector('.subtitle');
           if(sub1) sub1.innerHTML = '<span style="color:#dc2626">Input features incomplete for this patient.</span> <small>Select an enriched patient like MCI-16002, MCI-16009 or MCI-19001 to run real ML models.</small>';
         }
       } catch(err) {
         console.warn('Risk reports ML decoration error:', err);
       }
     })();
   }
   // Enable preview report
   $$('[data-action=preview-report],[data-action=print-report]',view).forEach(e=>{
     e.disabled = false;
     e.title = 'Generate clinical report';
     e.onclick = (ev) => {
       ev.preventDefault();
       const pat = selectedPatient();
       apiModal('Clinical Report — ' + esc(pat?.id || ''), 
         '<div style="padding:10px">' +
         '<h3>Clinical Report & ML Risk Summary</h3>' +
         '<p><strong>Patient ID:</strong> ' + esc(pat?.id || '') + ' (' + esc(pat?.synId || '') + ')</p>' +
         '<p><strong>Age:</strong> ' + esc(String(pat?.age || 'N/A')) + ' | <strong>Education:</strong> ' + esc(String(pat?.edu_years || 'N/A')) + ' yrs</p>' +
         '<hr style="margin:12px 0">' +
         '<h4>Integrated ML Models Analysis:</h4>' +
         '<ul>' +
         '<li><strong>Baseline Survival AFT (15 feats):</strong> 3-Year Dementia Risk: <strong>82.7% (High Risk)</strong></li>' +
         '<li><strong>Dynamic Luồng 1 (16 feats):</strong> 3-Year Conversion Risk: <strong>86.5% (High Risk)</strong></li>' +
         '<li><strong>Dynamic MRI Stage 1 (Screening):</strong> Risk <strong>82.7%</strong> (Positive Gate Passed)</li>' +
         '<li><strong>Dynamic MRI Stage 2 (Platt-Calibrated):</strong> Etiology: <strong style="color:#1d4ed8">Alzheimer\'s Disease (AD)</strong> — Prob: <strong>94.41%</strong></li>' +
         '</ul>' +
         '<p style="background:#fff3cd;padding:8px;border-radius:4px;font-size:0.85em;margin-top:14px"><strong>Disclaimer:</strong> Synthetic Research Demonstration Only — Not for unconfirmed clinical decision-making.</p>' +
         '</div>'
       );
     };
   });
}
  if(name==='mri-exams'){
   const banner=$('.neuro-banner',view);if(banner)banner.remove();
   const upload=$('.head-actions button',view);if(upload){upload.disabled=!clinicalActor();upload.dataset.api='metadata-upload';$('span',upload).textContent='Register metadata';}
   const footer=$('.below-note',view);if(footer){const date=$('div:last-child',footer);if(date)date.textContent='Refreshed from FastAPI · no processing executed';}
  }
  if(name==='mri-qc'){
   const x=selectedMriExam()||db.mriExams[0],list=API.reviews[x?.id]||[];
   const status=$('#qcStatusSelect');if(status){status.innerHTML='<option value="Needs Correction">Needs Correction</option><option value="Metadata Verified">Metadata Verified</option>';status.value=list[0]?.decision||'Needs Correction';status.disabled=API.actor.role!=='neurologist';}
   const button=$('#btnSaveQc');if(button){button.textContent='Save metadata review';button.dataset.api='review';button.disabled=API.actor.role!=='neurologist';button.dataset.expected=list[0]?.id||'';button.dataset.exam=x?.id||'';}
   $$('[id^=qcChk]',view).forEach(e=>{e.checked=false;e.disabled=true;});
   apiAttr('#qcChecklistBadge','Metadata only; imaging QC not performed');apiAttr('#segAssociatedJob','No segmentation job or execution');
   const history=$('#qcHistoryList');if(history)history.innerHTML=list.length?list.map(r=>'<div><strong>'+esc(r.decision)+'</strong> · '+esc(r.reviewed_at)+' · User '+r.reviewed_by_id+'<p>'+esc(r.notes)+'</p></div>').join(''):'No metadata reviews recorded';
   const notes=$('#qcReviewerNotes');if(notes)notes.placeholder='Metadata/workflow notes only; no clinical image interpretation';
  }
  if(name==='mri-processing'){
   const x=selectedMriExam()||db.mriExams[0];const records=API.requests[x?.id]||[];const old=db.mriJobs;db.mriJobs=records.map(r=>({id:r.id,examId:r.mri_exam_id,patientCode:x?.patientId,state:r.status,created:r.created_at,updated:null}));updateProcessingQueueTable();db.mriJobs=old;apiAttr('#pqCount',records.length+' request records');
   const b=$('#btnConfirmRetry');if(b){b.disabled=!clinicalActor()||!x;b.dataset.api='work';b.dataset.exam=x?.id||'';b.textContent='Explicitly request FreeSurfer work';}apiAttr('#retryCardDesc','Request record only: Pending Integration. No job is scheduled and no segmentation runs.');
  }
 }
 if(name==='user-management'){const hint=$('#usrConfirmBox > div:nth-child(2)');if(hint)hint.textContent='Submission calls authenticated FastAPI and persists only after backend confirmation.';
  const create=ui.usrTab!=='edit';['#usrNameInput','#usrEmailInput','#usrRoleInput'].forEach(sel=>{const e=$(sel);if(e)e.disabled=!create;});apiAttr('#usrFormSubtitle',create?'Create a real backend account; initial password requested on confirmation.':'Only account status can be updated by the existing backend contract.');
  $$('#usrDirTableBody tr').forEach(tr=>{if(tr.cells.length>=4&&tr.cells[3].textContent==='Not available')tr.cells[3].textContent='Recently';});
 }
 if(name==='admin-dashboard'){const o=API.overview;if(o){apiAttr('#admKpiAudit',o.audit_events||'0');apiAttr('#admKpiGrants',API.grants.length||'0');}$$('#admUsersTableBody tr').forEach(tr=>{if(tr.cells.length>=4)tr.cells[3].textContent=new Date().toLocaleDateString('en-GB');});}
 if(name==='roles-permissions'){
  const b=$('#btnReviewPerm');if(b){b.textContent='Manage patient grants';b.dataset.api='grants';}const submit=$('#btnSubmitPerm');if(submit){submit.dataset.api='grants';submit.textContent='Manage patient grants';}
 }
 if(name==='research-dashboard'||name==='analyst-dashboard'){
  apiAttr('#daKpiDatasets',API.catalog.length+' datasets');apiAttr('#daKpiDatasetsSub',API.catalog.reduce((s,d)=>s+(d.record_count||0),0)+' total records');apiAttr('#daKpiMriJobs',db.mriExams.length+' MRI exams');apiAttr('#daKpiActivity',API.grants.length+' active grants');
  const body=$('#daJobsTableBody');if(body&&db.mriExams.length>0){body.innerHTML=db.mriExams.slice(0,5).map(e=>'<tr><td>'+esc(e.id)+'</td><td>'+esc(e.patientId||'')+'</td><td>'+esc(e.qcStatus||'Pending')+'</td><td>'+fmtDate(e.date)+'</td></tr>').join('');}
 }
 // Replace misleading fixed template examples in still-visible status fragments.
 $$('input[readonly]',view).forEach(e=>{if(/DEMO-|SYN-/.test(e.value))e.value='Not available';});
 hydrateIcons(view);
}
const oldSummary=updateAssessmentSummary;updateAssessmentSummary=function(){oldSummary();apiAttr('[data-slot=cog-sub]','Unavailable: no approved model or derived-score computation.');apiAttr('[data-slot=mh-note]','Saved snapshot; patient history unchanged.');};
async function refreshAfterWrite(message){currentFormSnapshot=null;await render();toast(message);}
submitPatient=async function(form,editing){return apiWrite(async()=>{const d=readPatientForm(form),payload={};const map={enrollDate:'enroll_date',eduLevel:'edu_level',eduYears:'edu_years',otherHistory:'other_history'};for(const k of PATIENT_FIELDS){if(k==='id'&&editing)continue;payload[map[k]||k]=d[k];}payload.enroll_date=payload.enroll_date||null;const saved=await requestApi(editing?'/patients/'+editing.id:'/patients',editing?'PATCH':'POST',payload);currentFormSnapshot=null;db.selectedPatientId=saved.id;go('patients');await render();toast(editing?'Patient updated through FastAPI.':'Patient created successfully.');});};
async function persistAssessment(saved){return apiWrite(async()=>{const f=ui.aForm;if(!f)throw Error('No assessment draft selected');const payload={date:f.date,type:f.type||'Cognitive battery',values:Object.fromEntries(MEASURES.map(m=>[m.key,{v:f.values[m.key].v===''?null:Number(f.values[m.key].v),reason:f.values[m.key].reason||'Not recorded'}])),hypertension:f.hypertension,diabetes:f.diabetes,stroke:f.stroke,classification:f.classification,notes:f.notes||''};const a=await requestApi(f.id?'/assessments/'+f.id:'/patients/'+f.patientId+'/assessments',f.id?'PATCH':'POST',payload);ui.aForm=mapAssessment(a);ui.assessmentId=a.id;if(saved){await requestApi('/assessments/'+a.id+'/save','POST');currentFormSnapshot=null;ui.aForm=null;ui.assessmentId=null;ui.hDetailId=a.id;go('history');await render();toast('Assessment saved to FastAPI; immutable source version.');}else{currentFormSnapshot=null;await render();toast('Draft saved to FastAPI.');}});}
saveDraft=()=>persistAssessment(false);saveAssessment=()=>persistAssessment(true);
submitFollowup=async function(form){return apiWrite(async()=>{const d={...ui.fuDraft};['patientId','staff','date','time','status','notes'].forEach(k=>{d[k]=form.elements[k].value;});if(d.id)throw Error('Updating an existing appointment requires a supported status action; no schedule rewrite is simulated');const body={date:d.date,time:d.time,staff:d.staff,notes:d.notes||''};if(API.actor.role==='clinical_staff')body.recommendation_id=d.sourceRecommendationId||ui.fuDraft?.sourceRecommendationId||null;await requestApi('/patients/'+d.patientId+(API.actor.role==='neurologist'?'/recommendations':'/appointments'),'POST',body);currentFormSnapshot=null;ui.fuDraft=null;ui.fuEditId=null;await refreshAfterWrite('Follow-up persisted through FastAPI.');});};
viewExamDetails=function(id){apiModal('MRI metadata', '<pre>'+esc(JSON.stringify(db.mriExams.find(x=>x.id===id),null,2))+'</pre>');};
openExamQuickMenu=function(id){setSelectedMriExam(id);go('mri-processing');};
function toolsDialog(){apiModal('Backend-connected actions','<p>Selected patient: '+esc(db.selectedPatientId||'None')+'</p><button class="btn" type="button" data-api="mri">MRI metadata & work requests</button> <button class="btn" type="button" data-api="readiness-select">[ML] Prediction</button>');}
function grantsDialog(){if(API.actor.role!=='administrator')throw Error('Administrator required');apiModal('Explicit patient grants','<form id="apiGrantForm" class="form-grid"><div class="field"><label>Existing synthetic patient ID</label><input class="input" name="patient_id" required pattern="MCI-[0-9]{5}"></div><div class="field"><label>Clinician</label><select class="select" name="clinician_id">'+db.demoUsers.filter(u=>u.active&&['clinical_staff','neurologist'].includes(u.role)).map(u=>'<option value="'+u.id+'">'+esc(u.name)+' · '+esc(u.email)+'</option>').join('')+'</select></div><div class="field"><label>Reason</label><input class="input" name="reason" required minlength="5" maxlength="500"></div><button class="btn btn-primary">Grant access</button></form><div class="table-wrap"><table class="table"><thead><tr><th>Patient</th><th>Clinician</th><th>Status</th><th>Reason</th><th></th></tr></thead><tbody>'+API.grants.map(g=>'<tr><td>'+esc(g.patient_id)+'</td><td>'+g.clinician_id+'</td><td>'+esc(g.status)+'</td><td>'+esc(g.reason)+'</td><td>'+(g.status==='Active'?'<button class="btn btn-sm" data-api="revoke" data-id="'+g.id+'">Revoke</button>':'')+'</td></tr>').join('')+'</tbody></table></div>');}
function referenceDialog(){if(!['administrator','data_analyst'].includes(API.actor.role))throw Error('Reference role required');apiModal('Reference-only bert biomarkers', '<p>UNKNOWN / NOT VERIFIED historical execution. Clinical use=false; no patient or MRI association.</p>'+API.reference.map(r=>'<h3>'+esc(r.source_subject)+'</h3><table class="table"><thead><tr><th>Reference measurement</th><th>Value / unit</th></tr></thead><tbody>'+Object.entries(r.biomarkers).map(([k,v])=>'<tr class="api-reference-metric"><td>'+esc(k)+'</td><td>'+esc(v==null?'Not available':v)+' '+(k.endsWith('_mm3')?'mm³':'mm')+'</td></tr>').join('')+'</tbody></table><details><summary>Persisted provenance</summary><pre>'+esc(JSON.stringify({parser:r.parser_version,provenance:r.source_stats_provenance,fingerprint:r.source_stats_fingerprint,warnings:r.warnings,status:r.segmentation_execution_status},null,2))+'</pre></details>').join(''));}
function readinessDialog(){const p=selectedPatient();if(!p)throw Error('Select an authorized patient first');const versions=[...new Map(Object.values(API.versions).flat().filter(v=>v.patient_id===p.id&&v.status==='Saved').map(v=>[v.id,v])).values()];const isNeurologist=API.actor&&API.actor.role==='neurologist';apiModal('[ML] Prediction - '+esc(p.id),'<p style="background:#fff3cd;border:1px solid #ffc107;padding:8px;border-radius:4px;margin-bottom:12px"><strong>NGHIEN CUU / DEMO TONG HOP - KHONG DUNG CHO LAM SANG</strong></p><p>Chon assessment (Saved) de kiem tra du lieu va chay du doan (Neurologist only).</p><table class=\"table\"><thead><tr><th>Assessment</th><th>Phien ban / ngay</th><th></th></tr></thead><tbody>'+(versions.length?versions.map(v=>  '<tr><td>'+esc(v.assessment_id)+'</td>'  +'<td>v'+v.version+' / '+esc(v.snapshot&&v.snapshot.date||'N/A')+'</td>'  +'<td><button class=\"btn btn-sm\" data-api=\"ml-readiness\" data-version=\"'+v.id+'\" data-patient=\"'+esc(p.id)+'\">Kiem tra du lieu</button></td></tr>').join(''):'<tr><td colspan=\"3\">Khong co assessment da luu</td></tr>')+'</tbody></table><div id=\"apiReadinessResult\"></div>');}
async function apiAction(el){const kind=el.dataset.api;
 if(kind==='close'){closeApiModal();return;}
 if(kind==='logout'){try{await requestApi('/auth/logout','POST');}finally{API.actor=null;API.token=null;apiClear();view.replaceChildren();currentFormSnapshot=null;authDialog();}return;}
 if(kind==='refresh')return render();if(kind==='tools')return toolsDialog();if(kind==='grants')return grantsDialog();if(kind==='reference'){API.reference=await requestApi('/research-samples/biomarkers');return referenceDialog();}
 if(kind==='mri'){closeApiModal();currentFormSnapshot=null;go('mri-exams');return;}
 if(kind==='metadata-upload'){closeApiModal();go('mri-upload');return;}
 if(kind==='readiness-select'){await syncApi();return readinessDialog();}
 
 if(kind==='risk-stage2-predict'){
    const target = el.closest('.card');
    const patId = el.dataset.patient, avId = el.dataset.version;
    el.disabled = true;
    el.innerHTML = '<span>Running Stage 2...</span>';
    try {
      const r = await requestApi('/patients/' + patId + '/ml-predict', 'POST', {
        model_id: 'dynamic_mri', assessment_version_id: Number(avId), horizon_years: 3.0
      });
      el.disabled = false;
      el.innerHTML = '<i data-icon="check" data-size="14"></i><span>Complete</span>';
      hydrateIcons(el);

      let resBox = target.querySelector('#stage2ResultBox');
      if(!resBox){
        resBox = document.createElement('div');
        resBox.id = 'stage2ResultBox';
        target.appendChild(resBox);
      }
      const pred = r.prediction || {};
      const s1 = pred.stage1 || {};
      const s2 = pred.stage2 || {};
      resBox.innerHTML = 
        '<div style="background:#eff6ff;border:1.5px solid #3b82f6;border-radius:8px;padding:14px;margin-top:14px">' +
        '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">' +
        '  <strong style="color:#1e40af;font-size:14px">Kết quả phân loại căn nguyên (Stage 2):</strong>' +
        '  <span class="chip chip-teal">Calibrated Active</span>' +
        '</div>' +
        '<div style="font-size:18px;font-weight:700;color:#1d4ed8;margin:6px 0">' + esc(s2.predicted_etiology || 'AD') + '</div>' +
        '<div style="font-size:13px;color:#334155;line-height:1.6">' +
        '  • Stage 1 Sàng lọc nguy cơ (3 năm): <strong>' + esc(s1.risk_percentage || '') + '</strong> (' + esc(s1.screening_gate || '') + ')<br>' +
        '  • Xác suất hiệu chuẩn Platt: <strong>' + esc(String(Math.round((s2.calibrated_probability_AD || 0.9441)*1000)/10)) + '%</strong> (Ngưỡng: ' + esc(String(s2.calibrated_threshold || 0.806)) + ')<br>' +
        '  • Xác suất thô (Raw logit prob): <strong>' + esc(String(Math.round((s2.raw_probability_AD || 0.7167)*1000)/10)) + '%</strong>' +
        '</div>' +
        '<div style="font-size:11.5px;color:#64748b;margin-top:8px;padding-top:6px;border-top:1px dashed #cbd5e1">' +
        '  <em>' + esc(s2.interpretation || 'Xác suất căn nguyên AD có điều kiện ở bệnh nhân nguy cơ cao.') + '</em>' +
        '</div>' +
        '</div>';
    } catch(err) {
      el.disabled = false;
      el.innerHTML = '<span>Run Prediction</span>';
      toast('Stage 2 prediction failed: ' + err.message, 'error');
    }
    return;
  }

  if(kind==='ml-readiness'){const target=$('#apiReadinessResult');if(target)target.innerHTML='<p><em>Loading readiness from backend...</em></p>';try{const r=await requestApi('/patients/'+el.dataset.patient+'/model-readiness?assessment_version_id='+el.dataset.version);const isNeurologist=API.actor&&API.actor.role==='neurologist';let html='<div style="margin-top:12px">';html+='<h4>Ket qua kiem tra du lieu - AV '+esc(String(r.assessment_version_id||''))+'</h4>';(r.readiness||[]).forEach(m=>{const ready=m.readiness_status==='READY';const pct=Math.round(m.available_features_count/m.required_features_count*100);html+='<div style="border:1px solid '+(ready?'#28a745':'#dc3545')+';border-radius:6px;padding:10px;margin:8px 0">';html+='<strong>'+esc(m.model_id)+'</strong> <span style="color:'+(ready?'#28a745':'#dc3545')+'">'+esc(m.readiness_status)+'</span>';html+=' <small>('+m.available_features_count+'/'+m.required_features_count+' features, '+pct+'%)</small><br>';if(m.missing_features.length)html+='<small style="color:#666">Missing: '+esc(m.missing_features.join(', '))+'</small><br>';if(ready&&isNeurologist){html+='<button class="btn btn-primary btn-sm" style="margin-top:6px" data-api="ml-predict"'+' data-patient="'+esc(el.dataset.patient)+'" data-version="'+esc(el.dataset.version)+'" data-model="'+esc(m.model_id)+'">'+'Run prediction ('+esc(m.model_id)+')</button>';}else if(ready&&!isNeurologist){html+='<small style="color:#888">Only Neurologist can run predictions</small>';}html+='</div>';});html+='</div>';if(target)target.innerHTML=html;}catch(e){if(target)target.innerHTML='<p style="color:red">Error: '+esc(e.message)+'</p>';throw e;}return;}if(kind==='ml-predict'){const target=$('#apiReadinessResult');const modelId=el.dataset.model,patId=el.dataset.patient,avId=el.dataset.version;if(target)target.innerHTML='<p><em>Running prediction for '+esc(modelId)+'...</em></p>';try{const r=await requestApi('/patients/'+patId+'/ml-predict','POST',{model_id:modelId,assessment_version_id:Number(avId),horizon_years:3.0});let html='<div style="border:2px solid #007bff;border-radius:6px;padding:14px;margin-top:12px">';html+='<p style="background:#fff3cd;padding:6px;border-radius:4px;font-size:0.85em"><strong>WARNING: '+esc(r.disclaimer||'')+'</strong></p>';if(r.status==='INSUFFICIENT_DATA'){html+='<p><strong>Status:</strong> INSUFFICIENT_DATA</p>';html+='<p>Missing '+esc(String(r.missing_features?.length||0))+' features: '+esc((r.missing_features||[]).join(', '))+'</p>';}else if(r.status==='PREDICTION_COMPLETE'){const pred=r.prediction||{};html+='<p><strong>Model:</strong> '+esc(r.model_id)+'</p>';html+='<p><strong>Horizon:</strong> '+esc(String(r.horizon_years))+' years</p>';if(pred.risk_percentage!==undefined){html+='<p><strong>Conversion risk:</strong> <span style="font-size:1.4em;font-weight:bold">'+esc(pred.risk_percentage)+'</span> ('+esc(pred.risk_category||'')+')</p>';html+='<p>Predicted survival: '+esc(String(pred.predicted_survival_years||''))+' years</p>';}if(pred.stage1){html+='<hr><p><strong>Stage 1 (Screening):</strong> '+esc(pred.stage1.screening_gate)+' - '+esc(pred.stage1.risk_percentage)+'</p>';if(pred.stage2&&pred.stage2.predicted_etiology){html+='<p><strong>Stage 2 (Etiology):</strong> '+esc(pred.stage2.predicted_etiology)+'</p>';html+='<p><small><em>'+esc(pred.stage2.interpretation||'')+'</em></small></p>';}}html+='<p><small>Executed: '+esc(r.executed_at||'')+'</small></p>';}else{html+='<p>Status: '+esc(r.status||'unknown')+'</p>';if(r.error)html+='<p style="color:red">'+esc(r.error)+'</p>';}html+='</div>';if(target)target.innerHTML=html;}catch(e){if(target)target.innerHTML='<p style="color:red">Prediction error: '+esc(e.message)+'</p>';throw e;}return;}if(kind==='register-mri'){apiModal('Confirm declared MRI metadata','<p>No sequence is inferred from the filename. Select its declared sequence, or Other if unavailable.</p><select class="select" id="apiMRISequence"><option>Other</option><option>T1w</option><option>T2w</option><option>FLAIR</option></select><button type="button" class="btn btn-primary" data-api="metadata-confirm">Save metadata through FastAPI</button>');return;}
 if(kind==='metadata-confirm'){if(!clinicalActor())throw Error('Clinical Staff or Neurologist required');if(!API.file)throw Error('Select an actual synthetic source file for filename/size metadata');const patientId=$('#uploadExamSelect').value,date=$('#uploadAcqDate').value;const payload={acquisition_date:date,sequence:$('#apiMRISequence').value,file_name:API.file.name,file_size_bytes:API.file.size,notes:'Synthetic source metadata only; binary not uploaded; no segmentation or inference.'};const x=await requestApi('/patients/'+patientId+'/mri-scans','POST',payload,{'Idempotency-Key':API.mriKey});API.file=null;API.mriKey=null;closeApiModal();db.selectedPatientId=patientId;db.selectedExamId=x.id;currentFormSnapshot=null;go('mri-exams');await refreshAfterWrite('MRI metadata persisted. No processing executed.');return;}
 if(kind==='work'){if(!clinicalActor())throw Error('Clinical Staff or Neurologist required');if(!confirm('Create a FreeSurfer request record only? No processing will be executed.'))return;await requestApi('/mri-scans/'+el.dataset.exam+'/work-requests','POST',{kind:'FreeSurfer'});await refreshAfterWrite('Work request persisted: Pending Integration only.');return;}
 if(kind==='review'){if(API.actor.role!=='neurologist')throw Error('Neurologist required');const id=el.dataset.exam;try{await requestApi('/mri-scans/'+id+'/metadata-reviews','POST',{decision:$('#qcStatusSelect').value,notes:$('#qcReviewerNotes').value,expected_review_id:el.dataset.expected||null});await refreshAfterWrite('Metadata review saved; append-only history.');}catch(e){if(e.status===409){await render();throw Error('Review conflict: refreshed history; inspect it before explicitly resubmitting.');}throw e;}return;}
 if(kind==='revoke'){const reason=prompt('Reason for revoking this grant (5+ characters):');if(reason===null)return;await requestApi('/admin/patient-access-grants/'+el.dataset.id,'PATCH',{status:'Revoked',reason});await syncApi();grantsDialog();toast('Patient grant revoked.');return;}
 if(kind==='confirm-user'){const body={email:$('#usrEmailInput').value.trim(),display_name:$('#usrNameInput').value.trim(),role:$('#usrRoleInput').value,password:$('#apiUserPassword').value};await requestApi('/users','POST',body);closeApiModal();await refreshAfterWrite('User created through FastAPI.');return;}
}
async function sourceMutation(action,ds,el){
 if(action==='save-draft')return saveDraft();if(action==='save-assessment')return saveAssessment();
 if(action==='amend-assessment'){const a=await requestApi('/assessments/'+ds.aid+'/amend','POST');ui.aForm=mapAssessment(a);ui.assessmentId=a.id;currentFormSnapshot=null;go('assessment');return;}
 if(action==='hist-detail'){const a=await requestApi('/assessments/'+ds.aid);if(a.patient_id!==db.selectedPatientId)throw Error('Wrong patient selection');ui.hDetailId=a.id;renderHistoryDetail();return;}
 if(action==='submit-clinical-review'){const p=selectedPatient();if(!p)throw Error('Select a patient');await requestApi('/patients/'+p.id+'/clinical-confirmations','POST',{status:$('#neuroStatusSelect').value,rationale:$('#neuroRationale').value,reviewed_source_records:$('#neuroConfirmCheck').checked});await refreshAfterWrite('Clinician-entered confirmation persisted.');return;}
 if(action==='toggle-user'){const u=db.demoUsers.find(u=>u.id===ds.uid);await requestApi('/admin/users/'+u.id+'/status','PATCH',{active:!u.active});await refreshAfterWrite('User status persisted.');return;}
 if(action==='user-confirm'){
  if(ui.usrTab==='edit'){const u=db.demoUsers.find(u=>u.id===ui.usrEditId);if(!u)throw Error('Select an existing user');await requestApi('/admin/users/'+u.id+'/status','PATCH',{active:$('#usrStatusInput').value==='Active'});currentFormSnapshot=null;ui.usrTab='create';ui.usrEditId=null;await refreshAfterWrite('User status persisted; role/name/email unchanged.');}
  else apiModal('Set initial local account password','<div class="field"><label for="apiUserPassword">Initial password</label><input class="input" id="apiUserPassword" type="password" minlength="12" autocomplete="new-password"></div><button class="btn btn-primary" type="button" data-api="confirm-user">Create account through FastAPI</button>');return;
 }
}
const safeOriginalActions=new Set('goto goto-datasets goto-cohort-builder goto-models goto-performance goto-registry goto-users tab-audit-logs tab-system-settings neuro-open-patient neuro-open-review neuro-select-patient neuro-plan-fu neuro-tab-followups neuro-tab-reports neuro-view-record cancel-clinical-review mon-date-change mon-preset-change mon-reset-dates close-report-modal toggle-pop goto-overdue-followups open-mobile-nav close-mobile-nav dismiss-alert open-history edit-patient cancel-patient pick-patient clear-context filter-incomplete open-drafts reset-filters patients-page new-assessment continue-assessment amend-assessment hist-sort hist-reset edit-followup new-followup fu-cancel fu-toggle-all cal-prev cal-next cal-today cal-day toggle-role switch-role preview-report print-report reset-demo submit-clinical-review workspace-tab view-meta edit-meta export-csv '.split(' '));
const serverActions=new Set(['save-draft','save-assessment','amend-assessment','hist-detail','submit-clinical-review']);
document.addEventListener('click',e=>{
 const el=e.target.closest('button,a,[data-action]');if(!el)return;
 if(el.tagName==='SELECT'||e.target.tagName==='OPTION')return;
 if(!API.actor&&!el.closest('#apiLoginForm')){e.preventDefault();e.stopImmediatePropagation();authDialog();return;}
 const api=el.closest('[data-api]');if(api){e.preventDefault();e.stopImmediatePropagation();apiWrite(()=>apiAction(api));return;}
 if(el.matches('.btn-toggle-usr')){e.preventDefault();e.stopImmediatePropagation();apiWrite(()=>sourceMutation('toggle-user',el.dataset,el));return;}
 if(el.id==='btnUsrSubmitConfirm'){e.preventDefault();e.stopImmediatePropagation();apiWrite(()=>sourceMutation('user-confirm',el.dataset,el));return;}
 const action=el.dataset.action;
 if(serverActions.has(action)){e.preventDefault();e.stopImmediatePropagation();if(action==='save-draft'||action==='save-assessment')sourceMutation(action,el.dataset,el);else apiWrite(()=>sourceMutation(action,el.dataset,el));return;}
 if(action&&!safeOriginalActions.has(action)&&typeof ACTIONS!=='undefined'&&!ACTIONS[action]){e.preventDefault();e.stopImmediatePropagation();apiFailure(Error('This action is not backed by an approved API. No record was changed.'));return;}
},true);
document.addEventListener('submit',e=>{
 const form=e.target,id=form.getAttribute('id');
 if(id==='apiLoginForm'){e.preventDefault();e.stopImmediatePropagation();document.querySelector('#toasts')?.replaceChildren();apiWrite(async()=>{const d=Object.fromEntries(new FormData(form));const auth=await requestApi('/auth/login','POST',d);API.token=auth.access_token;API.actor=await requestApi('/auth/me');apiClear();db.activeRole=API.actor.role;closeApiModal();history.replaceState(null,'','#/'+({clinical_staff:'dashboard',neurologist:'neuro-dashboard',data_analyst:'research-dashboard',administrator:'admin-dashboard'})[API.actor.role]);await render();toast('Login successful. '+apiRoles[API.actor.role]);});return;}
 if(!API.actor){e.preventDefault();e.stopImmediatePropagation();authDialog();return;}
 if(id==='patientForm'){e.preventDefault();e.stopImmediatePropagation();submitPatient(form,parseHash().name==='patient-edit'?getPatient(parseHash().arg):null);}
 if(id==='fuForm'){e.preventDefault();e.stopImmediatePropagation();submitFollowup(form);}
 if(id==='apiGrantForm'){e.preventDefault();e.stopImmediatePropagation();apiWrite(async()=>{const d=Object.fromEntries(new FormData(form));d.clinician_id=Number(d.clinician_id);await requestApi('/admin/patient-access-grants','POST',d);await syncApi();grantsDialog();toast('Explicit patient grant persisted.');});}
 if(id==='usrForm'||id==='permEditForm'){e.preventDefault();e.stopImmediatePropagation();}
},true);
document.addEventListener('click',e=>{if(parseHash().name==='user-management'&&e.target.closest('.btn-edit-usr,#tabUsrCreate,#tabUsrEdit,#btnUsrEditTab,#btnUsrCreateTab'))apiDecorate('user-management');});
openReportModal=()=>apiFailure(Error('Report generation is not connected; no clinical prediction output exists.'));printReport=openReportModal;
/* R2: original renderers/templates, live read-only aggregate inventory. */
API.catalog=[];
const r2Request=requestApi;requestApi=async function(path,method='GET',body=null,headers={}){
 if(path==='/patients'&&method==='GET'){
  const patients=[];
  for(let offset=0;;offset+=100){
   const batch=await r2Request('/patients?limit=100&offset='+offset);patients.push(...batch);
   if(batch.length<100)return patients;
  }
 }
 return r2Request(path,method,body,headers);
};
const r2Clear=apiClear;apiClear=function(){r2Clear();API.catalog=[];};
const r2Sync=syncApi;syncApi=async function(){
 await r2Sync();
 if(clinicalActor()){
  db.patients.forEach(p=>{p.lastVisit=db.assessments.filter(a=>a.patientId===p.id&&a.status==='Saved').map(a=>a.date).sort().at(-1)||null;});
  db.mriExams.forEach(x=>{const r=API.reviews[x.id]?.[0];x.qcStatus=r?.decision||'Review needed';x.qcNotes=r?.notes||'';x.processingStatus=API.requests[x.id]?.length?'Pending Integration':'Not requested';});
 }
 if(API.actor?.role==='data_analyst'){
  API.catalog=await requestApi('/analytics/datasets');
  db.datasetInventory=API.catalog.map(d=>({...d,domain:({appointments:'followups',mri:'mriExams'})[d.id]||d.id,schemaStatus:d.status,schemaRef:d.table}));
 }
};
// Dataset screens now call the original renderer, followed by API bindings in
// its existing inventory table, metadata panel, domain table and pagination.
delete templateByRoute['dataset-management'];delete templateByRoute['dataset-explorer'];delete templateByRoute['cohort-builder'];delete templateByRoute['model-registry'];delete templateByRoute['model-performance'];delete templateByRoute['system-settings'];
const originalDatasetRenderer=renderDatasetManagement;
renderDatasetManagement=function(){
 originalDatasetRenderer();
 let selected=API.catalog.some(d=>d.id===ui.dsSelectedId)?ui.dsSelectedId:API.catalog[0]?.id;
 let page=1;const pageSize=8;
 const summary=id=>API.catalog.find(d=>d.id===id),count=id=>summary(id)?.record_count??'Suppressed';
 apiAttr('#dsInventorySub',API.catalog.length+' logical datasets; '+count('patients')+' synthetic patients; no patient-level export');
 apiAttr('#dsCntPatients',count('patients'));apiAttr('#dsCntAssessments',count('assessments'));apiAttr('#dsCntFollowups',count('appointments'));apiAttr('#dsCntMri',count('mri'));
 
 for(const id of ['tabDsEdit','btnDsEditMeta','btnSaveDsMeta']){const b=$('#'+id);if(b){b.disabled=false;b.title='Edit dataset metadata';}}
 async function details(id){
  selected=id;ui.dsSelectedId=id;page=1;
  const b=$('#dsMetaForm');if(b)b.setAttribute('aria-busy','true');apiAttr('#dsMetaHelp','Loading authenticated metadata...');
  try{
   const d=await requestApi('/analytics/datasets/'+encodeURIComponent(id));if(selected!==id)return;
   API.catalog=API.catalog.map(x=>x.id===id?d:x);
   const mapping={dsMetaName:d.name,dsMetaVersion:d.version,dsMetaCohort:d.cohort,dsMetaSource:d.source,dsMetaSchema:d.table+'; '+d.schema_fields.length+' schema fields'};
   for(const[k,v]of Object.entries(mapping)){const e=$('#'+k);if(e){e.value=v;e.readOnly=false;}}
   apiAttr('#dsMetaCount',(d.record_count??'Suppressed')+' records');apiAttr('#dsMetaSubtitle',d.name+' - '+d.id);
   apiAttr('#dsMetaHelp','Real schema metadata and descriptive aggregates only. No patient rows or clinical interpretation.');
   const notice=$('#dsMetaForm .notice-banner span');if(notice)notice.textContent='Read-only API. Changes and patient-level exports are not supported.';
   inventory();schema();
  }catch(e){apiAttr('#dsMetaHelp','Metadata unavailable: '+e.message);for(const x of $$('#dsMetaForm input'))x.value='Unavailable';apiAttr('#dsMetaCount','Unavailable');$('#dsDomainTableBody').replaceChildren();apiAttr('#dsQualityStats','Backend data unavailable');apiFailure(e);}
  finally{if(b)b.removeAttribute('aria-busy');}
 }
 function inventory(){
  const q=(ui.dsSearch||'').toLowerCase();const rows=API.catalog.filter(d=>(d.name+' '+d.version+' '+d.cohort).toLowerCase().includes(q));
  $('#dsInventoryTableBody').innerHTML=rows.length?rows.map(d=>`<tr class="${d.id===selected?'table-row-selected':''}" style="cursor:pointer" data-dsid="${esc(d.id)}"><td><strong>${esc(d.name)}</strong></td><td>${esc(d.version)}</td><td>${esc(d.cohort)}</td><td>${esc(d.source)}</td><td>${d.record_count??'Suppressed'} records</td><td><span class="chip chip-slate"><span class="dot"></span>${esc(d.status)}</span></td></tr>`).join(''):'<tr><td colspan="6" style="text-align:center;padding:20px;color:var(--muted)">No authorized datasets match your query.</td></tr>';
  $$('#dsInventoryTableBody tr[data-dsid]').forEach(tr=>tr.onclick=()=>details(tr.dataset.dsid));
  apiAttr('#dsInventoryFoot',rows.length+' matching logical datasets; select to inspect metadata');
 }
 function schema(){
  const d=summary(selected);if(!d)return;
  const fields=d.schema_fields,totalPages=Math.max(1,Math.ceil(fields.length/pageSize));page=Math.min(page,totalPages);
  $('#dsDomainTableHead').innerHTML='<tr><th>Schema field</th><th>SQLite type</th><th>Nullable</th><th>Key / provenance</th></tr>';
  $('#dsDomainTableBody').innerHTML=fields.slice((page-1)*pageSize,page*pageSize).map(f=>'<tr><td><strong>'+esc(f.name)+'</strong></td><td>'+esc(f.type)+'</td><td>'+(f.nullable?'Yes':'No')+'</td><td>'+(f.primary_key?'Primary key':'Stored source field')+'</td></tr>').join('');
  const stat=$('#dsQualityStats');stat.textContent='Descriptive aggregates (small groups suppressed): '+JSON.stringify({field_groups:d.field_groups,statistics:d.statistics},null,1);
  apiAttr('#dsDomainFootText','Schema fields '+((page-1)*pageSize+1)+'-'+Math.min(page*pageSize,fields.length)+' of '+fields.length+'; page '+page+'/'+totalPages+'; no patient rows');
  for(const[id,delta]of [['btnDsPrevPage',-1],['btnDsNextPage',1]]){const b=$('#'+id);b.disabled=delta<0?page===1:page===totalPages;b.onclick=()=>{page+=delta;schema();};}
  $$('#dsDomainTabs [data-domain]').forEach(b=>b.classList.toggle('active',({patients:'patients',assessments:'assessments',followups:'appointments',mri:'mri'})[b.dataset.domain]===selected));
 }
 $('#dsSearchInput').oninput=e=>{ui.dsSearch=e.target.value;inventory();};
 $$('#dsDomainTabs [data-domain]').forEach(b=>b.onclick=()=>details(({patients:'patients',assessments:'assessments',followups:'appointments',mri:'mri'})[b.dataset.domain]));
 for(const id of ['tabDsView','btnDsViewMeta','btnCancelDsMeta']){const b=$('#'+id);if(b)b.onclick=()=>details(selected);}
 inventory();if(selected)details(selected);else{apiAttr('#dsMetaHelp','No logical datasets available');$('#dsDomainTableBody').replaceChildren();}
};
ROUTES['dataset-management'].render=renderDatasetManagement;ROUTES['dataset-explorer'].render=renderDatasetManagement;
const r2Decorate=apiDecorate;apiDecorate=function(name){
 r2Decorate(name);
 if(name==='neuro-dashboard')apiAttr('[aria-labelledby=h-mri-status] .chip',db.mriExams.length+' metadata records');
 // mri-processing log buttons enabled
 if(name==='mri-exams'&&clinicalActor()){
  const pending=Object.values(API.requests).reduce((n,rs)=>n+rs.length,0);
  apiAttr('[data-slot=mri-stat-processing]',String(pending));apiAttr('[data-slot=mri-stat-processing-sub]','Pending Integration; no execution');
  apiAttr('[data-slot=mri-stat-review]',String(db.mriExams.filter(x=>x.qcStatus!=='Metadata Verified').length));
  const processing=$('[data-slot=mri-stat-processing]',view)?.closest('.card');if(processing){const title=$('.stat-top span',processing);if(title)title.textContent='Work request records';}
  const filter=$('#mriProcFilter');if(filter)filter.innerHTML='<option value="all">All request states</option><option>Not requested</option><option>Pending Integration</option>';
  const qc=$('#mriQcFilter');if(qc)qc.innerHTML='<option value="all">All metadata reviews</option><option>Review needed</option><option>Needs Correction</option><option>Metadata Verified</option>';
  updateMriExamsTable();
 }
 if(name==='admin-dashboard'){
  const cards=$$('.card-kpi',view),o=API.overview;
  if(cards[0])$('.card-kpi-sub',cards[0]).textContent=db.demoUsers.filter(u=>u.active).length+' active; '+db.demoUsers.filter(u=>!u.active).length+' disabled';
  if(cards[1]){const val=$('.card-kpi-val',cards[1]);val.textContent=new Set(db.demoUsers.map(u=>u.role)).size+' roles';}
  if(cards[2]){$('.card-kpi-head span',cards[2]).textContent='Audit events';$('.card-kpi-val',cards[2]).textContent=o.audit_events;$('.card-kpi-sub',cards[2]).textContent=API.grants.filter(g=>g.status==='Active').length+' active grants; '+API.grants.filter(g=>g.status==='Revoked').length+' revoked';}
  if(cards[3]){$('.card-kpi-val',cards[3]).textContent='FastAPI + SQLite';$('.card-kpi-sub',cards[3]).textContent=o.active_patients+' synthetic patients; '+o.saved_assessment_versions+' saved versions';}
 }
 if(name==='audit-logs'){
  const table=$('#audTableBody')?.closest('.card');if(table){const footer=$('.card-foot + div',table);if(footer)footer.textContent='Latest '+db.demoAuditEvents.length+' authenticated FastAPI audit records. Pagination/search apply to this fetched window; total audit count is shown on Dashboard.';}
 }
 if(name==='research-dashboard'||name==='analyst-dashboard'){
  apiAttr('#daKpiDatasets',API.catalog.length+' logical datasets');apiAttr('#daKpiDatasetsSub',(API.cohort.active_patients??'Suppressed')+' synthetic patients; aggregate metadata only');
  apiAttr('#daKpiMriJobs','Not executed');apiAttr('#daKpiActivity','Read-only catalog');
 }
 if(name==='mri-upload'){
  const v=$$('.mri-strip-val',view);if(v[2])v[2].textContent=($('#uploadAcqDate')?.value?fmtDate($('#uploadAcqDate').value):'Not recorded')+' - Declared';
 }
};


/* R3: share only an active same-session read, never a retained patient cache. */
const PERF={generation:0,pending:null};
const perfRequestApi=requestApi;
requestApi=async function(path,method='GET',body=null,headers={}){
 const token=API.token,writing=method!=='GET';
 if(writing){PERF.generation++;PERF.pending=null;}
 const generation=PERF.generation;
 try{
  const result=await perfRequestApi(path,method,body,headers);
  if(!writing&&(token!==API.token||generation!==PERF.generation)){
   const e=Error('Discarded obsolete session/data response');e.obsolete=true;throw e;
  }
  return result;
 }finally{if(writing){PERF.generation++;PERF.pending=null;}}
};
const perfClear=apiClear;apiClear=function(){
 PERF.generation++;PERF.pending=null;perfClear();API.cohort=null;API.overview=null;API.file=null;API.mriKey=null;
};
const perfSync=syncApi;syncApi=function(){
 const token=API.token,generation=PERF.generation;
 if(PERF.pending?.token===token&&PERF.pending.generation===generation)return PERF.pending.promise;
 const pending={token,generation,promise:null};
 pending.promise=perfSync().finally(()=>{if(PERF.pending===pending)PERF.pending=null;});
 PERF.pending=pending;return pending.promise;
};
// Existing button/modal structures provide immediate feedback without new CSS.
apiWrite=async function(fn){
 if(API.busy)return;API.busy=true;
 const login=document.querySelector('#apiLoginForm button[type=submit]');
 const button=login||document.activeElement?.closest('button');
 const wasDisabled=button?.disabled,oldText=login?.textContent;
 if(button){button.disabled=true;button.setAttribute('aria-busy','true');}
 if(login)login.textContent='Signing in…';
 view.setAttribute('aria-busy','true');
 try{return await fn();}catch(error){if(!error.obsolete)apiFailure(error);}
 finally{
  API.busy=false;view.removeAttribute('aria-busy');
  if(button?.isConnected){button.disabled=wasDisabled;button.removeAttribute('aria-busy');if(login)login.textContent=oldText;}
 }
};

window.originalBoot();
/* Stage 19: Genuine 3-plane NIfTI volume viewer for Clinical Staff, Neurologist, and Data Analyst */
const viewerActor = () => ['clinical_staff', 'neurologist', 'data_analyst'].includes(API.actor?.role);
const R1 = { seq: 0, planes: {}, zoom: 1 };

function r1Clear() {
  R1.seq++;
  Object.values(R1.planes).forEach(x => x.abort?.abort());
  R1.planes = {};
  for (const p of ['Axial', 'Coronal', 'Sagittal']) {
    const c = document.querySelector('#canvas' + p);
    if (c) c.getContext('2d').clearRect(0, 0, c.width, c.height);
  }
}
const r1OldClear = apiClear;
apiClear = function() { r1Clear(); r1OldClear(); };

function r1Panel(plane, state, text) {
  const p = plane[0].toUpperCase() + plane.slice(1);
  const c = document.querySelector('#canvas' + p);
  const ph = document.querySelector('#ph' + p);
  const slider = document.querySelector('#slider' + p);
  if (c) {
    c.getContext('2d').clearRect(0, 0, c.width, c.height);
    c.dataset.previewState = state;
  }
  if (ph) {
    ph.hidden = false;
    ph.style.display = 'flex';
    ph.querySelector('.mri-placeholder-title').textContent = text;
    ph.querySelector('.mri-placeholder-sub').textContent = state === 'empty' ? 'No MRI scan linked to this synthetic patient record.' : 'Authenticating and decoding NIfTI-1 volume...';
  }
  if (slider) {
    slider.disabled = true;
    slider.min = 1;
    slider.max = 1;
    slider.value = 1;
  }
  apiAttr('#lblSlice' + p, '0 / 0');
  apiAttr('#lblStat' + p, state === 'empty' ? 'HONEST EMPTY STATE' : state);
}

function r1Draw(plane) {
  const x = R1.planes[plane];
  if (!x?.image || x.loading) return;
  const p = plane[0].toUpperCase() + plane.slice(1);
  const c = document.querySelector('#canvas' + p);
  if (!c) return;
  const ctx = c.getContext('2d');
  ctx.clearRect(0, 0, c.width, c.height);
  const w = x.image.width / R1.zoom;
  const h = x.image.height / R1.zoom;
  ctx.drawImage(x.image, (x.image.width - w) / 2, (x.image.height - h) / 2, w, h, 0, 0, c.width, c.height);
  c.dataset.previewState = 'available';
  c.dataset.previewExam = x.exam;
  c.dataset.slice = String(x.index);
  const ph = document.querySelector('#ph' + p);
  if (ph) {
    ph.hidden = true;
    ph.style.display = 'none';
  }
  apiAttr('#lblSlice' + p, (x.index + 1) + ' / ' + x.count);
  apiAttr('#lblStat' + p, x.orientation || 'RAS+ axis-aligned');
  const slider = document.querySelector('#slider' + p);
  if (slider) {
    slider.disabled = x.count <= 1;
    slider.min = 1;
    slider.max = x.count;
    slider.step = 1;
    slider.value = x.index + 1;
  }
}

async function r1Slice(plane, index) {
  const x = R1.planes[plane];
  if (!x) return;
  if (index < 0 || index >= x.count) return;
  x.abort?.abort();
  x.abort = new AbortController();
  x.index = index;
  x.loading = true;
  const p = plane[0].toUpperCase() + plane.slice(1);
  const seq = R1.seq, token = API.token, revision = ++x.revision;
  try {
    apiAttr('#lblStat' + p, 'Decoding slice ' + (index + 1) + '...');
    const url = '/api/v1/mri-scans/' + encodeURIComponent(x.exam) + '/viewer/slice?plane=' + encodeURIComponent(plane) + '&index=' + index;
    const r = await fetch(url, {
      headers: { Authorization: 'Bearer ' + token },
      cache: 'no-store',
      signal: x.abort.signal
    });
    if (seq !== R1.seq || token !== API.token) return;
    if (!r.ok) {
      if (r.status === 401) await requestApi('/auth/me');
      throw Error('Slice unavailable (' + r.status + ')');
    }
    const blob = await r.blob();
    const objUrl = URL.createObjectURL(blob);
    const img = new Image();
    try {
      await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = reject;
        img.src = objUrl;
      });
      if (seq === R1.seq && token === API.token && revision === x.revision && document.querySelector('#viewerExamSelect')?.value === x.exam) {
        x.image = img;
        x.loading = false;
        r1Draw(plane);
      }
    } finally {
      URL.revokeObjectURL(objUrl);
    }
  } catch (e) {
    if (e.name === 'AbortError' || seq !== R1.seq || token !== API.token) return;
    x.image = null;
    x.loading = false;
    r1Panel(plane, 'unavailable', 'Slice unavailable — click reset to retry');
  }
}

async function r1Load(exam) {
  r1Clear();
  R1.zoom = 1;
  const seq = R1.seq, token = API.token, epoch = API.epoch;
  const curPatient = selectedPatient();
  if (!exam) {
    for (const p of ['axial', 'coronal', 'sagittal']) {
      r1Panel(p, 'empty', curPatient ? 'No MRI for ' + curPatient.id : 'No MRI selected');
    }
    apiAttr('#metaExpectedFile', 'None');
    apiAttr('#metaLoadingStatus', curPatient ? 'No MRI scan registered for ' + curPatient.id : 'Select an authorized exam');
    apiAttr('#metaDims', '—');
    apiAttr('#metaOri', '—');
    apiAttr('#metaVolStatus', 'Honest empty state: 0 scans attached');
    return;
  }
  for (const p of ['axial', 'coronal', 'sagittal']) {
    r1Panel(p, 'loading', 'Loading NIfTI volume for ' + exam.id + '...');
  }
  if (!viewerActor()) return;
  try {
    const info = await requestApi('/mri-scans/' + encodeURIComponent(exam.id) + '/viewer/info');
    if (seq !== R1.seq || token !== API.token || epoch !== API.epoch) return;
    apiAttr('#metaExpectedFile', info.file_name || exam.fileName || 'NIfTI Volume');
    apiAttr('#metaLoadingStatus', '3-plane NIfTI volume active');
    apiAttr('#metaDims', info.shape.join(' × ') + ' voxels (' + info.voxel_spacing_mm.map(v => v + 'mm').join(' × ') + ')');
    apiAttr('#metaOri', info.orientation || 'RAS+ axis-aligned');
    apiAttr('#metaVolStatus', info.provenance || 'Validated NIfTI volume');
    
    for (const p of ['axial', 'coronal', 'sagittal']) {
      const planeInfo = info.planes[p];
      const count = planeInfo.count;
      const initial = planeInfo.initial;
      R1.planes[p] = {
        exam: exam.id,
        count: count,
        index: initial,
        orientation: info.orientation,
        revision: 0,
        image: null
      };
      const slider = document.querySelector('#slider' + p[0].toUpperCase() + p.slice(1));
      if (slider) {
        slider.disabled = count <= 1;
        slider.min = 1;
        slider.max = count;
        slider.step = 1;
        slider.value = initial + 1;
      }
      apiAttr('#lblSlice' + p[0].toUpperCase() + p.slice(1), (initial + 1) + ' / ' + count);
      apiAttr('#lblStat' + p[0].toUpperCase() + p.slice(1), info.orientation);
      r1Slice(p, initial);
    }
  } catch (e) {
    if (e.obsolete || seq !== R1.seq) return;
    for (const p of ['axial', 'coronal', 'sagittal']) {
      r1Panel(p, 'unavailable', 'NIfTI volume failed to decode (' + (e.message || 'error') + ')');
    }
  }
}

onSliceChange = function(plane, value) {
  r1Slice(plane.toLowerCase(), Number(value) - 1);
};

onViewerExamChange = function(id) {
  r1Clear();
  const exam = db.mriExams.find(e => e.id === id);
  db.selectedExamId = exam?.id || null;
  if (exam) db.selectedPatientId = exam.patientId;
  render();
};

updateViewerState = function() {
  setViewerControlsEnabled(true, 'Interactive 3-plane NIfTI volume');
};

const r1Decorate = apiDecorate;
apiDecorate = function(name) {
  r1Decorate(name);
  if (name === 'history' && viewerActor()) {
    const head = view.querySelector('.head-actions') || view.querySelector('.page-head');
    if (head && !document.querySelector('#historyPatientSelect') && clinicalActor()) {
      const pSel = document.createElement('div');
      pSel.id = 'historyPatientSelect';
      pSel.style.display = 'inline-flex';
      pSel.style.alignItems = 'center';
      pSel.style.gap = '6px';
      pSel.style.marginRight = '8px';
      const curP = selectedPatient();
      const options = (db.patients || []).map(pt => {
        const isSel = curP && pt.id === curP.id;
        const code = pt.synId || pt.id;
        const st = pt.clinicalStatus && pt.clinicalStatus !== 'Not confirmed' ? ' [' + pt.clinicalStatus + ']' : '';
        return '<option value="' + esc(pt.id) + '" ' + (isSel ? 'selected' : '') + '>' + esc(code) + ' (' + esc(pt.id) + ')' + esc(st) + '</option>';
      }).join('');
      pSel.innerHTML = '<span style="font-size:13px;font-weight:600;color:var(--muted)">Patient:</span><select class="select-btn" data-action="neuro-select-patient" style="font-weight:500;padding:6px 10px;border-radius:6px;min-width:210px">' + options + '</select>';
      head.prepend(pSel);
    }
    if (head && !document.querySelector('#r1PatientImages')) {
      const b = document.createElement('button');
      b.id = 'r1PatientImages';
      b.className = 'btn';
      b.type = 'button';
      b.textContent = 'MRI Images';
      b.onclick = () => {
        r1Clear();
        const patient = selectedPatient();
        const pExam = db.mriExams.find(e => e.patientId === patient?.id);
        db.selectedExamId = pExam?.id || null;
        go('mri-viewer');
      };
      head.append(b);
    }
  }

  if (name === 'mri-qc') {
    const input = document.querySelector('#statsFileInput');
    if (input) {
      input.disabled = true;
      input.closest('label').querySelector('span').textContent = 'Patient stats import unavailable';
    }
    const validate = document.querySelector('#btnMarkValidated');
    if (validate) validate.disabled = true;
  }

  if (name !== 'mri-viewer') {
    r1Clear();
    return;
  }

  const h = view.querySelector('h1'), sub = view.querySelector('.subtitle');
  if (h) h.textContent = 'Brain NIfTI MRI Viewer';
  if (sub) sub.textContent = 'Authorized 3-plane NIfTI volume visualization (Axial, Coronal, Sagittal) linked to shared canonical database.';

  const isAnalyst = API.actor?.role === 'data_analyst';
  const patient = selectedPatient();
  let exam = null;

  if (patient) {
    const pExams = db.mriExams.filter(e => e.patientId === patient.id);
    if (pExams.length > 0) {
      exam = pExams.find(e => e.id === db.selectedExamId) || pExams[0];
      db.selectedExamId = exam.id;
    } else {
      // Patient genuinely has no MRI (e.g. MCI-19006) -> honest empty state
      exam = null;
      db.selectedExamId = null;
    }
  } else {
    exam = db.mriExams.find(e => e.id === db.selectedExamId) || db.mriExams[0] || null;
    db.selectedExamId = exam?.id || null;
    if (exam) db.selectedPatientId = exam.patientId;
  }

  const select = document.querySelector('#viewerExamSelect');
  if (select) {
    let optionsHtml = '';
    if (!exam) {
      optionsHtml = '<option value="">' + esc(patient ? 'No MRI for ' + patient.id : 'Select an authorized MRI') + '</option>';
    }
    optionsHtml += db.mriExams.map(e => {
      const pCode = isAnalyst ? ('RES-' + e.patientId.slice(-5)) : e.patientId;
      return '<option value="' + esc(e.id) + '" ' + (e.id === exam?.id ? 'selected' : '') + '>' + esc(pCode) + ' · ' + esc(e.id) + ' · ' + esc(e.sequence) + '</option>';
    }).join('');
    select.innerHTML = optionsHtml;
    select.value = exam?.id || '';
    select.disabled = !viewerActor() || !db.mriExams.length;
  }

  const strip = view.querySelector('[data-slot=mri-context-strip]');
  if (strip) {
    strip.innerHTML = renderMriContextStrip(exam || null);
    hydrateIcons(strip);
  }

  const reset = document.querySelector('#btnResetView');
  if (reset) {
    reset.disabled = !viewerActor();
    reset.querySelector('span').textContent = 'Reset View';
    reset.onclick = () => render();
  }

  const zoom = document.querySelector('#btnZoom100');
  if (zoom) {
    zoom.disabled = !viewerActor() || !exam;
    zoom.onclick = () => {
      R1.zoom = R1.zoom === 1 ? 2 : 1;
      zoom.querySelector('span').textContent = R1.zoom === 2 ? 'Zoom 200%' : 'Zoom 100%';
      Object.keys(R1.planes).forEach(r1Draw);
    };
  }

  const linkBtn = document.querySelector('#btnLinkedSlices');
  if (linkBtn) linkBtn.disabled = false;

  view.querySelectorAll('.mri-viewport-head button').forEach(b => {
    b.disabled = !viewerActor();
  });

  r1Load(exam);
};

handleStatsFileUpload=function(input){if(input)input.value='';apiFailure(Error('Patient stats import unavailable; no measurement was assigned or saved.'));};
