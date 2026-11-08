/* Stage 05.5B core. Original design language + real API. No localStorage, sessionStorage or cookies. */
(() => {
  'use strict';
  const base = '/api/v1';
  const state = { token: null, user: null, tab: 'patients', patients: [], patient: null,
    details: null, form: null, admin: null, analyst: null, referenceSamples: null, referenceLoading: false, referenceError: null, history: null, viewer: null,
    patientLoading: false, patientError: null, patientTarget: null, patientRequest: 0, mriSaving: false, work: null, review: null, pageLoading:false, pageError:null, pageRequest:0, adminDraft:null, adminBusy:false };
  const byId = id => document.getElementById(id);
  const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = value => value === null || value === undefined || value === '' ? '—' : esc(value);
  const qs = (key, value) => encodeURIComponent(key) + '=' + encodeURIComponent(value);
  const roles = { clinical_staff: 'Clinical Staff', neurologist: 'Neurologist', administrator: 'Administrator', data_analyst: 'Data Analyst' };
  const isClinical = () => ['clinical_staff','neurologist'].includes(state.user?.role);
  const staff = () => state.user?.role === 'clinical_staff';
  const neuro = () => state.user?.role === 'neurologist';
  const field = (label, name, type='text', value='', extra='') => `<div class="field"><label for="f-${esc(name)}">${esc(label)}</label><input id="f-${esc(name)}" name="${esc(name)}" type="${esc(type)}" value="${esc(value)}" ${extra}></div>`;
  const area = (label,name,value='') => `<div class="field wide"><label for="f-${esc(name)}">${esc(label)}</label><textarea id="f-${esc(name)}" name="${esc(name)}">${esc(value)}</textarea></div>`;
  const choice = (label,name,options,value='') => `<div class="field"><label for="f-${esc(name)}">${esc(label)}</label><select id="f-${esc(name)}" name="${esc(name)}">${options.map(o=>`<option ${o===value?'selected':''} value="${esc(o)}">${esc(o)}</option>`).join('')}</select></div>`;
  const button = (label,action,extra='',css='btn') => `<button type="button" class="${css}" data-action="${esc(action)}" ${extra}>${esc(label)}</button>`;
  const title = (h,sub,buttons='') => `<div class="heading"><div><h1>${esc(h)}</h1><p>${esc(sub)}</p></div><div class="row">${buttons}</div></div>`;
  const badge = (value) => `<span class="chip ${/saved|scheduled|verified|active|booked/i.test(value) ? 'good' : 'pending'}">${esc(value)}</span>`;
  const rows = (cols, items) => `<div class="table-wrap"><table><thead><tr>${cols.map(h=>`<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${items.length ? items.join('') : `<tr><td class="empty" colspan="${cols.length}">No records available</td></tr>`}</tbody></table></div>`;
  function notify(message, isError=false) {
    const el = byId('notice'); el.textContent=String(message); el.className='notice'+(isError?' error':''); el.hidden=false;
    // Visible until next action; no timers needed.
  }
  function clearNotice(){ byId('notice').hidden=true; }
  function formValue(form,name) { return new FormData(form).get(name)?.toString().trim() ?? ''; }
  function stringifyError(detail) {
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) return detail.map(d=>`${Array.isArray(d.loc) ? d.loc.join('.') : 'field'}: ${d.msg || 'Invalid'}`).join('; ');
    return 'Request failed';
  }
  async function api(path, method='GET', body=null, useToken=true, extraHeaders={}) {
    const patientContext=state.patientTarget;
    const headers = {'Accept':'application/json',...extraHeaders};
    if (body !== null) headers['Content-Type']='application/json';
    if (useToken && state.token) headers['Authorization']='Bearer '+state.token;
    let res;
    try { res = await fetch(base+path,{method,headers,body:body===null ? undefined : JSON.stringify(body),cache:'no-store'}); }
    catch(_) { throw new Error('Cannot reach FastAPI at '+location.origin+'. Keep this draft and retry the same submission after connectivity returns.'); }
    const data = res.status===204 ? null : await res.json().catch(()=>null);
    if (!res.ok) {
      if (res.status===401 && path!=='/auth/login') { resetSession(); render(); }
      if(res.status===403 && data?.detail==='No active patient access grant' && patientContext && patientContext===state.patientTarget){
        state.patientRequest++;state.patient=null;state.details=null;state.form=null;state.work=null;state.review=null;
        state.history=null;state.patientTarget=null;state.patientLoading=false;state.patientError=null;
        state.patients=state.patients.filter(x=>x.id!==patientContext);clearViewer();render();
        notify('Patient access denied or revoked. Ask an Administrator to review the explicit grant.',true);
      }
      const error=new Error(`${res.status} ${stringifyError(data?.detail)}`);error.status=res.status;throw error;
    }
    return data;
  }
  function resetSession(){ clearViewer(); state.token=null; state.user=null; state.patient=null; state.details=null; state.history=null; state.form=null; state.patients=[]; state.admin=null; state.analyst=null; state.referenceSamples=null; state.tab='patients'; state.patientRequest++;state.patientTarget=null;state.patientLoading=false;state.patientError=null;state.mriSaving=false;state.work=null;state.review=null;state.pageRequest++;state.pageLoading=false;state.pageError=null;state.adminDraft=null;state.adminBusy=false; }
  function renderChrome(){
    const choices = isClinical() ? [
      ['patients','Patients'],['assessments','Assessments'],['reviews','Clinical Review'],
      ['followups','Follow-ups & Appointments'],['mri','MRI Metadata']
    ] : state.user?.role==='administrator' ? [
      ['overview','System Overview'],['users','User Management'],['grants','Patient Access'],['audit','Audit Logs'],['reference','Reference Biomarkers']
    ] : state.user?.role==='data_analyst' ? [['analyst','Cohort Summary'],['reference','Reference Biomarkers']] : [];
    byId('account').innerHTML = state.user ? `<div class="account"><strong>${esc(state.user.display_name)}</strong><small>${esc(roles[state.user.role] || state.user.role)} · Authenticated</small></div>` : '<div class="account">Sign in required</div>';
    byId('nav').innerHTML = choices.map(([tab,label])=>`<button type="button" class="nav-btn ${state.tab===tab?'is-active':''}" data-action="tab" data-tab="${tab}">${esc(label)}</button>`).join('');
    if(state.user) byId('nav').innerHTML += button('Sign out','logout','','btn');
    byId('context-label').textContent=state.user ? (choices.find(([tab])=>tab===state.tab)?.[1]||'Workspace') : 'Sign in';
    byId('top-role').textContent=state.user ? roles[state.user.role] : '';
  }
  function renderLogin(){
    byId('main').innerHTML=`<section class="card auth-card"><h1>Sign in to the backend</h1><p class="subtle">Use a synthetic demo account or an account created by an Administrator. This form authenticates with FastAPI, not with the old role-switching demo.</p>
      <form id="login-form" data-form="login" class="grid">
        <div class="field wide"><label for="f-email">Email</label><input type="email" id="f-email" name="email" autocomplete="username" required placeholder="staff@example.com"></div>
        <div class="field wide"><label for="f-password">Password</label><input type="password" id="f-password" name="password" autocomplete="current-password" required></div>
        <div class="field wide"><button class="btn primary" type="submit">Sign in</button></div>
      </form><p class="callout warn">Synthetic research demonstration only. Access tokens stay in memory and disappear when the page is refreshed. Never use real patient information.</p></section>`;
  }
  function patientForm(){
    const editing=state.form?.kind==='edit-patient';
    const p=editing?state.patient:{};
    return `<section class="card"><h2>${editing?'Edit Patient':'Create synthetic Patient'}</h2><form data-form="patient" class="grid">
      ${field('Patient ID','id','text',p.id || 'MCI-00998',editing?'readonly required':'required pattern="MCI-[0-9]{5}"')}
      ${field('Age (40–105)','age','number',p.age ?? 70,'min="40" max="105"')}
      ${choice('Sex','sex',['Unknown','Female','Male','Not recorded'],p.sex||'Unknown')}
      ${choice('Language','language',['Unknown','Vietnamese','English','Spanish','French','Mandarin','Other'],p.language||'Unknown')}
      ${field('Enrollment date','enroll_date','date',p.enroll_date||'')}
      ${choice('Education level','edu_level',['Unknown','Primary','Secondary','Post-secondary / vocational','Undergraduate degree','Postgraduate degree'],p.edu_level||'Unknown')}
      ${choice('Hypertension','hypertension',['Unknown','Yes','No'],p.hypertension||'Unknown')}
      ${choice('Staff coordinator','staff',['Coordinator A','Coordinator B','Coordinator C'],p.staff||'Coordinator A')}
      ${area('Notes (synthetic only)','notes',p.notes||'')}
      <div class="field wide row"><button type="submit" class="btn primary">${editing?'Save changes':'Create Patient'}</button>${button('Cancel','cancel-form')}</div>
    </form></section>`;
  }
  function renderPatients(){
    const p=state.patient,d=state.details,tab=state.tab;
    const labels={patients:'Patients',assessments:'Assessment History',reviews:'Clinical Review',followups:'Follow-ups & Appointments',mri:'MRI Metadata'};
    let html=title(labels[tab]||'Patients','Authenticated records from FastAPI / SQLite. Synthetic demonstration data only.',button('Refresh','refresh'));
    html += '<div class="top-strip">Live API session · Server-enforced role access · No browser-local patient database</div>';
    if(state.patientLoading)html+='<section class="card" role="status">Loading patient records and MRI metadata...</section>';
    if(state.patientError)html+=`<section class="card" role="alert">Patient records unavailable: ${esc(state.patientError)} ${button('Retry patient','retry-patient')}</section>`;
    if(tab==='patients'){
      const create=staff()?button('New Patient','new-patient','','btn primary'):'';
      const items=state.patients.map(x=>`<tr><td><code>${esc(x.id)}</code></td><td>${fmt(x.age)}</td><td>${fmt(x.sex)}</td><td>${badge(x.status)}</td><td>${button('View','view-patient',`data-id="${esc(x.id)}"`)}</td></tr>`);
      if(state.form?.kind==='new-patient' || state.form?.kind==='edit-patient')html+=patientForm();
      html+=`<section class="card"><div class="card-title"><h2>Patient records (first 100)</h2>${create}</div>${rows(['Patient ID','Age','Sex','Status',''],items)}</section>`;
    }
    if(tab!=='patients' && !p){
      html+=`<section class="card"><h2>Choose a Patient</h2><p class="workflow-hint">Select a Patient to view live ${esc(labels[tab].toLowerCase())} records.</p>${rows(['Patient ID','Age',''],state.patients.map(x=>`<tr><td>${esc(x.id)}</td><td>${fmt(x.age)}</td><td>${button('Select','view-patient',`data-id="${esc(x.id)}"`)}</td></tr>`))}</section>`;
    }
    if(p&&d){
      html+=`<section class="card"><div class="heading"><div><h2>${esc(p.id)}</h2><span class="mini">${esc(p.sex)} · Age ${fmt(p.age)} · ${esc(p.status)}</span></div><div class="row">${staff()&&tab==='patients'?button('Edit patient','edit-patient'):''}${tab!=='patients'?button('Choose other Patient','choose-patient'):''}${button('Refresh record','refresh-detail')}</div></div>`;
      if(tab==='patients'){
        html+=`<h3>Record summary</h3><div class="stat-grid"><div class="card stat"><div class="number">${d.assessments.length}</div><div class="label">Assessment versions</div></div><div class="card stat"><div class="number">${d.appointments.length}</div><div class="label">Appointments</div></div><div class="card stat"><div class="number">${d.mri.length}</div><div class="label">MRI metadata records</div></div></div><p class="workflow-hint">Select a workflow from the sidebar to view or update details.</p>`;
      }
      if(tab==='assessments'){
        html+=`<h3>Assessment history</h3>${rows(['Assessment','Version','Status','MoCA',''],d.assessments.map(a=>`<tr><td><code>${esc(a.id)}</code></td><td>v${fmt(a.version)}</td><td>${badge(a.status)}</td><td>${fmt(a.values?.MOCA?.v)}</td><td class="row">${staff()&&a.status==='Draft'?button('Save','save-assessment',`data-id="${esc(a.id)}"`):''}${staff()&&a.status==='Saved'?button('Amend','amend-assessment',`data-id="${esc(a.id)}"`):''}${staff()&&a.status==='Draft'?button('Edit scores','edit-assessment',`data-id="${esc(a.id)}"`):''}${button('Versions','versions',`data-id="${esc(a.id)}"`)}${button('ML unavailable','ml-select',`data-id="${esc(a.id)}"`)}</td></tr>`))}${staff()?button('Add Assessment','new-assessment'):''}`;
      }
      if(tab==='reviews'){
        html+=`<h3>Clinical confirmations</h3>${rows(['Status','Evidence version','Reviewed by'],d.confirmations.map(x=>`<tr><td>${badge(x.status)}</td><td>${fmt(x.evidence_version_id)}</td><td>User ${fmt(x.confirmed_by_id)}</td></tr>`))}${neuro()?button('Confirm clinical status','new-confirm'):''}`;
      }
      if(tab==='followups'){
        html+=`<h3>Follow-up recommendations</h3>${rows(['Date / time','Status','Appointment',''],d.recommendations.map(x=>`<tr><td>${esc(x.date)} ${esc(x.time)}</td><td>${badge(x.status)}</td><td><code>${fmt(x.appointment_id)}</code></td><td>${staff()&&x.status==='Pending Coordinator Review'?button('Book appointment','book-rec',`data-id="${esc(x.id)}"`):''}</td></tr>`))}${neuro()?button('Recommend follow-up','new-recommend'):''}`;
        html+=`<h3>Appointments</h3>${rows(['Date / time','Staff','Status','Recommendation'],d.appointments.map(x=>`<tr><td>${esc(x.date)} ${esc(x.time)}</td><td>${fmt(x.staff)}</td><td>${badge(x.status)}</td><td><code>${fmt(x.recommendation_id)}</code></td></tr>`))}${staff()?button('Book without recommendation','new-appointment'):''}`;
      }
      if(tab==='mri'){
        html+=`<h3>MRI metadata & NIfTI viewer</h3><p class="workflow-hint">Registered means metadata saved; it does not establish upload, processing or clinical review. Reference biomarkers are not patient findings. Existing image and dry-run tools are separate workflows.</p>${rows(['MRI ID','Sequence','Metadata','Status',''],d.mri.map(x=>`<tr data-mri-id="${esc(x.id)}"><td><code>${esc(x.id)}</code></td><td>${esc(x.sequence)}</td><td><strong>${esc(x.file_name)}</strong><div>Acquired: ${fmt(x.acquisition_date)} · Declared size: ${fmt(x.file_size_bytes)} bytes</div><details><summary>Metadata details and notes</summary><p>Patient: ${esc(x.patient_id)}</p><p>SHA-256 (declared): ${fmt(x.sha256)}</p><p class="mri-notes">${fmt(x.notes)}</p></details></td><td>${badge(x.status)}</td><td class="row">${staff()?button('Edit notes','edit-mri-notes',`data-id="${esc(x.id)}"`):''}${button('View image (if uploaded)','open-viewer',`data-id="${esc(x.id)}"`)}${button('Work requests','work-list',`data-id="${esc(x.id)}"`)}${button('Processing jobs','processing-list',`data-id="${esc(x.id)}"`)}${staff()?button('Request work','new-work',`data-id="${esc(x.id)}"`)+button('Processing disabled','disabled-processing','disabled title="No processing is allowed in this demo"'):''}${neuro()?button('Review metadata','new-review',`data-id="${esc(x.id)}"`):button('Review history','review-detail',`data-id="${esc(x.id)}"`)}</td></tr>`))}${staff()?button('Register MRI metadata','new-mri'):''}`;
      }
      html+='</section>';
      if(tab==='mri' && state.work && state.work.patientId===p.id)html+=workMarkup(state.work);
      if(tab==='mri' && state.review && state.review.patientId===p.id)html+=reviewMarkup(state.review);
      if(tab==='mri' && state.viewer && state.viewer.patientId===p.id)html+=viewerMarkup();
      if(state.form && !['new-patient','edit-patient'].includes(state.form.kind)) html+=renderClinicalForm(state.form);
      if(state.history)html+=`<section class="card"><div class="heading"><h2>${esc(state.history.title)}</h2>${button('Close','close-history')}</div>${state.history.html}</section>`;
    }
    html+='<p class="portal-foot">Synthetic research demonstration · Not for real patient information or clinical decisions</p>';
    byId('main').innerHTML=html;
  }
  function renderClinicalForm(f){
    const today=new Date().toISOString().slice(0,10);
    let content='';
    if(f.kind==='assessment' || f.kind==='edit-assessment') {
      const a=f.record||{};
      content=field('Assessment date','date','date',a.date||today,'required')+choice('Type','type',['Cognitive battery','Medical history'],a.type||'Cognitive battery')+field('MMSE (0–30)','MMSE','number',a.values?.MMSE?.v??'','min="0" max="30"')+field('MoCA (0–30)','MOCA','number',a.values?.MOCA?.v??'','min="0" max="30"')+area('Notes','notes',a.notes||'');
    } else if(f.kind==='confirm') {
      content=choice('Clinical status','status',['Inconclusive / Further review required','Cognitively Normal (CN)','Mild Cognitive Impairment (MCI)','Dementia'],'Inconclusive / Further review required')+area('Clinical rationale (5+ characters)','rationale','Synthetic review: further clinical assessment required.')+`<div class="field wide"><label><input type="checkbox" name="reviewed" required> I have reviewed saved source records (synthetic test)</label></div>`;
    } else if(f.kind==='recommend' || f.kind==='appointment') {
      content=field('Date','date','date',f.recommendation?.date||today,'required')+choice('Time','time',['09:00','09:30','10:00','10:30','11:00','14:00','14:30','15:00'],f.recommendation?.time||'10:00')+choice('Coordinator','staff',['Coordinator A','Coordinator B','Coordinator C'],f.recommendation?.staff||'Coordinator A')+area('Notes','notes','Synthetic follow-up coordination.');
      if(f.kind==='appointment') content+=`<p class="mini field wide">Recommendation ID: <code>${fmt(f.recommendation?.id)}</code></p>`;
    } else if(f.kind==='mri') {
      const v=f.values||{};
      content='<p class="field wide callout">Retries of this form reuse a submission identity. Keep the form after uncertainty; do not open another registration for the same action.</p>'+field('Acquisition date','acquisition_date','date',v.acquisition_date||today,'required')+choice('Sequence','sequence',['T1w','T2w','FLAIR','Other'],v.sequence||'T1w')+field('Synthetic filename (.nii or .nii.gz)','file_name','text',v.file_name??'synthetic_T1w.nii.gz','required minlength="5" maxlength="200"')+field('File size bytes (metadata only)','file_size_bytes','number',v.file_size_bytes??'8192','min="1" max="1000000000000" step="1" required')+field('SHA-256 (optional declaration)','sha256','text',v.sha256||'','pattern="[a-fA-F0-9]{64}" maxlength="64"')+area('Notes','notes',v.notes??'Synthetic MRI metadata only; no binary scan uploaded.');
    } else if(f.kind==='mri-notes') {
      content=`<p>Notes only for ${esc(f.record.id)}. Patient: ${esc(f.record.patient_id)}. Other metadata remains immutable.</p>`+area('Notes','notes',f.values?.notes??f.record.notes);
    } else if(f.kind==='review') {
      content=choice('Metadata review decision','decision',['Metadata Verified','Needs Correction'],'Metadata Verified')+area('Notes','notes','Metadata fields reviewed; imaging quality has not been assessed.');
    }
    return `<section class="card"><h2>${esc(f.heading)}</h2><form data-form="${esc(f.kind)}" class="grid">${content}<div class="field wide row"><button class="btn primary" type="submit" ${state.mriSaving?'disabled':''}>${state.mriSaving?'Saving metadata...':'Submit to FastAPI'}</button>${button('Cancel','cancel-form')}</div></form></section>`;
  }
  // Stage 06.2: authenticated slice preview. Object URLs are revoked on exit.
  const viewerPlanes=['axial','coronal','sagittal'];
  function clearViewer(){
    if(state.viewer){
      for(const url of Object.values(state.viewer.images||{})){if(url)URL.revokeObjectURL(url);}
      state.viewer=null;
    }
  }
  function viewerMarkup(){
    const v=state.viewer;
    return `<section class="card nifti-viewer" aria-label="Three-plane NIfTI viewer">
      <div class="heading"><div><h2>Three-plane NIfTI Viewer · ${esc(v.info.file_name)}</h2>
      <p>Real uploaded NIfTI · grayscale auto contrast · research preview only, NOT for diagnosis.</p></div>
      ${button('Close viewer','close-viewer')}</div>
      <p class="callout ${v.info.orientation_warning?'warn':''}">${esc(v.info.orientation_warning||'Axis-aligned RAS+ orientation inferred from NIfTI sform. Oblique resampling not performed.')}</p>
      <div class="viewer-grid">${viewerPlanes.map(plane=>{
        const item=v.info.planes[plane],i=v.indices[plane];
        return `<div class="viewer-plane"><h3>${esc(plane[0].toUpperCase()+plane.slice(1))}</h3>
          <div class="viewer-canvas"><img id="viewer-img-${plane}" alt="${esc(plane)} synthetic MRI slice ${i}" ${v.images[plane]?`src="${esc(v.images[plane])}"`:''}>
          <span id="viewer-load-${plane}" class="mini" ${v.images[plane]?'hidden':''}>Loading slice…</span></div>
          <label for="viewer-range-${plane}">Slice <output id="viewer-index-${plane}">${i+1}</output> / ${item.count}</label>
          <input aria-label="${esc(plane)} slice" id="viewer-range-${plane}" data-viewer-plane="${esc(plane)}" type="range" min="0" max="${item.count-1}" value="${i}" step="1"></div>`;
      }).join('')}</div><p class="mini">${esc(v.info.orientation)} · Shape ${v.info.shape.join(' × ')} · Uploaded file remains private; only authorized PNG slices are returned.</p>
    </section>`;
  }
  async function loadViewerSlice(plane,index,viewer=state.viewer){
    if(!viewer||!viewerPlanes.includes(plane))return;
    const path=base+'/mri-scans/'+encodeURIComponent(viewer.examId)+'/viewer/slice?plane='+encodeURIComponent(plane)+'&index='+index;
    const response=await fetch(path,{headers:{Authorization:'Bearer '+state.token},cache:'no-store'});
    if(!response.ok){const problem=await response.json().catch(()=>({}));throw new Error(stringifyError(problem.detail)||'Cannot load MRI slice');}
    const blob=await response.blob();
    if(blob.type!=='image/png')throw new Error('Unexpected MRI slice content type');
    const url=URL.createObjectURL(blob);
    if(viewer!==state.viewer || viewer.indices[plane]!==index){URL.revokeObjectURL(url);return;}
    if(viewer.images[plane])URL.revokeObjectURL(viewer.images[plane]);
    viewer.images[plane]=url;
    const img=byId('viewer-img-'+plane),msg=byId('viewer-load-'+plane);
    if(img){img.src=url;img.alt=plane+' MRI slice '+(index+1);}
    if(msg)msg.hidden=true;
  }
  async function openViewer(examId){
    clearViewer();
    const info=await api('/mri-scans/'+encodeURIComponent(examId)+'/viewer/info');
    state.viewer={examId,patientId:state.patient.id,info,images:{},indices:Object.fromEntries(viewerPlanes.map(p=>[p,info.planes[p].initial]))};
    render();
    await Promise.all(viewerPlanes.map(async plane=>{
      try{await loadViewerSlice(plane,state.viewer.indices[plane]);}
      catch(e){notify('Cannot render '+plane+': '+e.message,true);}
    }));
  }
  // Stage 06.4.4: separate, read-only FreeSurfer reference dashboard. Never map to Patient IDs.
  const referenceMeasures = [
    ['left_hippocampus_volume_mm3','Left hippocampus','mm³',1],
    ['right_hippocampus_volume_mm3','Right hippocampus','mm³',1],
    ['bilateral_hippocampus_volume_mm3','Bilateral hippocampus','mm³',1],
    ['left_lateral_ventricle_volume_mm3','Left lateral ventricle','mm³',1],
    ['right_lateral_ventricle_volume_mm3','Right lateral ventricle','mm³',1],
    ['estimated_intracranial_volume_mm3','Estimated intracranial volume (eTIV)','mm³',1],
    ['left_cortex_mean_thickness_mm','Left mean cortical thickness','mm',3],
    ['right_cortex_mean_thickness_mm','Right mean cortical thickness','mm',3],
    ['left_entorhinal_thickness_mm','Left entorhinal thickness','mm',3],
    ['right_entorhinal_thickness_mm','Right entorhinal thickness','mm',3],
  ];
  function referenceNumber(value,digits=1){
    if(typeof value!=='number'||!Number.isFinite(value))return 'Not available';
    return new Intl.NumberFormat('en-US',{minimumFractionDigits:digits,maximumFractionDigits:digits}).format(value);
  }
  function referencePair(name,left,right,unit){
    const ok=v=>typeof v==='number'&&Number.isFinite(v)&&v>=0;
    const max=ok(left)&&ok(right)?Math.max(left,right):0;
    const bar=(label,v)=>`<div class="reference-bar-row"><span>${esc(label)}</span><progress class="reference-progress" aria-label="${esc(label)} ${esc(name)}" max="${max>0?max:1}" value="${ok(v)?v:0}"></progress><strong>${ok(v)?referenceNumber(v,unit==='mm'?3:1)+' '+esc(unit):'N/A'}</strong></div>`;
    return `<div class="reference-comparison"><h3>${esc(name)} — left / right</h3>${bar('Left',left)}${bar('Right',right)}</div>`;
  }
  function renderReference(){
    if(!['administrator','data_analyst'].includes(state.user?.role)){
      byId('main').innerHTML='<section class="card"><p>Not authorized.</p></section>';return;
    }
    const samples=Array.isArray(state.referenceSamples)?state.referenceSamples:[];
    let html=title('FreeSurfer Reference Biomarkers',
      'Technical sample statistics from FreeSurfer bert. Read-only; NOT patient data.',button('Refresh','refresh'));
    html+=`<div class="reference-warning" role="note"><strong>REFERENCE SAMPLE ONLY · NOT FOR CLINICAL USE</strong><p>No MCI Patient or MRI exam is associated with these values. Historical segmentation execution in this project is <b>UNKNOWN / NOT VERIFIED</b>. These are FreeSurfer bundled example outputs, not normal ranges or a clinical diagnosis.</p></div>`;
    if(state.referenceLoading){html+='<section class="card" role="status">Loading reference biomarkers...</section>';}
    else if(state.referenceError){html+=`<section class="card" role="alert">Reference biomarkers unavailable: ${esc(state.referenceError)}. Use Refresh to retry.</section>`;}
    else if(!samples.length){html+='<section class="card"><h2>Reference samples</h2><p class="subtle">No imported FreeSurfer reference samples yet. Import the bundled bert .stats through the internal backend CLI first.</p></section>';}
    for(const doc of samples){
      // An unexpected association should never be displayed as a valid reference record.
      if(doc.clinical_use!==false||doc.patient_id!==null||doc.mri_exam_id!==null||doc.segmentation_run_in_this_project!==false){
        html+='<section class="card"><p class="callout warn">Unexpected provenance or clinical attribution. This reference record is withheld from display.</p></section>';continue;
      }
      const b=doc.biomarkers||{},provenance=doc.source_stats_provenance||{};
      html+=`<section class="card reference-sample" aria-label="FreeSurfer reference sample ${esc(doc.source_subject)}">
        <div class="card-title"><div><h2>Reference subject: ${esc(doc.source_subject)}</h2><p class="mini">Record #${fmt(doc.id)} · Source: ${fmt(doc.source_type)} · Parser ${fmt(doc.parser_version)}</p></div><span class="chip pending">Not patient data</span></div>
        <div class="reference-metadata"><div><span>Patient ID</span><strong>None (unlinked)</strong></div><div><span>MRI exam ID</span><strong>None (unlinked)</strong></div><div><span>Clinical use</span><strong>No</strong></div><div><span>Segmentation run here</span><strong>UNKNOWN / NOT VERIFIED</strong></div></div>
        <h3>Extracted measurements</h3><p class="mini">Values reflect the reference .stats files. No normative interpretation or patient-level comparison is provided.</p>
        <div class="reference-metrics">${referenceMeasures.map(([key,label,unit,digits])=>`<div class="reference-metric"><span>${esc(label)}</span><strong>${referenceNumber(b[key],digits)}</strong><small>${esc(unit)}</small></div>`).join('')}</div>
        <div class="reference-pairs">${referencePair('Hippocampus volume',b.left_hippocampus_volume_mm3,b.right_hippocampus_volume_mm3,'mm³')}${referencePair('Mean cortical thickness',b.left_cortex_mean_thickness_mm,b.right_cortex_mean_thickness_mm,'mm')}</div>
        <details class="reference-provenance"><summary>Source provenance, SHA-256 and parser warnings</summary>
          <p class="callout warn">Historical execution gate: BLOCKED. The legacy API boolean is not historical evidence. ${fmt(doc.segmentation_execution_note || 'No independently attested project execution history is available.')}</p>
          <p><strong>Source file fingerprint:</strong> <code>${fmt(doc.source_stats_fingerprint)}</code></p>
          ${rows(['FreeSurfer stats file','SHA-256'],['aseg.stats','lh.aparc.stats','rh.aparc.stats'].map(name=>`<tr><td><code>${esc(name)}</code></td><td><code>${fmt(provenance[name]?.sha256)}</code></td></tr>`))}
          <p class="mini">Imported at: ${fmt(doc.imported_at)}. Source file digests are recorded for traceability, not for diagnosing clinical accuracy.</p>
          <h3>Warnings</h3><ul>${(Array.isArray(doc.warnings)?doc.warnings:[]).map(w=>`<li>${esc(w)}</li>`).join('')}</ul>
        </details>
      </section>`;
    }
    html+='<p class="portal-foot">Reference-only workspace · API enforces role-based access · Never link bert metrics to MCI Patient records</p>';
    byId('main').innerHTML=html;
  }
  function adminForm(){
    const draft=state.adminDraft;if(!draft)return '';
    const v=draft.values||{},kind=draft.kind;let body='',heading='';
    if(kind==='user'){
      heading='Create synthetic user';
      body=field('Email','email','email',v.email||'','required')+field('Display name','display_name','text',v.display_name||'','required maxlength="120"')+
        field('Initial password (12+ characters)','password','password',v.password||'','required minlength="12" autocomplete="new-password"')+choice('Role','role',Object.keys(roles),v.role||'clinical_staff');
    }else{
      heading=kind==='grant'?'Grant patient access':'Revoke patient access';
      if(kind==='grant'){
        const users=state.admin.users.filter(u=>u.active&&['clinical_staff','neurologist'].includes(u.role));
        body=field('Known patient ID (no clinical read access)','patient_id','text',v.patient_id||'','required pattern="MCI-[0-9]{5}"')+
          `<div class="field"><label for="grant-clinician">Active clinician</label><select id="grant-clinician" name="clinician_id" required><option value="">Choose a clinician</option>${users.map(u=>`<option value="${u.id}" ${String(v.clinician_id)===String(u.id)?'selected':''}>${esc(u.email)} - ${esc(roles[u.role])}</option>`).join('')}</select></div>`;
      }else body=`<p class="field wide">Revoke grant ${esc(draft.id)} for ${esc(draft.patientId)}. Existing history will be retained.</p>`;
      body+=area('Reason (5+ characters)','reason',v.reason||'').replace('<textarea ','<textarea required minlength="5" maxlength="500" ');
    }
    return `<section class="card"><h2>${heading}</h2><form data-form="admin-${kind}" class="grid">${body}<div class="field wide row"><button type="submit" class="btn primary" ${state.adminBusy?'disabled':''}>${state.adminBusy?'Saving...':heading}</button>${button('Cancel','cancel-admin',state.adminBusy?'disabled':'')}</div></form></section>`;
  }
  function auditContext(event){
    try{const data=JSON.parse(event.details);if(data.contract==='mri-create-v1')return 'MRI '+data.mri_exam_id+' registered; safe submission retries enabled.';}catch(_){}
    return event.details||'';
  }
  function renderAdmin(){
    const a=state.admin,tab=state.tab;
    const titles={overview:'System Overview',users:'User Management',grants:'Patient Access',audit:'Audit Logs',reference:'Reference Biomarkers'};
    let html=title(titles[tab]||'Administrator','Administration only. Patient access decisions do not grant this role clinical read access.',button('Refresh','refresh',state.pageLoading||state.adminBusy?'disabled':''));
    html+='<div class="top-strip">Administrator - server-enforced permissions - explicit patient authorization</div>';
    if(tab==='reference'){renderReference();return;}
    if(state.pageLoading)html+='<section class="card" role="status">Loading administration records...</section>';
    if(state.pageError)html+=`<section class="card" role="alert">Administration unavailable: ${esc(state.pageError)}. Use Refresh to retry; no fallback records are shown.</section>`;
    if(a){
      if(tab==='overview')html+=`<div class="stat-grid">${Object.entries(a.overview).map(([k,v])=>`<div class="card stat"><div class="number">${fmt(v)}</div><div class="label">${esc(k.replaceAll('_',' '))}</div></div>`).join('')}</div>`;
      if(tab==='users')html+=`<section class="card"><div class="card-title"><h2>Users</h2>${button('Create user','new-user',state.adminBusy?'disabled':'')}</div>${rows(['User','Role','Status',''],a.users.map(u=>`<tr data-user-id="${u.id}"><td>${esc(u.email)}<br><small>${esc(u.display_name)}</small></td><td>${fmt(roles[u.role])}</td><td>${badge(u.active?'Active':'Disabled')}</td><td>${u.id===state.user.id?'Current Admin':button(u.active?'Disable':'Enable','toggle-user',`data-id="${u.id}" data-active="${u.active?'false':'true'}" ${state.adminBusy?'disabled':''}`)}</td></tr>`))}</section>`;
      if(tab==='grants')html+=`<section class="card"><div class="card-title"><h2>Explicit patient grants</h2>${button('Grant access','new-grant',state.adminBusy?'disabled':'')}</div><p class="workflow-hint">Enter the patient ID supplied by Clinical Staff. Creation never grants access. Only the selected active clinician receives access.</p>${rows(['Grant / patient','Clinician','Status','Authorization / revocation',''],a.grants.map(g=>{const u=a.users.find(x=>x.id===g.clinician_id);return `<tr data-grant-id="${g.id}"><td>${g.id}<br><code>${esc(g.patient_id)}</code></td><td>${esc(u?.email||'User '+g.clinician_id)}</td><td>${badge(g.status)}</td><td>Admin ${g.authorized_by_id}: ${fmt(g.authorized_at)}<br>${g.revoked_at?'Revoked by '+g.revoked_by_id+': '+esc(g.revoked_at):'Not revoked'}<br>${esc(g.reason)}</td><td>${g.status==='Active'?button('Revoke','revoke-grant',`data-id="${g.id}" ${state.adminBusy?'disabled':''}`):'History retained'}</td></tr>`;}))}</section>`;
      if(tab==='audit')html+=`<section class="card"><h2>Recent audit events (latest 100)</h2>${rows(['Time / actor','Event','Resource / context'],a.events.map(x=>`<tr data-audit-id="${x.id}"><td>${esc(x.timestamp)}<br>${esc(x.actor_role)} / User ${x.actor_user_id}</td><td>${esc(x.action)}<br>${esc(x.result)}</td><td>${esc(x.resource)}<br>${esc(auditContext(x))}</td></tr>`))}</section>`;
      html+=adminForm();
    }
    html+='<p class="portal-foot">Synthetic administration only - no clinical records available to this role</p>';byId('main').innerHTML=html;
  }
  function renderAnalyst(){
    if(state.tab==='reference'){ renderReference(); return; }
    let html=title('Data Analyst','Aggregate analytics only; no identifiable patient records.',button('Refresh','refresh',state.pageLoading?'disabled':''));
    if(state.pageLoading)html+='<section class="card" role="status">Loading cohort summary...</section>';
    if(state.pageError)html+=`<section class="card" role="alert">Cohort summary unavailable: ${esc(state.pageError)}. Use Refresh to retry.</section>`;
    if(state.analyst){
      const d=state.analyst;
      html+=`<section class="card"><h2>Cohort summary</h2><p>Suppression: ${badge(d.suppressed?'Enabled':'Not required')}</p><p>Minimum cohort size: <b>${fmt(d.minimum_cohort_size)}</b></p><p>Active patients: <b>${fmt(d.active_patients)}</b></p><p>MRI metadata records: <b>${fmt(d.mri_metadata_records)}</b></p><p class="callout">Small cohorts are suppressed by the API. The portal cannot retrieve patient-level data for this role.</p></section>`;
    }
    byId('main').innerHTML=html;
  }
  function render(){ renderChrome(); if(!state.user) return renderLogin(); if(isClinical()) return renderPatients(); if(state.user.role==='administrator') return renderAdmin(); return renderAnalyst(); }
  function activeReview(review){return state.review===review && state.token===review.token && state.patient?.id===review.patientId && state.tab==='mri';}
  function reviewMarkup(review){
    let html=`<section class="card mri-review-workspace" data-review-exam="${esc(review.examId)}"><div class="heading"><div><h2>MRI metadata/workflow review</h2><p>Patient ${esc(review.patientId)} · MRI ${esc(review.examId)}</p></div><div class="row">${button('Refresh review','refresh-review',review.loading||review.busy?'disabled':'')}${button('Close review','close-review')}</div></div>`;
    html+='<p class="callout warn">SYNTHETIC METADATA/WORKFLOW REVIEW ONLY — not image interpretation or diagnosis. Source verification is NOT VERIFIED by this review API. FreeSurfer processing is Pending Integration; this screen supplies no segmentation results. Metadata Verified does not mean image quality or processing passed.</p>';
    if(review.message)html+=`<p class="review-message" role="status">${esc(review.message)}</p>`;
    if(review.loading)html+='<p role="status">Loading MRI review context...</p>';
    if(review.busy)html+='<p role="status">Saving metadata review...</p>';
    if(review.error)html+=`<p class="callout warn" role="alert">MRI review unavailable: ${esc(review.error)}. Refresh review to reconcile persisted history before retrying.</p>`;
    if(review.exam && Array.isArray(review.items) && Array.isArray(review.work)){
      const exam=review.exam,latest=review.items[0];
      html+=`<div class="review-metadata"><h3>MRI examination detail</h3><p>${esc(exam.file_name)} · ${esc(exam.sequence)} · Acquired ${esc(exam.acquisition_date)} · Declared size ${fmt(exam.file_size_bytes)} bytes</p><p>Persisted MRI status: ${esc(exam.status)} · Declared SHA-256: ${fmt(exam.sha256)}</p><p>${fmt(exam.notes)}</p></div><h3>Linked work requests</h3>`;
      html+=rows(['Request','Kind','Persisted status','Prerequisites'],review.work.map(x=>`<tr data-review-work="${esc(x.id)}"><td>${esc(x.id)}</td><td>${esc(x.kind)}</td><td>${esc(x.status)}</td><td>${fmt(x.prerequisites)}</td></tr>`));
      html+=`<h3>Metadata review history</h3><p class="review-latest">Latest metadata decision: ${latest?esc(latest.decision):'Not reviewed'}</p>`;
      html+=rows(['Review ID','Metadata decision','Reviewer','Reviewed at','Notes'],review.items.map(x=>`<tr data-review-id="${esc(x.id)}"><td>${fmt(x.id)}</td><td>${esc(x.decision)}</td><td>User ${fmt(x.reviewed_by_id)}</td><td>${fmt(x.reviewed_at)}</td><td>${esc(x.notes)}</td></tr>`));
      if(neuro()){
        const draft=review.draft||{};
        html+=`<form data-form="review" class="grid">${choice('Metadata review decision','decision',['Metadata Verified','Needs Correction'],draft.decision||latest?.decision||'Metadata Verified')}<div class="field wide"><label for="review-notes">Metadata/workflow notes</label><textarea id="review-notes" name="notes" required minlength="5" maxlength="1000">${esc(draft.notes||'')}</textarea></div><p class="field wide mini">Append a metadata review using the loaded history version. Existing history is not overwritten.</p><div class="field wide"><button class="btn primary" type="submit" ${review.busy?'disabled':''}>${review.busy?'Saving review...':'Save metadata review'}</button></div></form>`;
      }
    }
    return html+'</section>';
  }
  function checkedReview(doc,review){
    if(!doc || !Number.isInteger(doc.id) || doc.mri_exam_id!==review.examId || !['Metadata Verified','Needs Correction'].includes(doc.decision) ||
      typeof doc.notes!=='string' || !Number.isInteger(doc.reviewed_by_id) || typeof doc.reviewed_at!=='string')
      throw new Error('Review response does not match the selected MRI or metadata contract');
    return doc;
  }
  async function loadReview(review){
    if(!activeReview(review))return false;
    review.loading=true;review.error=null;review.exam=null;review.work=null;review.items=null;render();
    try{
      const path='/mri-scans/'+encodeURIComponent(review.examId);
      const [exam,work,items]=await Promise.all([api(path),api(path+'/work-requests'),api(path+'/metadata-reviews')]);
      if(!activeReview(review))return false;
      if(!exam || exam.id!==review.examId || exam.patient_id!==review.patientId || !Array.isArray(work)||!Array.isArray(items))
        throw new Error('MRI review context does not match the selected patient');
      work.forEach(x=>checkedWork(x,review));items.forEach(x=>checkedReview(x,review));
      review.exam=exam;review.work=work;review.items=items;
      const latest=items[0];
      if(review.draft&&latest&&latest.reviewed_by_id===state.user.id&&latest.notes===review.draft.notes.trim()&&latest.decision===review.draft.decision){
        review.draft=null;review.message='Matching metadata review is already persisted; no automatic resubmission.';
      }
      return true;
    }catch(error){if(activeReview(review))review.error=error.message;return false;}
    finally{if(activeReview(review)){review.loading=false;render();}}
  }
  async function openReview(examId){
    const exam=state.details?.mri.find(x=>x.id===examId&&x.patient_id===state.patient?.id);
    if(!exam)throw new Error('Select an MRI in the current patient context');
    state.form=null;state.work=null;
    if(state.review?.examId===examId){if(!state.review.loading&&!state.review.busy)await loadReview(state.review);return;}
    const review={examId,patientId:exam.patient_id,token:state.token,exam:null,work:null,items:null,draft:null,message:null,error:null,loading:false,busy:false};
    state.review=review;await loadReview(review);
  }
  async function saveReview(form){
    const review=state.review;
    if(!neuro())throw new Error('Neurologist role required');
    if(!review||!activeReview(review)||review.busy||review.loading||review.error||!Array.isArray(review.items))return;
    const draft={decision:formValue(form,'decision'),notes:formValue(form,'notes')};
    const expected=review.items[0]?.id??null;
    review.draft=draft;review.busy=true;review.message=null;render();
    try{
      const doc=checkedReview(await api('/mri-scans/'+encodeURIComponent(review.examId)+'/metadata-reviews','POST',{...draft,expected_review_id:expected}),review);
      if(!activeReview(review))return;
      review.draft=null;review.message='Metadata review #'+doc.id+' saved. This is not image interpretation or processing completion.';
      await loadReview(review);
      if(activeReview(review))notify('Saved through FastAPI / SQLite: metadata review #'+doc.id+'. No processing started.');
    }catch(error){
      if(!activeReview(review))return;
      review.exam=null;review.work=null;review.items=null;
      if(error.message.startsWith('409 ') || error.message.startsWith('412 ') || error.message.startsWith('428 ')){
        review.message='Review history changed. Inspect the refreshed history and your draft before explicitly resubmitting.';
        await loadReview(review);
      }else review.error=error.message;
    }finally{if(activeReview(review)){review.busy=false;render();}}
  }
  // Request records have their own UI state. No queue/worker endpoint is called here.
  function activeWork(work){return state.work===work && state.token===work.token && state.patient?.id===work.patientId && state.tab==='mri';}
  function workMarkup(work){
    let html=`<section class="card work-requests" data-work-exam="${esc(work.examId)}"><div class="heading"><div><h2>FreeSurfer work requests</h2><p>Patient ${esc(work.patientId)} · MRI ${esc(work.examId)}</p></div><div class="row">${button('Refresh requests','refresh-work',work.busy||work.loading?'disabled':'')}${button('Close requests','close-work')}</div></div>`;
    html+='<p class="callout warn">REQUEST RECORD ONLY — not a processing execution. Source-file availability is not verified here. The separate FreeSurfer dry-run requires T1w MRI metadata and a validated NIfTI upload. This workflow does not queue or launch processing.</p>';
    if(work.message)html+=`<p class="work-message" role="status">${esc(work.message)}</p>`;
    if(work.loading)html+='<p role="status">Loading work requests...</p>';
    if(work.busy)html+='<p role="status">Recording request...</p>';
    if(work.error)html+=`<p class="callout warn" role="alert">Work requests unavailable: ${esc(work.error)}. Refresh requests to reconcile persisted records before retrying.</p>`;
    if(Array.isArray(work.items)){
      html+=rows(['Request ID','Type','Persisted status','Requester','Created at',''],work.items.map(x=>`<tr data-work-id="${esc(x.id)}"><td><code>${esc(x.id)}</code></td><td>${esc(x.kind)}</td><td>${badge(x.status)}</td><td>User ${fmt(x.requested_by_id)}</td><td>${fmt(x.created_at)}</td><td>${button('View request','work-detail',`data-id="${esc(x.id)}" ${work.busy||work.loading?'disabled':''}`)}</td></tr>`));
      if(staff()&&!work.loading&&!work.error&&!work.confirmedId&&!work.items.some(x=>x.kind==='FreeSurfer'))
        html+=button('Record FreeSurfer request','confirm-work',work.busy?'disabled':'','btn primary');
    }
    if(work.detail)html+=`<div class="work-detail"><h3>Persisted request ${esc(work.detail.id)}</h3><p>MRI: ${esc(work.detail.mri_exam_id)} · Status: ${esc(work.detail.status)}</p><p>Requester: ${fmt(work.detail.requested_by_id)} · Created: ${fmt(work.detail.created_at)}</p><p>${fmt(work.detail.prerequisites)}</p></div>`;
    return html+'</section>';
  }
  function checkedWork(doc,work){
    if(!doc || typeof doc.id!=='string' || doc.mri_exam_id!==work.examId || doc.status!=='Pending Integration' ||
      !['FreeSurfer','NIfTI Header Validation'].includes(doc.kind) || typeof doc.requested_by_id!=='number' || typeof doc.created_at!=='string')
      throw new Error('Work request response does not match the selected MRI or contract');
    return doc;
  }
  async function loadWork(work){
    if(!activeWork(work))return false;
    work.loading=true;work.error=null;work.items=null;work.detail=null;render();
    try {
      const items=await api('/mri-scans/'+encodeURIComponent(work.examId)+'/work-requests');
      if(!activeWork(work))return false;
      if(!Array.isArray(items))throw new Error('Invalid work request list');
      items.forEach(x=>checkedWork(x,work));work.items=items;return true;
    } catch(error){if(activeWork(work))work.error=error.message;return false;}
    finally{if(activeWork(work)){work.loading=false;render();}}
  }
  async function openWork(examId){
    const exam=state.details?.mri.find(x=>x.id===examId && x.patient_id===state.patient?.id);
    if(!exam)throw new Error('Select an MRI in the current patient context');
    state.review=null;
    if(state.work?.examId===examId){if(!state.work.busy&&!state.work.loading)await loadWork(state.work);return;}
    const work={examId,patientId:exam.patient_id,token:state.token,items:null,detail:null,error:null,message:null,busy:false,loading:false,confirmedId:null};
    state.work=work;await loadWork(work);
  }
  async function recordWork(){
    const work=state.work;
    if(!staff())throw new Error('Clinical Staff role required');
    if(!work||!activeWork(work)||work.busy||work.loading||work.error||!Array.isArray(work.items)||work.confirmedId||work.items.some(x=>x.kind==='FreeSurfer'))return;
    work.busy=true;work.error=null;work.message=null;render();
    try {
      const saved=checkedWork(await api('/mri-scans/'+encodeURIComponent(work.examId)+'/work-requests','POST',{kind:'FreeSurfer'}),work);
      if(!activeWork(work))return;
      work.confirmedId=saved.id;work.message='Request '+saved.id+' recorded. This action recorded intent only; no job was queued.';
      await loadWork(work);
    } catch(error){
      if(!activeWork(work))return;
      work.items=null;
      if(error.message.startsWith('409 ')){
        work.message='A request of this kind already exists. Showing persisted records; no duplicate was created.';
        await loadWork(work);
      } else work.error=error.message;
    } finally{if(activeWork(work)){work.busy=false;render();}}
  }
  async function loadPatients(){ state.patients=await api('/patients?limit=100&offset=0'); }
  async function loadPatient(id){
    const p=encodeURIComponent(id);
    const request=++state.patientRequest, token=state.token;
    state.patientTarget=id; state.patient=null; state.details=null; state.history=null; state.work=null; state.review=null;
    state.patientLoading=true; state.patientError=null; render();
    try {
      const [patient,assessments,confirmations,recommendations,appointments,mri]=await Promise.all([
      api('/patients/'+p),api('/patients/'+p+'/assessments'),api('/patients/'+p+'/clinical-confirmations'),
      api('/patients/'+p+'/recommendations'),api('/patients/'+p+'/appointments'),api('/patients/'+p+'/mri-scans'),
    ]);
      if(request!==state.patientRequest || token!==state.token)return;
      if(patient.id!==id || !Array.isArray(mri) || mri.some(x=>!x || x.patient_id!==id))
        throw new Error('MRI response does not match the selected patient');
      state.patient=patient; state.details={assessments,confirmations,recommendations,appointments,mri};
    } catch(error) {
      if(request!==state.patientRequest || token!==state.token)return;
      state.patient=null;state.details=null;state.patientError=error.message;
      throw error;
    } finally {
      if(request===state.patientRequest && token===state.token){state.patientLoading=false;render();}
    }
  }
  async function refresh(){
    if(!state.user) return;
    if(isClinical()){ const selected=state.patient?.id||state.patientTarget;await loadPatients();if(selected)await loadPatient(selected); }
    else if(state.tab==='reference' && ['administrator','data_analyst'].includes(state.user.role)) {
      state.referenceSamples=null; state.referenceError=null; state.referenceLoading=true; render();
      try {
        state.referenceSamples=await api('/research-samples/biomarkers');
        if(!Array.isArray(state.referenceSamples))throw new Error('Invalid reference response');
        for(const doc of state.referenceSamples){
          if(!doc || typeof doc!=='object' || !doc.biomarkers || typeof doc.biomarkers!=='object' ||
            referenceMeasures.some(([key])=>!Object.hasOwn(doc.biomarkers,key) ||
              (doc.biomarkers[key]!==null && (typeof doc.biomarkers[key]!=='number' || !Number.isFinite(doc.biomarkers[key]) || doc.biomarkers[key]<0))))
            throw new Error('Invalid reference measurements');
        }
      } catch(error) {
        state.referenceSamples=null; state.referenceError=error.message; throw error;
      } finally {state.referenceLoading=false; render();}
    } else {
      const request=++state.pageRequest,token=state.token,tab=state.tab,role=state.user.role;
      state.pageLoading=true;state.pageError=null;state.admin=null;state.analyst=null;render();
      try{
        const data=role==='administrator'?await Promise.all([api('/admin/overview'),api('/users'),api('/audit-events?limit=100'),tab==='grants'?api('/admin/patient-access-grants'):Promise.resolve([])]):await api('/analytics/cohort-summary');
        if(request!==state.pageRequest||token!==state.token||tab!==state.tab)return;
        if(role==='administrator'){const [overview,users,events,grants]=data;if(!overview||![users,events,grants].every(Array.isArray))throw new Error('Invalid administration response');state.admin={overview,users,events,grants};}
        else {if(!data||typeof data.suppressed!=='boolean')throw new Error('Invalid cohort response');state.analyst=data;}
      }catch(error){if(request===state.pageRequest&&token===state.token)state.pageError=error.message;throw error;}
      finally{if(request===state.pageRequest&&token===state.token){state.pageLoading=false;render();}}
    }
    render();
  }
  async function handleAction(el){
    const action=el.dataset.action;
    if(action==='logout') {let revoked=true;try{if(state.token)await api('/auth/logout','POST');}catch(_){revoked=false;}resetSession();render();notify(revoked?'Signed out.':'Signed out locally. Server session revocation could not be confirmed.',!revoked);return;}
    if(action==='refresh'){await refresh();notify('Data refreshed from SQLite.');return;}
    if(action==='tab'){if(state.adminBusy||state.mriSaving)return;if(el.dataset.tab!=='mri')clearViewer();state.adminDraft=null;state.tab=el.dataset.tab;await refresh();return;}
    if(action==='choose-patient'){clearViewer();state.patientRequest++;state.patient=null;state.details=null;state.patientTarget=null;state.patientLoading=false;state.patientError=null;state.form=null;state.history=null;state.work=null;state.review=null;state.tab='patients';await loadPatients();render();return;}
    if(action==='view-patient'){clearViewer();state.form=null;await loadPatient(el.dataset.id);render();return;}
    if(action==='refresh-detail'){await loadPatient(state.patient.id);render();return;}
    if(action==='retry-patient'){if(state.patientTarget)await loadPatient(state.patientTarget);return;}
    if(action==='new-patient'){state.form={kind:'new-patient'};render();return;}
    if(action==='edit-patient'){state.form={kind:'edit-patient'};render();return;}
    if(action==='cancel-form'){state.form=null;render();return;}
    if(action==='new-assessment'){state.form={kind:'assessment',heading:'New Assessment'};render();return;}
    if(action==='new-confirm'){state.form={kind:'confirm',heading:'Neurologist clinical confirmation'};render();return;}
    if(action==='new-recommend'){state.form={kind:'recommend',heading:'Neurologist follow-up recommendation'};render();return;}
    if(action==='new-mri'){state.form={kind:'mri',heading:'Register MRI Metadata (no image uploaded)',submissionKey:crypto.randomUUID()};render();return;}
    if(action==='edit-mri-notes'){
      if(!staff())throw new Error('Clinical Staff role required');
      const record=state.details?.mri.find(x=>x.id===el.dataset.id && x.patient_id===state.patient?.id);
      if(!record)throw new Error('Select an MRI in the current patient context');
      state.form={kind:'mri-notes',heading:'Edit MRI metadata notes',record};render();return;
    }
    if(action==='new-appointment'){state.form={kind:'appointment',heading:'Book appointment'};render();return;}
    if(action==='book-rec'){const rec=state.details.recommendations.find(x=>x.id===el.dataset.id);state.form={kind:'appointment',heading:'Book recommended appointment',recommendation:rec};render();return;}
    if(action==='edit-assessment'){const a=state.details.assessments.find(x=>x.id===el.dataset.id);state.form={kind:'edit-assessment',heading:'Edit draft Assessment',record:a};render();return;}
    if(action==='save-assessment'){await api('/assessments/'+encodeURIComponent(el.dataset.id)+'/save','POST');await loadPatient(state.patient.id);render();notify('Assessment saved as immutable snapshot.');return;}
    if(action==='amend-assessment'){const a=await api('/assessments/'+encodeURIComponent(el.dataset.id)+'/amend','POST');await loadPatient(state.patient.id);state.form={kind:'edit-assessment',heading:'Edit Amendment v'+a.version,record:a};render();notify('Amendment draft created: '+a.id);return;}
    if(action==='versions'){
      const a=await api('/assessments/'+encodeURIComponent(el.dataset.id)+'/versions');
      state.history={title:'Saved assessment versions',html:rows(['Version','MoCA','MMSE','Saved by'],a.map(v=>`<tr><td>v${fmt(v.version)}</td><td>${fmt(v.snapshot?.values?.MOCA?.v)}</td><td>${fmt(v.snapshot?.values?.MMSE?.v)}</td><td>User ${fmt(v.saved_by_id)}</td></tr>`))};render();return;
    }
    if(action==='ml-select' || action==='ml-check'){
      const patientId=state.patient?.id, token=state.token, request=state.patientRequest;
      if(!patientId)throw new Error('Select an authorized patient first');
      const current=()=>state.patient?.id===patientId && state.token===token && state.patientRequest===request && state.history===panel;
      const retry=action==='ml-select'?button('Retry selection','ml-select',`data-id="${esc(el.dataset.id)}"`):button('Retry readiness','ml-check',`data-version="${esc(el.dataset.version)}"`);
      const panel={title:'Research ML — unavailable',html:'<p role="status">Loading saved input selection...</p>'};state.history=panel;render();
      try{
        if(action==='ml-select'){
          const versions=await api('/assessments/'+encodeURIComponent(el.dataset.id)+'/versions');
          if(!current())return;
          panel.html='<p>MODEL_NOT_READY. Research only. No inference or predictions. Select an explicit immutable assessment version; this is not a validated model visit or landmark.</p>'+rows(['Saved version','Assessment date',''],versions.map(v=>`<tr><td>v${fmt(v.version)} · record ${fmt(v.id)}</td><td>${fmt(v.snapshot?.date)}</td><td>${button('Check readiness only','ml-check',`data-version="${esc(v.id)}"`)}</td></tr>`));
        }else{
          const result=await api('/patients/'+encodeURIComponent(patientId)+'/ml-readiness?assessment_version_id='+encodeURIComponent(el.dataset.version));
          if(!current())return;
          if(!['MODEL_NOT_READY','INSUFFICIENT_DATA'].includes(result.status) || result.inference_enabled!==false || result.patient_id!==patientId)throw new Error('Unexpected readiness response');
          panel.html=`<p class="callout warn" data-ml-status="${esc(result.status)}">${esc(result.status)} — research only. No prediction was generated.</p><p>Saved assessment version: ${fmt(result.assessment_version_id)} · Date: ${fmt(result.assessment_date)} · Alignment: ${esc(result.alignment)}</p><ul>${result.reasons.map(r=>`<li>${esc(r)}</li>`).join('')}</ul><p>Observed measurement fields: ${esc(result.available_measurements.join(', ')||'None')}. Model-required fields are not yet validated.</p>`+retry;
        }
      }catch(error){if(!current())return;panel.html=`<p role="alert">Readiness unavailable: ${esc(error.message)}. No prediction was generated.</p>`+retry;}
      if(current())render();return;
    }
    if(action==='close-history'){state.history=null;render();return;}
    if(action==='new-work'){if(!staff())throw new Error('Clinical Staff role required');await openWork(el.dataset.id);return;}
    if(action==='work-list'){await openWork(el.dataset.id);return;}
    if(action==='confirm-work'){await recordWork();return;}
    if(action==='refresh-work'){if(state.work&&!state.work.busy&&!state.work.loading)await loadWork(state.work);return;}
    if(action==='close-work'){state.work=null;render();return;}
    if(action==='work-detail'){
      const work=state.work;
      if(!work||!activeWork(work)||work.busy||work.loading)return;
      work.detail=null;work.error=null;work.loading=true;render();
      try{const doc=await api('/mri-scans/'+encodeURIComponent(work.examId)+'/work-requests/'+encodeURIComponent(el.dataset.id));if(activeWork(work))work.detail=checkedWork(doc,work);}
      catch(error){if(activeWork(work)){work.error=error.message;work.items=null;}}
      finally{if(activeWork(work)){work.loading=false;render();}}return;
    }
    if(action==='queue-dryrun'){
      const job=await api('/mri-scans/'+encodeURIComponent(el.dataset.id)+'/processing-jobs','POST');
      notify('Dry-run job '+job.id+' queued. It will NOT run automatically. Operator must launch the read-only WSL worker.');
      return;
    }
    if(action==='processing-list'){
      const items=await api('/mri-scans/'+encodeURIComponent(el.dataset.id)+'/processing-jobs');
      state.history={title:'FreeSurfer dry-run jobs (NO recon-all processing)',html:rows(
        ['Job ID','Status','Input readiness','Result'],items.map(x=>`<tr><td><code>${esc(x.id)}</code></td><td>${badge(x.status)}</td><td>${esc(x.input_readiness)}</td><td>${esc(x.summary)}</td></tr>`))};
      render(); return;
    }
    if(action==='open-viewer'){await openViewer(el.dataset.id);return;}
    if(action==='close-viewer'){clearViewer();render();return;}
    if(action==='new-review'){if(!neuro())throw new Error('Neurologist role required');await openReview(el.dataset.id);return;}
    if(action==='review-detail'){await openReview(el.dataset.id);return;}
    if(action==='refresh-review'){if(state.review&&!state.review.loading&&!state.review.busy)await loadReview(state.review);return;}
    if(action==='close-review'){state.review=null;render();return;}
    if(action==='new-user'||action==='new-grant'){if(state.user?.role!=='administrator'||state.adminBusy)return;state.adminDraft={kind:action==='new-user'?'user':'grant',values:{}};render();return;}
    if(action==='cancel-admin'){if(!state.adminBusy){state.adminDraft=null;render();}return;}
    if(action==='revoke-grant'){
      if(state.user?.role!=='administrator'||state.adminBusy)return;
      const g=state.admin?.grants.find(x=>x.id===Number(el.dataset.id)&&x.status==='Active');if(!g)throw new Error('Refresh the current grant before revoking');
      state.adminDraft={kind:'revoke',id:g.id,patientId:g.patient_id,values:{}};render();return;
    }
    if(action==='toggle-user'){
      const id=Number(el.dataset.id), active=el.dataset.active==='true';
      const target=state.admin?.users.find(x=>x.id===id);
      if(!target||id===state.user.id)throw new Error('Cannot modify current administrator');
      if(!confirm(`${active?'Enable':'Disable'} ${target.email}?`))return;
      await api('/admin/users/'+id+'/status','PATCH',{active});await refresh();notify('User status updated in SQLite.');return;
    }
  }
  async function handleSubmit(form){
    const kind=form.dataset.form;
    if(kind.startsWith('admin-')){
      if(state.user?.role!=='administrator')throw new Error('Administrator role required');
      if(state.adminBusy||!state.adminDraft)return;
      const draft=state.adminDraft,token=state.token;draft.values=Object.fromEntries(new FormData(form).entries());state.adminBusy=true;render();
      try{
        const v=draft.values;let saved;
        if(draft.kind==='user')saved=await api('/users','POST',{email:v.email,display_name:v.display_name,password:v.password,role:v.role});
        else if(draft.kind==='grant')saved=await api('/admin/patient-access-grants','POST',{patient_id:v.patient_id,clinician_id:Number(v.clinician_id),reason:v.reason.trim()});
        else saved=await api('/admin/patient-access-grants/'+draft.id,'PATCH',{status:'Revoked',reason:v.reason.trim()});
        if(token!==state.token)return;state.adminDraft=null;
        try{await refresh();}catch(error){notify('Saved record '+saved.id+'. Refresh failed: '+error.message,true);return;}
        notify((draft.kind==='user'?'User created':draft.kind==='grant'?'Patient access granted':'Patient access revoked')+' through FastAPI. Record '+saved.id+'.');
      }finally{if(token===state.token){state.adminBusy=false;render();}}return;
    }
    if(kind==='review'){await saveReview(form);return;}
    if(kind==='login') {
      const login=await api('/auth/login','POST',{email:formValue(form,'email'),password:formValue(form,'password')},false);
      state.token=login.access_token;
      state.user=await api('/auth/me');
      state.tab=isClinical()?'patients':state.user.role==='administrator'?'overview':'analyst';
      await refresh(); notify('Signed in as '+roles[state.user.role]+'.'); return;
    }
    const id=state.patient?.id;
    if(kind==='patient') {
      if(!staff()) throw new Error('Clinical Staff role required');
      const data={id:formValue(form,'id'),age:Number(formValue(form,'age'))||null,sex:formValue(form,'sex'),language:formValue(form,'language'),
        hypertension:formValue(form,'hypertension'),edu_level:formValue(form,'edu_level'),staff:formValue(form,'staff'),notes:formValue(form,'notes')};
      if(formValue(form,'enroll_date'))data.enroll_date=formValue(form,'enroll_date');
      let rec;
      if(state.form?.kind==='edit-patient'){delete data.id;rec=await api('/patients/'+encodeURIComponent(id),'PATCH',data);}
      else rec=await api('/patients','POST',data);
      state.form=null;await loadPatients();
      if(state.patients.some(x=>x.id===rec.id))await loadPatient(rec.id);
      render();notify('Patient saved in SQLite: '+rec.id+'. An Administrator must explicitly grant access before patient workflows are available.');return;
    }
    if(!id)throw new Error('Select a Patient first');
    const p=encodeURIComponent(id), date=formValue(form,'date');
    if(kind==='assessment'||kind==='edit-assessment') {
      const values=kind==='edit-assessment'?{...state.form.record.values}:{}; for(const key of ['MMSE','MOCA']){const v=formValue(form,key);if(v!=='')values[key]={...(values[key]||{}),v:Number(v)};else if(key in values)values[key]={v:null,reason:'Not recorded'};}
      const data={date,type:formValue(form,'type'),values,notes:formValue(form,'notes')};
      const a=kind==='assessment' ? await api('/patients/'+p+'/assessments','POST',data) : await api('/assessments/'+encodeURIComponent(state.form.record.id),'PATCH',data);
      state.form=null;await loadPatient(id);render();notify('Assessment Draft saved to SQLite: '+a.id);return;
    }
    if(kind==='confirm') {
      if(!form.querySelector('[name=reviewed]').checked)throw new Error('Review confirmation must be checked');
      await api('/patients/'+p+'/clinical-confirmations','POST',{status:formValue(form,'status'),rationale:formValue(form,'rationale'),reviewed_source_records:true});
    } else if(kind==='recommend'){
      await api('/patients/'+p+'/recommendations','POST',{date,time:formValue(form,'time'),staff:formValue(form,'staff'),notes:formValue(form,'notes')});
    } else if(kind==='appointment'){
      await api('/patients/'+p+'/appointments','POST',{date,time:formValue(form,'time'),staff:formValue(form,'staff'),notes:formValue(form,'notes'),recommendation_id:state.form.recommendation?.id??null});
    } else if(kind==='mri'||kind==='mri-notes'){
      if(!staff())throw new Error('Clinical Staff role required');
      if(state.mriSaving)return;
      const draft=state.form, token=state.token;
      const values=Object.fromEntries(new FormData(form).entries());
      draft.values=values; state.mriSaving=true; render();
      try {
        let saved;
        if(kind==='mri'){
          const payload={acquisition_date:values.acquisition_date,sequence:values.sequence,file_name:values.file_name,
            file_size_bytes:Number(values.file_size_bytes),notes:values.notes};
          if(values.sha256)payload.sha256=values.sha256;
          draft.submissionKey ||= crypto.randomUUID();
          saved=await api('/patients/'+p+'/mri-scans','POST',payload,true,{'Idempotency-Key':draft.submissionKey});
        } else {
          if(draft.record.patient_id!==id)throw new Error('MRI patient context changed');
          saved=await api('/mri-scans/'+encodeURIComponent(draft.record.id),'PATCH',{notes:values.notes});
        }
        if(!saved||typeof saved.id!=='string'||saved.patient_id!==id)throw new Error('MRI response could not be verified. Keep this form and retry the same submission.');
        if(token!==state.token)return;
        if(state.form===draft)state.form=null;
        if(state.patientTarget===id){
          try{await loadPatient(id);}catch(error){notify('MRI metadata saved: '+saved.id+'. Refresh failed: '+error.message,true);return;}
        }
        notify('MRI metadata saved: '+saved.id+'. Metadata only; no processing started.');
      } finally {state.mriSaving=false;if(token===state.token)render();}
      return;
    } else throw new Error('Unsupported form');
    state.form=null;await loadPatient(id);render();notify('Saved through FastAPI / SQLite.');
  }
  document.addEventListener('click',async event=>{
    const el=event.target.closest('[data-action]'); if(!el)return;
    event.preventDefault(); clearNotice();el.disabled=true;
    try{await handleAction(el);}catch(err){notify(err.message,true);}finally{if(document.contains(el))el.disabled=false;}
  });
  document.addEventListener('input',event=>{
    const el=event.target.closest('input[data-viewer-plane]');if(!el)return;
    const label=byId('viewer-index-'+el.dataset.viewerPlane);if(label)label.textContent=String(Number(el.value)+1);
  });
  document.addEventListener('change',async event=>{
    const el=event.target.closest('input[data-viewer-plane]');if(!el||!state.viewer)return;
    const plane=el.dataset.viewerPlane,index=Number(el.value);
    state.viewer.indices[plane]=index;
    const msg=byId('viewer-load-'+plane);if(msg){msg.hidden=false;msg.textContent='Loading slice…';}
    try{await loadViewerSlice(plane,index);}catch(e){notify(e.message,true);}
  });
  document.addEventListener('submit',async event=>{
    const form=event.target.closest('form[data-form]'); if(!form)return;
    event.preventDefault();clearNotice();
    const submit=form.querySelector('button[type=submit]');if(submit)submit.disabled=true;
    try{await handleSubmit(form);}catch(err){notify(err.message,true);}finally{if(submit&&document.contains(submit))submit.disabled=false;}
  });
  async function init(){
    render();try {const r=await fetch('/health',{cache:'no-store'});const health=await r.json();byId('health').textContent=health.status==='ok'?'FastAPI online · '+health.api:'API status unknown';}
    catch(_) {byId('health').textContent='Backend offline';notify('Cannot connect to backend',true);}
  }
  init();
})();
