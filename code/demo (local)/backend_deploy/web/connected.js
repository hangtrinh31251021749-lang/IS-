/* Stage 05.5A. Synthetic-data API workspace. No localStorage, sessionStorage or cookies. */
(() => {
  'use strict';
  const base = '/api/v1';
  const state = { token: null, user: null, tab: 'patients', patients: [], patient: null,
    details: null, form: null, admin: null, analyst: null, history: null, patientTarget:null, patientRequest:0 };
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
  async function api(path, method='GET', body=null, useToken=true) {
    const patientContext=state.patientTarget;
    const headers = {'Accept':'application/json'};
    if (body !== null) headers['Content-Type']='application/json';
    if (useToken && state.token) headers['Authorization']='Bearer '+state.token;
    let res;
    try { res = await fetch(base+path,{method,headers,body:body===null ? undefined : JSON.stringify(body),cache:'no-store'}); }
    catch(_) { throw new Error('Cannot reach FastAPI. Confirm Uvicorn is running on port 8001.'); }
    const data = res.status===204 ? null : await res.json().catch(()=>null);
    if (!res.ok) {
      if (res.status===401 && path!=='/auth/login') { resetSession(); render(); }
      if(res.status===403&&data?.detail==='No active patient access grant'&&patientContext===state.patientTarget){
        state.patientRequest++;state.patient=null;state.details=null;state.form=null;state.history=null;
        state.patientTarget=null;state.patients=state.patients.filter(x=>x.id!==patientContext);render();
      }
      throw new Error(`${res.status} ${stringifyError(data?.detail)}`);
    }
    return data;
  }
  function resetSession(){ state.token=null; state.user=null; state.patient=null; state.details=null; state.history=null; state.form=null; state.patients=[]; state.admin=null; state.analyst=null; state.tab='patients';state.patientRequest++;state.patientTarget=null; }
  function renderChrome(){
    byId('account').innerHTML = state.user ? `<div class="account"><strong>${esc(state.user.display_name)}</strong><small>${esc(roles[state.user.role] || state.user.role)}</small></div>` : '<div class="account">Not signed in</div>';
    byId('nav').innerHTML = state.user ? [
      ...(isClinical() ? [['patients','Patient workspace']] : []),
      ...(state.user.role==='administrator' ? [['admin','Users & overview']] : []),
      ...(state.user.role==='data_analyst' ? [['analyst','Cohort summary']] : []),
    ].map(([tab,label])=>`<button class="nav-btn ${state.tab===tab?'is-active':''}" data-action="tab" data-tab="${tab}">${esc(label)}</button>`).join('')+button('Sign out','logout','','btn') : '';
  }
  function renderLogin(){
    byId('main').innerHTML=`<section class="card auth-card"><h1>Sign in to the backend</h1><p class="subtle">Use an account you created in Swagger. This form authenticates with FastAPI, not with the old role-switching demo.</p>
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
    const p=state.patient, d=state.details;
    const create=staff()?button('New Patient','new-patient','','btn primary'):'';
    const items=state.patients.map(x=>`<tr><td><code>${esc(x.id)}</code></td><td>${fmt(x.age)}</td><td>${fmt(x.sex)}</td><td>${badge(x.status)}</td><td>${button('View','view-patient',`data-id="${esc(x.id)}"`)}</td></tr>`);
    let html=title('Patient workspace','Live records from FastAPI / SQLite. This is not the localStorage design demo.',create+button('Refresh','refresh'));
    html+=state.form?.kind==='new-patient' || state.form?.kind==='edit-patient' ? patientForm():'';
    html+=`<section class="card"><h2>Patients (first 100)</h2>${rows(['ID','Age','Sex','Status',''],items)}</section>`;
    if(p && d){
      html+=`<section class="card"><div class="heading"><div><h2>${esc(p.id)}</h2><span class="mini">${esc(p.sex)} · Age ${fmt(p.age)} · ${esc(p.status)}</span></div><div class="row">${staff()?button('Edit patient','edit-patient'):''}${button('Refresh record','refresh-detail')}</div></div>`;
      html+=`<h3>Assessment history</h3>${rows(['Assessment','Version','Status','MoCA',''],d.assessments.map(a=>`<tr><td><code>${esc(a.id)}</code></td><td>v${fmt(a.version)}</td><td>${badge(a.status)}</td><td>${fmt(a.values?.MOCA?.v)}</td><td class="row">${staff()&&a.status==='Draft'?button('Save','save-assessment',`data-id="${esc(a.id)}"`):''}${staff()&&a.status==='Saved'?button('Amend','amend-assessment',`data-id="${esc(a.id)}"`):''}${staff()&&a.status==='Draft'?button('Edit scores','edit-assessment',`data-id="${esc(a.id)}"`):''}${button('Versions','versions',`data-id="${esc(a.id)}"`)}</td></tr>`))}
      ${staff()?button('Add Assessment','new-assessment'):''}`;
      html+=`<h3>Clinical confirmations</h3>${rows(['Status','Evidence version','Reviewed by'],d.confirmations.map(x=>`<tr><td>${badge(x.status)}</td><td>${fmt(x.evidence_version_id)}</td><td>User ${fmt(x.confirmed_by_id)}</td></tr>`))}${neuro()?button('Confirm clinical status','new-confirm'):''}`;
      html+=`<h3>Follow-up recommendations</h3>${rows(['Date / time','Status','Appointment',''],d.recommendations.map(x=>`<tr><td>${esc(x.date)} ${esc(x.time)}</td><td>${badge(x.status)}</td><td><code>${fmt(x.appointment_id)}</code></td><td>${staff()&&x.status==='Pending Coordinator Review'?button('Book appointment','book-rec',`data-id="${esc(x.id)}"`):''}</td></tr>`))}${neuro()?button('Recommend follow-up','new-recommend'):''}`;
      html+=`<h3>Appointments</h3>${rows(['Date / time','Staff','Status','Recommendation'],d.appointments.map(x=>`<tr><td>${esc(x.date)} ${esc(x.time)}</td><td>${fmt(x.staff)}</td><td>${badge(x.status)}</td><td><code>${fmt(x.recommendation_id)}</code></td></tr>`))}${staff()?button('Book without recommendation','new-appointment'):''}`;
      html+=`<h3>MRI Metadata (no image uploaded)</h3>${rows(['MRI ID','Sequence','Filename','Status',''],d.mri.map(x=>`<tr><td><code>${esc(x.id)}</code></td><td>${esc(x.sequence)}</td><td>${esc(x.file_name)}</td><td>${badge(x.status)}</td><td class="row">${button('Work requests','work-list',`data-id="${esc(x.id)}"`)}${staff()?button('Request work','new-work',`data-id="${esc(x.id)}"`):''}${neuro()?button('Review metadata','new-review',`data-id="${esc(x.id)}"`):''}</td></tr>`))}${staff()?button('Register MRI metadata','new-mri'):''}`;
      html+='</section>';
      if(state.form && !['new-patient','edit-patient'].includes(state.form.kind)) html+=renderClinicalForm(state.form);
      if(state.history) html+=`<section class="card"><div class="heading"><h2>${esc(state.history.title)}</h2>${button('Close','close-history')}</div>${state.history.html}</section>`;
    }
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
      content=field('Acquisition date','acquisition_date','date',today,'required')+choice('Sequence','sequence',['T1w','T2w','FLAIR','Other'],'T1w')+field('Synthetic filename (.nii or .nii.gz)','file_name','text','synthetic_T1w.nii.gz','required')+field('File size bytes (metadata only)','file_size_bytes','number','8192','min="1" required')+area('Notes','notes','Synthetic MRI metadata only; no binary scan uploaded.');
    } else if(f.kind==='review') {
      content=choice('Metadata review decision','decision',['Metadata Verified','Needs Correction'],'Metadata Verified')+area('Notes','notes','Metadata fields reviewed; imaging quality has not been assessed.');
    }
    return `<section class="card"><h2>${esc(f.heading)}</h2><form data-form="${esc(f.kind)}" class="grid">${content}<div class="field wide row"><button class="btn primary" type="submit">Submit to FastAPI</button>${button('Cancel','cancel-form')}</div></form></section>`;
  }
  function renderAdmin(){
    const a=state.admin;
    let html=title('Administrator','Aggregate system overview and account management. Administrator cannot read patient records.',button('Refresh','refresh'));
    if(a){
      html+=`<div class="stat-grid">${Object.entries(a.overview).map(([k,v])=>`<div class="card stat"><div class="number">${fmt(v)}</div><div class="label">${esc(k.replaceAll('_',' '))}</div></div>`).join('')}</div>`;
      html+=`<section class="card"><h2>Users</h2>${rows(['User','Role','Status',''],a.users.map(u=>`<tr><td>${esc(u.email)}<br><small>${esc(u.display_name)}</small></td><td>${fmt(roles[u.role])}</td><td>${badge(u.active?'Active':'Disabled')}</td><td>${u.id===state.user.id?'Current Admin':button(u.active?'Disable':'Enable','toggle-user',`data-id="${u.id}" data-active="${u.active?'false':'true'}"` )}</td></tr>`))}</section>`;
      html+=`<section class="card"><h2>Recent audit events</h2>${rows(['Event','Actor','Resource'],a.events.map(x=>`<tr><td>${esc(x.action)}</td><td>${esc(x.actor_role)}</td><td>${esc(x.resource)}</td></tr>`))}</section>`;
    }
    byId('main').innerHTML=html;
  }
  function renderAnalyst(){
    let html=title('Data Analyst','Privacy-preserving aggregate analytics only; no identifiable patient records.',button('Refresh','refresh'));
    if(state.analyst){
      const d=state.analyst;
      html+=`<section class="card"><h2>Cohort summary</h2><p>Suppression: ${badge(d.suppressed?'Enabled':'Not required')}</p><p>Minimum cohort size: <b>${fmt(d.minimum_cohort_size)}</b></p><p>Active patients: <b>${fmt(d.active_patients)}</b></p><p>MRI metadata records: <b>${fmt(d.mri_metadata_records)}</b></p><p class="callout">Small cohorts are suppressed by the API. The portal cannot retrieve patient-level data for this role.</p></section>`;
    }
    byId('main').innerHTML=html;
  }
  function render(){ renderChrome(); if(!state.user) return renderLogin(); if(isClinical()) return renderPatients(); if(state.user.role==='administrator') return renderAdmin(); return renderAnalyst(); }
  async function loadPatients(){ state.patients=await api('/patients?limit=100&offset=0'); }
  async function loadPatient(id){
    const p=encodeURIComponent(id);
    const request=++state.patientRequest,token=state.token;
    state.patientTarget=id;state.patient=null;state.details=null;state.history=null;render();
    const [patient,assessments,confirmations,recommendations,appointments,mri]=await Promise.all([
      api('/patients/'+p),api('/patients/'+p+'/assessments'),api('/patients/'+p+'/clinical-confirmations'),
      api('/patients/'+p+'/recommendations'),api('/patients/'+p+'/appointments'),api('/patients/'+p+'/mri-scans'),
    ]);
    if(request!==state.patientRequest||token!==state.token)return;
    state.patient=patient; state.details={assessments,confirmations,recommendations,appointments,mri}; state.history=null;
  }
  async function refresh(){
    if(!state.user) return;
    if(isClinical()){ await loadPatients(); if(state.patient) await loadPatient(state.patient.id); }
    else if(state.user.role==='administrator') {
      const [overview,users,events]=await Promise.all([api('/admin/overview'),api('/users'),api('/audit-events?limit=20')]);
      state.admin={overview,users,events};
    } else state.analyst=await api('/analytics/cohort-summary');
    render();
  }
  async function handleAction(el){
    const action=el.dataset.action;
    if(action==='logout') { try{if(state.token) await api('/auth/logout','POST');}catch(_){/* local state cleared regardless */} resetSession();render();notify('Signed out.');return; }
    if(action==='refresh'){await refresh();notify('Data refreshed from SQLite.');return;}
    if(action==='tab'){state.tab=el.dataset.tab;await refresh();return;}
    if(action==='view-patient'){state.form=null;await loadPatient(el.dataset.id);render();return;}
    if(action==='refresh-detail'){await loadPatient(state.patient.id);render();return;}
    if(action==='new-patient'){state.form={kind:'new-patient'};render();return;}
    if(action==='edit-patient'){state.form={kind:'edit-patient'};render();return;}
    if(action==='cancel-form'){state.form=null;render();return;}
    if(action==='new-assessment'){state.form={kind:'assessment',heading:'New Assessment'};render();return;}
    if(action==='new-confirm'){state.form={kind:'confirm',heading:'Neurologist clinical confirmation'};render();return;}
    if(action==='new-recommend'){state.form={kind:'recommend',heading:'Neurologist follow-up recommendation'};render();return;}
    if(action==='new-mri'){state.form={kind:'mri',heading:'Register MRI Metadata (no image uploaded)'};render();return;}
    if(action==='new-appointment'){state.form={kind:'appointment',heading:'Book appointment'};render();return;}
    if(action==='book-rec'){const rec=state.details.recommendations.find(x=>x.id===el.dataset.id);state.form={kind:'appointment',heading:'Book recommended appointment',recommendation:rec};render();return;}
    if(action==='edit-assessment'){const a=state.details.assessments.find(x=>x.id===el.dataset.id);state.form={kind:'edit-assessment',heading:'Edit draft Assessment',record:a};render();return;}
    if(action==='save-assessment'){await api('/assessments/'+encodeURIComponent(el.dataset.id)+'/save','POST');await loadPatient(state.patient.id);render();notify('Assessment saved as immutable snapshot.');return;}
    if(action==='amend-assessment'){const a=await api('/assessments/'+encodeURIComponent(el.dataset.id)+'/amend','POST');await loadPatient(state.patient.id);state.form={kind:'edit-assessment',heading:'Edit Amendment v'+a.version,record:a};render();notify('Amendment draft created: '+a.id);return;}
    if(action==='versions'){
      const a=await api('/assessments/'+encodeURIComponent(el.dataset.id)+'/versions');
      state.history={title:'Saved assessment versions',html:rows(['Version','MoCA','MMSE','Saved by'],a.map(v=>`<tr><td>v${fmt(v.version)}</td><td>${fmt(v.snapshot?.values?.MOCA?.v)}</td><td>${fmt(v.snapshot?.values?.MMSE?.v)}</td><td>User ${fmt(v.saved_by_id)}</td></tr>`))};render();return;
    }
    if(action==='close-history'){state.history=null;render();return;}
    if(action==='new-work') { const x=await api('/mri-scans/'+encodeURIComponent(el.dataset.id)+'/work-requests','POST',{kind:'FreeSurfer'});notify('FreeSurfer work request '+x.id+' recorded as Pending Integration. No worker ran.');return;}
    if(action==='work-list') {
      const items=await api('/mri-scans/'+encodeURIComponent(el.dataset.id)+'/work-requests');
      state.history={title:'Work requests (none executed)',html:rows(['ID','Type','Status'],items.map(x=>`<tr><td>${esc(x.id)}</td><td>${esc(x.kind)}</td><td>${badge(x.status)}</td></tr>`))};render();return;
    }
    if(action==='new-review'){
      const items=await api('/mri-scans/'+encodeURIComponent(el.dataset.id)+'/metadata-reviews');
      state.form={kind:'review',heading:'Review MRI Metadata only',examId:el.dataset.id,expectedReviewId:items[0]?.id??null};render();return;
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
    if(kind==='login') {
      const login=await api('/auth/login','POST',{email:formValue(form,'email'),password:formValue(form,'password')},false);
      state.token=login.access_token;
      state.user=await api('/auth/me');
      state.tab=isClinical()?'patients':state.user.role==='administrator'?'admin':'analyst';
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
      state.form=null;await loadPatients();if(state.patients.some(x=>x.id===rec.id))await loadPatient(rec.id);
      render();notify('Patient saved in SQLite: '+rec.id+'. Administrator access grant required for patient workflows.');return;
    }
    if(!id)throw new Error('Select a Patient first');
    const p=encodeURIComponent(id), date=formValue(form,'date');
    if(kind==='assessment'||kind==='edit-assessment') {
      const values={}; for(const key of ['MMSE','MOCA']){const v=formValue(form,key);if(v!=='')values[key]={v:Number(v)};}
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
    } else if(kind==='mri'){
      await api('/patients/'+p+'/mri-scans','POST',{acquisition_date:formValue(form,'acquisition_date'),sequence:formValue(form,'sequence'),file_name:formValue(form,'file_name'),file_size_bytes:Number(formValue(form,'file_size_bytes')),notes:formValue(form,'notes')});
    } else if(kind==='review'){
      await api('/mri-scans/'+encodeURIComponent(state.form.examId)+'/metadata-reviews','POST',{decision:formValue(form,'decision'),notes:formValue(form,'notes'),expected_review_id:state.form.expectedReviewId??null});
    } else throw new Error('Unsupported form');
    state.form=null;await loadPatient(id);render();notify('Saved through FastAPI / SQLite.');
  }
  document.addEventListener('click',async event=>{
    const el=event.target.closest('[data-action]'); if(!el)return;
    event.preventDefault(); clearNotice();el.disabled=true;
    try{await handleAction(el);}catch(err){notify(err.message,true);}finally{if(document.contains(el))el.disabled=false;}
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
