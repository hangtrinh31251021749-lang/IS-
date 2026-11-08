from pathlib import Path
import json,time
from browser_support import Browser,ROOT
b=Browser('http://127.0.0.1:8095','login_final');creds=json.loads((ROOT/'private/LOCAL_CREDENTIALS.json').read_text());checks=[]
def check(x,s):
 if not x:raise AssertionError(s)
 checks.append(s)
def enter(role,password=None):
 c=creds[role];b.eval("document.querySelector('#apiEmail').value="+json.dumps(c['email'])+";document.querySelector('#apiPassword').value="+json.dumps(password or c['password'])+";document.querySelector('#apiLoginForm').requestSubmit()")
try:
 b.wait('!!document.querySelector("#apiLoginForm")');enter('administrator','invalid-diagnostic-input');b.wait('!API.busy&&document.querySelector("#toasts").textContent.includes("Incorrect email or password.")');check(True,'Invalid credentials visible; no account disclosure')
 b.eval("window.realFetch=window.fetch;window.fetch=async()=>{throw new TypeError('Injected connection failure')}");enter('administrator');b.wait('!API.busy&&document.querySelector("#toasts").textContent.includes("Connection error:")');check(not b.eval('document.querySelector("#toasts").textContent.includes("Incorrect email")'),'New connection failure clears stale invalid-credentials toast');b.eval("window.fetch=async()=>new Response('Upstream unavailable',{status:502,headers:{'Content-Type':'text/html'}})");enter('administrator');b.wait('!API.busy&&document.querySelector("#toasts").textContent.includes("backend unavailable (502)")');check(not b.eval('!!API.actor'),'HTTP502 shows connection error, not invalid credentials or success');b.eval('window.fetch=window.realFetch')
 for role in creds:
  enter(role);b.wait('!!API.actor&&!API.busy&&document.querySelector("#reportModalBackdrop").hidden');check(b.eval('API.actor.role')==role,'Correct final role '+role);check(b.eval('document.querySelector("#toasts").textContent.includes("Login successful.")&&!document.querySelector("#toasts").textContent.includes("Connection error:")'),'Login success shown without stale errors '+role)
  if role=='clinical_staff':
   b.eval("location.hash='#/mri-viewer'");b.wait('!!document.querySelector("#viewerExamSelect")&&!API.busy');b.eval("document.querySelector('#viewerExamSelect').value='MRI-0a1fe7bf04a243f6906e';document.querySelector('#viewerExamSelect').dispatchEvent(new Event('change',{bubbles:true}))");b.wait('document.querySelectorAll("canvas[data-preview-state=available]").length===3&&document.querySelector("#canvasAxial").dataset.previewExam==="MRI-0a1fe7bf04a243f6906e"');check(b.eval('!!document.querySelector(".mri-context-strip svg")'),'Original context-strip icon restored');b.screenshot(ROOT/'evidence/STAFF_SHARED_MRI_FINAL.png')
  b.eval("closePopovers();document.querySelector('[data-target=userPop]').click();document.querySelector('#popRoleBtn').click()");b.wait('!API.actor&&!API.token&&!API.busy')
 check(b.eval('window.__qaErrors.length')==0,'No UI errors');out={'verdict':'PASS','checks':checks}
finally:b.close()
(ROOT/'evidence/LOGIN_FINAL.json').write_text(json.dumps(out,indent=2));print('PASS',len(checks))
