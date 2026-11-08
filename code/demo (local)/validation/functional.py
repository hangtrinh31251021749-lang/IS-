from pathlib import Path
import json,time,base64,sys
from browser_support import Browser,ROOT
b=Browser('http://127.0.0.1:8095','stage17_core');start=time.perf_counter()
try:
 b.wait('!!document.querySelector("#apiLoginForm")');a=json.loads((ROOT/'private/LOCAL_CREDENTIALS.json').read_text());roles={k:v['email']for k,v in a.items()};passwords={k:v['password']for k,v in a.items()}
 b.eval('window.qaRoleEmails='+json.dumps(roles));b.eval("window.__businessStorageCalls=[];const prev=Storage.prototype.setItem;Storage.prototype.setItem=function(k,v){if(k==='mciClinicalDemo.v1')window.__businessStorageCalls.push(k);return prev.apply(this,arguments)}")
 js=Path(__file__).with_suffix('.js').read_text(encoding='utf-8');fixture=base64.b64encode((ROOT/'validation/mci_synthetic_16x16x16.nii').read_bytes()).decode()
 out=b.eval('('+js+')('+json.dumps(passwords)+','+json.dumps(sys.argv[1])+','+json.dumps(fixture)+')',True);out['seconds']=round(time.perf_counter()-start,3)
 (ROOT/'evidence/CORE_BROWSER.json').write_text(json.dumps(out,indent=2));b.screenshot(ROOT/'evidence/CORE_BROWSER.png');print(json.dumps({k:v for k,v in out.items()if k not in ['checks','mri_retry']},indent=2));print('CHECKS',len(out['checks']))
finally:b.close()
if out['verdict']!='PASS':raise SystemExit(1)
