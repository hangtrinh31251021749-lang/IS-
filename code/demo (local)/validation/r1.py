from pathlib import Path
import json,time,traceback
from browser_support import Browser,ROOT
b=Browser('http://127.0.0.1:8095','r1_all_roles');start=time.perf_counter();out={}
try:
 b.wait('!!document.querySelector("#apiLoginForm")');b.eval("window.__qaFinal=null;window.qaScreenshot=async tag=>{window.__qaShot=tag;for(let i=0;i<2000;i++){if(window.__qaAck===tag){window.__qaShot=null;return;}await new Promise(r=>setTimeout(r,10));}throw Error('screenshot timeout')}")
 creds=json.loads((ROOT/'private/LOCAL_CREDENTIALS.json').read_text());js=Path(__file__).with_suffix('.js').read_text(encoding='utf-8-sig');b.eval('('+js+')('+json.dumps(creds)+').then(x=>window.__qaFinal=x).catch(e=>window.__qaFinal={verdict:"FAIL",error:String(e)})');shots=[]
 for _ in range(2400):
  result=b.eval('window.__qaFinal');tag=b.eval('window.__qaShot')
  if result:out=result;break
  if tag and tag not in shots:b.screenshot(ROOT/'evidence'/(tag+'.png'));shots.append(tag);b.eval('window.__qaAck='+json.dumps(tag))
  time.sleep(.1)
 else:raise RuntimeError('Browser scenario timeout')
 out.update(seconds=round(time.perf_counter()-start,3),screenshots=shots)
except Exception as e:out={'verdict':'FAIL','error':type(e).__name__}
finally:
 (ROOT/'evidence/BROWSER.json').write_text(json.dumps(out,indent=2));b.close()
print(json.dumps({k:v for k,v in out.items()if k!='checks'},indent=2));print('CHECKS',len(out.get('checks',[])))
if out['verdict']!='PASS':raise SystemExit(1)
