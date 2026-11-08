from pathlib import Path
import json,time
from browser_support import Browser,ROOT
creds=json.loads((ROOT/'private/LOCAL_CREDENTIALS.json').read_text());b=Browser('http://127.0.0.1:8095','refresh');checks=[]
def login():
 b.wait('!!document.querySelector("#apiLoginForm")');c=creds['neurologist'];b.eval("document.querySelector('#apiEmail').value="+json.dumps(c['email'])+";document.querySelector('#apiPassword').value="+json.dumps(c['password'])+";document.querySelector('#apiLoginForm').requestSubmit()");b.wait('API.actor?.role==="neurologist"&&!API.busy&&!!document.querySelector("#view h1")')
try:
 login();assert b.eval("db.patients.find(p=>p.id==='MCI-16023').notes")=='SYNTHETIC R1 committed shared patient update.';checks.append('New backend restart retains canonical row in real browser')
 b.c.call('Page.reload',{'ignoreCache':True});login();assert b.eval("db.patients.find(p=>p.id==='MCI-16023').notes")=='SYNTHETIC R1 committed shared patient update.';checks.append('Full page refresh/relogin retains exact committed row')
 b.eval("closePopovers();document.querySelector('[data-target=userPop]').click();document.querySelector('#popRoleBtn').click()");b.wait('!API.actor&&!API.token&&!API.busy');checks.append('Logout clears in-memory token')
 out={'verdict':'PASS','checks':checks}
finally:b.close()
(ROOT/'evidence/REFRESH.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
