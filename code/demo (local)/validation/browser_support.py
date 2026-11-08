import pathlib,json,subprocess,time,secrets,urllib.request,base64,psutil
from cdp import CDP
ROOT=pathlib.Path(__file__).resolve().parents[1]
class Browser:
 def __init__(self,url,tag):
  self.profile=ROOT/'private'/('chrome_'+tag+'_'+secrets.token_hex(3));self.profile.mkdir()
  self.log=(ROOT/'evidence'/('CHROME_'+tag+'.txt')).open('w')
  self.process=subprocess.Popen([r'C:\Program Files\Google\Chrome\Application\chrome.exe','--headless','--disable-gpu','--no-first-run','--no-default-browser-check','--disable-background-networking','--remote-debugging-port=0','--user-data-dir='+str(self.profile),'--window-size=1366,900','about:blank'],stdout=subprocess.DEVNULL,stderr=self.log,creationflags=subprocess.CREATE_NO_WINDOW)
  self.created=psutil.Process(self.process.pid).create_time()
  dev=self.profile/'DevToolsActivePort'
  for _ in range(600):
   try:
    port=int(dev.read_text().splitlines()[0]);pages=json.load(urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list'));debug_url=next(p for p in pages if p['type']=='page')['webSocketDebuggerUrl'];break
   except (OSError,ValueError,IndexError,StopIteration):time.sleep(.05)
  else:raise RuntimeError('Own Chrome debug port did not become readable')
  self.c=CDP(debug_url)
  self.c.call('Page.enable');self.c.call('Runtime.enable');self.c.call('Network.enable');self.c.call('Network.setBlockedURLs',{'urls':['*fonts.googleapis.com*','*fonts.gstatic.com*']})
  self.c.call('Emulation.setDeviceMetricsOverride',{'width':1366,'height':900,'deviceScaleFactor':1,'mobile':False})
  self.c.call('Page.addScriptToEvaluateOnNewDocument',{'source':"window.__qaErrors=[];window.addEventListener('error',e=>window.__qaErrors.push(e.message));window.addEventListener('unhandledrejection',e=>window.__qaErrors.push(String(e.reason)));"})
  self.c.call('Page.navigate',{'url':url})
 def eval(self,s,await_promise=False):
  r=self.c.call('Runtime.evaluate',{'expression':s,'awaitPromise':await_promise,'returnByValue':True,'timeout':600000})
  if 'exceptionDetails'in r:raise RuntimeError(r['exceptionDetails'])
  return r['result'].get('value')
 def wait(self,expression):
  for _ in range(1200):
   if self.eval(expression):return
   time.sleep(.05)
  raise RuntimeError('Wait failed:'+expression+'; state='+str(self.eval('({url:location.href,ready:document.readyState,body:document.body?.textContent.slice(-1000),errors:window.__qaErrors})'))) 
 def screenshot(self,path):
  image=self.c.call('Page.captureScreenshot',{'format':'png','captureBeyondViewport':False});path.write_bytes(base64.b64decode(image['data']))
 def close(self):
  try:self.c.call('Browser.close')
  except (EOFError,OSError):pass
  self.c.close()
  try:self.process.wait(timeout=5)
  except subprocess.TimeoutExpired:
   process=psutil.Process(self.process.pid)
   assert process.create_time()==self.created and process.name().lower()=='chrome.exe'and '--user-data-dir='+str(self.profile)in process.cmdline()
   process.terminate();self.process.wait(timeout=10)
   path=ROOT/'evidence/OWNED_BROWSER_CLEANUP.json';events=json.loads(path.read_text())if path.exists()else[]
   events.append({'pid':self.process.pid,'profile':self.profile.name,'action':'Terminate only positively identified Chrome launched by this QA helper after Browser.close timeout; no existing browser/service affected'})
   path.write_text(json.dumps(events,indent=2))
  self.log.close()
if __name__=='__main__':
 b=Browser('http://127.0.0.1:8095','probe')
 try:
  b.wait('!!document.querySelector("#apiLoginForm")');pw=json.loads((ROOT/'private/LOCAL_DEMO_ACCESS.json').read_text())['password']
  result=b.eval("(async()=>{document.querySelector('#apiEmail').value='clinical_staff@demo.example.com';document.querySelector('#apiPassword').value="+json.dumps(pw)+";document.querySelector('#apiLoginForm').requestSubmit();for(let i=0;i<500;i++){if(document.querySelector('#view h1'))return {title:document.querySelector('#view h1').textContent,errors:window.__qaErrors,cacheCount:db.patients.length,body:document.querySelector('#view').textContent.slice(-300)};await new Promise(r=>setTimeout(r,20));}return {errors:window.__qaErrors,body:document.body.textContent.slice(-600)};})()",True)
  b.screenshot(ROOT/'evidence/PROBE_DASHBOARD.png');print(json.dumps(result,indent=2))
 finally:b.close()
