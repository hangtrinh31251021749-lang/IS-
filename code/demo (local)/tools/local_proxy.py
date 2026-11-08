"""Local proxy acceptance harness, NOT Netlify or a public deployment."""
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import urllib.request,urllib.error
ROOT=Path(__file__).resolve().parents[1]
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def handle_request(self):
  if self.path.startswith('/api/'):
   length=int(self.headers.get('Content-Length','0'))
   if length>2_000_000:self.send_error(413);return
   body=self.rfile.read(length)if length else None
   headers={k:v for k,v in self.headers.items()if k.lower()in ['authorization','content-type','idempotency-key']}
   req=urllib.request.Request('http://127.0.0.1:8100'+self.path,data=body,headers=headers,method=self.command)
   try:response=urllib.request.urlopen(req,timeout=20)
   except urllib.error.HTTPError as e:response=e
   except urllib.error.URLError:self.send_error(502);return
   with response as r:
    content=r.read();self.send_response(r.status)
    for k,v in r.headers.items():
     if k.lower()in ['content-type','cache-control','pragma','vary']:self.send_header(k,v)
    self.send_header('Content-Length',str(len(content)));self.end_headers();self.wfile.write(content)
  elif self.command=='GET'and self.path.split('?')[0]in ['/','/index.html','/api-adapter.js']:
   name='api-adapter.js'if self.path.startswith('/api-adapter.js')else'index.html';data=(ROOT/'netlify_deploy'/name).read_bytes()
   self.send_response(200);self.send_header('Content-Type','text/javascript'if name.endswith('.js')else'text/html');self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
  else:self.send_error(404)
 do_GET=do_POST=do_PATCH=do_DELETE=handle_request
if __name__=='__main__':ThreadingHTTPServer(('127.0.0.1',8101),Handler).serve_forever()
