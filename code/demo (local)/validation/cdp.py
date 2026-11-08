"""Minimal local CDP driver, Python stdlib only. No service or application changes."""
import pathlib,json,socket,base64,hashlib,os,struct,subprocess,time,urllib.request,secrets,sys
ROOT=pathlib.Path('D:/MCI_IS_ISOLATED/stage15_r2_20261103')
class CDP:
 def __init__(self,url):
  from urllib.parse import urlparse
  u=urlparse(url);self.s=socket.create_connection((u.hostname,u.port),timeout=120);self.buffer=b'';self.n=0
  key=base64.b64encode(secrets.token_bytes(16)).decode()
  self.s.sendall(('GET '+u.path+' HTTP/1.1\r\nHost: '+u.netloc+'\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: '+key+'\r\nSec-WebSocket-Version: 13\r\n\r\n').encode())
  data=b''
  while b'\r\n\r\n' not in data:data+=self.s.recv(4096)
  headers,self.buffer=data.split(b'\r\n\r\n',1)
  assert headers.startswith(b'HTTP/1.1 101 '),headers
  assert base64.b64encode(hashlib.sha1((key+'258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest()) in headers
 def read(self,n):
  while len(self.buffer)<n:
   chunk=self.s.recv(65536)
   if not chunk:raise EOFError('CDP closed')
   self.buffer+=chunk
  out=self.buffer[:n];self.buffer=self.buffer[n:];return out
 def send(self,data,opcode=1):
  data=data.encode() if isinstance(data,str) else data;mask=secrets.token_bytes(4);n=len(data)
  header=bytes([128|opcode,128|n]) if n<126 else bytes([128|opcode,128|126])+struct.pack('!H',n) if n<65536 else bytes([128|opcode,128|127])+struct.pack('!Q',n)
  self.s.sendall(header+mask+bytes(v^mask[i%4] for i,v in enumerate(data)))
 def recv(self):
  data=b''
  while True:
   a,b=self.read(2);n=b&127
   if n==126:n=struct.unpack('!H',self.read(2))[0]
   elif n==127:n=struct.unpack('!Q',self.read(8))[0]
   mask=self.read(4) if b&128 else None;part=self.read(n)
   if mask:part=bytes(v^mask[i%4] for i,v in enumerate(part))
   opcode=a&15
   if opcode==8:raise EOFError('Browser closed')
   if opcode==9:self.send(part,10);continue
   if opcode in (0,1):data+=part
   if a&128 and opcode in (0,1):return json.loads(data)
 def call(self,method,params=None):
  self.n+=1;identity=self.n;self.send(json.dumps({'id':identity,'method':method,'params':params or {}}))
  while True:
   result=self.recv()
   if result.get('id')==identity:
    if 'error' in result:raise RuntimeError(result['error'])
    return result.get('result',{})
 def close(self):self.s.close()
