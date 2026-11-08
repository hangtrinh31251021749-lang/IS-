"""Generate public proxy rules only; backend origin is not a credential."""
import os,ipaddress
from pathlib import Path
from urllib.parse import urlsplit
R=Path(__file__).resolve().parents[1]
def rules(origin):
 u=urlsplit(origin)
 if u.scheme!='https'or not u.hostname or u.username or u.password or u.port not in(None,443)or u.path not in('','/')or u.query or u.fragment:raise ValueError('Public HTTPS backend origin only')
 host=u.hostname.lower()
 if host=='localhost'or'.'not in host or host.endswith(('.localhost','.local','.invalid')):raise ValueError('Backend origin is not public')
 try:
  if not ipaddress.ip_address(host).is_global:raise ValueError('Private IP backend forbidden')
 except ValueError as e:
  if str(e)=='Private IP backend forbidden':raise
 return f'/api/*  {origin.rstrip("/")}/api/:splat  200!\n/*  /index.html  200\n'
if __name__=='__main__':
 result=rules(os.environ.get('MCI_PUBLIC_BACKEND_ORIGIN',''))
 (R/'netlify_deploy/_redirects').write_text(result,encoding='utf-8')
 print('Public HTTPS API proxy configured; no secrets written')
