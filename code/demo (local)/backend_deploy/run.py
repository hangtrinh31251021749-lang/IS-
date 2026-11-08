"""One explicitly configured worker, no reload; hosting supplies PORT."""
import os
import uvicorn
if __name__=='__main__':
 port=int(os.environ.get('PORT','8000'))
 if not 1024<=port<=65535:raise RuntimeError('Invalid service port')
 uvicorn.run('cloud:create_app',factory=True,host='127.0.0.1' if os.environ.get('MCI_DEPLOYMENT_MODE')=='isolated' else '0.0.0.0',port=port,workers=1,reload=False,proxy_headers=True,forwarded_allow_ips=os.environ.get('FORWARDED_ALLOW_IPS','127.0.0.1'))
