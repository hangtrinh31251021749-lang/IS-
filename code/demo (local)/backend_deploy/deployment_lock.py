"""One application process per SQLite volume. No database changes."""
import os
_HANDLE=None
def acquire(directory):
 global _HANDLE
 if _HANDLE is not None:raise RuntimeError('Application factory already owns the storage lock')
 path=directory/'.mci-service.lock'
 handle=open(path,'a+b')
 try:
  if os.name=='nt':
   import msvcrt
   if os.fstat(handle.fileno()).st_size==0:handle.write(b'0');handle.flush()
   handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
  else:
   import fcntl
   fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except OSError:
  handle.close();raise RuntimeError('Another application process owns this datastore')
 _HANDLE=handle
