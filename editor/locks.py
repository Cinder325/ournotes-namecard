"""Exclusive editor ownership and read-only process checks (no signals)."""
from contextlib import contextmanager
import hashlib,json,os,uuid
from pathlib import Path


def process_alive(pid):
    """Return True/False, or None when Windows denies a read-only query."""
    if type(pid) is not int or pid<=0:return None
    if os.name=='nt':
        import ctypes
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        k.OpenProcess.argtypes=[ctypes.c_ulong,ctypes.c_int,ctypes.c_ulong];k.OpenProcess.restype=ctypes.c_void_p
        k.GetExitCodeProcess.argtypes=[ctypes.c_void_p,ctypes.POINTER(ctypes.c_ulong)];k.GetExitCodeProcess.restype=ctypes.c_int
        k.CloseHandle.argtypes=[ctypes.c_void_p]
        handle=k.OpenProcess(0x1000,False,pid)
        if not handle:return False if ctypes.get_last_error()==87 else None
        try:
            code=ctypes.c_ulong()
            return code.value==259 if k.GetExitCodeProcess(handle,ctypes.byref(code)) else None
        finally:k.CloseHandle(handle)
    return Path('/proc',str(pid)).exists()


@contextmanager
def editor_lock(root,address,owner):
    folder=Path(root)/'outputs/locks';folder.mkdir(parents=True,exist_ok=True)
    name='editor_'+hashlib.sha256(address.encode()).hexdigest()[:16]
    lock=folder/(name+'.lock')
    def create():return os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    try:fd=create()
    except FileExistsError:
        # Serialize stale-owner recovery. If the recovery process itself was
        # interrupted, leave its guard for explicit review rather than steal it.
        guard=folder/(name+'.recovery')
        try:guard_fd=os.open(guard,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:raise RuntimeError('Editor lock recovery is already in progress; inspect its owner')
        try:
            os.write(guard_fd,str(os.getpid()).encode())
            try:raw=lock.read_bytes()
            except FileNotFoundError:fd=create()
            else:
                try:record=json.loads(raw);pid=record.get('pid')
                except (ValueError,AttributeError):pid=None
                if process_alive(pid) is not False:
                    raise RuntimeError('Another editor owner may still be running; lock retained for inspection')
                # Preserve the dead owner's record. Do not delete unknown locks
                # or use a PID signal as a liveness probe on Windows.
                stale=folder/'stale';stale.mkdir(exist_ok=True)
                lock.replace(stale/(name+'_'+uuid.uuid4().hex+'.json'))
                fd=create()
        finally:
            os.close(guard_fd);guard.unlink()
    record={**owner,'pid':os.getpid(),'token':uuid.uuid4().hex}
    payload=json.dumps(record,ensure_ascii=False).encode('utf-8')
    try:
        with os.fdopen(fd,'wb') as stream:stream.write(payload)
        yield lock
    finally:
        # Release only our own record; never unlink a replacement owner.
        try:
            if lock.read_bytes()==payload:lock.unlink()
        except FileNotFoundError:pass
