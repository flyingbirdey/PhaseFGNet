import hashlib
from pathlib import Path
import sys
import threading


class ReopeningLog:
    encoding='utf-8'
    errors='replace'

    def __init__(self,path,fallback):
        self.path=Path(path);self.fallback=Path(fallback)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.fallback.parent.mkdir(parents=True,exist_ok=True)
        self.lock=threading.Lock();self.failure_count=0;self.last_error=None

    def write(self,text):
        if not text:return 0
        with self.lock:
            try:
                
                with self.path.open('a',encoding=self.encoding,errors=self.errors) as stream:
                    stream.write(text)
            except OSError as exc:
                self.failure_count+=1;self.last_error=repr(exc)
                try:
                    with self.fallback.open('a',encoding=self.encoding,errors=self.errors) as stream:
                        stream.write(f'[primary log unavailable: {exc}] {text}')
                except OSError:
                    
                    pass
        return len(text)

    def flush(self):pass
    def isatty(self):return False
    def writable(self):return True


def install(directory,prefix):
    directory=Path(directory)
    identity=hashlib.sha256(str(directory.resolve()).encode('utf-8')).hexdigest()[:16]
    fallback=Path(__file__).resolve().parents[1]/'experiments/runtime_log_fallback'/identity
    sys.stdout=ReopeningLog(directory/f'{prefix}.log',fallback/f'{prefix}.log')
    sys.stderr=ReopeningLog(directory/f'{prefix}_error.log',fallback/f'{prefix}_error.log')
