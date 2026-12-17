import io
import time
import requests


class RemoteZip(io.RawIOBase):
    """Seekable HTTP reader for zipfile with read-ahead for adjacent JPEGs."""
    def __init__(self):
        self.http = requests.Session()
        url = "https://api.kaggle.com/v1/datasets/download/solesensei/solesensei_bdd100k"
        with self.http.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=60) as r:
            if r.status_code != 206:
                raise RuntimeError(f"Kaggle range request failed ({r.status_code})")
            self.url = r.url
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos = 0
        self.start = 0
        self.block = b""

    def close(self):
        self.http.close()
        super().close()

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        if self.pos < self.start or end > self.start + len(self.block):
            stop = min(self.size, max(end, self.pos + 8 * 1024**2))
            block = self.fetch(self.pos, stop)
            self.start, self.block = self.pos, block
        data = self.block[self.pos-self.start:end-self.start]
        self.pos = end
        return data

    def fetch(self, start, stop):
        for attempt in range(5):
            try:
                with requests.get(self.url, headers={"Range": f"bytes={start}-{stop-1}"},
                                  stream=True, timeout=30) as r:
                    if r.status_code != 206 or not r.headers["Content-Range"].startswith(f"bytes {start}-"):
                        raise IOError("Unexpected response from Kaggle")
                    block = r.content
                    if len(block) != stop - start:
                        raise IOError("Incomplete download")
                    return block
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
