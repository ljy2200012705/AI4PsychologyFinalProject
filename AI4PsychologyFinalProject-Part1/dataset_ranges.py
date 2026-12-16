"""Read entries from publisher ZIP archives without downloading whole archives."""

from io import RawIOBase
from urllib.error import URLError
from urllib.request import Request, urlopen


class RemoteZipFile(RawIOBase):
    def __init__(self, url: str, size: int) -> None:
        super().__init__()
        self.url = url
        self.size = size
        self.position = 0
        self.cache_start = 0
        self.cache = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = (0, self.position, self.size)[whence] + offset
        if position < 0:
            raise OSError("Cannot seek before the archive start")
        self.position = position
        return position

    def read(self, size=-1):
        start = self.position
        end = self.size if size < 0 else min(self.size, start + size)
        if start >= end:
            return b""
        if not (self.cache_start <= start and end <= self.cache_start + len(self.cache)):
            # ZIP readers normally request a small local header just before its payload.
            stop = min(self.size, max(end, start + 64 * 1024))
            self.cache = self.fetch(start, stop)
            self.cache_start = start
        self.position = end
        return self.cache[start - self.cache_start: end - self.cache_start]

    def fetch(self, start, stop):
        separator = "&" if "?" in self.url else "?"
        address = f"{self.url}{separator}member_range={start}-{stop - 1}"
        expected = f"bytes {start}-{stop - 1}/{self.size}"
        for attempt in range(3):
            try:
                request = Request(address, headers={"Range": f"bytes={start}-{stop - 1}"})
                with urlopen(request, timeout=40) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError("Archive host did not serve the requested byte range")
                    data = response.read()
                    if len(data) != stop - start:
                        raise OSError("Incomplete archive byte range")
                    return data
            except (OSError, URLError):
                if attempt == 2:
                    raise
