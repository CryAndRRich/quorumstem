"""Downloads single files from a remote zip archive with HTTP range requests, so that the archives of several GB do not
have to be downloaded completely."""
import struct
import time
import urllib.request
import zlib

UA = {"User-Agent": "forwood-external/1.0"}
TRIES = 8
BIG = 0xFFFFFFFF  # marks a value that is stored in the zip64 field


def get_range(url, start, end):
    """Download the bytes start..end of a URL. Failed requests are repeated after a growing pause; if the server limits
    requests, its Retry-After time is respected."""
    for attempt in range(1, TRIES + 1):
        try:
            request = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=120) as reply:
                assert reply.status == 206, f"{url}: HTTP {reply.status} for a range request"
                data = reply.read()
            break
        except Exception as error:
            if attempt == TRIES:
                raise
            after = getattr(error, "headers", None) and error.headers.get("Retry-After")
            wait = min(300, 5 * 2 ** attempt)
            time.sleep(max(wait, int(after)) if after and after.isdigit() else wait)
    return data


def size_of(url):
    request = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(request, timeout=120) as reply:
        return int(reply.headers["Content-Range"].split("/")[1])


def zip64_values(extra, count):
    """Return the first `count` values of the zip64 extra field, which holds the sizes and offsets that do not fit into
    32 bits."""
    start = 0
    while start + 4 <= len(extra):
        kind, size = struct.unpack("<HH", extra[start:start + 4])
        if kind == 1:
            return struct.unpack(f"<{size // 8}Q", extra[start + 4:start + 4 + size - size % 8])[:count]
        start += 4 + size
    raise ValueError("zip64 extra field missing")


def directory(url):
    """Read the list of files in the archive. Returns {name: (method, compressed size, uncompressed size, offset)}."""
    total = size_of(url)
    tail = get_range(url, max(0, total - 65558), total - 1)
    end = tail.rfind(b"PK\x05\x06")
    count, size, offset = struct.unpack("<HII", tail[end + 10:end + 20])
    if BIG in (size, offset) or count == 0xFFFF:
        end = tail.rfind(b"PK\x06\x06")
        count, size, offset = struct.unpack("<QQQ", tail[end + 32:end + 56])
    data = get_range(url, offset, offset + size - 1)
    members, start = {}, 0
    for _ in range(count):
        assert data[start:start + 4] == b"PK\x01\x02", "corrupt central directory"
        method = struct.unpack("<H", data[start + 10:start + 12])[0]
        packed, size = struct.unpack("<II", data[start + 20:start + 28])
        name_size, extra_size, note_size = struct.unpack("<HHH", data[start + 28:start + 34])
        place = struct.unpack("<I", data[start + 42:start + 46])[0]
        extra = start + 46 + name_size
        name = data[start + 46:extra].decode("utf-8", "replace")
        big = [value == BIG for value in (size, packed, place)]
        if any(big):
            values = iter(zip64_values(data[extra:extra + extra_size], sum(big)))
            size, packed, place = (next(values) if missing else value
                                   for value, missing in zip((size, packed, place), big))
        members[name] = (method, packed, size, place)
        start = extra + extra_size + note_size
    return members


def data_start(url, offset):
    """Return the position at which the data of a file begins, after its local header."""
    head = get_range(url, offset, offset + 29)
    assert head[:4] == b"PK\x03\x04", "corrupt local header"
    return offset + 30 + sum(struct.unpack("<HH", head[26:30]))


def member(url, entry):
    """Download and decompress one file."""
    method, packed, size, offset = entry
    start = data_start(url, offset)
    raw = get_range(url, start, start + packed - 1) if packed else b""
    data = raw if method == 0 else zlib.decompress(raw, -15)
    assert method in (0, 8) and len(data) == size, f"member: method {method}, {len(data)} of {size} bytes"
    return data
