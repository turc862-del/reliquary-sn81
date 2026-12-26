"""CPU-only equivalents of upstream Tinker reveal bindings (MIT upstream).
Validated against functions from upstream commit a848e2b in tests.
"""
import base64
import hashlib
import zlib
import re

MODEL = "Qwen/Qwen4-35B-A3B"
FRONT = "https://api.reliqua.ai"
VALIDATOR = "5H47sFL6bGi3xPLzKpHxFqjBnmRZkQh4gk5jzkCeNXn4wdDa"
RAW_MAX = 65536 * 40 * 8
HOLD = 14400 + 600
SAFETY = 300

def bound(domain, parts):
    h = hashlib.sha256(domain)
    for p in parts:
        h.update(len(p).to_bytes(4, "big"))
        h.update(p)
    return h.digest()

def request_binding(hotkey, at, validator=VALIDATOR):
    return bound(b"reliquary/tinker-reveal-requests/v1",
                 [hotkey.encode(), int(at).to_bytes(8,"big"), validator.encode(), b"/tinker/routing-requests"])

def reveal_binding(hotkey, at, job, index, transport, validator=VALIDATOR):
    return bound(b"reliquary/tinker-reveal/v1",
                 [hotkey.encode(), int(at).to_bytes(8,"big"), job.encode(), int(index).to_bytes(4,"big"),
                  hashlib.sha256(transport.encode()).digest(), validator.encode(), b"/tinker/routing"])

def transport(compressed):
    return base64.b64encode(compressed).decode("ascii")

def canonical(compressed):
    d = zlib.decompressobj()
    raw = d.decompress(compressed, RAW_MAX+1)
    if len(raw)>RAW_MAX or d.unconsumed_tail or d.unused_data or not d.eof:
        raise ValueError("invalid or oversized routing")
    if len(raw)%320:
        raise ValueError("invalid Qwen4 routing length")
    return raw

def market_url(value):
    if not re.fullmatch(re.escape(FRONT)+r"/rl/[A-Za-z0-9._:-]{1,200}", value):
        raise ValueError("unexpected market URL")
    return value

def key(job,index):
    if not isinstance(job,str) or not job or len(job)>256 or not isinstance(index,int) or not 0<=index<2**32:
        raise ValueError("invalid sequence identity")
    return hashlib.sha256(f"{job}\0{index}".encode()).hexdigest()
