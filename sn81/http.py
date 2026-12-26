"""Small JSON HTTP client for the CPU service and offline tests."""
import json
from urllib.request import Request,urlopen

def json_request(url,body=None,headers=None,timeout=30):
    h=dict(headers or {})
    data=None
    if body is not None:
        h["Content-Type"]="application/json"
        data=json.dumps(body).encode()
    with urlopen(Request(url,data=data,headers=h),timeout=timeout) as response:
        return json.load(response)
