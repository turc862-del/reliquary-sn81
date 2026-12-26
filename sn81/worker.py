"""Queue handler delegates generation and protocol requests to the pinned official miner."""
import base64
import hashlib
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

def wallet_install():
    # Only the dedicated hotkey file, never the coldkey or coldkey seed.
    base=Path("/tmp/sn81-wallet")
    name=os.environ.get("WALLET_NAME","sn81"); hk=os.environ.get("HOTKEY_NAME","miner")
    for x in (name,hk):
        if not x or x in (".","..") or "/" in x or "\\" in x: raise ValueError("invalid wallet path")
    path=base/name/"hotkeys"/hk; path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    path.write_bytes(base64.b64decode(os.environ["HOTKEY_FILE_B64"],validate=True)); path.chmod(0o600)
    os.environ["WALLET_PATH"]=str(base)

def handler(job):
    inp=job.get("input") or {}
    if inp.get("action")!="mine": return {"error":"expected action=mine"}
    # A session duration is a soft drain trigger; no automatic financial cap.
    soft=int(inp.get("session_seconds",0))
    if soft<0: return {"error":"session_seconds must be >=0"}
    wallet_install()
    env=os.environ.copy(); env["SESSION_SECONDS"]=str(soft)
    # The subprocess owns vLLM; exit frees weights, even if Runpod reuses the worker.
    child=subprocess.Popen([sys.executable,"-m","sn81.mine"],env=env,start_new_session=True)
    try:
        code=child.wait()
    finally:
        if child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL); child.wait()
    if code: raise RuntimeError(f"miner exit code {code}; see worker logs")
    return {"ok":True,"message":"Mining session drained. Check controller audits and official payout ledger."}

if __name__=="__main__":
    import runpod
    runpod.serverless.start({"handler":handler})
