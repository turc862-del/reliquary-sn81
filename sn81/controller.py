"""Always-on CPU audit service; no mining leases, no GPU requests."""
import hmac
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from .http import json_request
from .protocol import FRONT,MODEL,VALIDATOR,RAW_MAX,request_binding,reveal_binding,transport,market_url
from .store import Store,S3Blobs

LOG=logging.getLogger("sn81.controller")
class Auditor:
    def __init__(self,store,hotkey,sign,post=None):
        self.store,self.hotkey,self.sign=store,hotkey,sign
        self.post=post or self._post; self.last_cycle=0
        self.success=0; self.failures=0; self.lock=threading.Lock()
    @staticmethod
    def _post(url,body):
        return json_request(url,body,timeout=25)
    def poll(self,url):
        try:
            market_url(url)
            at=int(time.time())
            payload={"miner_hotkey":self.hotkey,"at":at,"signature":self.sign(request_binding(self.hotkey,at))}
            reply=self.post(url+"/tinker/routing-requests",payload)
            if not isinstance(reply,dict) or reply.get("error") or not isinstance(reply.get("requests",[]),list):
                raise ValueError("invalid audit list")
            for item in reply.get("requests",[]):
                try:
                    job,index=str(item["job_id"]),int(item["index"])
                    proof=self.store.fetch(job,index,extend=True)
                    if proof is None:
                        LOG.error("requested proof unavailable: %s/%d",job,index); self.failures+=1; continue
                    data=transport(proof); at=int(time.time())
                    payload={"miner_hotkey":self.hotkey,"at":at,"job_id":job,"index":index,"routing":data,
                             "signature":self.sign(reveal_binding(self.hotkey,at,job,index,data))}
                    ans=self.post(url+"/tinker/routing",payload)
                    if not ans.get("ok"): raise RuntimeError("reveal refused")
                    with self.lock: self.success+=1
                except Exception:
                    with self.lock: self.failures+=1
                    LOG.exception("audit reveal failed; will retry next poll")
            return True
        except Exception:
            LOG.exception("audit poll failed: %s",url)
            return False
    def loop(self):
        active=[]; updated=-1e9
        with ThreadPoolExecutor(max_workers=8) as pool:
            while True:
                start=time.monotonic()
                try:
                    try:
                        if start-updated>60:
                            listing=json_request(FRONT+"/rl/tasks",timeout=10)
                            active=[]
                            for row in listing:
                                a=row.get("auction",{})
                                if a.get("kind")=="tinker" and a.get("open") and a.get("model",{}).get("id")==MODEL:
                                    active.append(market_url(FRONT+"/rl/"+row["task_id"]))
                            updated=start
                    except Exception:
                        LOG.exception("market discovery failed; polling stored markets anyway")
                    markets=list(dict.fromkeys(self.store.markets()+active))
                    results=list(pool.map(self.poll,markets))
                    if (markets and all(results)) or (not markets and start-updated<90):
                        self.last_cycle=time.time()
                    self.store.prune()
                except Exception:
                    LOG.exception("audit cycle failed")
                time.sleep(max(1,10-(time.monotonic()-start)))

class State:
    def __init__(self,store,auditor,token):
        self.store,self.auditor,self.token=store,auditor,token
        self.flag=store.root/"drain.flag"
        self.drain=self.flag.exists()
        self.lock=threading.Lock()
    def set_drain(self,enabled):
        with self.lock:
            if enabled: self.flag.touch()
            else: self.flag.unlink(missing_ok=True)
            self.drain=enabled
    def health(self):
        return self.store.stats()|{"hotkey":self.auditor.hotkey,"audit_ready":time.time()-self.auditor.last_cycle<90,
                "audit_success":self.auditor.success,"audit_failures":self.auditor.failures,
                "drain":self.drain}

def handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,fmt,*args): LOG.info(fmt,*args)
        def send_json(self,status,msg):
            data=json.dumps(msg).encode(); self.send_response(status)
            self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(data)))
            self.end_headers(); self.wfile.write(data)
        def authorized(self):
            if not hmac.compare_digest(self.headers.get("Authorization",""),"Bearer "+state.token):
                self.send_json(401,{"error":"unauthorized"}); return False
            return True
        def do_GET(self):
            if not self.authorized(): return
            if self.path!="/health": return self.send_json(404,{"error":"not found"})
            self.send_json(200,state.health())
        def do_POST(self):
            if not self.authorized(): return
            try:
                if self.path in ("/drain","/resume"):
                    state.set_drain(self.path=="/drain")
                    return self.send_json(200,{"ok":True,"drain":state.drain})
                if self.path!="/proof": return self.send_json(404,{"error":"not found"})
                n=int(self.headers["Content-Length"])
                if not 0<n<=RAW_MAX+65536: raise ValueError("bad proof size")
                self.connection.settimeout(45)
                body=self.rfile.read(n)
                if len(body)!=n: raise ValueError("short body")
                expiry=state.store.put(self.headers["X-Job"],int(self.headers["X-Index"]),
                    self.headers["X-Market"],float(self.headers["X-Lease-Until"]),body,self.headers["X-SHA256"])
                self.send_json(200,{"ok":True,"expires":expiry})
            except (ValueError,KeyError,TypeError):
                LOG.exception("invalid proof request"); self.send_json(400,{"error":"invalid proof"})
            except Exception:
                LOG.exception("proof write failed"); self.send_json(503,{"error":"storage unavailable"})
    return Handler

def main():
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    from bittensor_wallet import Wallet
    w=Wallet(name=os.environ["WALLET_NAME"],hotkey=os.environ["HOTKEY_NAME"],path=os.environ["WALLET_PATH"])
    kp=w.hotkey
    token=os.environ["CONTROLLER_TOKEN"]
    if len(token)<32: raise ValueError("CONTROLLER_TOKEN must be at least 32 characters")
    store=Store(os.environ.get("PROOF_STATE_DIR","./state"),S3Blobs() if os.environ.get("PROOF_BACKEND")=="s3" else None,
                int(os.environ.get("PROOF_MAX_BYTES","0")))
    auditor=Auditor(store,kp.ss58_address,lambda b:kp.sign(b).hex())
    state=State(store,auditor,token)
    threading.Thread(target=auditor.loop,daemon=True).start()
    # TLS terminates at the reverse proxy; never expose this HTTP socket publicly.
    ThreadingHTTPServer(("127.0.0.1",int(os.environ.get("CONTROLLER_PORT","8765"))),handler(state)).serve_forever()

if __name__=="__main__": main()
