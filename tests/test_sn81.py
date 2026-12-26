import base64
import hashlib
import json
import tempfile
import threading
import time
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer

from sn81.protocol import *
from sn81.store import Store
from sn81.controller import Auditor,State,handler
from sn81.model_cache import populate,restore
from sn81.mine import TrackedExecutor,adapt,RemoteSpool
from sn81.worker import handler as worker_handler

MARKET=FRONT+"/rl/order-demo"
RAW=bytes(range(256))*5
BODY=zlib.compress(RAW)
SHA=hashlib.sha256(RAW).hexdigest()

class ProofTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.now=1000
        self.s=Store(self.temp.name,clock=lambda:self.now)
    def tearDown(self):
        self.s.db.close(); self.temp.cleanup()
    def put(self,idx=0):
        return self.s.put("job",idx,MARKET,1100,BODY,SHA)
    def test_roundtrip_restart(self):
        expires=self.put()
        self.assertEqual(expires,1100+HOLD+SAFETY)
        self.s.db.close()
        self.s=Store(self.temp.name,clock=lambda:self.now)
        self.assertEqual(self.s.fetch("job",0),BODY)
        self.assertEqual(self.s.markets(),[MARKET])
    def test_expiry(self):
        expiry=self.put()
        self.now=expiry-1
        self.assertEqual(self.s.prune(),0)
        self.now=expiry+1
        self.assertEqual(self.s.prune(),1)
        self.assertIsNone(self.s.fetch("job",0))
    def test_capacity_never_evict(self):
        self.s.max_bytes=len(BODY)
        self.put()
        with self.assertRaises(OSError): self.put(1)
        self.assertEqual(self.s.fetch("job",0),BODY)
    def test_conflict(self):
        self.put()
        altered=RAW[::-1]
        with self.assertRaises(ValueError):
            self.s.put("job",0,MARKET,1100,zlib.compress(altered),hashlib.sha256(altered).hexdigest())
    def test_bad_digest(self):
        with self.assertRaises(ValueError): self.s.put("job",0,MARKET,1100,BODY,"f"*64)
    def test_bad_market(self):
        with self.assertRaises(ValueError): self.s.put("job",0,"https://evil.example/rl/x",1100,BODY,SHA)
    def test_invalid_length(self):
        with self.assertRaises(ValueError): canonical(zlib.compress(b"abc"))
    def test_audit_no_gpu(self):
        self.put()
        posts=[]
        def post(url,body):
            posts.append((url,body))
            if url.endswith("/routing-requests"): return {"requests":[{"job_id":"job","index":0}]}
            return {"ok":True}
        a=Auditor(self.s,"5Miner",lambda b:b.hex(),post)
        self.assertTrue(a.poll(MARKET))
        self.assertEqual(a.success,1)
        req=posts[0][1]
        self.assertEqual(req["signature"],request_binding("5Miner",req["at"]).hex())
        body=posts[1][1]
        self.assertEqual(zlib.decompress(base64.b64decode(body["routing"])),RAW)
        self.assertEqual(body["signature"],reveal_binding("5Miner",body["at"],"job",0,body["routing"]).hex())
    def test_drain_persistent(self):
        a=Auditor(self.s,"5Miner",lambda b:b.hex())
        state=State(self.s,a,"x"*64)
        state.set_drain(True)
        self.assertTrue(State(self.s,a,"x"*64).drain)
        state.set_drain(False)
        self.assertFalse(State(self.s,a,"x"*64).drain)
    def test_http_durable_ack_and_auth(self):
        a=Auditor(self.s,"5Miner",lambda b:b.hex())
        state=State(self.s,a,"x"*64)
        server=ThreadingHTTPServer(("127.0.0.1",0),handler(state))
        t=threading.Thread(target=server.serve_forever,daemon=True);t.start()
        url=f"http://127.0.0.1:{server.server_port}"
        try:
            with self.assertRaises(HTTPError) as err: urlopen(url+"/health")
            self.assertEqual(err.exception.code,401)
            headers={"Authorization":"Bearer "+"x"*64,"X-Job":"job","X-Index":"0",
                "X-Market":MARKET,"X-Lease-Until":"1100","X-SHA256":SHA}
            with urlopen(Request(url+"/proof",data=BODY,headers=headers)) as r:
                self.assertTrue(json.load(r)["ok"])
            self.assertEqual(self.s.fetch("job",0),BODY)
        finally:
            server.shutdown();server.server_close();t.join()

class OtherTests(unittest.TestCase):
    def test_upstream_signing_vectors(self):
        v=json.loads((Path(__file__).parent/"upstream_vectors.json").read_text())
        self.assertEqual(request_binding("5Miner",1000,"5Validator").hex(),v["request"])
        self.assertEqual(reveal_binding("5Miner",1000,"job-x",2,"abc=","5Validator").hex(),v["reveal"])
    def test_model_cache_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"global";src=Path(d)/"source";dest=Path(d)/"dest"
            src.mkdir();(src/"weights.safetensors").write_bytes(b"model")
            populate(root,src,"revision")
            restore(root,dest,"revision")
            self.assertEqual((dest/"weights.safetensors").read_bytes(),b"model")
            (root/"files"/"weights.safetensors").write_bytes(b"wrong")
            (dest/"weights.safetensors").unlink()
            with self.assertRaises(ValueError): restore(root,dest,"revision")
    def test_tracked_executor(self):
        gate=threading.Event()
        exe=TrackedExecutor(ThreadPoolExecutor(max_workers=1))
        f=exe.submit(gate.wait)
        self.assertEqual(exe.count(),1)
        gate.set();f.result();exe.shutdown(wait=True)
        self.assertEqual(exe.count(),0)
    def test_drain_blocks_new_leases(self):
        class Fake:
            def __init__(self): self._submitters=ThreadPoolExecutor(max_workers=1);self.calls=0;self.beats=0
            def fill(self): self.calls+=1;return 1
            def heartbeat(self): self.beats+=1
            def held(self): return 0
            def pump(self): return 0
        m=adapt(Fake)()
        self.assertEqual(m.fill(),1)
        m.begin_drain()
        self.assertEqual(m.fill(),0)
        self.assertEqual(m.calls,1)
        self.assertEqual(m.beats,1)
        self.assertTrue(m.drained())
        m._submitters.shutdown()
    def test_remote_spool_before_official_submit(self):
        events=[]
        class Remote:
            def put(self,job,index,canonical,market,until):
                events.append(("persist",job,index,canonical,market,until))
        class Fake:
            def __init__(self):
                self._submitters=ThreadPoolExecutor(max_workers=1)
                self.spool=RemoteSpool(Remote())
            def _submit_until(self,url,job,sequences,until,routed):
                self.spool.put(job["job_id"],0,routed[0])
                events.append(("submit",))
                return True
        m=adapt(Fake)()
        self.assertTrue(m._submit_until(MARKET,{"job_id":"job","prompt_tokens":[1]},[{"tokens":[2]}],1100,[RAW]))
        self.assertEqual(events,[("persist","job",0,RAW,MARKET,1100),("submit",)])
        m._submitters.shutdown()
    def test_invalid_worker_input_no_gpu(self):
        self.assertIn("error",worker_handler({"input":{"action":"anything"}}))
if __name__=="__main__":unittest.main()
