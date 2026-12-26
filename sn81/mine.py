"""Run official TinkerMiner with remote durable proof spool and graceful draining."""
import hashlib
import logging
import os
import signal
import threading
import time
import zlib
from pathlib import Path
from .protocol import FRONT,MODEL,VALIDATOR,HOLD
from .model_cache import model_path
LOG=logging.getLogger("sn81.mine")

class Remote:
    def __init__(self):
        self.url=os.environ["CONTROLLER_URL"].rstrip("/")
        if not self.url.startswith("https://"): raise ValueError("controller HTTPS required")
        self.headers={"Authorization":"Bearer "+os.environ["CONTROLLER_TOKEN"]}
    def health(self):
        import requests
        r=requests.get(self.url+"/health",headers=self.headers,timeout=10)
        r.raise_for_status(); return r.json()
    def put(self,job,index,canonical,market,until):
        import requests
        headers=self.headers|{"X-Job":job,"X-Index":str(index),"X-Market":market,
                "X-Lease-Until":str(until),"X-SHA256":hashlib.sha256(canonical).hexdigest(),
                "Content-Type":"application/octet-stream"}
        data=zlib.compress(canonical,6)
        for attempt in range(3):
            try:
                if time.time()>=until: raise OSError("lease expired before proof persisted")
                r=requests.post(self.url+"/proof",headers=headers,data=data,timeout=(5,min(30,max(1,until-time.time()))))
                r.raise_for_status()
                if not r.json().get("ok"): raise OSError("controller did not acknowledge")
                return
            except (requests.RequestException,ValueError,OSError) as exc:
                if attempt==2: raise OSError("proof persistence failed") from exc
                time.sleep(1)

class RemoteSpool:
    ttl_s=HOLD
    def __init__(self,remote): self.remote=remote; self.ctx=threading.local()
    def put(self,job,index,canonical):
        self.remote.put(job,index,canonical,self.ctx.market,self.ctx.until)

class TrackedExecutor:
    def __init__(self,inner):
        self.inner=inner; self.n=0; self.lock=threading.Lock()
    def count(self):
        with self.lock: return self.n
    def submit(self,*a,**kw):
        with self.lock: self.n+=1
        try: f=self.inner.submit(*a,**kw)
        except BaseException:
            with self.lock: self.n-=1
            raise
        def ended(_):
            with self.lock: self.n-=1
        f.add_done_callback(ended); return f
    def shutdown(self,*a,**kw): return self.inner.shutdown(*a,**kw)

def adapt(base):
    class SessionMiner(base):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self._submitters=TrackedExecutor(self._submitters)
            self.drain=threading.Event()
            self.fill_lock=threading.Lock()
            self.pump_lock=threading.Lock()
            self.out_tokens=0; self.work_units=0.0; self.refused=0
            self.stats_lock=threading.Lock()
        def poll_reveals(self):
            # The VPS does this from durable proofs, even when GPU is off.
            return
        def fill(self):
            with self.fill_lock:
                if self.drain.is_set():
                    self.heartbeat()
                    return 0
                return super().fill()
        def pump(self):
            with self.pump_lock: return super().pump()
        def _submit_until(self,url,job,sequences,until,routed=None):
            self.spool.ctx.market=url; self.spool.ctx.until=until
            try:
                ok=super()._submit_until(url,job,sequences,until,routed)
                prompt=len(job["prompt_tokens"]); out=sum(len(s["tokens"]) for s in sequences)
                units=0.0
                for seq in sequences:
                    n=len(seq["tokens"]); length=prompt+n
                    factor=1 if length<=8192 else 2.05 if length<=32768 else 3.06 if length<=65536 else 5.45
                    units+=n*factor+prompt*0.076
                with self.stats_lock:
                    if ok: self.out_tokens+=out; self.work_units+=units
                    else: self.refused+=1
                return ok
            finally:
                self.spool.ctx.__dict__.clear()
        def begin_drain(self):
            with self.fill_lock: self.drain.set()
        def drained(self):
            with self.fill_lock,self.pump_lock:
                return self.drain.is_set() and self.held()==0 and self._submitters.count()==0
    return SessionMiner

def mine():
    import requests
    import bittensor as bt
    from reliquary.cli.main import _model_eos_ids
    from reliquary.miner.vllm_generation import VLLMRolloutGenerator
    from reliquary.models.registry import family_for_repo
    from reliquary.moe.routing import routing_shape
    from reliquary.moe.spool import spool_ttl_s
    from reliquary.tinker_market.follow import TinkerFollower,first_revision
    from reliquary.tinker_market.miner import AdapterCache,TinkerMiner,vllm_max_lora_rank
    from reliquary.shared.log_levels import unmute_reliquary_loggers
    unmute_reliquary_loggers()
    wallet=bt.Wallet(name=os.environ.get("WALLET_NAME","sn81"),hotkey=os.environ.get("HOTKEY_NAME","miner"),path=os.environ["WALLET_PATH"])
    kp=wallet.hotkey; remote=Remote()
    def check():
        h=remote.health()
        if h["hotkey"]!=kp.ss58_address or not h["audit_ready"]: raise RuntimeError("VPS audit service not ready / wrong hotkey")
        return h
    if check()["drain"]: raise RuntimeError("controller is in drain mode")
    def fetch():
        r=requests.get(FRONT+"/rl/tasks",timeout=30); r.raise_for_status(); return r.json()
    revision=first_revision(fetch(),model_id=MODEL)
    if not revision: raise RuntimeError("no open market for required base; no GPU startup")
    family=family_for_repo(MODEL); shape=routing_shape(family)
    if (shape.layers,shape.top_k,shape.experts)!=(40,8,256) or spool_ttl_s(family.moe_audit)!=HOLD:
        raise RuntimeError("audit profile changed; review integration first")
    max_jobs=int(os.environ.get("MAX_JOBS","32"))
    max_seqs=int(os.environ.get("MAX_NUM_SEQS","64"))
    max_loras=int(os.environ.get("MAX_LORAS","4"))
    max_context=int(os.environ.get("MAX_MODEL_LEN","65536"))
    max_images=int(os.environ.get("MAX_IMAGES","0"))
    price=float(os.environ.get("USD_PER_MUNITS","0.6"))
    mem=float(os.environ.get("GPU_MEMORY_UTILIZATION","0.94"))
    if not 1<=max_jobs<=64 or not 1<=max_seqs<=256 or not 0<price<=0.6 or not 0.85<=mem<1:
        raise ValueError("invalid mining configuration")
    model_dir=model_path(MODEL,revision)
    generator=VLLMRolloutGenerator(model_dir,max_model_len=max_context,max_num_seqs=max_seqs,
        gpu_memory_utilization=mem,max_loras=max_loras,max_lora_rank=vllm_max_lora_rank(
           model_dir,32,published_vllm_form=bool(family.lora_published_vllm_form)),routing=True,images=max_images)
    if check()["drain"]: raise RuntimeError("controller drain requested during loading")
    spool=RemoteSpool(remote)
    miner=adapt(TinkerMiner)(hotkey=kp.ss58_address,sign=lambda b:kp.sign(b).hex(),validator_hotkey=VALIDATOR,
        generator=generator,cache=AdapterCache(Path("/tmp/sn81-adapters"),max_adapters=max(65,max_jobs+1),
              published_vllm_form=bool(family.lora_published_vllm_form)),
        eos_ids=_model_eos_ids(model_dir),max_jobs=max_jobs,max_samples=max_seqs,
        routing_shape=shape,spool=spool,ask_usd_per_munits=price,max_context=max_context,max_images=max_images)
    follower=TinkerFollower(miner,validator_url=FRONT,fetch=fetch,model_id=MODEL,revision=revision)
    stop=threading.Event(); want_drain=threading.Event()
    signal.signal(signal.SIGTERM,lambda *_:want_drain.set())
    signal.signal(signal.SIGINT,lambda *_:want_drain.set())
    started=time.monotonic(); soft=int(os.environ.get("SESSION_SECONDS","0"))
    def monitor():
        misses=0
        while not stop.wait(10):
            try:
                if check()["drain"]: want_drain.set()
                misses=0
            except Exception:
                misses+=1
                LOG.exception("controller unavailable")
                if misses>=2: want_drain.set()
            elapsed=time.monotonic()-started
            if soft and elapsed>=soft: want_drain.set()
            if want_drain.is_set() and not miner.drain.is_set():
                LOG.warning("draining: no new leases")
                miner.begin_drain()
            with miner.stats_lock:
                LOG.info("METRICS elapsed=%.1f accepted_output_tokens=%s output_tps=%.2f accepted_work_units=%.2f rejected_jobs=%s jobs=%s",
                    elapsed,miner.out_tokens,miner.out_tokens/max(1,elapsed),miner.work_units,miner.refused,miner.submitted)
            if miner.drained():
                stop.set(); return
    threading.Thread(target=monitor,daemon=True).start()
    miner.run(stop,before_lease=follower.step)

if __name__=="__main__":
    logging.basicConfig(level=logging.INFO,format="%(asctime)s %(levelname)s %(message)s")
    mine()
