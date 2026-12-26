"""Durable metadata and compressed blobs; never evict a live proof."""
import hashlib
import os
import sqlite3
import threading
import time
from pathlib import Path
from .protocol import canonical,key,market_url,HOLD,SAFETY

class LocalBlobs:
    def __init__(self, path):
        self.path=Path(path); self.path.mkdir(parents=True,exist_ok=True)
    def put(self,k,b):
        path=self.path/k
        temp=self.path/(k+".tmp")
        with open(temp,"wb") as f:
            f.write(b); f.flush(); os.fsync(f.fileno())
        os.replace(temp,path)
        fd=os.open(self.path,os.O_DIRECTORY)
        try: os.fsync(fd)
        finally: os.close(fd)
    def get(self,k):
        return (self.path/k).read_bytes()
    def delete(self,k):
        (self.path/k).unlink(missing_ok=True)

class S3Blobs:
    def __init__(self):
        import boto3
        self.bucket=os.environ["S3_BUCKET"]
        self.prefix=os.environ.get("S3_PREFIX","reliquary-sn81/proofs").strip("/")+"/"
        self.client=boto3.client("s3",endpoint_url=os.environ["S3_ENDPOINT_URL"],
                                 region_name=os.environ.get("AWS_DEFAULT_REGION","auto"))
    def put(self,k,b):
        self.client.put_object(Bucket=self.bucket,Key=self.prefix+k,Body=b,ContentType="application/octet-stream")
    def get(self,k):
        return self.client.get_object(Bucket=self.bucket,Key=self.prefix+k)["Body"].read()
    def delete(self,k):
        self.client.delete_object(Bucket=self.bucket,Key=self.prefix+k)

class Store:
    def __init__(self,root,blobs=None,max_bytes=0,clock=time.time):
        root=Path(root); root.mkdir(parents=True,exist_ok=True)
        self.root=root
        self.blobs=blobs or LocalBlobs(root/"blobs")
        self.db=sqlite3.connect(root/"proofs.sqlite",check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS proofs
          (id TEXT PRIMARY KEY, job TEXT NOT NULL, idx INTEGER NOT NULL, market TEXT NOT NULL,
           sha TEXT NOT NULL, size INTEGER NOT NULL, expires REAL NOT NULL)""")
        self.db.commit()
        self.lock=threading.RLock(); self.clock=clock; self.max_bytes=max_bytes
    def put(self,job,index,market,lease_until,body,sha):
        market_url(market); k=key(job,index)
        now=self.clock()
        # A conservative lease expiry; never start TTL before a possible delivery.
        if not now-120<=lease_until<=now+86400:
            raise ValueError("lease outside expected window")
        if hashlib.sha256(canonical(body)).hexdigest()!=sha:
            raise ValueError("routing digest mismatch")
        expiry=max(now,lease_until)+HOLD+SAFETY
        with self.lock:
            old=self.db.execute("SELECT sha,size,market FROM proofs WHERE id=?",(k,)).fetchone()
            if old and (old[0]!=sha or old[2]!=market):
                raise ValueError("conflicting proof identity")
            total=self.stats()["bytes"]-(old[1] if old else 0)+len(body)
            if self.max_bytes and total>self.max_bytes:
                raise OSError("proof storage full; refusing new proof, not evicting live data")
            # Confirm backing-store write before committing metadata / acknowledging worker.
            self.blobs.put(k,body)
            self.db.execute("""INSERT INTO proofs VALUES (?,?,?,?,?,?,?)
              ON CONFLICT(id) DO UPDATE SET expires=max(expires,excluded.expires),size=excluded.size""",
              (k,job,index,market,sha,len(body),expiry))
            self.db.commit()
        return expiry
    def fetch(self,job,index,extend=False):
        k=key(job,index)
        with self.lock:
            row=self.db.execute("SELECT sha FROM proofs WHERE id=? AND expires>=?",(k,self.clock())).fetchone()
            if not row: return None
            b=self.blobs.get(k)
            if hashlib.sha256(canonical(b)).hexdigest()!=row[0]:
                raise ValueError("stored proof corruption")
            if extend:
                self.db.execute("UPDATE proofs SET expires=max(expires,?) WHERE id=?", (self.clock()+600+SAFETY,k))
                self.db.commit()
            return b
    def markets(self):
        with self.lock:
            return [r[0] for r in self.db.execute("SELECT DISTINCT market FROM proofs WHERE expires>=?",(self.clock(),))]
    def extend(self,job,index):
        with self.lock:
            self.db.execute("UPDATE proofs SET expires=max(expires,?) WHERE id=?",
                            (self.clock()+600+SAFETY,key(job,index))); self.db.commit()
    def prune(self):
        with self.lock:
            rows=self.db.execute("SELECT id FROM proofs WHERE expires<?",(self.clock(),)).fetchall()
            for (k,) in rows:
                self.blobs.delete(k)
                self.db.execute("DELETE FROM proofs WHERE id=?",(k,))
                self.db.commit()
            return len(rows)
    def stats(self):
        with self.lock:
            n,b=self.db.execute("SELECT count(*),coalesce(sum(size),0) FROM proofs").fetchone()
            return {"proofs":n,"bytes":b}
