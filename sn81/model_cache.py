"""Resolve Runpod Model Store snapshots or an explicit legacy Global Volume cache."""
import hashlib
import json
import logging
import os
import re
import shutil
from pathlib import Path

def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(8<<20),b""): h.update(chunk)
    return h.hexdigest()

def files(root):
    return [p for p in root.rglob("*") if p.is_file() and ".cache" not in p.relative_to(root).parts]

def safe_rel(name):
    p=Path(name)
    if p.is_absolute() or ".." in p.parts or not p.parts: raise ValueError("unsafe model path")
    return p

def restore(root,dest,revision):
    manifest=json.loads((root/"READY.json").read_text())
    if manifest["revision"]!=revision or not manifest["files"]: raise ValueError("wrong cache revision")
    for entry in manifest["files"]:
        rel=safe_rel(entry["name"]); src=root/"files"/rel; target=dest/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.is_file() or target.stat().st_size!=entry["size"] or digest(target)!=entry["sha256"]:
            shutil.copyfile(src,target)
            if target.stat().st_size!=entry["size"] or digest(target)!=entry["sha256"]:
                target.unlink(missing_ok=True); raise ValueError("global cache incomplete or corrupt")
    return str(dest)

def populate(root,dest,revision):
    if (root/"READY.json").exists(): raise RuntimeError("immutable snapshot already exists")
    manifest={"revision":revision,"files":[]}
    for path in files(dest):
        rel=path.relative_to(dest); target=root/"files"/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
        manifest["files"].append({"name":str(rel),"size":path.stat().st_size,"sha256":digest(path)})
    if not manifest["files"]: raise RuntimeError("empty snapshot")
    # Object-mounted filesystem does not support POSIX atomic rename. Mark last;
    # all files verified on restore; never read partial data as model weights.
    (root/"READY.json").write_text(json.dumps(manifest))

def native_snapshot(model, revision, root):
    """Use only the exact, pre-downloaded HF snapshot. No copy or network fallback."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*", model):
        raise ValueError("invalid Hugging Face model id")
    if not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("expected pinned HF commit")
    repo = Path(root) / ("models--" + model.replace("/", "--"))
    snapshot = repo / "snapshots" / revision
    if not snapshot.is_dir():
        raise RuntimeError(f"RUNPOD_CACHE_MISS: required {model}@{revision} not present at {snapshot}; "
                           "configure Cached model for the required revision; refusing paid download")
    def require_file(path):
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"RUNPOD_CACHE_INCOMPLETE: missing/empty {path}; refusing paid download")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        require_file(snapshot / name)
        try:
            # tokenizer.json is large; existence check suffices, the loader parses it.
            if name != "tokenizer.json":
                if not isinstance(json.loads((snapshot / name).read_text()), dict):
                    raise ValueError("expected object")
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"RUNPOD_CACHE_INCOMPLETE: invalid {name}") from exc
    index = snapshot / "model.safetensors.index.json"
    if index.exists() or index.is_symlink():
        require_file(index)
        try:
            weight_map = json.loads(index.read_text())["weight_map"]
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("empty or invalid weight_map")
            shards = {safe_rel(name) for name in weight_map.values()}
            if any(p.suffix != ".safetensors" for p in shards):
                raise ValueError("unexpected weight format")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            raise RuntimeError("RUNPOD_CACHE_INCOMPLETE: invalid weight index") from exc
        for shard in shards:
            require_file(snapshot / shard)
    else:
        require_file(snapshot / "model.safetensors")
        shards = {Path("model.safetensors")}
    logging.getLogger(__name__).info(
        "RUNPOD_CACHE_HIT model=%s revision=%s shards=%d path=%s",
        model, revision, len(shards), snapshot)
    return str(snapshot)


def model_path(model,revision):
    if not re.fullmatch(r"[a-f0-9]{40}",revision): raise ValueError("expected pinned HF commit")
    mode=os.environ.get("MODEL_CACHE_MODE","runpod")
    if mode == "runpod":
        return native_snapshot(model, revision, os.environ.get(
            "RUNPOD_MODEL_CACHE_ROOT", "/runpod-volume/huggingface-cache/hub"))
    if mode not in ("read","populate","off"): raise ValueError("invalid MODEL_CACHE_MODE")
    from huggingface_hub import snapshot_download
    local=Path(os.environ.get("LOCAL_MODEL_ROOT","/tmp/sn81-model"))/revision
    local.mkdir(parents=True,exist_ok=True)
    root=Path(os.environ.get("GLOBAL_VOLUME_PATH","/runpod-volume"))
    if mode!="off" and not os.path.ismount(root):
        raise RuntimeError("Global Volume not mounted; attach or set MODEL_CACHE_MODE=off")
    cache=root/"sn81-models"/revision
    if mode!="off" and (cache/"READY.json").exists():
        return restore(cache,local,revision)
    model_dir=Path(snapshot_download(model,revision=revision,local_dir=str(local)))
    if mode=="populate":
        cache.mkdir(parents=True,exist_ok=True)
        populate(cache,model_dir,revision)
    return str(model_dir)
