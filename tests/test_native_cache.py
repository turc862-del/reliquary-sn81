import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sn81.model_cache import model_path, native_snapshot

MODEL = "Qwen/Qwen4-35B-A3B"
REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
OTHER = "a" * 40

class RunpodCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / ("models--" + MODEL.replace("/", "--"))
        self.path = self.repo / "snapshots" / REV
        self.path.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
            (self.path / name).write_text("{}")
        self.shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        self.index = self.path / "model.safetensors.index.json"
        self.index.write_text(json.dumps({"weight_map": {"a":self.shards[0], "b":self.shards[1]}}))
        for name in self.shards:
            (self.path / name).write_bytes(b"fixture")

    def test_exact_snapshot_and_no_copy_or_hf_download(self):
        with patch.dict(os.environ, {"MODEL_CACHE_MODE":"runpod","RUNPOD_MODEL_CACHE_ROOT":str(self.root)}), \
             patch.dict("sys.modules", {"huggingface_hub":None}):
            self.assertEqual(model_path(MODEL,REV),str(self.path))

    def test_default_is_native(self):
        with patch.dict(os.environ, {"RUNPOD_MODEL_CACHE_ROOT":str(self.root)}, clear=True):
            self.assertEqual(model_path(MODEL,REV),str(self.path))

    def test_wrong_revision_never_falls_back_to_main(self):
        (self.repo/"refs").mkdir()
        (self.repo/"refs"/"main").write_text(REV)
        with self.assertRaisesRegex(RuntimeError,"RUNPOD_CACHE_MISS"):
            native_snapshot(MODEL,OTHER,self.root)

    def test_missing_shard_fails(self):
        (self.path/self.shards[1]).unlink()
        with self.assertRaisesRegex(RuntimeError,"RUNPOD_CACHE_INCOMPLETE"):
            native_snapshot(MODEL,REV,self.root)

    def test_zero_length_shard_fails(self):
        (self.path/self.shards[1]).write_bytes(b"")
        with self.assertRaisesRegex(RuntimeError,"RUNPOD_CACHE_INCOMPLETE"):
            native_snapshot(MODEL,REV,self.root)

    def test_hf_symlink_layout(self):
        blobs=self.repo/"blobs"
        blobs.mkdir()
        weight=self.path/self.shards[0]
        weight.rename(blobs/"hash")
        weight.symlink_to("../../blobs/hash")
        self.assertEqual(native_snapshot(MODEL,REV,self.root),str(self.path))
        (blobs/"hash").unlink()
        with self.assertRaisesRegex(RuntimeError,"RUNPOD_CACHE_INCOMPLETE"):
            native_snapshot(MODEL,REV,self.root)

    def test_empty_index_rejected(self):
        self.index.write_text('{"weight_map":{}}')
        with self.assertRaisesRegex(RuntimeError,"RUNPOD_CACHE_INCOMPLETE"):
            native_snapshot(MODEL,REV,self.root)

    def test_unsafe_index_rejected(self):
        self.index.write_text('{"weight_map":{"a":"../other.safetensors"}}')
        with self.assertRaisesRegex(RuntimeError,"RUNPOD_CACHE_INCOMPLETE"):
            native_snapshot(MODEL,REV,self.root)

    def test_missing_config_rejected(self):
        (self.path/"config.json").unlink()
        with self.assertRaisesRegex(RuntimeError,"RUNPOD_CACHE_INCOMPLETE"):
            native_snapshot(MODEL,REV,self.root)

    def test_wrong_model_rejected(self):
        with self.assertRaisesRegex(RuntimeError,"RUNPOD_CACHE_MISS"):
            native_snapshot("Other/Model",REV,self.root)

    def test_invalid_repo_and_revision(self):
        with self.assertRaises(ValueError):
            native_snapshot("../Qwen",REV,self.root)
        with self.assertRaises(ValueError):
            native_snapshot(MODEL,"main",self.root)

    def test_single_file_snapshot(self):
        self.index.unlink()
        (self.path/"model.safetensors").write_bytes(b"fixture")
        self.assertEqual(native_snapshot(MODEL,REV,self.root),str(self.path))

if __name__ == "__main__":
    unittest.main()
