FROM ghcr.io/reliquadotai/reliquary-evaluation:miner-qwen4-sha-a848e2ba9f0d12a337d302404888eca708434793@sha256:bba22fad1d30184d1f537764f11b1cfbb1f95e7f3f9d8b7511c8700a637f8789
USER root
WORKDIR /opt/sn81
COPY sn81 /opt/sn81/sn81
# Preserve the pinned torch/vLLM/transformers/HF stack. Fail if pip would change it.
RUN python3 -c 'from importlib.metadata import version; print("\n".join(n+"=="+version(n) for n in ("torch","vllm","transformers","huggingface-hub")))' > /tmp/keep.txt \
 && python3 -m pip install --no-cache-dir -c /tmp/keep.txt 'runpod==1.10.1' \
 && python3 -c 'from importlib.metadata import version; print("\n".join(n+"=="+version(n) for n in ("torch","vllm","transformers","huggingface-hub")))' > /tmp/after.txt \
 && cmp /tmp/keep.txt /tmp/after.txt \
 && python3 -c 'import runpod; from reliquary.tinker_market.miner import TinkerMiner; from reliquary.miner.vllm_generation import SUPPORTED_VLLM_V2_BUILDS; import vllm; assert vllm.__version__ in SUPPORTED_VLLM_V2_BUILDS' \
 && rm /tmp/keep.txt /tmp/after.txt
ENV PYTHONPATH=/opt/sn81 PYTHONUNBUFFERED=1 MODEL_CACHE_MODE=runpod
# Root is needed only if Runpod presents the volume root-owned. Do not mount coldkey.
ENTRYPOINT []
CMD ["python3","-m","sn81.worker"]
