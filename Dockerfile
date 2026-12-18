FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN git clone https://github.com/fashn-AI/fashn-vton-1.5.git /opt/fashn && cd /opt/fashn && git checkout 194a30deb69ebf9acc445a13a8695a0d85aa16ea && pip install --no-cache-dir . 'diffusers>=0.37,<0.39' 'transformers>=4.57,<5' accelerate safetensors sentencepiece pillow protobuf 'runpod>=1.7,<2' 'gguf>=0.17' && python -c "from fashn_vton import TryOnPipeline; from diffusers import QwenImageEditPlusPipeline, GGUFQuantizationConfig, QwenImageTransformer2DModel"
COPY handler.py worker.py images.py ./
ENV MODEL=qwen2511-q4
CMD ["python","-u","handler.py"]
