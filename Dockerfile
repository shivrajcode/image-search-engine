FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# CPU-only PyTorch and a matching torchvision (open_clip needs both from the same build);
# the default wheels bundle CUDA and are several GB larger.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" torchvision

COPY pyproject.toml README.md ./
COPY image_search ./image_search
RUN pip install . && useradd --create-home --uid 1000 app && mkdir -p /data && chown app /data

USER app

ARG CLIP_MODEL=ViT-B-32
ARG CLIP_PRETRAINED=laion2b_s34b_b79k
ENV IMAGE_SEARCH_DATA_DIR=/data \
    IMAGE_SEARCH_CLIP_MODEL=${CLIP_MODEL} \
    IMAGE_SEARCH_CLIP_PRETRAINED=${CLIP_PRETRAINED}

# Bake the model weights into the image so containers start without downloading them.
RUN python -c "import open_clip; open_clip.create_model_and_transforms('${CLIP_MODEL}', pretrained='${CLIP_PRETRAINED}')"
ENV HF_HUB_OFFLINE=1

VOLUME /data
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4)"

CMD ["image-search", "serve", "--host", "0.0.0.0", "--port", "8000"]
