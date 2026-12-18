"""Image and text embeddings in a shared vector space (CLIP)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Protocol

import numpy as np
from PIL import Image


class Embedder(Protocol):
    """Maps images and text into the same L2-normalized vector space."""

    model_id: str
    dim: int

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray: ...

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray: ...


class ClipEmbedder:
    """OpenCLIP model. Weights are downloaded on first use and cached by Hugging Face Hub."""

    def __init__(
        self, model_name: str, pretrained: str, device: str = "auto", batch_size: int = 32
    ) -> None:
        import open_clip
        import torch

        self._torch = torch
        self._device = _resolve_device(torch, device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self._device
        )
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(model_name)
        self._batch_size = batch_size
        # One forward pass at a time: keeps peak memory bounded and is safe on every backend.
        self._lock = threading.Lock()
        self.model_id = f"{model_name}/{pretrained}"
        self.dim = int(self.embed_texts(["a photo"]).shape[1])

    @property
    def device(self) -> str:
        return self._device

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        outputs = []
        for start in range(0, len(images), self._batch_size):
            batch = images[start : start + self._batch_size]
            pixels = self._torch.stack([self._preprocess(img) for img in batch])
            outputs.append(self._encode(self._model.encode_image, pixels))
        return self._concat(outputs)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        outputs = []
        for start in range(0, len(texts), self._batch_size):
            tokens = self._tokenizer(list(texts[start : start + self._batch_size]))
            outputs.append(self._encode(self._model.encode_text, tokens))
        return self._concat(outputs)

    def _encode(self, encode, inputs) -> np.ndarray:
        torch = self._torch
        with self._lock, torch.inference_mode():
            features = encode(inputs.to(self._device)).float()
            features = torch.nn.functional.normalize(features, dim=-1)
            return features.cpu().numpy().astype(np.float32)

    def _concat(self, outputs: list[np.ndarray]) -> np.ndarray:
        if not outputs:
            return np.zeros((0, getattr(self, "dim", 0)), dtype=np.float32)
        return np.concatenate(outputs, axis=0)


def _resolve_device(torch, requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
