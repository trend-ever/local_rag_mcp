"""Four-track Embedding client: OpenAI/DashScope API, local_onnx (offline), bm25_only, local_hash_demo.

Pure stdlib HTTP + local ONNX Runtime with security hardening: URL scheme whitelist,
disabled cross-host redirects, truncated error reading, secret redaction, and NaN/zero-norm vector guards.
"""

from __future__ import annotations

import array
import contextlib
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib import error as urllib_error
from urllib import request as urllib_request

from local_rag.config import DEFAULT_HASH_DIM, LocalRagConfig
from local_rag.errors import EmbeddingError
from local_rag.security import redact_secrets, validate_embed_base_url

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None

_HASH_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z0-9_+-]+")


def detect_vector_math_backend() -> str:
    return "blob_numpy" if _np is not None else "blob_python"


def normalize_and_pack_vector(vec: Sequence[float]) -> Optional[bytes]:
    """L2-normalize a float vector and pack as little-endian float32 bytes.

    Returns None for zero-norm or non-finite vectors (prevents NaN poisoning).
    """
    if not vec:
        return None
    sq_sum = 0.0
    cleaned: List[float] = []
    for x in vec:
        fx = float(x)
        if not math.isfinite(fx):
            return None
        cleaned.append(fx)
        sq_sum += fx * fx
    norm = math.sqrt(sq_sum)
    if not math.isfinite(norm) or norm <= 1e-12:
        return None
    inv = 1.0 / norm
    normed = [x * inv for x in cleaned]
    arr = array.array("f", normed)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def unpack_vector(blob: bytes) -> array.array:
    arr = array.array("f")
    arr.frombytes(blob)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def cosine_dot_blobs(query_blob: bytes, cand_blob: bytes) -> float:
    """Exact cosine similarity between two L2-normalized little-endian float32 blobs."""
    if len(query_blob) != len(cand_blob) or not query_blob:
        return 0.0
    if _np is not None:
        q = _np.frombuffer(query_blob, dtype="<f4").astype(_np.float64, copy=False)
        c = _np.frombuffer(cand_blob, dtype="<f4").astype(_np.float64, copy=False)
        val = float(_np.dot(q, c))
    else:
        q_arr = unpack_vector(query_blob)
        c_arr = unpack_vector(cand_blob)
        val = float(sum(a * b for a, b in zip(q_arr, c_arr)))
    if not math.isfinite(val):
        return 0.0
    return max(-1.0, min(1.0, val))


def batch_cosine_scores(
    query_blob: bytes, candidates: Sequence[Tuple[int, bytes]]
) -> Dict[int, float]:
    """Compute exact cosine similarity between query_blob and candidate (rowid, blob) pairs."""
    if not query_blob or not candidates:
        return {}
    expected_bytes = len(query_blob)
    valid = [(rid, b) for rid, b in candidates if b is not None and len(b) == expected_bytes]
    if not valid:
        return {}
    if _np is not None:
        q = _np.frombuffer(query_blob, dtype="<f4")
        mat = _np.vstack([_np.frombuffer(b, dtype="<f4") for _, b in valid])
        dots = _np.einsum("ij,j->i", mat, q)
        out: Dict[int, float] = {}
        for (rid, _), score in zip(valid, dots.tolist()):
            fval = float(score)
            out[rid] = max(-1.0, min(1.0, fval)) if math.isfinite(fval) else 0.0
        return out
    q_arr = unpack_vector(query_blob)
    out = {}
    for rid, b in valid:
        c_arr = unpack_vector(b)
        val = float(sum(x * y for x, y in zip(q_arr, c_arr)))
        out[rid] = max(-1.0, min(1.0, val)) if math.isfinite(val) else 0.0
    return out


class _NoRedirectHandler(urllib_request.HTTPRedirectHandler):
    """Block HTTP redirects to prevent Authorization header exfiltration across hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise EmbeddingError(f"HTTP redirect ({code}) blocked for embedding API security.")


def _hash_embed_text(text: str, dim: int = DEFAULT_HASH_DIM) -> Optional[bytes]:
    """Deterministic offline feature-hashing vector for explicit `local_hash_demo` mode only.

    Explicitly marked `local_hash_demo:v1` / `hash_demo_uncalibrated`; NOT semantic embedding.
    """
    vec = [0.0] * dim
    features: List[Tuple[str, float]] = []
    for m in _HASH_TOKEN_RE.finditer((text or "").lower()):
        tok = m.group(0)
        if not tok:
            continue
        if "\u4e00" <= tok[0] <= "\u9fff":
            n = len(tok)
            for i in range(n):
                features.append(("u:" + tok[i], 0.5))
                if i + 2 <= n:
                    features.append(("b:" + tok[i : i + 2], 1.2))
                if i + 3 <= n:
                    features.append(("t:" + tok[i : i + 3], 1.0))
        else:
            features.append(("w:" + tok, 1.5))
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append(("c:" + tok[i : i + 3], 0.4))
    if not features:
        return None
    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h_int = struct.unpack("<Q", digest)[0]
        bucket = h_int % dim
        sign = 1.0 if ((h_int >> 63) & 1) == 0 else -1.0
        vec[bucket] += sign * weight
    return normalize_and_pack_vector(vec)


_LOCAL_ONNX_KNOWN_DIMS: Dict[str, int] = {
    "BAAI/bge-small-zh-v1.5": 512,
    "BAAI/bge-base-zh-v1.5": 768,
    "BAAI/bge-small-en-v1.5": 384,
    "intfloat/multilingual-e5-large": 1024,
}

# BGE Chinese retrieval recommends this short prefix ONLY for queries (not documents)
_BGE_ZH_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


class _LocalOnnxEmbedder:
    """Zero-API-key offline semantic embedder backed by fastembed (or direct ONNX Runtime).

    Redirects stdout -> stderr during lazy load/download to keep stdio MCP framing 100% clean.
    """

    def __init__(self, model_name: str, cache_dir: Path) -> None:
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._fastembed_model: Any = None
        self._ort_session: Any = None
        self._tokenizer: Any = None
        self._dim: Optional[int] = _LOCAL_ONNX_KNOWN_DIMS.get(model_name)

    def _ensure_loaded(self) -> None:
        if self._fastembed_model is not None or self._ort_session is not None:
            return
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Never pollute stdout (critical when running inside stdio MCP server!)
        with contextlib.redirect_stdout(sys.stderr):
            try:
                from fastembed import TextEmbedding  # type: ignore
                cpu_threads = min(os.cpu_count() or 4, 8)
                self._fastembed_model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir),
                    threads=cpu_threads,
                )
                return
            except ImportError:
                pass
            except Exception as exc:
                raise EmbeddingError(f"Failed to load local fastembed model {self.model_name!r}: {exc}") from exc

            # Direct ONNX Runtime + tokenizers fallback if model directory is pre-cached locally
            try:
                import onnxruntime as ort  # type: ignore
                from tokenizers import Tokenizer  # type: ignore
            except ImportError as exc:
                raise EmbeddingError(
                    "local_onnx mode requires `fastembed` (or `onnxruntime` + `tokenizers`)."
                ) from exc

            model_dir = self.cache_dir / self.model_name.replace("/", "__")
            onnx_file = model_dir / "model_optimized.onnx"
            if not onnx_file.exists():
                onnx_file = model_dir / "model.onnx"
            tok_file = model_dir / "tokenizer.json"
            if not onnx_file.exists() or not tok_file.exists():
                raise EmbeddingError(
                    f"Local ONNX model files missing in {model_dir}; install fastembed or pre-download ONNX weights."
                )
            self._ort_session = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
            tok = Tokenizer.from_file(str(tok_file))
            tok.enable_truncation(max_length=512)
            tok.enable_padding(pad_id=0, pad_token="[PAD]")
            self._tokenizer = tok

    def embed(self, texts: List[str], is_query: bool = False) -> Tuple[List[Optional[bytes]], Optional[int]]:
        if not texts:
            return [], self._dim
        self._ensure_loaded()
        prepared = [
            (_BGE_ZH_QUERY_PREFIX + t if (is_query and "bge-" in self.model_name.lower() and "-zh" in self.model_name.lower()) else t)
            for t in texts
        ]
        if self._fastembed_model is not None:
            blobs: List[Optional[bytes]] = [None] * len(prepared)
            # Length-bucket sorting avoids padding short chunks to max batch length (100% lossless)
            order = sorted(range(len(prepared)), key=lambda i: len(prepared[i]))
            sorted_texts = [prepared[i] for i in order]
            with contextlib.redirect_stdout(sys.stderr):
                gen = self._fastembed_model.embed(sorted_texts, batch_size=32)
                for orig_idx, vec in zip(order, gen):
                    vlist = vec.tolist() if hasattr(vec, "tolist") else list(vec)
                    if self._dim is None and vlist:
                        self._dim = len(vlist)
                    blobs[orig_idx] = normalize_and_pack_vector(vlist)
            return blobs, self._dim

        assert self._ort_session is not None and self._tokenizer is not None and _np is not None
        blobs = []
        for start in range(0, len(prepared), 32):
            batch = prepared[start : start + 32]
            encs = self._tokenizer.encode_batch(batch)
            ids = _np.array([e.ids for e in encs], dtype=_np.int64)
            mask = _np.array([e.attention_mask for e in encs], dtype=_np.int64)
            inputs: Dict[str, Any] = {"input_ids": ids, "attention_mask": mask}
            input_names = {inp.name for inp in self._ort_session.get_inputs()}
            if "token_type_ids" in input_names:
                inputs["token_type_ids"] = _np.zeros_like(ids)
            outputs = self._ort_session.run(None, inputs)
            # BGE uses CLS pooling (index 0)
            cls_vecs = outputs[0][:, 0, :]
            for row in cls_vecs:
                vlist = row.tolist()
                if self._dim is None and vlist:
                    self._dim = len(vlist)
                blobs.append(normalize_and_pack_vector(vlist))
        return blobs, self._dim


class EmbeddingClient:
    """Unified 4-track embedding interface (api / local_onnx / bm25_only / local_hash_demo)."""

    def __init__(self, config: LocalRagConfig) -> None:
        self._config = config
        self.mode = config.embed_mode
        self._api_key = config.embed_api_key
        self._timeout = config.embed_timeout_sec
        self._batch_size = config.embed_batch_size
        self._base_url = ""
        self._host_key = ""
        self._opener = urllib_request.build_opener(_NoRedirectHandler())
        self._local_onnx: Optional[_LocalOnnxEmbedder] = None

        if self.mode == "api":
            if not self._api_key:
                # Gracefully degrade to bm25_only when no API key is present
                self.mode = "bm25_only"
            else:
                self._base_url, self._host_key = validate_embed_base_url(config.embed_base_url)
        elif self.mode == "local_onnx":
            self._local_onnx = _LocalOnnxEmbedder(
                model_name=config.local_onnx_model,
                cache_dir=config.models_dir or (config.data_dir / "models"),
            )

    @property
    def produces_vectors(self) -> bool:
        return self.mode in ("api", "local_onnx", "local_hash_demo")

    @property
    def model_key(self) -> str:
        if self.mode == "api":
            return f"api:{self._host_key}:{self._config.embed_model}"
        if self.mode == "local_onnx":
            return f"local_onnx:{self._config.local_onnx_model}"
        if self.mode == "local_hash_demo":
            return "local_hash_demo:v1"
        return "bm25_only"

    @property
    def expected_dim(self) -> Optional[int]:
        if self.mode == "local_hash_demo":
            return DEFAULT_HASH_DIM
        if self.mode == "local_onnx":
            return _LOCAL_ONNX_KNOWN_DIMS.get(self._config.local_onnx_model)
        if self.mode == "api":
            return self._config.embed_dim
        return None

    def embed_documents(self, texts: List[str]) -> Tuple[List[Optional[bytes]], Optional[int]]:
        if not texts or not self.produces_vectors:
            return [None] * len(texts), None
        if self.mode == "local_hash_demo":
            blobs = [_hash_embed_text(t, DEFAULT_HASH_DIM) for t in texts]
            return blobs, DEFAULT_HASH_DIM
        if self.mode == "local_onnx" and self._local_onnx is not None:
            return self._local_onnx.embed(texts, is_query=False)
        # API mode in batches
        all_blobs: List[Optional[bytes]] = []
        resolved_dim: Optional[int] = self._config.embed_dim
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vecs = self._call_api(batch)
            for v in vecs:
                if resolved_dim is None and v:
                    resolved_dim = len(v)
                all_blobs.append(normalize_and_pack_vector(v))
        return all_blobs, resolved_dim

    def embed_query(self, query: str) -> Tuple[Optional[bytes], Optional[int]]:
        cleaned = (query or "").strip()
        if not cleaned or not self.produces_vectors:
            return None, None
        if self.mode == "local_onnx" and self._local_onnx is not None:
            blobs, dim = self._local_onnx.embed([cleaned], is_query=True)
            return (blobs[0] if blobs else None), dim
        blobs, dim = self.embed_documents([cleaned])
        return (blobs[0] if blobs else None), dim

    def _call_api(self, texts: List[str]) -> List[List[float]]:
        endpoint = f"{self._base_url}/embeddings"
        payload: Dict[str, Any] = {"model": self._config.embed_model, "input": texts}
        if self._config.embed_dim is not None:
            payload["dimensions"] = self._config.embed_dim
        req = urllib_request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        deadline = time.monotonic() + min(90.0, float(self._timeout) + 20.0)
        body = ""
        for attempt in range(4):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise EmbeddingError(f"Embedding retry budget exhausted (model={self._config.embed_model}).")
            try:
                with self._opener.open(req, timeout=min(self._timeout, remaining)) as resp:
                    body = resp.read().decode("utf-8")
                break
            except EmbeddingError:
                raise
            except urllib_error.HTTPError as exc:
                raw_detail = exc.read(4096).decode("utf-8", errors="ignore")
                safe_detail = redact_secrets(raw_detail, self._api_key)
                transient = exc.code in (429, 500, 502, 503, 504)
                pause = min(4.0, 0.25 * (2 ** attempt))
                if transient and attempt < 3 and (deadline - time.monotonic()) > pause:
                    time.sleep(pause)
                    continue
                raise EmbeddingError(
                    f"Embedding HTTP {exc.code} (model={self._config.embed_model}): {safe_detail}"
                ) from exc
            except (urllib_error.URLError, TimeoutError, OSError) as exc:
                safe_msg = redact_secrets(str(exc), self._api_key)
                pause = min(4.0, 0.25 * (2 ** attempt))
                if attempt < 3 and (deadline - time.monotonic()) > pause:
                    time.sleep(pause)
                    continue
                raise EmbeddingError(
                    f"Embedding network error (model={self._config.embed_model}): {safe_msg}"
                ) from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise EmbeddingError("Embedding endpoint returned non-JSON body.") from exc
        data = parsed.get("data") if isinstance(parsed, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise EmbeddingError("Embedding response data length mismatch.")
        vectors: List[Optional[List[float]]] = [None] * len(texts)
        for item in data:
            if not isinstance(item, dict):
                raise EmbeddingError("Malformed embedding response item.")
            idx = int(item.get("index", -1))
            if idx < 0 or idx >= len(vectors) or vectors[idx] is not None:
                raise EmbeddingError("Invalid or duplicate embedding index in response.")
            emb = item.get("embedding")
            if not isinstance(emb, list) or not emb:
                raise EmbeddingError("Missing embedding vector in response item.")
            vectors[idx] = [float(v) for v in emb]
        if any(v is None for v in vectors):
            raise EmbeddingError("Incomplete embedding response.")
        return [v for v in vectors if v is not None]
