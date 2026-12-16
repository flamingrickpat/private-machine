"""Serve independent PPLX documents, queries and images on POST /v1/embeddings.

Use "input" with text, a list of strings, or PM's list of image_url documents.
The single "image" base64 input still works. Each image produces one vector.
The model runs in BF16. Its official int8 output transform precedes L2 normalization.
"""

import base64
import binascii
import io
import json
import sys
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from PIL import Image, ImageOps
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AttentionInterface, AttentionMaskInterface, AutoModel
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5 import modeling_qwen3_5

MODEL = "pplx-embed-v2-context-0.6b"
REVISION = "91073e9a1fa6f797033647ee7acc6ff27aad77fb"
MAX_TOKENS = 32768
MAX_BODY = 24 * 1024 * 1024
MAX_TEXT_ROWS = 32
MAX_PADDED_TOKENS = 8192
DIMENSIONS = 1024
MODEL_NAMES = (MODEL, f"perplexity/{MODEL}", f"perplexity-ai/{MODEL}")


def bidirectional_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    # The Windows Torch build supports 256-wide heads in efficient SDPA with equal head counts.
    groups = module.num_key_value_groups
    result = torch.nn.functional.scaled_dot_product_attention(
        query, key.repeat_interleave(groups, dim=1), value.repeat_interleave(groups, dim=1),
        attn_mask=attention_mask, scale=scaling,
    )
    return result.transpose(1, 2).contiguous(), None


def decode_image(value):
    if not isinstance(value, str):
        raise ValueError("image must be base64 text")
    if value.startswith("data:image/"):
        header, _, value = value.partition(",")
        if not header.endswith(";base64"):
            raise ValueError("Image data URLs must use base64")
    try:
        with Image.open(io.BytesIO(base64.b64decode(value, validate=True))) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except (binascii.Error, OSError, Image.DecompressionBombError) as error:
        raise ValueError("image must contain a valid base64-encoded image") from error


@dataclass(frozen=True)
class Inputs:
    texts: list[str]
    images: list[str]
    role: str


def image_data(document) -> str:
    parts = document.get("content") if isinstance(document, dict) else None
    if not isinstance(parts, list) or len(parts) != 1:
        raise ValueError("An image document must contain exactly one image_url part")
    part = parts[0]
    if not isinstance(part, dict) or part.get("type") != "image_url":
        raise ValueError("Expected an image_url content part")
    source = part.get("image_url")
    url = source.get("url") if isinstance(source, dict) else None
    if not isinstance(url, str) or not url.startswith("data:image/"):
        raise ValueError("image_url.url must be an inline image data URL")
    return url


def parse_inputs(body) -> Inputs:
    if not isinstance(body, dict) or ("input" in body) == ("image" in body):
        raise ValueError("Provide either input or image")
    if body.get("model", MODEL) not in MODEL_NAMES:
        raise ValueError(f"Unknown embedding model. This server runs {MODEL}")
    if body.get("encoding_format", "float") != "float":
        raise ValueError("Only encoding_format=float is supported")
    if body.get("dimensions", DIMENSIONS) != DIMENSIONS:
        raise ValueError(f"Only {DIMENSIONS} dimensions are supported")
    role = body.get("input_type", "document")
    if role not in ("query", "document"):
        raise ValueError("input_type must be query or document")
    if "image" in body:
        if not isinstance(body["image"], str):
            raise ValueError("image must be base64 text")
        images = [body["image"]]
    else:
        items = body["input"]
        if isinstance(items, str):
            items = [items]
        if not isinstance(items, list) or not items:
            raise ValueError("input must be a string or a nonempty array")
        if all(isinstance(item, str) for item in items):
            if any(not item.strip() for item in items):
                raise ValueError("Every text input must be nonempty")
            return Inputs(items, [], role)
        images = [image_data(item) for item in items]
    if role != "document":
        raise ValueError("Images use document embeddings")
    return Inputs([], images, role)


@torch.inference_mode()
def embed(model, features, role):
    count = features["input_ids"].shape[1]
    if count > MAX_TOKENS:
        raise ValueError(f"Input has {count} tokens and exceeds the {MAX_TOKENS}-token context")
    features = {key: value.to(model.device) for key, value in features.items()}
    # Keep full attention fused so a 32K input never creates a dense score matrix.
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                      SDPBackend.EFFICIENT_ATTENTION]):
        projected = model._pool(features, role)[:, 0]
    # Match the checkpoint's encode() and encode_images() output transform.
    # Each row has its own norm. Never normalize a batch as a single vector.
    vectors = torch.round(torch.tanh(projected) * 127).clamp(-128, 127)
    norms = vectors.norm(dim=-1, keepdim=True)
    if not (torch.isfinite(norms) & (norms > 0)).all().item():
        raise RuntimeError("Model returned an invalid embedding")
    return (vectors / norms).tolist()


def encode(model, inputs: Inputs) -> tuple[list[list[float]], int]:
    vectors: list[list[float]] = []
    count = 0
    for image in inputs.images:
        features = model.prepare_images([decode_image(image)], chunks=1)
        vectors.extend(embed(model, features, "document"))
        count += int(features["attention_mask"].sum())
    for start in range(0, len(inputs.texts), MAX_TEXT_ROWS):
        texts = inputs.texts[start:start + MAX_TEXT_ROWS]
        # A document per row, never one document containing adjacent chunks.
        rows = model.prepare_inputs([[text] for text in texts], task=inputs.role)
        lengths = rows["attention_mask"].sum(dim=1).tolist()
        if max(lengths) > MAX_TOKENS:
            raise ValueError(f"Input exceeds the {MAX_TOKENS}-token context")
        count += sum(lengths)
        first = 0
        while first < len(texts):
            end = first + 1
            width = lengths[first]
            while end < len(texts) and max(width, lengths[end]) * (end - first + 1) <= MAX_PADDED_TOKENS:
                width = max(width, lengths[end])
                end += 1
            features = {key: values[first:end] for key, values in rows.items()}
            for key in ("input_ids", "attention_mask"):
                features[key] = features[key][:, :width].contiguous()
            vectors.extend(embed(model, features, inputs.role))
            first = end
    if len(vectors) != len(inputs.texts) + len(inputs.images):
        raise RuntimeError("The model returned an unexpected number of embeddings")
    return vectors, count


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, value):
        payload = json.dumps(value, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/health":
            self.respond(200, {"status": "ok"})
        elif self.path == "/props":
            self.respond(200, {"default_generation_settings": {"n_ctx": MAX_TOKENS}})
        elif self.path == "/v1/models":
            self.respond(200, {"object": "list", "data": [{"id": name, "object": "model"} for name in MODEL_NAMES]})
        else:
            self.respond(404, {"error": {"message": "Unknown endpoint"}})

    def do_POST(self):
        if self.path != "/v1/embeddings":
            self.respond(404, {"error": {"message": "Unknown endpoint"}})
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > MAX_BODY:
                self.respond(413, {"error": {"message": "Request body exceeds 24 MiB"}})
                return
            if length <= 0:
                raise ValueError("Request body is empty")
            body = json.loads(self.rfile.read(length))
            inputs = parse_inputs(body)
            with self.server.inference_lock:
                vectors, count = encode(self.server.model, inputs)
            self.respond(200, {
                "object": "list",
                "model": body.get("model", MODEL),
                "data": [{"object": "embedding", "index": index, "embedding": vector}
                         for index, vector in enumerate(vectors)],
                "usage": {"prompt_tokens": count, "total_tokens": count},
            })
        except ValueError as error:
            self.respond(400, {"error": {"message": str(error)}})
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as error:
            self.log_error("%s", error)
            self.respond(500, {"error": {"message": "Embedding failed. See the server console."}})


def main(host, port, gpu):
    if gpu >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA GPU {gpu} is unavailable")
    torch.cuda.set_device(gpu)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    # Transformers selected its eager fallback with this Windows FLA distribution.
    modeling_qwen3_5.torch_chunk_gated_delta_rule = chunk_gated_delta_rule
    print(f"Loading {MODEL} on {torch.cuda.get_device_name(gpu)} (BF16)")
    model = AutoModel.from_pretrained(
        f"perplexity-ai/{MODEL}", revision=REVISION, trust_remote_code=True,
        dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(f"cuda:{gpu}").eval()
    AttentionInterface.register("pplx_bidirectional", bidirectional_attention)
    AttentionMaskInterface.register("pplx_bidirectional", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.config.text_config._attn_implementation = "pplx_bidirectional"
    print("Warming up CUDA kernels. The first launch compiles and caches them.")
    encode(model, Inputs(["warmup", "a longer warmup document"], [], "document"))
    embed(model, model.prepare_images([Image.new("RGB", (224, 224))], chunks=1), "document")

    with ThreadingHTTPServer((host, port), Handler) as server:
        server.model = model
        server.inference_lock = threading.Lock()
        print(f"POST http://{host}:{port}/v1/embeddings ({MAX_TOKENS} tokens per input, "
              "independent rows, official int8 transform + L2-normalized float output)")
        server.serve_forever()


if __name__ == "__main__":
    host, port, gpu = sys.argv[1:]
    try:
        main(host, int(port), int(gpu))
    except KeyboardInterrupt:
        sys.exit(130)
