"""Lazy Transformers adapter with explicit device and generation contracts."""
import base64
import copy
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import re
import threading
import time
import uuid

from .cache import ResponseCache, canonical

INSTALL_HINT = "Hugging Face fallback dependencies missing; run: pip install torch transformers accelerate"


def dependencies():
    try:
        return importlib.import_module("torch"), importlib.import_module("transformers")
    except ImportError as exc:
        raise RuntimeError(INSTALL_HINT) from exc


def select_device(requested="auto", torch=None):
    torch = torch or dependencies()[0]
    cuda = torch.cuda.is_available()
    rocm = bool(getattr(torch.version, "hip", None))
    mps = getattr(torch.backends, "mps", None)
    mps = bool(mps and mps.is_available())
    if requested == "auto":
        return ("rocm" if rocm else "cuda") if cuda else ("mps" if mps else "cpu")
    if requested not in ("cuda", "rocm", "mps", "cpu"):
        raise ValueError("device must be auto, cuda, rocm, mps or cpu")
    available = {"cuda": cuda and not rocm, "rocm": cuda and rocm, "mps": mps, "cpu": True}
    if not available[requested]:
        raise ValueError("requested device is unavailable: " + requested)
    return requested


def positive_int(value, name, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"{name} must be an integer from 1 to {maximum}")
    return value


def strings(value):
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or not values or len(values) > 256:
        raise ValueError("input must be a string or 1 to 256 strings")
    if not all(isinstance(item, str) and item for item in values):
        raise ValueError("input strings must be nonempty")
    return values


def assistant_message(text):
    reasoning = re.findall(r"<think>(.*?)</think>", text, re.S)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    calls = []
    for match in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        try:
            item = json.loads(match.group(1))
            name, arguments = item["name"], item.get("arguments", {})
            if not isinstance(name, str) or not name:
                continue
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            if not isinstance(arguments, dict):
                continue
            calls.append({"id": "call_" + uuid.uuid4().hex, "type": "function",
                          "function": {"name": name, "arguments": canonical(arguments)}})
        except (ValueError, TypeError, KeyError):
            continue
    if calls:
        text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    result = {"role": "assistant", "content": text or None}
    if reasoning:
        result["reasoning_content"] = "\n".join(reasoning)
    if calls:
        result["tool_calls"] = calls
    return result


def image_input(url):
    if not isinstance(url, str):
        raise ValueError("image_url.url must be a base64 image data URI")
    if url.startswith("data:image/"):
        try:
            header, payload = url.split(",", 1)
            if not header.endswith(";base64"):
                raise ValueError("image data URI must use base64")
            data = base64.b64decode(payload, validate=True)
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid base64 image data URI") from exc
    else:
        if "://" in url or url.startswith("data:"):
            raise ValueError("remote or invalid image URLs are unsupported; use a base64 image data URI")
        raise ValueError("local image paths are disabled; use a base64 image data URI")
    if len(data) > 8 << 20:
        raise ValueError("image exceeds 8 MiB")
    from PIL import Image
    image = Image.open(io.BytesIO(data))
    if image.width * image.height > 16_000_000:
        raise ValueError("image exceeds 16 million pixels")
    image.load()
    return image.convert("RGB"), hashlib.sha256(data).hexdigest()


class Runtime:
    def __init__(self, model, device="auto", cache_dir=None, revision=None):
        self.torch, self.tf = dependencies()
        self.device = select_device(device, self.torch)
        self.target = "cuda" if self.device == "rocm" else self.device
        self.model_id = model
        self.options = {"trust_remote_code": False}
        if revision:
            self.options["revision"] = revision
        self.config = self.tf.AutoConfig.from_pretrained(model, **self.options)
        self.model_type = self.config.model_type
        self.tokenizer = self.tf.AutoTokenizer.from_pretrained(model, **self.options)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.processor = None
        self.vision = bool(getattr(self.config, "vision_config", None))
        if self.vision:
            self.processor = self.tf.AutoProcessor.from_pretrained(model, **self.options)
        self.generator_class = (getattr(self.tf, "AutoModelForImageTextToText", None) if self.vision else
                                self.tf.AutoModelForSeq2SeqLM if self.config.is_encoder_decoder else
                                self.tf.AutoModelForCausalLM)
        self.capabilities = {"chat": self.supports(self.generator_class), "vision": self.vision and self.supports(self.generator_class),
                             "embeddings": self.supports(self.tf.AutoModel),
                             "rerank": self.supports(self.tf.AutoModel), "ssd_cache": bool(cache_dir)}
        self.cache = ResponseCache(cache_dir)
        local = Path(model)
        stamp = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(local.iterdir())
                 if p.is_file()] if local.is_dir() else []
        identity = [getattr(self.config, "_commit_hash", None), revision, stamp,
                    self.config.to_dict(), self.device, getattr(self.tf, "__version__", "unknown"),
                    getattr(self.torch, "__version__", "unknown")]
        self.revision = hashlib.sha256(canonical(identity).encode()).hexdigest()
        self.generator = self.encoder = None
        self.lock = threading.Lock()

    def supports(self, cls):
        return cls is not None and type(self.config) in cls._model_mapping

    def health(self):
        return {"status": "ok", "backend": "hf_transformers_fallback", "device": self.device,
                "model": self.model_id, "model_type": self.model_type, "capabilities": self.capabilities}

    def load(self, generation=False):
        name = "generator" if generation else "encoder"
        if getattr(self, name) is None:
            cls = self.generator_class if generation else self.tf.AutoModel
            if not self.supports(cls):
                raise ValueError("this Transformers architecture does not support the requested endpoint")
            model = cls.from_pretrained(self.model_id, **self.options).to(self.target).eval()
            setattr(self, name, model)
        return getattr(self, name)

    def prepare(self, messages, tools):
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty array")
        messages = copy.deepcopy(messages)
        fingerprints = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in (
                    "system", "developer", "user", "assistant", "tool"):
                raise ValueError("invalid message role")
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for part in content:
                    if not isinstance(part, dict):
                        raise ValueError("invalid content part")
                    if part.get("type") == "text" and isinstance(part.get("text"), str):
                        parts.append({"type": "text", "text": part["text"]})
                    elif part.get("type") == "image_url" and self.processor:
                        spec = part["image_url"]
                        img, digest = image_input(spec.get("url") if isinstance(spec, dict) else spec)
                        parts.append({"type": "image", "image": img})
                        fingerprints.append(digest)
                    else:
                        raise ValueError("unsupported content part or model has no vision processor")
                message["content"] = parts if self.processor else "".join(p["text"] for p in parts)
            elif not isinstance(content, str) and not (content is None and message.get("tool_calls")):
                raise ValueError("message content must be text or supported content parts")
            elif isinstance(content, str) and self.processor:
                message["content"] = [{"type": "text", "text": content}]
            for call in message.get("tool_calls", []):
                function = call.get("function", {})
                if isinstance(function.get("arguments"), str):
                    function["arguments"] = json.loads(function["arguments"])
        formatter = self.processor or self.tokenizer
        options = {"tools": tools} if tools else {}
        if self.processor:
            inputs = formatter.apply_chat_template(messages, tokenize=True, return_dict=True,
                                                   return_tensors="pt", add_generation_prompt=True, **options)
        else:
            prompt = formatter.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)
            inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        return {k: v.to(self.target) for k, v in inputs.items()}, fingerprints

    def chat(self, request):
        temperature = request.get("temperature", 0.0)
        if type(temperature) not in (int, float) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be a finite nonnegative number")
        maximum = positive_int(request.get("max_tokens", 256), "max_tokens", 32768)
        if request.get("n", 1) != 1:
            raise ValueError("only n=1 is supported")
        params = {"max_new_tokens": maximum, "do_sample": temperature > 0, "num_beams": 1}
        if temperature > 0:
            params["temperature"] = temperature
        tools = request.get("tools")
        if tools is not None and (not isinstance(tools, list) or not all(
                isinstance(t, dict) and t.get("type") == "function" and isinstance(t.get("function"), dict)
                for t in tools)):
            raise ValueError("tools must be an array of function tool definitions")
        unsupported = set(request) - {"model", "messages", "tools", "stream", "temperature", "max_tokens", "n"}
        if unsupported:
            raise ValueError("unsupported chat parameters: " + ", ".join(sorted(unsupported)))
        with self.lock, self.torch.inference_mode():
            inputs, images = self.prepare(request.get("messages"), tools)
            key = self.cache.key(self.model_id, self.revision,
                                 [request.get("messages"), tools, images], params)
            result = self.cache.get(key) if temperature == 0 else None
            if result is None:
                model = self.load(generation=True)
                generated = model.generate(**inputs, **params)[0]
                prompt_tokens = inputs["input_ids"].shape[-1]
                output = generated if self.config.is_encoder_decoder else generated[prompt_tokens:]
                text = self.tokenizer.decode(output, skip_special_tokens=False)
                for special in (self.tokenizer.eos_token, self.tokenizer.pad_token):
                    if special:
                        text = text.replace(special, "")
                message = assistant_message(text)
                result = {"choices": [{"index": 0, "message": message,
                           "finish_reason": "tool_calls" if message.get("tool_calls") else
                           "length" if len(output) >= maximum else "stop"}],
                          "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(output),
                                    "total_tokens": prompt_tokens + len(output)}}
                if temperature == 0:
                    self.cache.put(key, result)
            return dict(result, id="chatcmpl-" + uuid.uuid4().hex, object="chat.completion",
                        created=int(time.time()), model=self.model_id)

    def vectors(self, texts):
        with self.lock, self.torch.inference_mode():
            inputs = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
            inputs = {k: v.to(self.target) for k, v in inputs.items()}
            hidden = self.load()(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
            vectors = self.torch.nn.functional.normalize(pooled.float(), p=2, dim=1).tolist()
            return vectors, int(inputs["attention_mask"].sum().item())

    def embeddings(self, request):
        if request.get("encoding_format", "float") != "float":
            raise ValueError("only float embeddings are supported")
        vectors, tokens = self.vectors(strings(request.get("input")))
        return {"object": "list", "model": self.model_id,
                "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
                "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]}

    def rerank(self, request):
        query = strings(request.get("query"))
        if len(query) != 1:
            raise ValueError("query must be one string")
        documents = strings(request.get("documents"))
        vectors, _ = self.vectors(query + documents)
        scores = [{"index": i, "relevance_score": sum(a * b for a, b in zip(vectors[0], vector))}
                  for i, vector in enumerate(vectors[1:])]
        scores.sort(key=lambda item: (-item["relevance_score"], item["index"]))
        top = positive_int(request.get("top_n", len(documents)), "top_n", len(documents))
        return {"model": self.model_id, "results": scores[:top]}
