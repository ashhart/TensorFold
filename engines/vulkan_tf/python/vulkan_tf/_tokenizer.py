# TensorFold vulkan_tf tokenizer and response dataclasses.
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Optional

from ._loader import is_gguf_path


@dataclass
class GenerationResponse:
    text: str
    token: int
    prompt_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tokens: int = 0
    generation_tps: float = 0.0
    finish_reason: Optional[str] = None


@dataclass
class ParallelWaveResult:
    texts: list[str]
    token_ids: list[list[int]]
    prefix_tokens: int
    cached_tokens: int
    total_generated: int
    decode_ms: float
    total_ms: float
    tok_per_sec: float


class VulkanTfTokenizer:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.eos_token_ids: set[int] = set()
        self.chat_style: str = "inkling2" if is_gguf_path(model_dir) else "qwen"
        self.has_think_token: bool = is_gguf_path(model_dir)

        tok_p = os.path.join(model_dir, "tokenizer.json")
        if os.path.exists(tok_p):
            try:
                with open(tok_p, "r", encoding="utf-8") as f:
                    tj = json.load(f)
                for item in tj.get("added_tokens", []):
                    c = item.get("content", "")
                    if c == "<|start_header_id|>":
                        self.chat_style = "llama3"
                    elif c == "<start_of_turn>":
                        self.chat_style = "gemma"
                    elif c == "<|turn>":
                        self.chat_style = "gemma4"
                    elif c == "[INST]":
                        self.chat_style = "mistral"
                    elif c == "<\uff5cUser\uff5c>":
                        self.chat_style = "deepseek"
                    elif c == "<|user|>":
                        self.chat_style = "glm"
                    elif c == "<|message_user|>":
                        self.chat_style = "inkling2"
                    elif c == "<|startoftext|>" and self.chat_style == "qwen":
                        self.chat_style = "lfm2"
                    if c in ("<think>", "<|content_thinking|>"):
                        self.has_think_token = True
            except Exception:
                pass

        cfg_p = os.path.join(model_dir, "config.json")
        if os.path.exists(cfg_p):
            with open(cfg_p, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            tc = cfg.get("text_config", cfg) if isinstance(cfg.get("text_config"), dict) else cfg
            for src in (tc, cfg):
                val = src.get("eos_token_id")
                if isinstance(val, int):
                    self.eos_token_ids.add(val)
                elif isinstance(val, list):
                    self.eos_token_ids.update(int(x) for x in val)

    def apply_chat_template(
        self,
        messages: Sequence[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        if tokenize:
            raise ValueError("vulkan_tf passes UTF-8 strings directly to the native Zig BPE tokenizer; use tokenize=False.")
        style = self.chat_style
        parts: list[str] = []

        if style == "llama3":
            parts.append("<|begin_of_text|>")
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
            if add_generation_prompt:
                parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        elif style == "mistral":
            parts.append("<s>")
            sys_prefix = ""
            sys_used = False
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    sys_prefix = content
                elif role == "user":
                    body = f"{sys_prefix}\n\n{content}" if (sys_prefix and not sys_used) else content
                    if sys_prefix:
                        sys_used = True
                    parts.append(f"[INST] {body} [/INST]")
                else:
                    parts.append(f" {content}</s>")
        elif style == "gemma":
            parts.append("<bos>")
            sys_prefix = ""
            sys_used = False
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    sys_prefix = content
                    continue
                r = "model" if role == "assistant" else role
                body = f"{sys_prefix}\n\n{content}" if (sys_prefix and not sys_used and r == "user") else content
                if sys_prefix and r == "user":
                    sys_used = True
                parts.append(f"<start_of_turn>{r}\n{body}<end_of_turn>\n")
            if add_generation_prompt:
                parts.append("<start_of_turn>model\n")
        elif style == "gemma4":
            parts.append("<bos>")
            for msg in messages:
                r = "model" if msg.get("role", "user") == "assistant" else msg.get("role", "user")
                parts.append(f"<|turn>{r}\n{msg.get('content', '')}<turn|>\n")
            if add_generation_prompt:
                parts.append("<|turn>model\n")
        elif style == "deepseek":
            parts.append("<\uff5cbegin\u2581of\u2581sentence\uff5c>")
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    parts.append(f"{content}\n\n")
                elif role == "user":
                    parts.append(f"<\uff5cUser\uff5c>{content}")
                else:
                    parts.append(f"<\uff5cAssistant\uff5c>{content}<\uff5cend\u2581of\u2581sentence\uff5c>")
            if add_generation_prompt:
                parts.append("<\uff5cAssistant\uff5c>")
                if self.has_think_token:
                    parts.append("<think>\n" if enable_thinking else "<think>\n\n</think>\n\n")
        elif style == "glm":
            parts.append("[gMASK]<sop>")
            for msg in messages:
                role = msg.get("role", "user")
                tag = "<|system|>" if role == "system" else ("<|assistant|>" if role == "assistant" else "<|user|>")
                parts.append(f"{tag}\n{msg.get('content', '')}")
            if add_generation_prompt:
                parts.append("<|assistant|>\n")
        elif style == "lfm2":
            parts.append("<|startoftext|>")
            for msg in messages:
                parts.append(f"<|im_start|>{msg.get('role', 'user')}\n{msg.get('content', '')}<|im_end|>\n")
            if add_generation_prompt:
                parts.append("<|im_start|>assistant\n")
        elif style == "inkling2":
            effort = "0.9" if enable_thinking else "none"
            has_sys = any(m.get("role") == "system" for m in messages)
            if not has_sys:
                parts.append(f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>")
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    body = content
                    if "Thinking effort level:" not in body:
                        sep = "\n" if body else ""
                        body = f"{body}{sep}Thinking effort level: {effort}"
                    parts.append(f"<|message_system|><|content_text|>{body}<|end_message|>")
                elif role in ("assistant", "model"):
                    parts.append(f"<|message_model|><|content_text|>{content}<|end_message|>")
                elif role == "tool":
                    parts.append(f"<|message_tool|><|content_text|>{content}<|end_message|>")
                else:
                    parts.append(f"<|message_user|><|content_text|>{content}<|end_message|>")
        else:
            for msg in messages:
                parts.append(f"<|im_start|>{msg.get('role', 'user')}\n{msg.get('content', '')}<|im_end|>\n")
            if add_generation_prompt:
                if self.has_think_token:
                    parts.append("<|im_start|>assistant\n<think>\n" if enable_thinking else "<|im_start|>assistant\n<think>\n\n</think>\n\n")
                else:
                    parts.append("<|im_start|>assistant\n")
        return "".join(parts)
