"""The H3 video decoder, written from the checkpoint's published configuration and behaviour."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from mlx import nn

from .config import pipeline_root

# The decoder emits ImageNet-normalized RGB, the space the transformer trained on.
PIXEL_MEAN = (0.485, 0.456, 0.406)
PIXEL_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class DecoderConfig:
    """Sizes and ratios read from ``video_vae/config.json`` and ``video_vae/source/config.json``."""

    latent_channels: int = 24
    out_channels: int = 3
    layers: int = 36
    heads: int = 32
    head_dim: int = 64
    ffn_mult: int = 4
    register_tokens: int = 4
    rope_theta: float = 100.0
    rope_dim_ratio: float = 0.75
    eps: float = 1e-5
    spatial_ratio: int = 16
    temporal_ratio: int = 4
    clip_length: int = 17
    token_drop: int = 3
    tile: int = 256
    tile_overlap: int = 64
    latents_mean: tuple[float, ...] = ()
    latents_std: tuple[float, ...] = ()

    @property
    def dim(self) -> int:
        return self.heads * self.head_dim

    @property
    def upscale(self) -> int:
        """Side growth of a packed head: one for the released decoder, two for a 12-channel head."""

        return math.isqrt(self.out_channels // 3)

    @classmethod
    def from_checkpoint(cls, model_dir) -> DecoderConfig:
        root = pipeline_root(model_dir)
        if root is None:
            raise FileNotFoundError(f"{model_dir} is not a MiniMax H3 pipeline folder")
        with open(root / "video_vae" / "config.json") as handle:
            wrapper = json.load(handle)
        with open(root / "video_vae" / "source" / "config.json") as handle:
            source = json.load(handle)
        vit = source["vit_decoder_kwargs"]
        return cls(
            latent_channels=source["z_channels"], out_channels=source["out_ch"], layers=vit["num_layers"],
            heads=vit["heads"], head_dim=vit["dim_head"], rope_theta=vit["rope_theta"],
            rope_dim_ratio=vit["rope_dim_ratio"], spatial_ratio=math.prod(source["space_down"]),
            temporal_ratio=math.prod(source["time_down"]), clip_length=wrapper.get("vae_clip_length", 17),
            token_drop=wrapper.get("vae_token_drop", 3), tile=wrapper.get("vae_tile_size", 256),
            tile_overlap=wrapper.get("vae_tile_overlap_min", 64),
            latents_mean=tuple(wrapper.get("latents_mean", ())), latents_std=tuple(wrapper.get("latents_std", ())))


def _tables(config: DecoderConfig, where: mx.array):
    """Per-position cos/sin pairs. ``where`` holds (t, h, w) triples in [-1, 1)."""

    turned = int(config.head_dim * config.rope_dim_ratio)
    inv = config.rope_theta ** (-_ladder(turned))
    angle = 2.0 * math.pi * where[..., None] * inv.reshape(1, 1, 1, -1)
    angle = angle.reshape(angle.shape[0], angle.shape[1], -1)
    # each rotated channel needs its angle twice: half rotates forward, half backward
    angle = mx.concatenate([angle, angle], axis=-1)[:, :, None, :]
    return mx.cos(angle), mx.sin(angle)


def torch_like_linspace(turned: int) -> list[float]:
    """Exponents theta**(6*i/turned) for i in range(turned // 2): the published rotary ladder."""

    step = 6 / turned
    return [i * step for i in range(math.ceil(1.0 / step))]


def _turn(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotate the first ``cos.shape[-1]`` channels by half-swap; the tail passes through."""

    width = cos.shape[-1]
    turned, kept = x[..., :width], x[..., width:]
    half = width // 2
    swung = mx.concatenate([-turned[..., half:], turned[..., :half]], axis=-1)
    out = turned * cos.astype(x.dtype) + swung * sin.astype(x.dtype)
    return out if kept.shape[-1] == 0 else mx.concatenate([out, kept], axis=-1)


class Attention(nn.Module):
    """Tile-local self-attention. Query and key take a weightless RMS norm in float32 first."""

    def __init__(self, config: DecoderConfig):
        super().__init__()
        self.heads, self.head_dim, self.eps = config.heads, config.head_dim, config.eps
        self.to_qkv = nn.Linear(config.dim, 3 * config.dim, bias=True)
        self.to_out = nn.Linear(config.dim, config.dim, bias=True)

    def _rms(self, x: mx.array) -> mx.array:
        wide = x.astype(mx.float32)
        scale = mx.rsqrt(mx.mean(wide * wide, axis=-1, keepdims=True) + self.eps)
        return (wide * scale).astype(x.dtype)

    def __call__(self, x: mx.array, rotary) -> mx.array:
        batch, rows, _ = x.shape
        # the checkpoint packs one row as (heads, 3, head_dim): q, k, v live in the size-3 axis
        qkv = self.to_qkv(x).reshape(batch, rows, self.heads, 3, self.head_dim)
        q = _turn(self._rms(qkv[:, :, :, 0]), *rotary).transpose(0, 2, 1, 3)
        k = _turn(self._rms(qkv[:, :, :, 1]), *rotary).transpose(0, 2, 1, 3)
        v = qkv[:, :, :, 2].transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)
        merged = out.transpose(0, 2, 1, 3).reshape(batch, rows, self.heads * self.head_dim)
        return self.to_out(merged)


class FeedForward(nn.Module):
    """SwiGLU. ``w1`` emits gate and value interleaved as [gate; value] halves."""

    def __init__(self, config: DecoderConfig):
        super().__init__()
        self.width = config.dim * config.ffn_mult
        self.w1 = nn.Linear(config.dim, 2 * self.width, bias=True)
        self.w2 = nn.Linear(self.width, config.dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        gate, value = self.w1(x).split(2, axis=-1)
        return self.w2(nn.silu(gate) * value)


class Block(nn.Module):
    """Pre-norm block. Every norm runs in float32 and each branch carries a learned scale."""

    def __init__(self, config: DecoderConfig):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.dim, eps=config.eps)
        self.attn = Attention(config)
        self.scale1 = mx.zeros((config.dim,))
        self.norm2 = nn.RMSNorm(config.dim, eps=config.eps)
        self.ff = FeedForward(config)
        self.scale2 = mx.zeros((config.dim,))

    def __call__(self, x: mx.array, rotary) -> mx.array:
        wide = x.astype(mx.float32)
        x = x + self.attn(self.norm1(wide).astype(x.dtype), rotary) * self.scale1
        return x + self.ff(self.norm2(x.astype(mx.float32)).astype(x.dtype)) * self.scale2


class ViT(nn.Module):
    """One token per latent voxel plus registers; every token expands to a 4 x 16 x 16 pixel block."""

    def __init__(self, config: DecoderConfig):
        super().__init__()
        self.config = config
        self.x_embedder = nn.Linear(config.latent_channels, config.dim)
        self.register_tokens = mx.zeros((1, config.register_tokens, config.dim))
        self.transformer_blocks = [Block(config) for _ in range(config.layers)]
        self.norm_out = nn.LayerNorm(config.dim, eps=config.eps, affine=True)
        self.proj_out = nn.Linear(
            config.dim, config.out_channels * config.temporal_ratio * config.spatial_ratio * config.spatial_ratio)

    def __call__(self, x: mx.array) -> mx.array:
        """(B, D, H, W, C) latents in, (B, D * 4, H * 16, W * 16, 3) pixels out."""

        config = self.config
        batch, depth, height, width, channels = x.shape
        voxels = depth * height * width
        tokens = self.x_embedder(x.reshape(batch, voxels, channels))
        # registers and one all-zero token join at position zero; they never read positions
        extra = config.register_tokens + 1
        registers = mx.broadcast_to(self.register_tokens, (batch, config.register_tokens, config.dim))
        blank = mx.zeros((batch, 1, config.dim), dtype=tokens.dtype)
        tokens = mx.concatenate([tokens, registers.astype(tokens.dtype), blank], axis=1)
        corners = [2.0 * ((mx.arange(size, dtype=mx.float32) + 0.5) / size) - 1.0 for size in (depth, height, width)]
        shape = (depth, height, width)
        where = mx.stack([mx.broadcast_to(corners[0].reshape(depth, 1, 1), shape),
                          mx.broadcast_to(corners[1].reshape(1, height, 1), shape),
                          mx.broadcast_to(corners[2].reshape(1, 1, width), shape)], axis=-1)
        where = mx.broadcast_to(where.reshape(1, voxels, 3), (batch, voxels, 3))
        where = mx.concatenate([where, mx.zeros((batch, extra, 3))], axis=1)
        rotary = _tables(config, where)
        for block in self.transformer_blocks:
            tokens = block(tokens, rotary)
        wide = self.norm_out(tokens.astype(mx.float32)).astype(tokens.dtype)
        tokens = self.proj_out(wide)[:, :voxels]
        pixel_t, pixel = config.temporal_ratio, config.spatial_ratio
        out = tokens.reshape(batch, depth, height, width, config.out_channels, pixel_t, pixel, pixel)
        order = (0, 1, 5, 2, 6, 3, 7, 4)
        return out.transpose(order).reshape(batch, depth * pixel_t, height * pixel, width * pixel, config.out_channels)


def _fade(a: mx.array, b: mx.array, extent: int, axis: int) -> mx.array:
    """``b`` whose first ``extent`` slices along ``axis`` cross-fade out of ``a``'s tail."""

    extent = min(a.shape[axis], b.shape[axis], extent)
    if extent <= 0:
        return b
    ramp_shape = [1] * a.ndim
    ramp_shape[axis] = extent
    ramp = (mx.arange(extent, dtype=mx.float32) / extent).reshape(ramp_shape).astype(b.dtype)
    a_tail = mx.take(a, mx.arange(a.shape[axis] - extent, a.shape[axis]), axis=axis)
    b_head = mx.take(b, mx.arange(extent), axis=axis)
    mixed = a_tail * (1.0 - ramp) + b_head * ramp
    if extent == b.shape[axis]:
        return mixed
    rest = mx.take(b, mx.arange(extent, b.shape[axis]), axis=axis)
    return mx.concatenate([mixed, rest], axis=axis)


class PostQuant(nn.Module):
    """The checkpoint's 1x1x1 convolution over latents, kept as a convolution."""

    def __init__(self, channels: int):
        super().__init__()
        self.weight = mx.zeros((channels, 1, 1, 1, channels))
        self.bias = mx.zeros((channels,))

    def __call__(self, z: mx.array) -> mx.array:
        return mx.conv3d(z, self.weight) + self.bias


class VideoDecoder(nn.Module):
    """Latents to frames: overlapping spatial tiles inside clips, clips blended over their token overlap."""

    def __init__(self, config: DecoderConfig, batch: int = 8):
        super().__init__()
        self.config = config
        self.batch = batch
        self.post_quant = PostQuant(config.latent_channels)
        self.decoder = ViT(config)

    def _axes(self, length: int):
        """Tile starts and overlaps along one pixel axis; spare pixels widen the overlaps."""

        ratio, tile, least = self.config.spatial_ratio, self.config.tile, self.config.tile_overlap
        if tile >= length:
            return [0], []
        count = math.ceil(length / tile)
        while tile * count - least * (count - 1) - length < 0:
            count += 1
        overlaps = [least] * (count - 1)
        spare = tile * count - sum(overlaps) - length
        for i in range(spare // ratio):
            overlaps[i % (count - 1)] += ratio
        starts = [0]
        for overlap in overlaps:
            starts.append(starts[-1] + tile - overlap)
        return starts, overlaps

    def _clip(self, z: mx.array) -> mx.array:
        """Decode one clip of latent frames (B, D, H, W, C) into tiled pixels."""

        ratio, tile = self.config.spatial_ratio, self.config.tile
        height, width = z.shape[2] * ratio, z.shape[3] * ratio
        ys, y_over = self._axes(height)
        xs, x_over = self._axes(width)
        rows_lat = min(tile, height) // ratio
        cols_lat = min(tile, width) // ratio
        picks = [z[:, :, y // ratio: y // ratio + rows_lat, x // ratio: x // ratio + cols_lat] for y in ys for x in xs]
        decoded = []
        for at in range(0, len(picks), max(self.batch, 1)):
            group = picks[at: at + max(self.batch, 1)]
            out = self.decoder(self.post_quant(mx.concatenate(group, axis=0)))
            mx.eval(out)
            decoded.extend(out[i * z.shape[0]: (i + 1) * z.shape[0]] for i in range(len(group)))
        # every tile fades against its neighbour as decoded, never against an already faded piece
        stitched = []
        for i in range(len(ys)):
            row = []
            for j in range(len(xs)):
                piece = decoded[i * len(xs) + j]
                if i > 0:
                    piece = _fade(decoded[(i - 1) * len(xs) + j], piece, y_over[i - 1], axis=2)
                if j > 0:
                    piece = _fade(decoded[i * len(xs) + j - 1], piece, x_over[j - 1], axis=3)
                if i < len(ys) - 1:
                    piece = piece[:, :, : piece.shape[2] - y_over[i]]
                if j < len(xs) - 1:
                    piece = piece[:, :, :, : piece.shape[3] - x_over[j]]
                row.append(piece)
            stitched.append(mx.concatenate(row, axis=3))
        return mx.concatenate(stitched, axis=2)


    def decode(self, z: mx.array) -> mx.array:
        """(B, C, F, H, W) latents to (B, 3, frames, height, width) pixels in the normalized range."""

        config = self.config
        z = z.transpose(0, 2, 3, 4, 1)
        ratio = config.temporal_ratio
        chunk = math.ceil(config.clip_length / ratio)
        lead = (-config.clip_length) % ratio
        token_overlap = (-config.token_drop) % chunk
        frame_overlap = max(token_overlap * ratio - lead, 0)
        tokens = z.shape[1] + config.token_drop
        pad = (-tokens) % chunk
        clips = (tokens + pad) // chunk - int(config.token_drop > 0)
        if clips < 1:
            raise ValueError(f"too few latent frames to decode: {z.shape[1]}, need {2 * chunk - config.token_drop}")
        if pad:
            # the stream ends with copies of the last latent frame, up to a whole clip
            z = mx.concatenate([z, mx.broadcast_to(z[:, -1:], (z.shape[0], pad, *z.shape[2:]))], axis=1)
        decoded, hold = [], None
        for index in range(clips):
            clip = self._clip(z[:, index * chunk: index * chunk + chunk + token_overlap])
            for part in range(int(config.token_drop > 0) + 1):
                piece = clip[:, part * chunk * ratio: (part + 1) * chunk * ratio][:, lead:]
                if part == 0:
                    decoded.append(piece if hold is None else _fade(hold, piece, frame_overlap, axis=1))
                else:
                    hold = piece
        if hold is not None:
            decoded.append(hold)
        out = mx.concatenate(decoded, axis=1)
        if pad:
            # a clip's first latent frame covers clip_length % ratio pixel frames, the rest cover ratio
            tail = config.clip_length % ratio
            real = z.shape[1] - pad
            drop = sum(tail if tail and (real + k) % chunk == 0 else ratio for k in range(pad))
            out = out[:, :-drop]
        return out.transpose(0, 4, 1, 2, 3)

    def frames(self, latents: mx.array) -> np.ndarray:
        """Normalized (B, C, F, H, W) latents to (F, H, W, 3) uint8 frames of the first batch item."""

        config = self.config
        shift = mx.array(np.array(config.latents_mean, np.float32)).reshape(1, -1, 1, 1, 1)
        scale = mx.array(np.array(config.latents_std, np.float32)).reshape(1, -1, 1, 1, 1)
        pixels = np.array(self.decode((latents * scale + shift).astype(mx.float32)))
        up = config.upscale
        if up > 1:
            # a packed head stores channel c * up * up + i * up + j as pixel (i, j) of colour c's cell
            batch, _, count, height, width = pixels.shape
            pixels = pixels.reshape(batch, 3, up, up, count, height, width).transpose(0, 1, 4, 5, 2, 6, 3)
            pixels = pixels.reshape(batch, 3, count, height * up, width * up)
        pixels = pixels * np.array(PIXEL_STD, np.float32).reshape(1, 3, 1, 1, 1)
        pixels = pixels + np.array(PIXEL_MEAN, np.float32).reshape(1, 3, 1, 1, 1)
        return (np.clip(pixels, 0.0, 1.0)[0].transpose(1, 2, 3, 0) * 255.0 + 0.5).astype(np.uint8)


def load_video_decoder(model_dir, int8: bool = True, batch: int = 8, upscale_decoder=None) -> VideoDecoder:
    """The video decoder from a released pipeline folder; the encoder half stays unread."""

    from mlx.utils import tree_flatten, tree_unflatten

    root = pipeline_root(model_dir)
    if root is None:
        raise FileNotFoundError(f"{model_dir} is not a MiniMax H3 pipeline folder")
    config = DecoderConfig.from_checkpoint(model_dir)
    sources = [mx.load(str(root / "video_vae" / "source" / "model.safetensors"))]
    if upscale_decoder is not None:
        replacement = mx.load(str(upscale_decoder))
        head = replacement.get("decoder.proj_out.weight")
        block = config.temporal_ratio * config.spatial_ratio * config.spatial_ratio
        if head is None or head.shape[0] % (3 * block) or math.isqrt(head.shape[0] // (3 * block)) ** 2 != head.shape[0] // (3 * block):
            raise ValueError(f"{upscale_decoder} has no packed decoder head")
        config = DecoderConfig(**{**config.__dict__, "out_channels": head.shape[0] // block})
        sources.append(replacement)  # read last so the replacement tensors win
    model = VideoDecoder(config, batch=batch)
    expected = {name: value for name, value in tree_flatten(model.parameters())}
    found = {}
    for tensors in sources:
        for name, tensor in tensors.items():
            if name == "post_quant_conv.weight":
                found["post_quant.weight"] = tensor.reshape(tensor.shape[0], 1, 1, 1, tensor.shape[1])
            elif name == "post_quant_conv.bias":
                found["post_quant.bias"] = tensor
            elif name in expected and tuple(tensor.shape) == tuple(expected[name].shape):
                found[name] = tensor
    target = found["decoder.x_embedder.weight"].dtype if upscale_decoder is None else mx.float32
    found = {name: tensor.astype(target) if tensor.dtype != target and upscale_decoder is not None else tensor
             for name, tensor in found.items()}
    missing = sorted(expected - found.keys())
    if missing:
        raise KeyError(f"{len(missing)} decoder parameters are not in the checkpoint, e.g. {missing[:3]}")
    model.update(tree_unflatten(list(found.items())))
    mx.eval(model.parameters())
    if int8:
        from .vae_fast import accelerate

        accelerate(model)
    return model
