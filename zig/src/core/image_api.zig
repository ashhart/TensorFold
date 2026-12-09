//! The image model's own request and reply types, beside the speech ones in engine_api.zig.
const std = @import("std");

/// One picture: the encoded PNG's byte count and why the pass ended; the bytes are in the request's `png`.
pub const ImageResult = struct { bytes: usize = 0, reason: @import("engine_api.zig").Reason = .stop };

/// What the engine's image host serves, fixed once it has loaded: the host's stated limits, each one non-zero.
pub const ImageInfo = struct {
    max_side: u16,
    max_pixels: u32,
    max_steps: u32,
    max_prompt_tokens: u32,
    progress: bool = false, // the engine calls `reportStep` after each step, so `stream` is served
    previews: bool = false, // the engine also passes a preview when `wantsPreview`, so `preview_interval` is served
    loras: bool = false, // the engine runs a request's `loras` as runtime overlays, so the field is served
    default_steps: u32 = 50,
    default_guidance: f32 = 3,
    supports_cfg: bool = true, // the engine supports guidance > 1 and negative_prompt
    edits: bool = false, // the engine serves POST /v1/images/edits with reference_images
    fast_sampling: bool = false, // the engine accepts `sampler`, `teacache` and `cfg_stop`
};

/// Sampling integrator for flow-matching image models.
pub const ImageSampler = enum { euler, dpmpp_2m };

/// One runtime LoRA a request names: an adapter in the engine's LoRA folder and the strength it runs at.
pub const LoraPick = struct { name: []const u8, scale: f32 = 1 };

/// A separate small PNG; borrowed only during the observer call, without changing the final image's state.
pub const ImagePreview = struct {
    pub const max_side = 128;
    pub const max_bytes = 80 * 1024;
    png: []const u8,
    width: u16,
    height: u16,
};

/// Called once after each completed denoising step; false asks the engine to finish cancelled at this boundary.
pub const ImageObserver = struct {
    ctx: *anyopaque,
    publish: *const fn (*anyopaque, u32, u32, ?ImagePreview) bool,
    preview_interval: u32 = 0,
};

/// The one picture a request carries, caller-owned until `finished`.
pub const ImageRequest = struct {
    prompt: []const u32,
    negative: []const u32 = &.{},
    width: u16,
    height: u16,
    steps: u32,
    guidance: f32,
    seed: u64,
    result: *ImageResult,
    /// The engine appends its one PNG here with `alloc`; the caller frees it after `finished`.
    png: *std.ArrayList(u8),
    /// The allocator `png` lives in: the engine appends with it, the caller frees with it.
    alloc: std.mem.Allocator,
    /// Null keeps progress and preview work off; the observer lives until the finished event.
    observer: ?ImageObserver = null,
    /// Runtime LoRAs, in order; empty runs the checkpoint's weights alone.
    loras: []const LoraPick = &.{},
    /// Reference image file bytes (PNG/JPEG/WebP) for image-to-image editing.
    reference_images: []const []const u8 = &.{},
    /// Optional sampler override; null uses the engine's configured default (euler).
    sampler: ?ImageSampler = null,
    /// Optional TeaCache relative-L1 skip threshold (0 = off, typical 0.15-0.25); null uses engine default.
    teacache: ?f32 = null,
    /// Optional dynamic CFG stop fraction (0..1, 1 = always CFG); null uses engine default.
    cfg_stop: ?f32 = null,

    /// Whether `reportStep` for this step must carry a preview; false without an observer, so no preview is made.
    pub fn wantsPreview(r: *const ImageRequest, step: u32) bool {
        const o = r.observer orelse return false;
        return o.preview_interval > 0 and step > 0 and step <= r.steps and step % o.preview_interval == 0;
    }

    /// Publish after the step; a due preview is separate from the final PNG and valid until this call returns.
    pub fn reportStep(r: *const ImageRequest, step: u32, preview: ?ImagePreview) bool {
        const o = r.observer orelse return true;
        return o.publish(o.ctx, step, r.steps, preview);
    }
};
