//! The video model's own request and reply types, beside the image ones in engine_api.zig.
const std = @import("std");

/// One rendered clip: byte count, frames that landed, and why the pass ended (`.cancelled` counts them).
pub const VideoResult = struct { bytes: usize = 0, frames: u32 = 0, reason: @import("engine_api.zig").Reason = .stop };

/// A request outside an engine's stated bounds, refused by `VideoInfo.admit` before any work.
pub const VideoError = error{
    Limits,
    Width,
    Height,
    FrameCount,
    Fps,
    PixelFrames,
    PromptTokens,
    NegativeTokens,
    Observer,
    Loras,
    ImageToVideo,
};

/// What the engine's video host serves, fixed once it has loaded: the host's stated limits.
pub const VideoInfo = struct {
    max_width: u16,
    max_height: u16,
    /// Admitted widths and heights are positive multiples of `side_align` (1 allows every integer).
    side_align: u16 = 1,
    min_frames: u32,
    max_frames: u32,
    /// Admitted frame counts are `k * frame_stride + frame_offset` inside the min/max above.
    frame_stride: u32,
    frame_offset: u32,
    min_fps: f32,
    max_fps: f32,
    /// The largest width * height * frames one clip may hold.
    max_pixel_frames: u64,
    max_prompt_tokens: u32,
    /// The most tokens a request's negative prompt may hold; zero refuses every negative prompt.
    max_negative_tokens: u32,
    progress: bool = false, // the engine calls `report` after each frame, so `observer` is served
    loras: bool = false, // the engine runs a request's `loras` as runtime overlays
    image_to_video: bool = false, // the engine starts from `first_frame` when a request names one

    /// Whether these limits admit one aligned frame count within the pixel-frame budget.
    pub fn usable(v: VideoInfo) bool {
        if (v.max_width == 0 or v.max_height == 0 or v.side_align == 0 or
            v.side_align > v.max_width or v.side_align > v.max_height or
            v.min_frames == 0 or v.max_frames < v.min_frames or
            v.frame_stride == 0 or v.frame_offset > v.max_frames or !std.math.isFinite(v.min_fps) or
            !std.math.isFinite(v.max_fps) or v.min_fps <= 0 or v.max_fps < v.min_fps or v.max_pixel_frames == 0)
            return false;
        const lo = @max(v.min_frames, v.frame_offset);
        const rem = (lo - v.frame_offset) % v.frame_stride;
        const first = @as(u64, lo) + (v.frame_stride - rem) % v.frame_stride;
        const min_pixels = @as(u128, v.side_align) * @as(u128, v.side_align) * @as(u128, first);
        return first <= v.max_frames and min_pixels <= v.max_pixel_frames;
    }

    /// The bounds to advertise: only a serving engine with usable limits reports video.
    pub fn advertised(v: VideoInfo, served: bool) ?VideoInfo {
        return if (served and v.usable()) v else null;
    }

    /// Refuse a request outside these bounds; `Limits` means the bounds themselves are unusable.
    pub fn admit(v: VideoInfo, r: *const VideoRequest) VideoError!void {
        if (!v.usable()) return error.Limits;
        if (r.width == 0 or r.width > v.max_width or r.width % v.side_align != 0) return error.Width;
        if (r.height == 0 or r.height > v.max_height or r.height % v.side_align != 0) return error.Height;
        if (r.frames < v.min_frames or r.frames > v.max_frames) return error.FrameCount;
        if (r.frames < v.frame_offset or (r.frames - v.frame_offset) % v.frame_stride != 0) return error.FrameCount;
        if (!std.math.isFinite(r.fps) or r.fps < v.min_fps or r.fps > v.max_fps) return error.Fps;
        const pixels = @as(u128, r.width) * @as(u128, r.height) * @as(u128, r.frames);
        if (pixels > v.max_pixel_frames) return error.PixelFrames;
        if (r.prompt.len > @as(usize, v.max_prompt_tokens)) return error.PromptTokens;
        if (r.negative.len > @as(usize, v.max_negative_tokens)) return error.NegativeTokens;
        if (r.observer != null and !v.progress and !r.observer.?.cancel_only) return error.Observer;
        if (r.loras.len != 0 and !v.loras) return error.Loras;
        if (r.first_frame != null and !v.image_to_video) return error.ImageToVideo;
    }
};

/// One runtime LoRA a request names: an adapter in the engine's LoRA folder and its strength.
pub const LoraPick = @import("image_api.zig").LoraPick;

/// Frames that have landed, reported once after each: `frames` of `total`, counting from one.
pub const VideoProgress = struct { frames: u32, total: u32 };

/// Called after frame `frames` lands; false cancels after it; it must not re-enter the engine, and lives to `finished`.
pub const VideoObserver = struct {
    ctx: *anyopaque,
    publish: *const fn (*anyopaque, VideoProgress) bool,
    /// A cancellation-only observer for an engine without progress: it never sees progress reports.
    cancel_only: bool = false,
};

/// The one clip a request carries, caller-owned with every slice it points to until `finished`.
pub const VideoRequest = struct {
    prompt: []const u32,
    /// A negative prompt, bounded by `VideoInfo.max_negative_tokens` beside the positive one.
    negative: []const u32 = &.{},
    width: u16,
    height: u16,
    frames: u32,
    fps: f32,
    seed: u64,
    result: *VideoResult,
    /// The engine appends its one encoded clip here with `alloc`; the caller frees it after `finished`.
    clip: *std.ArrayList(u8),
    /// The allocator `clip` lives in: the engine appends with it, the caller frees with it.
    alloc: std.mem.Allocator,
    /// Null keeps progress work off; the observer and its context live until the finished event.
    observer: ?VideoObserver = null,
    /// The encoded first frame an image-to-video request starts from; null renders text to video.
    first_frame: ?[]const u8 = null,
    /// Runtime LoRAs, in order; empty runs the checkpoint's weights alone.
    loras: []const LoraPick = &.{},

    /// Report that `completed` frames landed; false asks the engine to stop after this frame, cancelled.
    pub fn report(r: *const VideoRequest, completed: u32) bool {
        const o = r.observer orelse return true;
        return o.publish(o.ctx, .{ .frames = completed, .total = r.frames });
    }
};
