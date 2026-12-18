//! Music generation request, result, and capability types shared between native engines and the HTTP server.
const std = @import("std");

pub const MusicSampler = enum { ab3, euler };

/// Fixed music engine capabilities advertised once loaded.
pub const MusicInfo = struct {
    sample_rate: u32 = 48000,
    channels: u8 = 2,
    max_duration_s: u32 = 600,
    default_steps: u32 = 15,
    default_loop_depth: u32 = 2,
    has_drafter: bool = false,
};

/// Result metadata populated by the music engine before emitting `finished`.
pub const MusicResult = struct {
    samples: usize = 0,
    music_frames: usize = 0,
    duration_seconds: f64 = 0,
    lm_seconds: f64 = 0,
    dit_seconds: f64 = 0,
    decoder_seconds: f64 = 0,
    bpm: [32]u8 = @splat(0),
    bpm_len: usize = 0,
    keyscale: [64]u8 = @splat(0),
    keyscale_len: usize = 0,
    reason: @import("engine_api.zig").Reason = .stop,

    pub fn bpmSlice(self: *const MusicResult) []const u8 {
        return self.bpm[0..self.bpm_len];
    }

    pub fn keyscaleSlice(self: *const MusicResult) []const u8 {
        return self.keyscale[0..self.keyscale_len];
    }
};

/// Caller-owned music generation request held valid until the `finished` event arrives.
pub const MusicRequest = struct {
    caption: []const u8,
    lyrics: []const u8 = "",
    duration: ?f64 = null,
    max_duration: f64 = 600.0,
    bpm: ?[]const u8 = null,
    keyscale: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
    use_abc: bool = false,
    score: ?[]const u8 = null,
    seed: u64 = 42,
    steps: u32 = 15,
    sampler: MusicSampler = .ab3,
    loop_depth: u32 = 2,
    streaming: bool = true,
    use_drafter: bool = true,
    result: *MusicResult,
    /// Interleaved stereo FP32 PCM appended using `alloc`; caller frees after `finished`.
    pcm: *std.ArrayList(f32),
    alloc: std.mem.Allocator,
};
