//! Shared host-side request, metadata, and release definitions for ACE-Music-V1-Flash.
const std = @import("std");
pub const release = @import("release.zig");
pub const prompt = @import("prompt.zig");
pub const sampling = @import("sampling.zig");
pub const flow = @import("flow.zig");

pub const Request = struct {
    caption: []const u8,
    lyrics: []const u8 = "",
    duration: ?f64 = null,
    max_duration: f64 = prompt.max_duration_s,
    bpm: ?[]const u8 = null,
    keyscale: ?[]const u8 = null,
    timesignature: ?[]const u8 = null,
    use_abc: bool = false,
    score: ?[]const u8 = null,
    seed: u64 = 42,
    steps: u32 = 15,
    sampler: flow.SamplerKind = .ab3,
    loop_depth: u32 = 2,
    streaming: bool = true,
    use_drafter: bool = true,
    sampling: sampling.Sampling = .{},
};

pub const SongResult = struct {
    pcm: []f32 = &.{},
    samples: usize = 0,
    music_frames: usize = 0,
    plan_text: []u8 = &.{},
    abc_text: []u8 = &.{},
    bpm: []u8 = &.{},
    keyscale: []u8 = &.{},
    duration_seconds: f64 = 0,
    lm_seconds: f64 = 0,
    dit_seconds: f64 = 0,
    decoder_seconds: f64 = 0,

    pub fn deinit(self: *SongResult, a: std.mem.Allocator) void {
        if (self.pcm.len > 0) a.free(self.pcm);
        if (self.plan_text.len > 0) a.free(self.plan_text);
        if (self.abc_text.len > 0) a.free(self.abc_text);
        if (self.bpm.len > 0) a.free(self.bpm);
        if (self.keyscale.len > 0) a.free(self.keyscale);
    }
};
