//! Unified Magenta RealTime 3 Metal streaming engine (full-duplex audio-to-audio + token-to-token modes).
const std = @import("std");
const cfg = @import("../config.zig");
const gpu = @import("gpu.zig");
const wts = @import("weights.zig");
const df_mod = @import("depthformer.zig");
const ss_mod = @import("spectrostream.zig");

pub const Engine = struct {
    gpa: std.mem.Allocator,
    g: *gpu.Gpu,
    weights: wts.AllWeights,
    depthformer: df_mod.Depthformer,
    codec: ?ss_mod.SpectroStream = null,

    pub fn openSafetensors(gpa: std.mem.Allocator, io: std.Io, path: []const u8, load_codec: bool) !*Engine {
        const g = try gpu.Gpu.open(gpa);
        errdefer g.close();
        var weights = try wts.loadSafetensors(gpa, io, g, path, cfg.Config.base, load_codec);
        errdefer weights.deinit(gpa);
        const self = try gpa.create(Engine);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .g = g,
            .weights = weights,
            .depthformer = undefined,
            .codec = null,
        };
        self.depthformer = try df_mod.Depthformer.init(gpa, g, &self.weights.df);
        errdefer self.depthformer.deinit();
        if (self.weights.ss) |*ssw| self.codec = try ss_mod.SpectroStream.init(g, ssw);
        return self;
    }

    pub fn openSynthetic(gpa: std.mem.Allocator, c: cfg.Config, seed: u64, with_codec: bool) !*Engine {
        const g = try gpu.Gpu.open(gpa);
        errdefer g.close();
        var weights = try wts.initSynthetic(gpa, g, c, seed, with_codec);
        errdefer weights.deinit(gpa);
        const self = try gpa.create(Engine);
        errdefer gpa.destroy(self);
        self.* = .{
            .gpa = gpa,
            .g = g,
            .weights = weights,
            .depthformer = undefined,
            .codec = null,
        };
        self.depthformer = try df_mod.Depthformer.init(gpa, g, &self.weights.df);
        errdefer self.depthformer.deinit();
        if (self.weights.ss) |*ssw| self.codec = try ss_mod.SpectroStream.init(g, ssw);
        return self;
    }

    pub fn close(self: *Engine) void {
        self.depthformer.deinit();
        self.weights.deinit(self.gpa);
        self.g.close();
        self.gpa.destroy(self);
    }

    pub fn reset(self: *Engine) !void {
        try self.depthformer.reset();
        if (self.codec) |*c| try c.reset();
    }

    /// Step Depthformer directly from pre-encoded conditioning tokens -> 12 output SpectroStream RVQ codes.
    pub fn stepTokens(
        self: *Engine,
        style_tokens: ?[12]i32,
        input_audio_tokens: ?[8]i32,
        role: cfg.Role,
        scales: cfg.CfgScales,
        style_rvq_levels: usize,
        sampling: cfg.Sampling,
        forced_codes: ?[]const i32,
    ) ![12]u32 {
        const enc = cfg.encodeFrameTokens(style_tokens, input_audio_tokens, role, scales, style_rvq_levels);
        var out: [12]u32 = undefined;
        try self.depthformer.step(&enc.mulan, &enc.regular, sampling, forced_codes, &out);
        return out;
    }

    /// Full-duplex 40 ms audio step: 1920 stereo samples in -> SpectroStream enc -> Depthformer -> SpectroStream dec.
    pub fn stepAudio(
        self: *Engine,
        pcm_in: ?*const [cfg.samples_per_frame][2]f32,
        style_tokens: ?[12]i32,
        role: cfg.Role,
        scales: cfg.CfgScales,
        style_rvq_levels: usize,
        sampling: cfg.Sampling,
        forced_codes: ?[]const i32,
        pcm_out: *[cfg.samples_per_frame][2]f32,
    ) ![12]u32 {
        const codec = &(self.codec orelse return error.CodecNotLoaded);
        var in_toks: ?[8]i32 = null;
        if (pcm_in) |pcm| {
            const raw = try codec.encodeFrame(pcm);
            var cast: [8]i32 = undefined;
            for (0..8) |i| cast[i] = @intCast(raw[i]);
            in_toks = cast;
        }
        const out_codes = try self.stepTokens(style_tokens, in_toks, role, scales, style_rvq_levels, sampling, forced_codes);
        try codec.decodeFrame(&out_codes, pcm_out);
        return out_codes;
    }
};
