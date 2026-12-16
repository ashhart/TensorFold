//! The LFM3 entry of the Intel GPU lane host: its family table row, loader and prompt window.
const std = @import("std");
const xpu = @import("xpu");
const api = @import("engine_api");
const lfm3 = @import("lfm3_xpu");
const Allocator = std.mem.Allocator;

pub const model_type = "lfm3";
pub const formats: []const []const u8 = &.{"mlx-q4g64"};
pub const name = "xpu-lfm3";
pub const Engine = lfm3.engine.Engine;

/// Windows cut at any row give the same bits: states are kept and resumed anywhere, short prompts too.
pub const cache_rules: api.prompt_cache.Rules = .{ .min_prompt = 0, .min_gap = 64 };

/// Copies drafted after an 8-token match (the core's 4 lost 6% on a short chat on Iris Xe; XPU_COPY_MATCH overrides).
pub const copy_match: i64 = 8;

/// LFM3 draws the first reply from the last prompt row. The reply may fill the advertised context.
pub const extra_context_rows: usize = 0;

/// Rows of one prompt window (pdense above one row; the scratch is sized for it): 128 beat 32 and 64 on Iris Xe.
const prompt_rows: u32 = 128;

pub fn promptRows(_: *const Engine) u32 {
    return prompt_rows;
}

/// What the startup line adds about the engine's settings.
pub fn note(a: Allocator, e: *const Engine) ![]const u8 {
    return std.fmt.allocPrint(a, ", prompt windows of {d} rows, copy drafts of the lane core (no head)", .{e.window_rows});
}

/// A refusal before the driver opens: the checkpoint's scheme isn't served on XPU (unreadable configs: `init` says).
pub fn refuse(a: Allocator, io: std.Io, o: api.Open) ?[]const u8 {
    var c = lfm3.config.Config.read(a, io, o.dir) catch return null;
    defer c.deinit();
    lfm3.config.servedOn(&c, .xpu) catch |e| return lfm3.config.servedProblem(e);
    return null;
}

/// The engine for `o.dir`, or null with `problem` set (the caller releases the device).
pub fn init(a: Allocator, io: std.Io, ctx: *const xpu.Context, o: api.Open, window: usize, problem: *[]const u8) !?*Engine {
    return Engine.init(std.heap.page_allocator, io, ctx, o.dir, .{ .context = window, .window_rows = prompt_rows }) catch |e| {
        problem.* = if (lfm3.config.servedProblem(e)) |why| why else if (e == error.UnsupportedFormat)
            try std.fmt.allocPrint(a, "{s}: the Intel GPU engine reads LFM3 text checkpoints in MLX affine 4-bit, group 64", .{o.dir})
        else
            try std.fmt.allocPrint(a, "the Intel GPU engine cannot load {s} ({s})", .{ o.dir, @errorName(e) });
        return null;
    };
}
