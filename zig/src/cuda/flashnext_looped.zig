//! Launch wrappers for flashnext_looped.cu: small deterministic adapter operators and BF16 slice-adds.
const std = @import("std");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

pub const Kernels = struct {
    mod: Module,
    group_norm: Function,
    rms_fn: Function,
    mm_at_f32: Function,
    mm_bt_f32: Function,
    entry_fn: Function,
    mixer_fn: Function,
    mm_at_bf16: Function,
    mm_bt_add_bf16: Function,
    ctl_mm_at_half: ?Function = null,
    ctl_mm_bt_add_half: ?Function = null,

    pub fn load(d: *const Driver) !Kernels {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.flashnext_looped);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .group_norm = try mod.function("tf_loop_group_norm"),
            .rms_fn = try mod.function("tf_loop_rms"),
            .mm_at_f32 = try mod.function("tf_loop_mm_at_f32"),
            .mm_bt_f32 = try mod.function("tf_loop_mm_bt_f32"),
            .entry_fn = try mod.function("tf_loop_entry"),
            .mixer_fn = try mod.function("tf_loop_mixer"),
            .mm_at_bf16 = try mod.function("tf_loop_mm_at_bf16"),
            .mm_bt_add_bf16 = try mod.function("tf_loop_mm_bt_add_bf16"),
            .ctl_mm_at_half = mod.function("tf_loop_ctl_mm_at_half") catch null,
            .ctl_mm_bt_add_half = mod.function("tf_loop_ctl_mm_bt_add_half") catch null,
        };
    }

    pub fn unload(g: *Kernels) void {
        g.mod.unload();
    }

    fn blocks(n: usize) launch_.Dim3 {
        return .{ .x = @intCast((n + 127) / 128), .y = 1, .z = 1 };
    }

    pub fn groupNorm(g: *const Kernels, s: Stream, x: u64, w: u64, out: u64, rows: usize, hc: usize, d: usize) !void {
        var a: launch_.Args = .{};
        for ([_]u64{ x, w, out }) |v| a.add(v);
        for ([_]usize{ hc, d }) |v| a.add(@as(i32, @intCast(v)));
        try launch_.launch(g.group_norm, .{ .grid = .{ .x = @intCast(rows * hc) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn rmsRows(g: *const Kernels, s: Stream, x: u64, out: u64, rows: usize, hc: usize, d: usize) !void {
        var a: launch_.Args = .{};
        for ([_]u64{ x, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(d)));
        try launch_.launch(g.rms_fn, .{ .grid = .{ .x = @intCast(rows * hc) }, .block = .{ .x = 256 } }, s, &a);
    }

    pub fn mmAtF32(g: *const Kernels, s: Stream, x: u64, a: u64, out: u64, rows: usize, cols: usize, rank: usize) !void {
        var args: launch_.Args = .{};
        for ([_]u64{ x, a, out }) |v| args.add(v);
        for ([_]usize{ rows, cols, rank }) |v| args.add(@as(i32, @intCast(v)));
        try launch_.launch(g.mm_at_f32, .{ .grid = blocks(rows * rank), .block = .{ .x = 128 } }, s, &args);
    }

    pub fn mmBtF32(g: *const Kernels, s: Stream, h: u64, b: u64, out: u64, rows: usize, rank: usize, out_dim: usize) !void {
        var args: launch_.Args = .{};
        for ([_]u64{ h, b, out }) |v| args.add(v);
        for ([_]usize{ rows, rank, out_dim }) |v| args.add(@as(i32, @intCast(v)));
        try launch_.launch(g.mm_bt_f32, .{ .grid = blocks(rows * out_dim), .block = .{ .x = 128 } }, s, &args);
    }

    pub fn entry(g: *const Kernels, s: Stream, anchor: u64, ns: u64, delta: u64, ref_rms: u64, gs_base: u64, gs_pass: u64, gs_rem: u64, gm_base: u64, gm_pass: u64, gm_rem: u64, out: u64, rows: usize, hc: usize, d: usize, pass: usize, rem: usize) !void {
        var a: launch_.Args = .{};
        for ([_]u64{ anchor, ns, delta, ref_rms, gs_base, gs_pass, gs_rem, gm_base, gm_pass, gm_rem, out }) |v| a.add(v);
        for ([_]usize{ hc, d, pass, rem, rows }) |v| a.add(@as(i32, @intCast(v)));
        try launch_.launch(g.entry_fn, .{ .grid = blocks(rows * hc * d), .block = .{ .x = 128 } }, s, &a);
    }

    pub fn mixer(g: *const Kernels, s: Stream, x: u64, delta: u64, g_base: u64, g_pass: u64, g_rem: u64, dk_base: u64, dk_pass: u64, dk_rem: u64, out: u64, rows: usize, hc: usize, d: usize, pass: usize, rem: usize) !void {
        var a: launch_.Args = .{};
        for ([_]u64{ x, delta, g_base, g_pass, g_rem, dk_base, dk_pass, dk_rem, out }) |v| a.add(v);
        for ([_]usize{ hc, d, pass, rem, rows }) |v| a.add(@as(i32, @intCast(v)));
        try launch_.launch(g.mixer_fn, .{ .grid = blocks(rows * hc * d), .block = .{ .x = 128 } }, s, &a);
    }

    pub fn mmAtBf16(g: *const Kernels, s: Stream, x: u64, a: u64, out: u64, rows: usize, cols: usize, rank: usize) !void {
        var args: launch_.Args = .{};
        for ([_]u64{ x, a, out }) |v| args.add(v);
        for ([_]usize{ rows, cols, rank }) |v| args.add(@as(i32, @intCast(v)));
        try launch_.launch(g.mm_at_bf16, .{ .grid = blocks(rows * rank), .block = .{ .x = 128 } }, s, &args);
    }

    pub fn mmAtHalf(g: *const Kernels, s: Stream, x: u64, a: u64, out: u64, rows: usize, cols: usize, rank: usize) !void {
        const f = g.ctl_mm_at_half orelse return error.BuiltWithoutKernels;
        var args: launch_.Args = .{};
        for ([_]u64{ x, a, out }) |v| args.add(v);
        for ([_]usize{ rows, cols, rank }) |v| args.add(@as(i32, @intCast(v)));
        try launch_.launch(f, .{ .grid = blocks(rows * rank), .block = .{ .x = 128 } }, s, &args);
    }

    pub fn mmBtAddHalf(g: *const Kernels, s: Stream, h: u64, b: u64, base: u64, out: u64, rows: usize, rank: usize, out_dim: usize) !void {
        const f = g.ctl_mm_bt_add_half orelse return error.BuiltWithoutKernels;
        var args: launch_.Args = .{};
        for ([_]u64{ h, b, base, out }) |v| args.add(v);
        for ([_]usize{ rows, rank, out_dim }) |v| args.add(@as(i32, @intCast(v)));
        try launch_.launch(f, .{ .grid = blocks(rows * out_dim), .block = .{ .x = 128 } }, s, &args);
    }

    pub fn mmBtAddBf16(g: *const Kernels, s: Stream, h: u64, b: u64, base: u64, out: u64, rows: usize, rank: usize, out_dim: usize) !void {
        var args: launch_.Args = .{};
        for ([_]u64{ h, b, base, out }) |v| args.add(v);
        for ([_]usize{ rows, rank, out_dim }) |v| args.add(@as(i32, @intCast(v)));
        try launch_.launch(g.mm_bt_add_bf16, .{ .grid = blocks(rows * out_dim), .block = .{ .x = 128 } }, s, &args);
    }
};
