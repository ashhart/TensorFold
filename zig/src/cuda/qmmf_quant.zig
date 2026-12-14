//! FP4 and MXFP8 128x128 prompt tiles and FP4 fused split-K decode instances for qmmf.cu.
const std = @import("std");
const q = @import("qmmf.zig");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;

pub const PromptSet = [2][2][2]Function; // FP4 then MXFP8, Out, plain / fused
pub const FuseFp4 = [2][2]Function; // Out, row tile 16 then 32

pub fn promptSymbol(comptime mode: q.Mode, comptime out: q.Out, comptime fused: bool) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN7tf_qmmf11qmmf_kernelILi{d}ELi128ELi128ELi2ELi4ELi3ELb{d}ELb0ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{ @backingInt(mode), @intFromBool(out == .f32), @intFromBool(fused) });
}

pub fn promptShared(mode: q.Mode) u32 {
    const w: u32 = switch (mode) {
        .fp4 => 128 * q.group / 2,
        .mxfp8 => 128 * q.group,
        .bf16 => 128 * q.group * 2,
        else => unreachable,
    };
    const s: u32 = switch (mode) {
        .fp4 => 128 * 4,
        .mxfp8 => 128 * 2,
        else => 0,
    };
    const stage = (128 * q.group * 2 + w + s + 127) / 128 * 128;
    const partials: u32 = 4 * 4 * 4 * 256 * 4;
    return @max(3 * stage, partials) + if (mode == .bf16) @as(u32, 128) else 0;
}

pub fn loadPrompt(mod: Module) !PromptSet {
    var set: PromptSet = undefined;
    inline for (.{ q.Mode.fp4, q.Mode.mxfp8 }, 0..) |mode, mi| {
        inline for (.{ q.Out.bf16, q.Out.f32 }, 0..) |out, oi| {
            inline for (.{ false, true }, 0..) |fused, fi| {
                const f = try mod.function(promptSymbol(mode, out, fused));
                try f.allowDynamicShared(promptShared(mode));
                set[mi][oi][fi] = f;
            }
        }
    }
    return set;
}

pub fn loadFuseFp4(mod: Module) !FuseFp4 {
    var set: FuseFp4 = undefined;
    inline for (.{ false, true }, 0..) |wide, oi| inline for (.{ 16, 32 }, 0..) |bm, bi| {
        const name = std.fmt.comptimePrint("_ZN7tf_qmmf11qmmf_kernelILi0ELi{d}ELi64ELi1ELi4ELi4ELb{d}ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{ bm, @intFromBool(wide) });
        const f = try mod.function(name);
        try f.allowDynamicShared(q.sharedBytes(.fp4, bm));
        set[oi][bi] = f;
    };
    return set;
}

test "FP4 and MXFP8 prompt tile shared bytes and symbols match qmmf.cu" {
    try std.testing.expectEqual(@as(u32, 98432), promptShared(.bf16));
    try std.testing.expectEqual(@as(u32, 65536), promptShared(.fp4));
    try std.testing.expectEqual(@as(u32, 74496), promptShared(.mxfp8));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi0ELi128ELi128ELi2ELi4ELi3ELb0ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", promptSymbol(.fp4, .bf16, false));
    try std.testing.expectEqualStrings("_ZN7tf_qmmf11qmmf_kernelILi2ELi128ELi128ELi2ELi4ELi3ELb1ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", promptSymbol(.mxfp8, .f32, true));
}

test "a cut weight pinned to the whole weight's K slices plans as the whole one at every row count" {
    const whole: q.Weight = .{ .mode = .bf16, .codes = 0, .scales = 0, .n = 16480, .k = 2560, .npad = 16512 };
    var cut = whole;
    cut.n = 8240;
    cut.npad = 8320;
    try std.testing.expectEqual(@as(u32, 1), q.splitK(whole.n, whole.k));
    try std.testing.expectEqual(@as(u32, 2), q.splitK(cut.n, cut.k));
    const kept = try q.pinned(cut, q.splitK(whole.n, whole.k));
    for ([_]usize{ 1, 16, 64, 1536 }) |m| for ([_]bool{ false, true }) |cl| {
        try std.testing.expectEqual(q.plan(m, whole.n, whole.k, cl), q.planFor(m, kept, cl));
        try std.testing.expectEqual(q.plan(m, cut.n, cut.k, cl), q.planFor(m, cut, cl));
    };
    try std.testing.expect(q.planFor(1536, cut, false).sk != q.planFor(1536, kept, false).sk);
    try std.testing.expectEqual(q.splitK(whole.n, whole.k), q.slices(kept));
    try std.testing.expectEqual(q.splitK(cut.n, cut.k), q.slices(cut));
    try std.testing.expectEqual(@as(u32, 4), (try q.pinned(cut, 4)).sk);
    for ([_]u32{ 0, 3, 8, 16 }) |bad| try std.testing.expectError(error.BadSplit, q.pinned(cut, bad));
}

test "FP4 and MXFP8 128x128 prompt tiles dispatch with expected symbols, shared memory and scales" {
    const abi = @import("abi.zig");
    const Trace = struct {
        var id: usize = 0;
        var gx: u32 = 0;
        var bx: u32 = 0;
        var smem: u32 = 0;
        var scales: u64 = 0;
        fn launch(f: abi.Function, gx_: c_uint, _: c_uint, _: c_uint, bx_: c_uint, _: c_uint, _: c_uint, sm: c_uint, _: abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) abi.Result {
            id = @intFromPtr(f.?);
            gx = gx_;
            bx = bx_;
            smem = sm;
            scales = @as(*const u64, @ptrCast(@alignCast(args.?[2].?))).*;
            return abi.success;
        }
    };
    var d: @import("driver.zig").Driver = undefined;
    d.api.cuLaunchKernel = Trace.launch;
    const base: Function = .{ .d = &d, .handle = @ptrFromInt(10) };
    var pq: PromptSet = undefined;
    for (0..2) |mi| for (0..2) |oi| for (0..2) |fi| {
        pq[mi][oi][fi] = .{ .d = &d, .handle = @ptrFromInt(100 + mi * 4 + oi * 2 + fi) };
    };
    const lane: q.Lane = .{
        .mod = undefined,
        .fns = @splat(@splat(base)),
        .f32_fns = @splat(@splat(base)),
        .reduce = @splat(base),
        .half = @splat(@splat(@splat(base))),
        .prompt_quant = pq,
        .prompt_sms = 16,
        .clusters = true,
    };
    const stream: @import("stream.zig").Stream = .{ .d = &d, .handle = null };
    for ([_]q.Mode{ .fp4, .mxfp8 }, 0..) |mode, mi| {
        for ([_]q.Out{ .bf16, .f32 }, 0..) |out, oi| {
            for ([_]struct { n: u32, k: u32, fused: bool }{
                .{ .n = 2560, .k = 640, .fused = false },
                .{ .n = 2560, .k = 6144, .fused = true },
            }) |c| {
                const w: q.Weight = .{ .mode = mode, .codes = 11, .scales = 555 + mi, .n = c.n, .k = c.k, .npad = 2560 };
                try std.testing.expect(lane.usesPrompt(512, w));
                try lane.matmulOut(stream, 1, c.k, 512, w, 2, out, 0);
                try std.testing.expectEqual(@as(usize, 100 + mi * 4 + oi * 2 + @intFromBool(c.fused)), Trace.id);
                try std.testing.expectEqual(@as(u32, @intCast(q.promptBlocks(512, c.n))), Trace.gx);
                try std.testing.expectEqual(@as(u32, 256), Trace.bx);
                try std.testing.expectEqual(promptShared(mode), Trace.smem);
                try std.testing.expectEqual(@as(u64, 555 + mi), Trace.scales);
            }
        }
    }
}
