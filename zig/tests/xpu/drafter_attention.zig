//! Byte comparison of split-grid drafter attention against the served dattn, including ring wraps and guards.
const std = @import("std");
const xpu = @import("xpu");
const plan = @import("plan");
const images = @import("images");
const guarded = @import("contract_guarded.zig");

const nh = 32;
const nkv = 8;
const hd = 128;
const width = nh * hd;
const kv_width = nkv * hd;

const Device = struct {
    ctx: xpu.Context,
    s: xpu.Stream,
};

fn bf(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

pub fn main(init: std.process.Init) !u8 {
    if (images.bytes.len == 0) return error.QualificationImageRequired;
    const a = init.gpa;
    var driver = try xpu.Driver.open();
    defer driver.close();
    var dev: Device = .{ .ctx = try xpu.Context.init(&driver, null), .s = undefined };
    defer dev.ctx.deinit();
    dev.s = try xpu.Stream.init(&dev.ctx);
    defer dev.s.deinit();
    var module = try xpu.Module.loadNative(&dev.ctx, &images.bytes);
    defer module.unload();
    var old = try module.kernel("dattn", .{ 16, 1, 1 });
    defer old.deinit();
    var scores = try module.kernel("dattn_scores", .{ 16, 1, 1 });
    defer scores.deinit();
    var replay = try module.kernel("dattn_replay", .{ 16, 1, 1 });
    defer replay.deinit();
    var rig: guarded.Rig(Device) = .{ .a = a, .dev = &dev };
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(0x4005);
    const random = prng.random();
    var cells: usize = 0;
    var controls: usize = 0;
    for ([_]u32{ 0, 31, 2047, 2080, 8192, 32768 }) |base| {
        for ([_]u32{ 1, 2, 4, 16 }) |rows| {
            rig.reset();
            const qh = try a.alloc(u16, rows * width);
            defer a.free(qh);
            const kh = try a.alloc(u16, plan.capacity * kv_width);
            defer a.free(kh);
            const vh = try a.alloc(u16, kh.len);
            defer a.free(vh);
            for (qh) |*v| v.* = bf(random.float(f32) - 0.5);
            for (kh) |*v| v.* = bf(random.float(f32) - 0.5);
            for (vh) |*v| v.* = bf(random.float(f32) * 2 - 1);
            const last = (base + rows - 1) % plan.capacity;
            for (0..nkv) |h| @memset(vh[(h * plan.capacity + last) * hd ..][0..hd], bf(32));
            const q = try rig.input(std.mem.sliceAsBytes(qh));
            const k = try rig.input(std.mem.sliceAsBytes(kh));
            const v = try rig.input(std.mem.sliceAsBytes(vh));
            const staged = try rig.scratch(rows * nkv * 4 * plan.score_stride * 4);
            const want = try rig.scratch(rows * width * 2);
            const got = try rig.output(rows * width * 2);
            const before = try a.dupe(u8, try rig.inputBytes());
            defer a.free(before);
            const nil: ?*anyopaque = null;
            const p: i32 = @intCast(base);
            const l: i32 = @intCast(rows);
            const cap: i32 = plan.capacity;
            const win: i32 = plan.window;
            const scale: f32 = 1.0 / @sqrt(@as(f32, hd));
            try rig.launch(old, .{ rows, nkv, 1 }, .{ q, k, v, cap, @as(i32, 0), p, l, win, scale, want, nil, nil });
            const expected = try a.dupe(u8, try rig.bytes(want, rows * width * 2));
            defer a.free(expected);
            for (0..5) |_| {
                try rig.launch(scores, .{ rows, nkv, plan.score_stride }, .{ q, k, cap, @as(i32, 0), p, l, win, scale, staged, nil, nil });
                try rig.launch(replay, .{ rows, nkv, 1 }, .{ staged, v, cap, @as(i32, 0), p, l, win, got, nil, nil });
                if (!std.mem.eql(u8, expected, try rig.bytes(got, expected.len))) return error.DrafterAttentionByteMismatch;
                if (!try rig.intact() or rig.overlap()) return error.DrafterAttentionGuardMismatch;
                if (!std.mem.eql(u8, before, try rig.inputBytes())) return error.DrafterAttentionInputChanged;
            }
            try rig.launch(replay, .{ rows, nkv, 1 }, .{ staged, v, cap, @as(i32, 0), p, l - 1, win, got, nil, nil });
            if (std.mem.eql(u8, expected, try rig.bytes(got, expected.len))) return error.DrafterAttentionMissedControl;
            cells += 1;
            controls += 1;
        }
    }
    std.debug.print("SUMMARY drafter-attention: {d} cells byte-equal on five repeats; {d} dropped-key controls red\n", .{ cells, controls });
    return 0;
}
