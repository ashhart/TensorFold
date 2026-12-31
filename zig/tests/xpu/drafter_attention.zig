//! dattn's bytes against its split grid and the served dscore4 + dchain_s: ring wraps, NaN, blocks and guards.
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
    if (images.bytes128.len == 0) return error.QualificationImageRequired;
    var module128 = try xpu.Module.loadNative(&dev.ctx, &images.bytes128);
    defer module128.unload();
    var score4 = try module128.kernel("dscore4", .{ 16, 1, 1 });
    defer score4.deinit();
    var chain_s = try module128.kernel("dchain_s", .{ 64, 1, 1 });
    defer chain_s.deinit();
    const scmax = 2080; // drafter.cl's SCMAX
    var served: usize = 0;
    var nan_cells: usize = 0;
    var nan_equal: usize = 0;
    var rig: guarded.Rig(Device) = .{ .a = a, .dev = &dev };
    defer rig.deinit();
    var prng = std.Random.DefaultPrng.init(0x4005);
    const random = prng.random();
    var cells: usize = 0;
    var controls: usize = 0;
    for ([_]u32{ 0, 1, 15, 16, 17, 31, 2047, 2080, 8192, 32768 }) |base| {
        for ([_]u32{ 1, 2, 4, 8, 16 }) |rows| for ([_]bool{ false, true }) |nan| {
            if (nan and (base < 64 or rows != 4)) continue;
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
            // one NaN key inside every row's window, KV head 3
            if (nan) @memset(kh[(3 * plan.capacity + (base - 40) % plan.capacity) * hd ..][0..hd], 0x7fc0);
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
                if (!nan and !std.mem.eql(u8, expected, try rig.bytes(got, expected.len))) return error.DrafterAttentionByteMismatch;
                if (!try rig.intact() or rig.overlap()) return error.DrafterAttentionGuardMismatch;
                if (!std.mem.eql(u8, before, try rig.inputBytes())) return error.DrafterAttentionInputChanged;
            }
            const sc4 = try rig.scratch(rows * nh * scmax * 4);
            const got4 = try rig.scratch(rows * width * 2);
            const keys: u32 = @as(u32, @intCast(win)) + rows + 1;
            for (0..5) |_| {
                try rig.launch(score4, .{ rows, nkv, (keys + 15) / 16 }, .{ q, k, cap, @as(i32, 0), p, l, win, scale, nil, nil, sc4 });
                try rig.launch(chain_s, .{ rows, nkv, 1 }, .{ v, cap, @as(i32, 0), p, l, win, got4, nil, nil, sc4 });
                const same = std.mem.eql(u8, expected, try rig.bytes(got4, expected.len));
                if (nan) {
                    nan_cells += 1;
                    if (same) nan_equal += 1;
                } else if (!same) {
                    std.debug.print("dscore4+dchain_s differ from dattn at base {d} rows {d}\n", .{ base, rows });
                    return error.DrafterServedByteMismatch;
                }
                if (!try rig.intact() or rig.overlap()) return error.DrafterAttentionGuardMismatch;
                if (!std.mem.eql(u8, before, try rig.inputBytes())) return error.DrafterServedInputChanged;
            }
            if (nan) continue;
            served += 1;
            try rig.launch(replay, .{ rows, nkv, 1 }, .{ staged, v, cap, @as(i32, 0), p, l - 1, win, got, nil, nil });
            if (std.mem.eql(u8, expected, try rig.bytes(got, expected.len))) return error.DrafterAttentionMissedControl;
            cells += 1;
            controls += 1;
        };
    }
    std.debug.print("SUMMARY drafter-served: {d} cells dscore4+dchain_s byte-equal to dattn on five repeats, inputs unchanged; NaN key {d}/{d} equal\n", .{ served, nan_equal, nan_cells });
    if (nan_equal != nan_cells) return 1;
    // several blocks: each its own caches, end and context start, read through the ROWS and PTRS tables
    var blocks: usize = 0;
    for ([_]u32{ 2, 3 }) |nb| for ([_]u32{ 1, 4, 5 }) |rows| {
        rig.reset();
        const ends = [_]u32{ 17, 2080, 8195 };
        const R = nb * rows;
        const qh = try a.alloc(u16, R * width);
        defer a.free(qh);
        for (qh) |*v| v.* = bf(random.float(f32) - 0.5);
        const q = try rig.input(std.mem.sliceAsBytes(qh));
        var tab_rows: [3 * 5][4]i32 = undefined;
        var wide_rows: [3 * 5][4]i32 = undefined;
        var tab_ptrs: [3][2]u64 = undefined;
        var swapped: [3][2]u64 = undefined;
        const kh = try a.alloc(u16, plan.capacity * kv_width);
        defer a.free(kh);
        const vh = try a.alloc(u16, kh.len);
        defer a.free(vh);
        for (0..nb) |b| {
            for (kh) |*v| v.* = bf(random.float(f32) - 0.5);
            for (vh) |*v| v.* = bf(random.float(f32) * 2 - 1);
            const k = try rig.input(std.mem.sliceAsBytes(kh));
            const v = try rig.input(std.mem.sliceAsBytes(vh));
            tab_ptrs[b] = .{ @intFromPtr(k), @intFromPtr(v) };
            const e = ends[b];
            // block 1: a context start above end - WIN, so first = c0 there
            const c0: i32 = @intCast(if (b == 1) e - 100 else e -| plan.window);
            for (0..rows) |i| tab_rows[b * rows + i] = .{ @intCast(e + i), c0, @intCast(e), @intCast(b) };
            for (0..rows) |i| wide_rows[b * rows + i] = .{ @intCast(e + i), @intCast(e -| plan.window), @intCast(e), @intCast(b) };
        }
        for (0..nb) |b| swapped[b] = tab_ptrs[(b + 1) % nb];
        const rt = try rig.input(std.mem.sliceAsBytes(tab_rows[0..R]));
        const rw = try rig.input(std.mem.sliceAsBytes(wide_rows[0..R]));
        const pt = try rig.input(std.mem.sliceAsBytes(tab_ptrs[0..nb]));
        const ps = try rig.input(std.mem.sliceAsBytes(swapped[0..nb]));
        const want = try rig.scratch(R * width * 2);
        const sc4 = try rig.scratch(R * nh * scmax * 4);
        const got4 = try rig.output(R * width * 2);
        const before = try a.dupe(u8, try rig.inputBytes());
        defer a.free(before);
        const nil: ?*anyopaque = null;
        const l: i32 = @intCast(rows);
        const cap: i32 = plan.capacity;
        const win: i32 = plan.window;
        const scale: f32 = 1.0 / @sqrt(@as(f32, hd));
        const keys: u32 = @as(u32, @intCast(win)) + rows + 1;
        try rig.launch(old, .{ R, nkv, 1 }, .{ q, nil, nil, cap, @as(i32, 0), @as(i32, 0), l, win, scale, want, rt, pt });
        const expected = try a.dupe(u8, try rig.bytes(want, R * width * 2));
        defer a.free(expected);
        for (0..5) |_| {
            try rig.launch(score4, .{ R, nkv, (keys + 15) / 16 }, .{ q, nil, cap, @as(i32, 0), @as(i32, 0), l, win, scale, rt, pt, sc4 });
            try rig.launch(chain_s, .{ R, nkv, 1 }, .{ nil, cap, @as(i32, 0), @as(i32, 0), l, win, got4, rt, pt, sc4 });
            if (!std.mem.eql(u8, expected, try rig.bytes(got4, expected.len))) {
                std.debug.print("dscore4+dchain_s differ from dattn at {d} blocks of {d} rows\n", .{ nb, rows });
                return error.DrafterBlocksByteMismatch;
            }
            if (!try rig.intact() or rig.overlap()) return error.DrafterAttentionGuardMismatch;
            if (!std.mem.eql(u8, before, try rig.inputBytes())) return error.DrafterServedInputChanged;
        }
        // control: the caches handed to the wrong blocks must change the bytes
        try rig.launch(score4, .{ R, nkv, (keys + 15) / 16 }, .{ q, nil, cap, @as(i32, 0), @as(i32, 0), l, win, scale, rt, ps, sc4 });
        try rig.launch(chain_s, .{ R, nkv, 1 }, .{ nil, cap, @as(i32, 0), @as(i32, 0), l, win, got4, rt, ps, sc4 });
        if (std.mem.eql(u8, expected, try rig.bytes(got4, expected.len))) return error.DrafterBlocksMissedControl;
        if (!std.mem.eql(u8, before, try rig.inputBytes())) return error.DrafterServedInputChanged;
        // control: block 1's context start dropped back to end - WIN must change the bytes
        try rig.launch(score4, .{ R, nkv, (keys + 15) / 16 }, .{ q, nil, cap, @as(i32, 0), @as(i32, 0), l, win, scale, rw, pt, sc4 });
        try rig.launch(chain_s, .{ R, nkv, 1 }, .{ nil, cap, @as(i32, 0), @as(i32, 0), l, win, got4, rw, pt, sc4 });
        if (std.mem.eql(u8, expected, try rig.bytes(got4, expected.len))) return error.DrafterBlocksMissedControl;
        if (!std.mem.eql(u8, before, try rig.inputBytes())) return error.DrafterServedInputChanged;
        blocks += 1;
    };
    std.debug.print("SUMMARY drafter-blocks: {d} cells of 2 and 3 blocks byte-equal to dattn on five repeats, inputs unchanged; swapped caches and the dropped context start red\n", .{blocks});
    std.debug.print("SUMMARY drafter-attention: {d} cells byte-equal on five repeats; {d} dropped-key controls red\n", .{ cells, controls });
    return 0;
}
