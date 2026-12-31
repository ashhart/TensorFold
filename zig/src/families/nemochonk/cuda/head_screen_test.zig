// Host unit tests for NemoChonk certified 4-bit shadow proxy LM head.
const std = @import("std");
const lanes = @import("lanes");
const hs = @import("head_screen.zig");
const hsb = @import("head_screen_backend.zig");
test "head_screen: hs.canScreenSample fails closed on masks, top_p < 1, non-positive temp, and disabled/edge min_p" {
    const t = std.testing;
    try t.expect(hs.canScreenSample(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.005 }, false));
    try t.expect(hs.canScreenSample(.{ .seed = 1, .temperature = 1.0, .top_k = 20, .top_p = 1.0, .min_p = 0.05 }, false));
    try t.expect(hs.canScreenSample(.{ .seed = 1, .temperature = 0.6, .top_k = 64, .top_p = 0.0, .min_p = 0.01 }, false));
    // Must fail closed on grammar mask, top_p < 1, min_p <= 0 or >= 1, temp <= 0, NaN/Inf.
    try t.expect(!hs.canScreenSample(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.05 }, true));
    try t.expect(!hs.canScreenSample(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 0.95, .min_p = 0.05 }, false));
    try t.expect(!hs.canScreenSample(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.0 }, false));
    try t.expect(!hs.canScreenSample(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 1.0 }, false));
    try t.expect(!hs.canScreenSample(.{ .seed = 1, .temperature = 0.0, .top_k = 0, .top_p = 1.0, .min_p = 0.05 }, false));
    try t.expect(!hs.canScreenSample(.{ .seed = 1, .temperature = std.math.nan(f64), .top_k = 0, .top_p = 1.0, .min_p = 0.05 }, false));
    try t.expect(!hs.canScreenSample(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = std.math.nan(f64), .min_p = 0.05 }, false));
    try t.expect(!hs.canScreenSample(.{ .seed = 1, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = std.math.nan(f64) }, false));
}

test "head_screen: hs.sampleFromCompacted matches lanes.gpu_full.sample bit-for-bit across min_p, top_k, ties, and seeds" {
    const t = std.testing;
    const gpa = t.allocator;
    const V: usize = 4096;
    const logits = try gpa.alloc(f32, V);
    defer gpa.free(logits);

    var prng = std.Random.DefaultPrng.init(0xC0FFEE_11924);
    const rnd = prng.random();
    for (logits) |*v| v.* = -8.0 + 10.0 * rnd.float(f32);
    // Inject sharp peaks and exact ties.
    logits[17] = 11.5;
    logits[512] = 11.5;
    logits[1023] = 10.25;
    logits[2049] = 9.0;
    logits[4095] = 8.1;

    const cfgs = [_]lanes.Sampling{
        .{ .seed = 42, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.005 },
        .{ .seed = 99, .temperature = 0.7, .top_k = 0, .top_p = 1.0, .min_p = 0.05 },
        .{ .seed = 777, .temperature = 0.6, .top_k = 20, .top_p = 1.0, .min_p = 0.01 },
        .{ .seed = 1337, .temperature = 1.2, .top_k = 3, .top_p = 1.0, .min_p = 0.001 },
        .{ .seed = 9999, .temperature = 0.8, .top_k = 1, .top_p = 1.0, .min_p = 0.1 },
    };

    var ids_buf = try gpa.alloc(u32, V);
    defer gpa.free(ids_buf);
    var vals_buf = try gpa.alloc(f32, V);
    defer gpa.free(vals_buf);

    for (cfgs) |s| {
        try t.expect(hs.canScreenSample(s, false));
        const r = lanes.gpu_rule.rule(s);
        // Simulate a conservative lower seed logit (strictly below true max 11.5, e.g., 10.25).
        const seed_val: f32 = 10.25;
        const ms = seed_val * r.inv_t;
        const lo_seed = @max(ms + r.min_log, ms - hs.never_span);
        // Collect surviving tokens in reverse (unsorted) order to also test sorting invariance.
        var cnt: usize = 0;
        var idx: usize = V;
        while (idx > 0) {
            idx -= 1;
            if (logits[idx] * r.inv_t >= lo_seed) {
                ids_buf[cnt] = @intCast(idx);
                vals_buf[cnt] = logits[idx];
                cnt += 1;
            }
        }
        try t.expect(cnt > 0 and cnt < V / 2);
        for ([_]u32{ 0, 1, 7, 128, 9999 }) |pos| {
            const want = try lanes.gpu_full.sample(gpa, logits, s, pos, null);
            const got = try hs.sampleFromCompacted(gpa, ids_buf[0..cnt], vals_buf[0..cnt], s, pos);
            try t.expectEqual(want, got);
        }
    }
}

test "head_screen: hs.Layout sizes are 256-byte aligned and compact" {
    const t = std.testing;
    const l = hs.Layout.compute(262144, 16);
    try t.expectEqual(@as(u32, 8192), l.nb);
    try t.expectEqual(@as(usize, 0), l.total_bytes % 256);
    try t.expect(l.total_bytes < 4 * 1024 * 1024);
}

test "head_screen_backend: runDecode1Sample tracks last_argmax on screened and fallback paths" {
    const t = std.testing;
    const MockBuf = struct {
        data: []u8,
        pub fn uploadAsync(self: *@This(), off: usize, src: []const u8, _: usize) !void {
            @memcpy(self.data[off..][0..src.len], src);
        }
        pub fn download(self: *const @This(), off: usize, dst: []u8) !void {
            @memcpy(dst, self.data[off..][0..dst.len]);
        }
    };
    const MockRef = struct {
        pub fn at(_: @This(), _: usize) @This() {
            return .{};
        }
    };
    const MockW = struct {
        n: u32,
        pub fn rows(self: @This()) u32 {
            return self.n;
        }
    };
    const MockBackend = struct {
        a: std.mem.Allocator,
        model: struct {
            c: struct { hidden: u32 = 4, vocab: u32 = 8 } = .{},
            head: struct {
                lm_head_sharded: bool = false,
                head_screen: ?u8 = 1,
                lm_head_lo: MockW = .{ .n = 4 },
                lm_head_hi: MockW = .{ .n = 4 },
            } = .{},
        } = .{},
        sync: struct {
            tp: struct {
                pub fn active(_: @This()) bool {
                    return false;
                }
            } = .{},
        } = .{},
        scratch: struct {
            rows: usize = 1,
            hs_layout: hs.Layout,
            hs_scratch: MockBuf,
            h_final: MockBuf,
            logits: MockBuf,
            pub fn ref(_: *const @This(), _: []const u8) MockRef {
                return .{};
            }
        },
        stream: struct {
            handle: usize = 0,
            pub fn synchronize(_: *@This()) !void {}
        } = .{},
        graphs: struct {
            pub fn runTargetDecode1Ex(_: *@This(), _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: bool, _: bool, _: anytype, _: anytype) !void {}
        } = .{},
        k: struct {
            dense_calls: usize = 0,
            pub fn dense(self: *@This(), _: anytype, _: anytype, _: anytype, _: anytype, _: bool, _: anytype) !void {
                self.dense_calls += 1;
            }
        } = .{},
        state: struct {
            streams: [1]struct { pos: u64 = 0 } = .{.{}},
            advances: usize = 0,
            pub fn advance(self: *@This(), _: u32, _: u32, _: bool, _: u32) void {
                self.advances += 1;
            }
        } = .{},
        taps: ?struct {
            pub fn recordOne(_: *@This(), _: anytype, _: u32, _: u64) !void {}
        } = null,
        use_mtp: bool = false,
        slots: [1]struct { last_argmax: u32 = 99 } = .{.{}},
        slot_logits: [8]f32 = @splat(-20.0),
        values: []f32,
        pub fn tapCtx(_: *const @This()) ?u8 {
            return null;
        }
        pub fn hLastBytes(_: *@This(), _: u32) []u8 {
            return &.{};
        }
        pub fn logits(self: *@This(), _: u32) []f32 {
            return &self.slot_logits;
        }
    };

    const hl = hs.Layout.compute(8, 1);
    const hs_mem = try t.allocator.alloc(u8, hl.total_bytes);
    defer t.allocator.free(hs_mem);
    var full_logits = [_]f32{ -20.0, 9.9, -20.0, 10.0, -20.0, -20.0, 9.8, -20.0 };
    var vals_work: [8]f32 = undefined;
    const cfg: lanes.Sampling = .{ .seed = 17, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.05 };
    var st: lanes.Stream = undefined;
    st.sampling = cfg;

    // Screened path: fb_any = 0, cnt = 3; find a pos where picked != best_id (2) and check last_argmax == 2.
    @memset(hs_mem, 0);
    const s_ids = [_]u32{ 7, 2, 5 };
    const s_vals = [_]f32{ 9.9, 10.0, 9.8 };
    const s_cnt: u32 = 3;
    @memcpy(hs_mem[hl.off_sample_cnt..][0..4], std.mem.asBytes(&s_cnt));
    @memcpy(hs_mem[hl.off_sample_ids..][0..12], std.mem.sliceAsBytes(&s_ids));
    @memcpy(hs_mem[hl.off_sample_vals..][0..12], std.mem.sliceAsBytes(&s_vals));
    var saw_non_argmax_screen = false;
    for (0..32) |pos| {
        var m: MockBackend = .{
            .a = t.allocator,
            .scratch = .{
                .hs_layout = hl,
                .hs_scratch = .{ .data = hs_mem },
                .h_final = .{ .data = hs_mem[0..0] },
                .logits = .{ .data = std.mem.sliceAsBytes(&full_logits) },
            },
            .values = &vals_work,
        };
        const got = (try hsb.runDecode1Sample(&m, 0, &st, pos)).?;
        const want = try hs.sampleFromCompacted(t.allocator, &s_ids, &s_vals, cfg, @intCast(pos));
        try t.expectEqual(want, got);
        try t.expectEqual(@as(u32, 2), m.slots[0].last_argmax);
        try t.expectEqual(@as(usize, 0), m.k.dense_calls);
        try t.expectEqual(@as(usize, 1), m.state.advances);
        if (got != 2) {
            saw_non_argmax_screen = true;
            break;
        }
    }
    try t.expect(saw_non_argmax_screen);

    // Fallback path: fb_any = 1; verify materializeFullLogits runs and last_argmax tracks argmax (3) when picked != 3.
    const fb1: u32 = 1;
    @memcpy(hs_mem[hl.off_fb_any..][0..4], std.mem.asBytes(&fb1));
    var saw_non_argmax_fb = false;
    for (0..32) |pos| {
        var m: MockBackend = .{
            .a = t.allocator,
            .scratch = .{
                .hs_layout = hl,
                .hs_scratch = .{ .data = hs_mem },
                .h_final = .{ .data = hs_mem[0..0] },
                .logits = .{ .data = std.mem.sliceAsBytes(&full_logits) },
            },
            .values = &vals_work,
        };
        const got = (try hsb.runDecode1Sample(&m, 0, &st, pos)).?;
        const want = try lanes.gpu_full.sample(t.allocator, &full_logits, cfg, @intCast(pos), null);
        try t.expectEqual(want, got);
        try t.expectEqual(@as(u32, 3), m.slots[0].last_argmax);
        try t.expectEqual(@as(usize, 2), m.k.dense_calls);
        try t.expectEqual(@as(usize, 1), m.state.advances);
        if (got != 3) {
            saw_non_argmax_fb = true;
            break;
        }
    }
    try t.expect(saw_non_argmax_fb);
}
