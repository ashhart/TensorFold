// Host unit tests for NemoChonk certified 4-bit shadow proxy LM head.
const std = @import("std");
const lanes = @import("lanes");
const hs = @import("head_screen.zig");
const hsb = @import("head_screen_backend.zig");
const helpers = @import("backend_helpers.zig");
const state_mod = @import("state.zig");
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

test "head_screen_backend: runDecode1Sample pipelines h_final/meta and tracks last_argmax" {
    const t = std.testing;
    const MockBuf = struct {
        data: []u8,
        pub fn at(_: @This(), _: usize) !u64 {
            return 0;
        }
        pub fn copyFrom(_: @This(), _: usize, _: u64, _: usize, _: usize) !void {}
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
    const MockScratch = struct {
        rows: usize = 1,
        hs_layout: hs.Layout,
        hs_scratch: MockBuf,
        h_final: MockBuf,
        logits: MockBuf,
        ctrl_fb: u32 = 1,
        ctrl_cnts: [hs.max_rows]u32 = @splat(0),
        staged_ids: [hs.max_rows][16]u32 = undefined,
        staged_vals: [hs.max_rows][16]f32 = undefined,
        h_last_stage: [16]u8 = @splat(0),
        h_last_sync_at: ?usize = null,
        row_queues: usize = 0,
        pub fn ref(_: *const @This(), _: []const u8) MockRef {
            return .{};
        }
        pub fn uploadHeadScreenRules(self: *@This(), inv_t: []const f32, min_log: []const f32, _: anytype) !void {
            @memcpy(self.hs_scratch.data[self.hs_layout.off_inv_t..][0 .. inv_t.len * 4], std.mem.sliceAsBytes(inv_t));
            @memcpy(self.hs_scratch.data[self.hs_layout.off_min_log..][0 .. min_log.len * 4], std.mem.sliceAsBytes(min_log));
        }
        pub fn queueHLastDownload(self: *@This(), hidden: u32, stream: anytype) !void {
            self.h_last_sync_at = stream.syncs;
            const n: usize = @as(usize, hidden) * 2;
            @memcpy(self.h_last_stage[0..n], self.h_final.data[0..n]);
        }
        pub fn hLastSlice(self: *const @This(), hidden: u32) []const u8 {
            return self.h_last_stage[0 .. @as(usize, hidden) * 2];
        }
        pub fn queueHeadScreenMeta(self: *@This(), rows: usize, _: anytype) !void {
            self.ctrl_fb = std.mem.bytesToValue(u32, self.hs_scratch.data[self.hs_layout.off_fb_any..][0..4]);
            @memcpy(std.mem.sliceAsBytes(self.ctrl_cnts[0..rows]), self.hs_scratch.data[self.hs_layout.off_sample_cnt..][0 .. rows * 4]);
        }
        pub fn headScreenMeta(self: *const @This(), rows: usize) struct { fb_any: u32, counts: []const u32 } {
            return .{ .fb_any = self.ctrl_fb, .counts = self.ctrl_cnts[0..rows] };
        }
        pub fn queueHeadScreenRow(self: *@This(), row: usize, cnt: usize, _: anytype) !void {
            self.row_queues += 1;
            const off = row * hs.sample_cap * 4;
            @memcpy(std.mem.sliceAsBytes(self.staged_ids[row][0..cnt]), self.hs_scratch.data[self.hs_layout.off_sample_ids + off ..][0 .. cnt * 4]);
            @memcpy(std.mem.sliceAsBytes(self.staged_vals[row][0..cnt]), self.hs_scratch.data[self.hs_layout.off_sample_vals + off ..][0 .. cnt * 4]);
        }
        pub fn headScreenRow(self: *const @This(), row: usize, cnt: usize) struct { ids: []const u32, vals: []const f32 } {
            return .{ .ids = self.staged_ids[row][0..cnt], .vals = self.staged_vals[row][0..cnt] };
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
        scratch: MockScratch,
        stream: struct {
            handle: usize = 0,
            syncs: usize = 0,
            pub fn synchronize(self: *@This()) !void {
                self.syncs += 1;
            }
        } = .{},
        graphs: struct {
            verify_calls: usize = 0,
            pub fn runTargetDecode1Ex(_: *@This(), _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: bool, _: bool, _: anytype, _: anytype) !void {}
            pub fn runVerifySingleEx(self: *@This(), _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: u32, _: bool, _: bool, _: anytype, _: anytype) !void {
                self.verify_calls += 1;
            }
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
        use_mtp: bool = true,
        slots: [1]struct { last_argmax: u32 = 99 } = .{.{}},
        slot_h: [8]u8 = @splat(0),
        slot_logits: [8]f32 = @splat(-20.0),
        values: []f32,
        pub fn tapCtx(_: *const @This()) ?u8 {
            return null;
        }
        pub fn hLastBytes(self: *@This(), _: u32) []u8 {
            return &self.slot_h;
        }
        pub fn logits(self: *@This(), _: u32) []f32 {
            return &self.slot_logits;
        }
    };

    const hl = hs.Layout.compute(8, 1);
    const hs_mem = try t.allocator.alloc(u8, hl.total_bytes);
    defer t.allocator.free(hs_mem);
    var full_logits = [_]f32{ -20.0, 9.9, -20.0, 10.0, -20.0, -20.0, 9.8, -20.0 };
    var h_final_mem = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var vals_work: [8]f32 = undefined;
    const cfg: lanes.Sampling = .{ .seed = 17, .temperature = 1.0, .top_k = 0, .top_p = 1.0, .min_p = 0.05 };
    var st: lanes.Stream = undefined;
    st.sampling = cfg;

    // Screened path: fb_any = 0, cnt = 3; h_final queues before first sync and copies after.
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
                .h_final = .{ .data = &h_final_mem },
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
        try t.expectEqual(@as(usize, 2), m.stream.syncs);
        try t.expectEqual(@as(?usize, 0), m.scratch.h_last_sync_at);
        try t.expectEqualSlices(u8, &h_final_mem, &m.slot_h);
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
                .h_final = .{ .data = &h_final_mem },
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
        try t.expectEqual(@as(usize, 2), m.stream.syncs);
        if (got != 3) {
            saw_non_argmax_fb = true;
            break;
        }
    }
    try t.expect(saw_non_argmax_fb);
}

test "head_screen_backend: runVerifySample graphs multi-stream verify and batches survivor D2H in 2 syncs" {
    const t = std.testing;
    const MockBuf = struct {
        data: []u8,
        pub fn at(_: @This(), _: usize) !u64 {
            return 0;
        }
        pub fn copyFrom(_: @This(), _: usize, _: u64, _: usize, _: usize) !void {}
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
    const MockScratch = struct {
        rows: usize = 4,
        hs_layout: hs.Layout,
        hs_scratch: MockBuf,
        h_final: MockBuf,
        logits: MockBuf,
        ctrl_fb: u32 = 1,
        ctrl_cnts: [hs.max_rows]u32 = @splat(0),
        staged_ids: [hs.max_rows][16]u32 = undefined,
        staged_vals: [hs.max_rows][16]f32 = undefined,
        row_queues: usize = 0,
        pub fn ref(_: *const @This(), _: []const u8) MockRef {
            return .{};
        }
        pub fn uploadHeadScreenRules(self: *@This(), inv_t: []const f32, min_log: []const f32, _: anytype) !void {
            @memcpy(self.hs_scratch.data[self.hs_layout.off_inv_t..][0 .. inv_t.len * 4], std.mem.sliceAsBytes(inv_t));
            @memcpy(self.hs_scratch.data[self.hs_layout.off_min_log..][0 .. min_log.len * 4], std.mem.sliceAsBytes(min_log));
        }
        pub fn queueHeadScreenMeta(self: *@This(), rows: usize, _: anytype) !void {
            self.ctrl_fb = std.mem.bytesToValue(u32, self.hs_scratch.data[self.hs_layout.off_fb_any..][0..4]);
            @memcpy(std.mem.sliceAsBytes(self.ctrl_cnts[0..rows]), self.hs_scratch.data[self.hs_layout.off_sample_cnt..][0 .. rows * 4]);
        }
        pub fn headScreenMeta(self: *const @This(), rows: usize) struct { fb_any: u32, counts: []const u32 } {
            return .{ .fb_any = self.ctrl_fb, .counts = self.ctrl_cnts[0..rows] };
        }
        pub fn queueHeadScreenRow(self: *@This(), row: usize, cnt: usize, _: anytype) !void {
            self.row_queues += 1;
            const off = row * hs.sample_cap * 4;
            @memcpy(std.mem.sliceAsBytes(self.staged_ids[row][0..cnt]), self.hs_scratch.data[self.hs_layout.off_sample_ids + off ..][0 .. cnt * 4]);
            @memcpy(std.mem.sliceAsBytes(self.staged_vals[row][0..cnt]), self.hs_scratch.data[self.hs_layout.off_sample_vals + off ..][0 .. cnt * 4]);
        }
        pub fn headScreenRow(self: *const @This(), row: usize, cnt: usize) struct { ids: []const u32, vals: []const f32 } {
            return .{ .ids = self.staged_ids[row][0..cnt], .vals = self.staged_vals[row][0..cnt] };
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
        scratch: MockScratch,
        stream: struct {
            handle: usize = 0,
            syncs: usize = 0,
            pub fn synchronize(self: *@This()) !void {
                self.syncs += 1;
            }
        } = .{},
        graphs: struct {
            verify_calls: usize = 0,
            pub fn runVerifySingleEx(self: *@This(), _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: u32, _: bool, _: bool, _: anytype, _: anytype) !void {
                self.verify_calls += 1;
            }
        } = .{},
        k: struct {
            pub fn dense(_: *@This(), _: anytype, _: anytype, _: anytype, _: anytype, _: bool, _: anytype) !void {}
        } = .{},
        state: state_mod.State,
        taps: ?struct {
            pub fn recordVerify(_: *@This(), _: u32, _: usize, _: u64, _: u32) void {}
        } = null,
        use_mtp: bool = false,
        slots: [2]helpers.Slot,
        slot_verify_h: MockBuf,
        slot_logits: [8]f32 = @splat(-20.0),
        values: []f32,
        pub fn tapCtx(_: *const @This()) ?u8 {
            return null;
        }
        pub fn logits(self: *@This(), _: u32) []f32 {
            return &self.slot_logits;
        }
    };

    const hl = hs.Layout.compute(8, 4);
    const hs_mem = try t.allocator.alloc(u8, hl.total_bytes);
    defer t.allocator.free(hs_mem);
    @memset(hs_mem, 0);
    const row_ids = [4][2]u32{ .{ 1, 3 }, .{ 5, 2 }, .{ 6, 4 }, .{ 0, 7 } };
    const row_vals = [4][2]f32{ .{ 9.5, 10.0 }, .{ 10.0, 9.2 }, .{ 8.9, 10.5 }, .{ 10.2, 9.8 } };
    for (0..4) |r| {
        const cnt: u32 = 2;
        @memcpy(hs_mem[hl.off_sample_cnt + r * 4 ..][0..4], std.mem.asBytes(&cnt));
        const roff = r * hs.sample_cap * 4;
        @memcpy(hs_mem[hl.off_sample_ids + roff ..][0..8], std.mem.sliceAsBytes(&row_ids[r]));
        @memcpy(hs_mem[hl.off_sample_vals + roff ..][0..8], std.mem.sliceAsBytes(&row_vals[r]));
    }

    var stream_states = [_]state_mod.StreamState{ .{ .pos = 10 }, .{ .pos = 20 } };
    var vals_work: [8]f32 = undefined;
    var empty_mem: [0]u8 = .{};
    const cfg: lanes.Sampling = .{ .seed = 77, .temperature = 0.8, .top_k = 0, .top_p = 1.0, .min_p = 0.05 };
    var s0: lanes.Stream = undefined;
    s0.sampling = cfg;
    var s1: lanes.Stream = undefined;
    s1.sampling = null;

    var m: MockBackend = .{
        .a = t.allocator,
        .scratch = .{
            .hs_layout = hl,
            .hs_scratch = .{ .data = hs_mem },
            .h_final = .{ .data = &empty_mem },
            .logits = .{ .data = &empty_mem },
        },
        .state = .{
            .gpa = t.allocator,
            .d = undefined,
            .c = .{},
            .limits = .{ .slots = 2, .log_rows = 16, .max_ctx = 64 },
            .slab = undefined,
            .gdp = &.{},
            .dsa = &.{},
            .streams = &stream_states,
        },
        .slots = .{
            .{ .start = 10, .first = 0, .verified = 2 },
            .{ .start = 20, .first = 2, .verified = 2 },
        },
        .slot_verify_h = .{ .data = &empty_mem },
        .values = &vals_work,
    };

    const MockWin = struct { stream: *lanes.Stream, masks: []const u32 = &.{}, held: usize = 0, tokens: []const u32 = &.{}, positions: []const u64 };
    const MockOut = struct { sampled: []u32, drafts: []u32 };
    const MockSeg = struct { slot: u32 };
    var out0_s: [2]u32 = .{ 0, 0 };
    var out0_d: [1]u32 = .{0};
    var out1_s: [2]u32 = .{ 0, 0 };
    var out1_d: [1]u32 = .{0};
    const pos0 = [_]u64{ 11, 12 };
    const pos1 = [_]u64{ 21, 22 };
    const windows = [_]MockWin{
        .{ .stream = &s0, .positions = &pos0 },
        .{ .stream = &s1, .positions = &pos1 },
    };
    const outs = [_]MockOut{
        .{ .sampled = &out0_s, .drafts = &out0_d },
        .{ .sampled = &out1_s, .drafts = &out1_d },
    };
    const segs = [_]MockSeg{ .{ .slot = 0 }, .{ .slot = 1 } };

    try t.expect(try hsb.runVerifySample(&m, &windows, &outs, &segs, 4, true, 1));
    try t.expectEqual(@as(usize, 1), m.graphs.verify_calls);
    try t.expectEqual(@as(usize, 2), m.stream.syncs);
    try t.expectEqual(@as(usize, 4), m.scratch.row_queues);
    try t.expectEqual(try hs.sampleFromCompacted(t.allocator, &row_ids[0], &row_vals[0], cfg, 11), out0_s[0]);
    try t.expectEqual(try hs.sampleFromCompacted(t.allocator, &row_ids[1], &row_vals[1], cfg, 12), out0_s[1]);
    try t.expectEqual(@as(u32, 4), out1_s[0]);
    try t.expectEqual(@as(u32, 0), out1_s[1]);
}
