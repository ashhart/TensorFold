//! Host round-trip tests for Flash Next PCKV v1 captureAtMark and applySplice without GPU work.
const std = @import("std");
const mtl = @import("metal");
const fz = @import("replay.zig");
const Engine = @import("engine.zig").Engine;
const splice = @import("precog_splice.zig");
const shape_mod = @import("flashnext_memory").shape;

fn fillPattern(dst: []u8, tag: u32) void {
    for (dst, 0..) |*b, idx| {
        const k: u32 = @truncate(idx);
        const h: u32 = @truncate(idx >> 8);
        b.* = @truncate((tag *% 131 +% k *% 17) ^ (tag >> 3) ^ h);
    }
}

fn allocBuf(dev: mtl.Device, n: usize) !fz.Buf {
    return .{ .b = try dev.buffer(n, fz.opts), .off = 0 };
}

const Fixture = struct {
    run: fz.Run = undefined,
    model: fz.Model = undefined,
    eng: Engine = undefined,

    fn init(self: *Fixture, a: std.mem.Allocator, sh: shape_mod.Shape, has_mtp: bool, cap: usize) !void {
        mtl.allocator = a;
        self.run.shape = sh;
        self.run.has_mtp = has_mtp;
        self.run.arena = a;
        self.run.device = .{};
        self.run.tp = null;
        self.run.gpu_round = false;
        self.run.gsel = null;

        const kv_bytes = sh.kv_heads * cap * sh.head_dim * 2;
        const raw_bytes = cap * sh.index_kv_heads * sh.index_dim * 2;
        const cs_row = sh.csRowBytes();
        const so_row = sh.soRowBytes();
        const cin_bytes = (fz.PLE_TAIL + fz.MAXR) * sh.wide() * 2;

        self.model.r = &self.run;
        self.model.cap = cap;
        self.model.has_mtp = has_mtp;
        self.model.pos = 0;
        self.model.state = 0;
        self.model.state_row = 0;
        self.model.marks = null;
        self.model.horizon = null; // reset reads it; undefined here would be a stray pointer
        self.model.ple.eos = 7;
        self.model.ple.hist = .{ 7, 7 };
        self.model.ple.cin = try allocBuf(self.run.device, cin_bytes);

        for (0..sh.layers) |i| {
            const L = &self.model.layers[i];
            L.linear = sh.isLinearLayer(i);
            L.pooled_n = 0;
            if (L.linear) {
                L.cs[0] = try allocBuf(self.run.device, 2 * cs_row);
                L.cs[1] = try allocBuf(self.run.device, 2 * cs_row);
                L.so[0] = try allocBuf(self.run.device, 2 * so_row);
                L.so[1] = try allocBuf(self.run.device, 2 * so_row);
            } else {
                L.keys = try allocBuf(self.run.device, kv_bytes);
                L.vals = try allocBuf(self.run.device, kv_bytes);
                L.raw = try allocBuf(self.run.device, raw_bytes);
            }
        }
        if (has_mtp) {
            self.model.mtp.keys = try allocBuf(self.run.device, kv_bytes);
            self.model.mtp.vals = try allocBuf(self.run.device, kv_bytes);
            self.model.mtp.raw = try allocBuf(self.run.device, raw_bytes);
            self.model.mtp.pooled_n = 0;
        }

        self.eng.r = &self.run;
        self.eng.m = &self.model;
        self.eng.passed = null;
        self.eng.host = undefined;
        self.eng.cins[0] = self.model.ple.cin;
    }

    fn poisonAll(self: *Fixture, sh: shape_mod.Shape, val: u8) void {
        const m = &self.model;
        for (m.activeLayers()) |*L| {
            if (L.linear) {
                @memset(L.cs[0].b.data, val);
                @memset(L.cs[1].b.data, val);
                @memset(L.so[0].b.data, val);
                @memset(L.so[1].b.data, val);
            } else {
                @memset(L.keys.b.data, val);
                @memset(L.vals.b.data, val);
                @memset(L.raw.b.data, val);
                L.pooled_n = 7;
            }
        }
        if (m.has_mtp) {
            @memset(m.mtp.keys.b.data, val);
            @memset(m.mtp.vals.b.data, val);
            @memset(m.mtp.raw.b.data, val);
            m.mtp.pooled_n = 5;
        }
        @memset(m.ple.cin.b.data, val);
        _ = sh;
    }
};

fn runRoundTrip(sh: shape_mod.Shape, has_mtp: bool, begin: usize, cnt: usize, name: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    const cap: usize = 64;
    const end_pos = begin + cnt;
    const key_row = sh.head_dim * 2;
    const raw_row = sh.index_kv_heads * sh.index_dim * 2;
    const cs_row = sh.csRowBytes();
    const so_row = sh.soRowBytes();
    const tail_bytes = fz.PLE_TAIL * sh.wide() * 2;

    var fx: Fixture = .{};
    try fx.init(a, sh, has_mtp, cap);
    const m = &fx.model;

    // Capture from non-zero state/row to verify cs/so addressing against cs[0]/so[0] restore.
    m.pos = end_pos;
    m.state = 1;
    m.state_row = 1;
    for (m.activeLayers(), 0..) |*L, i| {
        const base: u32 = @intCast((i + 1) * 16);
        if (L.linear) {
            fillPattern(L.cs[1].b.data[cs_row .. 2 * cs_row], base + 4);
            fillPattern(L.so[1].b.data[so_row .. 2 * so_row], base + 5);
        } else {
            fillPattern(L.keys.b.data, base + 1);
            fillPattern(L.vals.b.data, base + 2);
            fillPattern(L.raw.b.data, base + 3);
        }
    }
    if (has_mtp) {
        fillPattern(m.mtp.keys.b.data, 901);
        fillPattern(m.mtp.vals.b.data, 902);
        fillPattern(m.mtp.raw.b.data, 903);
    }
    fillPattern(m.ple.cin.b.data[0..tail_bytes], 950);

    try splice.captureAtMark(&fx.eng, dir, name, begin, cnt, null);

    // Poison live buffers and metadata before splicing back (keep [0..begin) sentinel when begin > 0).
    m.reset();
    fx.poisonAll(sh, 0xA5);
    m.pos = begin;
    m.state = 1;
    m.state_row = 1;
    m.ple.hist = .{ 999, 999 };

    var prompt: [32]u32 = undefined;
    for (&prompt, 0..) |*tok, idx| tok.* = @intCast(100 + idx);

    const end = try splice.applySplice(&fx.eng, &prompt, dir, name, begin);
    try std.testing.expectEqual(end_pos, end);
    try std.testing.expectEqual(end_pos, m.pos);
    try std.testing.expectEqual(@as(usize, 0), m.state);
    try std.testing.expectEqual(@as(usize, 0), m.state_row);
    try std.testing.expectEqual([2]i64{ prompt[end_pos - 2], prompt[end_pos - 1] }, m.ple.hist);

    const exp_kv = try a.alloc(u8, sh.kv_heads * cap * key_row);
    const exp_raw = try a.alloc(u8, cap * raw_row);
    const exp_cs = try a.alloc(u8, cs_row);
    const exp_so = try a.alloc(u8, so_row);
    const exp_tail = try a.alloc(u8, tail_bytes);
    const prefix_kv = try a.alloc(u8, begin * key_row);
    @memset(prefix_kv, 0xA5);
    const prefix_raw = try a.alloc(u8, begin * raw_row);
    @memset(prefix_raw, 0xA5);

    for (m.activeLayers(), 0..) |*L, i| {
        const base: u32 = @intCast((i + 1) * 16);
        if (L.linear) {
            fillPattern(exp_cs, base + 4);
            fillPattern(exp_so, base + 5);
            try std.testing.expectEqualSlices(u8, exp_cs, L.cs[0].b.data[0..cs_row]);
            try std.testing.expectEqualSlices(u8, exp_so, L.so[0].b.data[0..so_row]);
        } else {
            try std.testing.expectEqual(@as(usize, 0), L.pooled_n);
            fillPattern(exp_kv, base + 1);
            for (0..sh.kv_heads) |hd| {
                const hd_off = hd * cap * key_row;
                const off = hd_off + begin * key_row;
                if (begin > 0) try std.testing.expectEqualSlices(u8, prefix_kv, L.keys.b.data[hd_off..off]);
                try std.testing.expectEqualSlices(
                    u8,
                    exp_kv[off .. off + cnt * key_row],
                    L.keys.b.data[off .. off + cnt * key_row],
                );
            }
            fillPattern(exp_kv, base + 2);
            for (0..sh.kv_heads) |hd| {
                const hd_off = hd * cap * key_row;
                const off = hd_off + begin * key_row;
                if (begin > 0) try std.testing.expectEqualSlices(u8, prefix_kv, L.vals.b.data[hd_off..off]);
                try std.testing.expectEqualSlices(
                    u8,
                    exp_kv[off .. off + cnt * key_row],
                    L.vals.b.data[off .. off + cnt * key_row],
                );
            }
            fillPattern(exp_raw, base + 3);
            const roff = begin * raw_row;
            if (begin > 0) try std.testing.expectEqualSlices(u8, prefix_raw, L.raw.b.data[0..roff]);
            try std.testing.expectEqualSlices(
                u8,
                exp_raw[roff .. roff + cnt * raw_row],
                L.raw.b.data[roff .. roff + cnt * raw_row],
            );
        }
    }
    if (has_mtp) {
        try std.testing.expectEqual(@as(usize, 0), m.mtp.pooled_n);
        fillPattern(exp_kv, 901);
        for (0..sh.kv_heads) |hd| {
            const hd_off = hd * cap * key_row;
            const off = hd_off + begin * key_row;
            if (begin > 0) try std.testing.expectEqualSlices(u8, prefix_kv, m.mtp.keys.b.data[hd_off..off]);
            try std.testing.expectEqualSlices(
                u8,
                exp_kv[off .. off + cnt * key_row],
                m.mtp.keys.b.data[off .. off + cnt * key_row],
            );
        }
        fillPattern(exp_kv, 902);
        for (0..sh.kv_heads) |hd| {
            const hd_off = hd * cap * key_row;
            const off = hd_off + begin * key_row;
            if (begin > 0) try std.testing.expectEqualSlices(u8, prefix_kv, m.mtp.vals.b.data[hd_off..off]);
            try std.testing.expectEqualSlices(
                u8,
                exp_kv[off .. off + cnt * key_row],
                m.mtp.vals.b.data[off .. off + cnt * key_row],
            );
        }
        fillPattern(exp_raw, 903);
        const roff = begin * raw_row;
        if (begin > 0) try std.testing.expectEqualSlices(u8, prefix_raw, m.mtp.raw.b.data[0..roff]);
        try std.testing.expectEqualSlices(
            u8,
            exp_raw[roff .. roff + cnt * raw_row],
            m.mtp.raw.b.data[roff .. roff + cnt * raw_row],
        );
    }
    fillPattern(exp_tail, 950);
    try std.testing.expectEqualSlices(u8, exp_tail, m.ple.cin.b.data[0..tail_bytes]);
}

test "precog_splice: captureAtMark and applySplice round-trip exact buffers for 125B and 35B" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    try runRoundTrip(shape_mod.flashnext_125b, true, 0, 16, "rt_125b.pckv");
    try runRoundTrip(shape_mod.flashnext_125b, true, 8, 16, "rt_125b_off.pckv");
    try runRoundTrip(shape_mod.qwen4_35b, false, 0, 16, "rt_35b.pckv");
}

test "precog_splice: applySplice rejects truncated file before mutating state and refuses TP" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &dir_buf);
    const dir = dir_buf[0..dir_len];

    const sh = shape_mod.qwen4_35b;
    var fx: Fixture = .{};
    try fx.init(arena.allocator(), sh, false, 64);
    fx.model.pos = 16;
    try splice.captureAtMark(&fx.eng, dir, "trunc.pckv", 0, 16, null);

    // Truncate by 1 byte so size check must fail before any Metal buffer is mutated.
    const f = try tmp.dir.openFile(std.testing.io, "trunc.pckv", .{ .mode = .read_write });
    const full_size = try f.length(std.testing.io);
    try f.setLength(std.testing.io, full_size - 1);
    f.close(std.testing.io);

    fx.poisonAll(sh, 0xA5);
    fx.model.pos = 12;
    const prompt: [32]u32 = @splat(1);
    const trunc_res = splice.applySplice(&fx.eng, &prompt, dir, "trunc.pckv", 0);
    try std.testing.expectError(error.PrecogSizeMismatch, trunc_res);
    try std.testing.expectEqual(@as(usize, 12), fx.model.pos);
    try std.testing.expectEqual(@as(u8, 0xA5), fx.model.ple.cin.b.data[0]);
    try std.testing.expectEqual(@as(u8, 0xA5), fx.model.layers[0].cs[0].b.data[0]);

    // Both captureAtMark and applySplice refuse tensor-parallel runs.
    const Tp = @typeInfo(@typeInfo(@TypeOf(fx.run.tp)).optional.child).pointer.child;
    var dummy_tp: Tp = undefined;
    fx.run.tp = &dummy_tp;
    const tp_cap = splice.captureAtMark(&fx.eng, dir, "tp.pckv", 0, 16, null);
    try std.testing.expectError(error.PrecogUnsupportedTP, tp_cap);
    const tp_sp = splice.applySplice(&fx.eng, &prompt, dir, "trunc.pckv", 0);
    try std.testing.expectError(error.PrecogUnsupportedTP, tp_sp);
}
