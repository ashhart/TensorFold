//! KDA's FITQ 2.0 projection cuts and their direct dispatch, on every rank and at both row counts.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const load = @import("cuda_kda_load.zig");
const block = @import("cuda_kda_block.zig");
const fitq = @import("cuda_fitq_load.zig");
const mul1 = @import("cuda_mul1.zig");
const Mock = @import("cuda_exl3_test.zig").Mock;
const shard = @import("cuda_shard.zig");
const Config = @import("config.zig").Config;
const codes = core.fitq.v2.codes;
const testing = std.testing;
const Tensor = core.checkpoint.Tensor;

const Folder = struct {
    records: std.ArrayList(fitq.Record) = .empty,
    signs: []const u8 = &.{},

    pub fn record(f: *const Folder, name: []const u8) !*const fitq.Record {
        for (f.records.items) |*r| if (std.mem.eql(u8, r.name, name)) return r;
        return error.MissingTensor;
    }

    pub fn inputSigns(f: *Folder, _: *const fitq.Record, k: usize) ![]const u8 {
        return f.signs[0 .. k / 8];
    }

    fn add(f: *Folder, m: *Mock, name: []const u8, k: usize, n: usize, seed: u64) !void {
        const a = m.arena.allocator();
        var random: std.Random.DefaultPrng = .init(seed);
        const words = codes.Code.fq4.spec().W;
        const bytes = try a.alloc(u8, k / 16 * (n / 16) * @as(usize, words) * 4);
        random.random().bytes(bytes);
        const full = try std.fmt.allocPrint(a, "{s}.weight", .{name});
        try m.add(try std.fmt.allocPrint(a, "{s}.streams", .{full}), .u32, &.{ k / 16, n / 16, words }, bytes);
        const out_signs = try a.alloc(u8, n / 8);
        random.random().bytes(out_signs);
        try m.add(try std.fmt.allocPrint(a, "{s}.out_signs", .{full}), .u32, &.{n / 32}, out_signs);
        const rows = try a.alloc(f32, n);
        for (rows, 0..) |*v, i| v.* = 0.25 + @as(f32, @floatFromInt(i % 7));
        try m.add(try std.fmt.allocPrint(a, "{s}.s_row", .{full}), .f32, &.{n}, std.mem.sliceAsBytes(rows));
        var r: fitq.Record = .{ .name = full, .kind = .@"packed", .layer = 0, .role = "linear_attn", .rank = 2, .shape = @splat(0) };
        r.code2 = .fq4;
        r.rot_in = 128;
        r.rot_out = 128;
        r.sign_in = "L0.in.q";
        r.shape[0] = n;
        r.shape[1] = k;
        r.unit = codes.Code.fq4.spec().unit64();
        try f.records.append(a, r);
    }
};

const Held = struct { config: Config, share: shard.Share };

const Reserve = struct {
    pub fn reserve(_: *Reserve, _: cuda.Stream, _: cuda.exl3.Weight) !void {}
};

var noop_reserve: Reserve = .{};

const Tools = struct {
    lane: *cuda.qmmf.Lane = undefined,
    mul1: ?*Reserve = &noop_reserve,
};

const Loader = struct {
    m: *Mock,
    w: Held,
    fitq: ?*Folder,
    gpa: std.mem.Allocator,
    host: *std.ArrayList(u8),
    ck: *core.Checkpoint = undefined,
    tools: Tools = .{},
    stream: cuda.Stream = undefined,
    prefix: []const u8 = "",
    last: []const u8 = "",
    asked: std.ArrayList([]const u8) = .empty,

    fn init(m: *Mock, f: *Folder, c: Config, share: shard.Share) Loader {
        return .{ .m = m, .w = .{ .config = c, .share = share }, .fitq = f, .gpa = m.gpa, .host = &m.host };
    }

    pub fn get(l: *Loader, comptime fmt: []const u8, args: anytype) !Tensor {
        l.last = try std.fmt.bufPrint(&l.m.name_buf, fmt, args);
        try l.asked.append(l.m.arena.allocator(), try l.m.arena.allocator().dupe(u8, l.last));
        return l.m.get(fmt, args);
    }

    pub fn has(l: *Loader, comptime fmt: []const u8, args: anytype) !bool {
        l.last = try std.fmt.bufPrint(&l.m.name_buf, fmt, args);
        try l.asked.append(l.m.arena.allocator(), try l.m.arena.allocator().dupe(u8, l.last));
        return l.m.has(fmt, args);
    }

    pub fn put(l: *Loader, comptime fmt: []const u8, args: anytype) !u64 {
        return l.m.put(fmt, args);
    }

    pub fn format(l: *Loader, comptime fmt: []const u8, args: anytype, want: @import("cuda_formats.zig").Format) !void {
        _ = l;
        _ = fmt;
        _ = args;
        _ = want;
        return error.UnexpectedTensor;
    }

    pub fn formatOne(l: *Loader, _: *core.Checkpoint, _: []const u8, _: []const @import("cuda_formats.zig").Format) !@import("cuda_formats.zig").Format {
        _ = l;
        return error.UnexpectedTensor;
    }

    fn add(l: *Loader, t: Tensor, lo: usize, hi: usize, to: core.checkpoint.DType) !void {
        if (t.dtype == to) {
            const size = t.bytes.len / t.numel();
            return l.host.appendSlice(l.gpa, t.bytes[lo * size .. hi * size]);
        }
        if (t.dtype != .bf16 or to != .f32) return error.UnexpectedTensor;
        for (lo..hi) |i| {
            const v: f32 = @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16);
            try l.host.appendSlice(l.gpa, std.mem.asBytes(&v));
        }
    }

    pub fn rows(l: *Loader, t: Tensor, lo: usize, hi: usize, total: usize, to: core.checkpoint.DType) !void {
        const per = t.numel() / total;
        if (per * total != t.numel()) return error.UnexpectedTensor;
        try l.add(t, lo * per, hi * per, to);
    }

    pub fn cols(l: *Loader, t: Tensor, lo: usize, hi: usize, to: core.checkpoint.DType) !void {
        if (t.rank != 2) return error.UnexpectedTensor;
        const k = t.dim(1);
        for (0..t.dim(0)) |r| try l.add(t, r * k + lo, r * k + hi, to);
    }

    pub fn whole(l: *Loader, t: Tensor, to: core.checkpoint.DType) !void {
        try l.add(t, 0, t.numel(), to);
    }
};

fn wasAsked(l: *const Loader, name: []const u8) bool {
    for (l.asked.items) |item| if (std.mem.eql(u8, item, name)) return true;
    return false;
}

fn exact(m: *Mock, name: []const u8, shape: []const usize, seed: u16) !void {
    var count: usize = 1;
    for (shape) |d| count *= d;
    const words = try m.arena.allocator().alloc(u16, count);
    for (words, 0..) |*v, i| v.* = seed + @as(u16, @intCast(i));
    try m.add(name, .bf16, shape, std.mem.sliceAsBytes(words));
}

fn synth(m: *Mock, f: *Folder, hidden: usize, heads: usize) !void {
    f.signs = try m.arena.allocator().alloc(u8, hidden / 8);
    @memset(@constCast(f.signs), 0x96);
    const all = heads * 128;
    for ([_][]const u8{ "q_proj", "k_proj", "v_proj" }, 1..) |name, seed| {
        const full = try std.fmt.allocPrint(m.arena.allocator(), "layers.0.self_attn.{s}", .{name});
        try f.add(m, full, hidden, all, seed);
    }
    try f.add(m, "layers.0.self_attn.o_proj", all, hidden, 4);
    try exact(m, "layers.0.self_attn.q_conv1d.weight", &.{ all, 1, 4 }, 100);
    try exact(m, "layers.0.self_attn.k_conv1d.weight", &.{ all, 1, 4 }, 200);
    try exact(m, "layers.0.self_attn.v_conv1d.weight", &.{ all, 1, 4 }, 300);
    try exact(m, "layers.0.self_attn.f_a_proj.weight", &.{ 128, hidden }, 400);
    try exact(m, "layers.0.self_attn.g_a_proj.weight", &.{ 128, hidden }, 500);
    try exact(m, "layers.0.self_attn.f_b_proj.weight", &.{ all, 128 }, 600);
    try exact(m, "layers.0.self_attn.g_b_proj.weight", &.{ all, 128 }, 700);
    try exact(m, "layers.0.self_attn.b_proj.weight", &.{ heads, hidden }, 800);
    try exact(m, "layers.0.self_attn.A_log", &.{heads}, 900);
    try exact(m, "layers.0.self_attn.dt_bias", &.{all}, 1000);
    try exact(m, "layers.0.self_attn.o_norm.weight", &.{128}, 1100);
}

fn uploaded(m: *const Mock, at: u64) ![]const u8 {
    for (m.puts.items) |p| if (at >= p.ptr and at < p.ptr + @max(p.bytes.len, 1)) return p.bytes[at - p.ptr ..];
    return error.MissingUpload;
}

fn appendRows(out: *std.ArrayList(u8), a: std.mem.Allocator, m: *const Mock, name: []const u8, lo: usize, hi: usize, total: usize, to: core.checkpoint.DType) !void {
    const t = m.tensors.get(name).?;
    const per = t.numel() / total;
    if (t.dtype == to) {
        const size = t.bytes.len / t.numel();
        return out.appendSlice(a, t.bytes[lo * per * size .. hi * per * size]);
    }
    if (t.dtype != .bf16 or to != .f32) return error.UnexpectedTensor;
    for (lo * per..hi * per) |i| {
        const v: f32 = @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16);
        try out.appendSlice(a, std.mem.asBytes(&v));
    }
}

fn expectCut(m: *const Mock, f: *const Folder, name: []const u8, w: cuda.exl3.Weight, k: usize, n: usize, ks: shard.Span, ns: shard.Span) !void {
    const a = @constCast(m).arena.allocator();
    try testing.expect(ks.hi <= k and ns.hi <= n);
    try testing.expectEqual(@as(u32, @intCast(ks.len())), w.k);
    try testing.expectEqual(@as(u32, @intCast(ns.len())), w.n);
    const full = try std.fmt.allocPrint(a, "{s}.weight", .{name});
    const streams = m.tensors.get(try std.fmt.allocPrint(a, "{s}.streams", .{full})).?.bytes;
    const words = cuda.exl3.tileWords(w.halves);
    const out = try a.alloc(u32, ks.len() / 16 * (ns.len() / 16) * words);
    const input = std.mem.bytesAsSlice(u32, streams);
    var at: usize = 0;
    for (ks.lo / 16..ks.hi / 16) |kt| for (ns.lo / 16..ns.hi / 16) |nt| {
        const from = kt * (n / 16 * words) + nt * words;
        cuda.exl3.fitq2_tiles.pairWords(w.halves, out[at..][0..words], input[from..][0..words]);
        at += words;
    };
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(out), try uploaded(m, w.trellis));
    var signs: std.ArrayList(u8) = .empty;
    for (ks.lo..ks.hi) |i| {
        const v: f16 = if (codes.signBit(f.signs, i) == 1) -1 else 1;
        try signs.appendSlice(a, std.mem.asBytes(&v));
    }
    try testing.expectEqualSlices(u8, signs.items, try uploaded(m, w.suh));
    const rows = m.tensors.get(try std.fmt.allocPrint(a, "{s}.s_row", .{full})).?.bytes;
    const out_signs = m.tensors.get(try std.fmt.allocPrint(a, "{s}.out_signs", .{full})).?.bytes;
    var scales: std.ArrayList(u8) = .empty;
    for (ns.lo..ns.hi) |i| {
        var v: f32 = @bitCast(std.mem.readInt(u32, rows[4 * i ..][0..4], .little));
        if (codes.signBit(out_signs, i) == 1) v = -v;
        try scales.appendSlice(a, std.mem.asBytes(&v));
    }
    try testing.expectEqualSlices(u8, scales.items, try uploaded(m, w.svh));
}

test "GLM FITQ: KDA loads separate q/k/v and o cuts on every rank" {
    for ([_]usize{ 1, 2 }) |world| for (0..world) |rank| {
        var m = Mock.init(testing.allocator);
        defer m.deinit();
        var f: Folder = .{};
        const hidden = 256;
        const heads = 2;
        const all = heads * 128;
        const c: Config = .{ .hidden = hidden, .kda_heads = heads, .exl3_mul1 = true, .fitq = true };
        try synth(&m, &f, hidden, heads);
        const share = try shard.Share.of(&c, rank, world);
        var l = Loader.init(&m, &f, c, share);
        const layer = try load.kda(&l, 0);
        const sp = switch (layer.proj) {
            .exl3_split3 => |sp| sp,
            else => return error.ExpectedSplit3,
        };
        const hr: shard.Span = .{ .lo = share.kda.lo * 128, .hi = share.kda.hi * 128 };
        const whole: shard.Span = .{ .lo = 0, .hi = hidden };
        for ([_][]const u8{ "q_proj", "k_proj", "v_proj" }, [_]cuda.exl3.Weight{ sp.q, sp.k, sp.v }) |name, w| {
            const full = try std.fmt.allocPrint(m.arena.allocator(), "layers.0.self_attn.{s}", .{name});
            try expectCut(&m, &f, full, w, hidden, all, whole, hr);
        }
        try testing.expect(sp.q.trellis != sp.k.trellis and sp.k.trellis != sp.v.trellis and sp.q.trellis != sp.v.trellis);
        try expectCut(&m, &f, "layers.0.self_attn.o_proj", layer.o.exl3, all, hidden, hr, whole);
        var expected: std.ArrayList(u8) = .empty;
        const a = m.arena.allocator();
        try appendRows(&expected, a, &m, "layers.0.self_attn.f_a_proj.weight", 0, 128, 128, .bf16);
        try appendRows(&expected, a, &m, "layers.0.self_attn.g_a_proj.weight", 0, 128, 128, .bf16);
        try appendRows(&expected, a, &m, "layers.0.self_attn.b_proj.weight", share.kda.lo, share.kda.hi, heads, .bf16);
        try testing.expectEqualSlices(u8, expected.items, try uploaded(&m, sp.rest));
        expected.clearRetainingCapacity();
        for ([_][]const u8{ "q_conv1d", "k_conv1d", "v_conv1d" }) |name| {
            const full = try std.fmt.allocPrint(a, "layers.0.self_attn.{s}.weight", .{name});
            try appendRows(&expected, a, &m, full, hr.lo, hr.hi, all, .f32);
        }
        try testing.expectEqualSlices(u8, expected.items, try uploaded(&m, layer.conv_w));
        try testing.expect(wasAsked(&l, "layers.0.self_attn.q_proj.weight.streams"));
        try testing.expect(wasAsked(&l, "layers.0.self_attn.q_conv1d.weight"));
        for (l.asked.items) |name| {
            try testing.expect(std.mem.indexOf(u8, name, "qkv_proj") == null);
            try testing.expect(!std.mem.eql(u8, name, "layers.0.self_attn.conv1d.weight"));
        }
    };
}

const Capture = struct {
    const Call = struct {
        id: usize,
        weight: u64 = 0,
        out: u64 = 0,
        dest: u64 = 0,
        rows: usize = 0,
        stride: usize = 0,
        n: usize = 0,
        k: usize = 0,
    };

    var calls: [64]Call = undefined;
    var count: usize = 0;
    var copies: [8]cuda.abi.Memcpy2D = undefined;
    var copy_count: usize = 0;

    fn arg(args: ?[*]?*anyopaque, index: usize) u64 {
        const p: [*]const u8 = @ptrCast(args.?[index].?);
        return std.mem.readInt(u64, p[0..8], .little);
    }

    fn int(args: ?[*]?*anyopaque, index: usize) usize {
        const p: [*]const u8 = @ptrCast(args.?[index].?);
        return @intCast(std.mem.readInt(i32, p[0..4], .little));
    }

    fn launch(f: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const id = @intFromPtr(f);
        if (id == 2) {
            calls[count] = .{ .id = id, .weight = arg(args, 1), .out = arg(args, 6), .dest = arg(args, 6), .rows = int(args, 12), .n = int(args, 10), .k = int(args, 13) };
            count += 1;
        } else if (id == 20) {
            calls[count] = .{ .id = id, .weight = arg(args, 1), .out = arg(args, 2), .dest = arg(args, 3), .rows = @intCast(arg(args, 4)), .stride = @intCast(arg(args, 5)), .n = @intCast(arg(args, 6)), .k = @intCast(arg(args, 7)) };
            count += 1;
        } else if (id == 30) {
            calls[count] = .{ .id = id, .out = arg(args, 0), .dest = arg(args, 2), .rows = int(args, 4), .stride = @intCast(arg(args, 3) / 2), .n = @intCast(arg(args, 1) / 2) };
            count += 1;
        }
        return cuda.abi.success;
    }

    fn copy(p: *const cuda.abi.Memcpy2D, _: cuda.abi.Stream) callconv(.c) c_int {
        copies[copy_count] = p.*;
        copy_count += 1;
        return 0;
    }
};

fn function(d: *const cuda.Driver, id: usize) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(id) };
}

fn weight(handle: u64, k: usize, n: usize) cuda.exl3.Weight {
    const st = cuda.exl3.strides(k, n, 8, false);
    return .{ .trellis = handle, .suh = handle + 1, .svh = handle + 2, .k = @intCast(k), .n = @intCast(n), .halves = 8, .codebook = .mul1, .stride_k = st.k, .stride_nb = st.nb };
}

fn runtime(d: *cuda.Driver) mul1.Runtime {
    var r: mul1.Runtime = .{ .dense = .{ .d = d, .lin = undefined }, .owns_module = false };
    r.dense.lin.pdl = false;
    r.dense.lin.midm = false;
    r.dense.lin.use_wc = false;
    r.dense.lin.rot_in = function(d, 1);
    for (&r.dense.lin.fns) |*f| f.* = function(d, 2);
    const len = 1 << 30;
    r.input = .{ .d = d, .ptr = 0x10000000, .len = len, .borrowed = true };
    r.output = .{ .d = d, .ptr = 0x20000000, .len = len, .borrowed = true };
    r.dense.xh = .{ .d = d, .ptr = 0x30000000, .len = len, .borrowed = true };
    r.dense.z = .{ .d = d, .ptr = 0x40000000, .len = len, .borrowed = true };
    r.dense.counters = .{ .d = d, .ptr = 0x50000000, .len = len, .borrowed = true };
    return r;
}

test "GLM FITQ: KDA dispatch runs q/k/v directly into the stack before the staged bf16 rest" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Capture.launch;
    d.api.cuLaunchKernelEx = @import("cuda_pdl.zig").forwardEx(Capture.launch);
    d.api.cuMemcpy2DAsync_v2 = Capture.copy;
    const stream: cuda.Stream = .{ .d = &d, .handle = null };
    var r = runtime(&d);
    var raw: @import("cuda_glue.zig").Kernels = undefined;
    raw.bmm_decode = function(&d, 20);
    raw.bmm_rows = function(&d, 20);
    raw.bmm_tile = function(&d, 20);
    raw.bmm_tile1 = function(&d, 20);
    raw.slice_sum = function(&d, 21);
    inline for (.{ "bmm_d32s1", "bmm_d32s2", "bmm_d32s3", "bmm_d64s2" }) |name| @field(raw, name) = function(&d, 20);
    const c: Config = .{ .hidden = 256, .kda_heads = 2, .exl3_mul1 = true, .fitq = true };
    for ([_]usize{ 1, 2 }) |world| for (0..world) |rank| for ([_]usize{ 1, 2 }) |rows| {
        const share = try shard.Share.of(&c, rank, world);
        const n = share.kda.len() * 128;
        const ws = [_]cuda.exl3.Weight{ weight(0x101, c.hidden, n), weight(0x201, c.hidden, n), weight(0x301, c.hidden, n) };
        const rest = 0x401;
        const l: block.Layer = .{ .proj = .{ .exl3_split3 = .{ .q = ws[0], .k = ws[1], .v = ws[2], .rest = rest } }, .fb = 0x501, .gb = 0x601, .o = .{ .bf16 = 0x701 }, .conv_w = 0, .a_log = 0, .dt_bias = 0, .norm_w = 0, .eps = c.eps, .lower = c.lower_bound, .heads = share.kda.len(), .dims = c.hidden };
        const s: block.Scratch = .{ .p = 0x100000000, .ka = 0x110000000, .kg = 0x120000000, .mm_part = 0x130000000, .tmp = 0x140000000, .saves = undefined, .wide = undefined };
        Capture.count = 0;
        Capture.copy_count = 0;
        try block.project(.{ .glue = &raw, .mul1 = &r, .copy_rows = function(&d, 30) }, stream, l, s, 0x150000000, c.hidden, rows);
        const w = l.matWidth();
        const fa = 3 * n;
        try testing.expectEqual(@as(usize, 3), Capture.copy_count);
        for (Capture.copies[0..3], ws, 0..) |p, expected, i| {
            try testing.expectEqual(s.p + i * n * 2, p.dst);
            try testing.expectEqual(w * 2, p.dst_pitch);
            try testing.expectEqual(n * 2, p.width);
            try testing.expectEqual(rows, p.height);
            try testing.expectEqual(expected.n * 2, p.src_pitch);
        }
        var linear: usize = 0;
        var rests: usize = 0;
        var staged: usize = 0;
        for (Capture.calls[0..Capture.count]) |call| {
            if (call.id == 2) {
                try testing.expectEqual(ws[linear].trellis, call.weight);
                try testing.expectEqual(rows, call.rows);
                try testing.expectEqual(n, call.n);
                try testing.expectEqual(c.hidden, call.k);
                linear += 1;
            } else if (call.id == 20 and call.weight == rest) {
                try testing.expectEqual(@as(usize, 3), linear);
                try testing.expectEqual(w - fa, call.n);
                try testing.expectEqual(c.hidden, call.k);
                try testing.expectEqual(rows, call.rows);
                try testing.expectEqual(if (rows == 1) s.p + fa * 2 else s.tmp, call.dest);
                rests += 1;
            } else if (call.id == 30) {
                try testing.expectEqual(@as(usize, 3), linear);
                try testing.expectEqual(@as(usize, 1), rests);
                try testing.expectEqual(s.tmp, call.out);
                try testing.expectEqual(s.p + fa * 2, call.dest);
                try testing.expectEqual(w - fa, call.n);
                try testing.expectEqual(w, call.stride);
                try testing.expectEqual(rows, call.rows);
                staged += 1;
            }
        }
        try testing.expectEqual(@as(usize, 3), linear);
        try testing.expectEqual(@as(usize, 1), rests);
        try testing.expectEqual(@as(usize, if (rows == 1) 0 else 1), staged);
    };
}

test "GLM FITQ: the kv_b absorb decodes a packed record's head windows to the original basis" {
    var m = Mock.init(testing.allocator);
    defer m.deinit();
    var f: Folder = .{};
    const d = 32; // the record's K, a multiple of the 16-wide tiles and of rot 16
    const heads = 2;
    const per = 32; // a head's rows, a multiple of rot 16
    const qk = 16; // a head's key rows inside `per`
    const all = heads * per;
    const name = "layers.3.self_attn.kv_b_proj.weight";
    f.signs = try m.arena.allocator().alloc(u8, d / 8);
    @memset(@constCast(f.signs), 0x96);
    try f.add(&m, "layers.3.self_attn.kv_b_proj", d, all, 7);
    const stored = @constCast(try f.record(name));
    stored.rot_in = 16;
    stored.rot_out = 16;
    const c: Config = .{ .hidden = 64, .kda_heads = heads, .exl3_mul1 = true, .fitq = true };
    var l = Loader.init(&m, &f, c, try shard.Share.of(&c, 0, 1));
    l.fitq = &f;
    const fitq_load = @import("cuda_fitq_load.zig");
    const dec = core.fitq.decode;
    // two head windows staged in order: head 0's keys, then its values
    try fitq_load.absorbRows(&l, &f, name, 0, qk);
    try fitq_load.absorbRows(&l, &f, name, qk, per);
    var expected: std.ArrayList(u8) = .empty;
    const a = m.arena.allocator();
    for ([_][2]usize{ .{ 0, qk }, .{ qk, per } }) |window| {
        var rr = (try f.record(name)).*;
        rr.parts.streams = m.tensors.get(try std.fmt.allocPrint(a, "{s}.streams", .{name})).?.bytes;
        rr.parts.s_row = m.tensors.get(try std.fmt.allocPrint(a, "{s}.s_row", .{name})).?.bytes;
        rr.parts.out_signs = m.tensors.get(try std.fmt.allocPrint(a, "{s}.out_signs", .{name})).?.bytes;
        const n = window[1] - window[0];
        const q = try a.alloc(u8, n * d);
        const wt = try a.alloc(f32, n * d);
        dec.rows(&rr, window[0], window[1], q, wt);
        const out = try a.alloc(f32, n * d);
        const scratch = try a.alloc(f64, n * d);
        dec.original(&rr, f.signs[0 .. d / 8], window[0], window[1], wt, out, scratch);
        for (out) |v| try expected.appendSlice(a, std.mem.asBytes(&core.bf16_round.bits(v)));
    }
    try testing.expectEqualSlices(u8, expected.items, m.host.items);
    try testing.expect(!wasAsked(&l, name)); // the plain tensor is never looked up, only its parts
}
