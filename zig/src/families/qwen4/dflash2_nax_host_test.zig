//! Host contract tests for DFlash2 OTF-Q8 / NAX Q6 ops integration, fallback, rollback, and quantization math.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const op = @import("qwen27_dflash").operators;
const execution = @import("qwen27_dflash").execution;
const fixtures = @import("qwen27_dflash").fixtures;
const lt = @import("dflash2_lanes_test.zig");
const ops_ = @import("dflash2_ops.zig");
const hk = @import("dflash2_host_kernels.zig");
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const E = @import("engine.zig").Engine(n.G);
const Scratch = @import("arena.zig").Arena(n.B);
const T = Scratch.Tensor;

/// Mock Metal 4 quant kernel over the numeric host backend to verify dflash2_ops routing, rollback, and parity.
const MockQuantKernels = struct {
    const Self = @This();
    pub const Attend_ = hk.Attend(T, n.B.Buffer);
    const Mat = struct { bytes: []u8, n: u32, k: u32 };
    base: hk.Kernels(n.B),
    active: bool = true,
    allow_head: bool = true,
    fail_quant_at: ?usize = null,
    quant_calls: usize = 0,
    quant_begins: usize = 0,
    quant_finishes: usize = 0,
    quant_aborts: usize = 0,
    quant_clears: usize = 0,
    project_quant_calls: usize = 0,
    head_topk_calls: usize = 0,
    read_head_topk_calls: usize = 0,
    fallback_topk_calls: usize = 0,
    matrices: std.AutoHashMapUnmanaged(usize, Mat) = .empty,
    head_mat: ?Mat = null,
    last_ids: std.ArrayList(u32) = .empty,
    last_vals: std.ArrayList(f32) = .empty,
    fn init(b: *n.B) Self {
        return .{ .base = .{ .a = a, .b = b } };
    }
    fn deinit(k: *Self) void {
        k.clearQuant();
        k.matrices.deinit(a);
        k.last_ids.deinit(a);
        k.last_vals.deinit(a);
    }
    pub fn rms(k: *Self, x: T, w: T, heads: u32, dim: u32, eps: f32, y: T) !void {
        return k.base.rms(x, w, heads, dim, eps, y);
    }
    pub fn rope(k: *Self, x: T, positions: []const u64, heads: u32, dim: u32, theta: f64, y: T) !void {
        return k.base.rope(x, positions, heads, dim, theta, y);
    }
    pub fn conv(k: *Self, x: T, dynamic: T, base_t: T, residual: ?T, branch: u32, group: u32, block: u32, y: T) !void {
        return k.base.conv(x, dynamic, base_t, residual, branch, group, block, y);
    }
    pub fn attend(k: *Self, s: Attend_, scratch: *Scratch, y: T) !void {
        return k.base.attend(s, scratch, y);
    }
    pub fn topk(k: *Self, logits: T, kk: u32, ids: []u32, values: []f32) !void {
        k.fallback_topk_calls += 1;
        return k.base.topk(logits, kk, ids, values);
    }
    pub fn quantActive(k: *const Self) bool {
        return k.active;
    }
    pub fn beginQuant(k: *Self) !void {
        k.quant_begins += 1;
    }
    pub fn abortQuant(k: *Self) void {
        k.quant_aborts += 1;
    }
    pub fn finishQuant(k: *Self) !void {
        k.quant_finishes += 1;
    }
    pub fn clearQuant(k: *Self) void {
        k.quant_clears += 1;
        var it = k.matrices.valueIterator();
        while (it.next()) |m| a.free(m.bytes);
        k.matrices.clearRetainingCapacity();
        if (k.head_mat) |h| {
            a.free(h.bytes);
            k.head_mat = null;
        }
    }
    pub fn quantizeMatrix(k: *Self, key: usize, src: n.B.Buffer, rows_n: u32, cols: u32) !bool {
        if (k.fail_quant_at) |at| if (k.quant_calls == at) return error.PlantedQuantFail;
        k.quant_calls += 1;
        if (cols == 0 or (cols & 255) != 0) return false;
        const need: usize = @as(usize, rows_n) * cols * 2;
        const copy = try a.dupe(u8, src[0..need]);
        errdefer a.free(copy);
        try k.matrices.put(a, key, .{ .bytes = copy, .n = rows_n, .k = cols });
        return true;
    }
    pub fn quantizeHead(k: *Self, src: n.B.Buffer, rows_n: u32, cols: u32, max_rows: u32, max_topk: u32) !bool {
        if (!k.allow_head or max_rows > 7 or max_topk > 16 or cols == 0 or (cols & 63) != 0) return false;
        const need: usize = @as(usize, rows_n) * cols * 2;
        k.head_mat = .{ .bytes = try a.dupe(u8, src[0..need]), .n = rows_n, .k = cols };
        return true;
    }
    pub fn projectQuant(k: *Self, key: usize, x: T, scratch: *Scratch) !?T {
        const m = k.matrices.get(key) orelse return null;
        k.project_quant_calls += 1;
        const y = try scratch.take(x.rows, m.n, .bf16);
        const xv = std.mem.bytesAsSlice(u16, x.buffer[x.offset..][0 .. x.rows * x.width * 2]);
        const wv = std.mem.bytesAsSlice(u16, m.bytes);
        const yv = std.mem.bytesAsSlice(u16, y.buffer[y.offset..][0 .. y.rows * y.width * 2]);
        for (0..x.rows) |r| for (0..m.n) |j| {
            var acc: f32 = 0;
            for (0..m.k) |c| acc += bfToF32(xv[r * m.k + c]) * bfToF32(wv[j * m.k + c]);
            yv[r * m.n + j] = hk.bf(acc);
        };
        return y;
    }
    pub fn headTopk(k: *Self, x: T, kk: u32) !bool {
        const h = k.head_mat orelse return false;
        if (x.rows == 0 or x.rows > 7 or kk == 0 or kk > 16 or x.width != h.k) return false;
        k.head_topk_calls += 1;
        const logits = try k.base.b.allocate(x.rows * h.n * 2);
        defer k.base.b.release(logits);
        const xv = std.mem.bytesAsSlice(u16, x.buffer[x.offset..][0 .. x.rows * x.width * 2]);
        const wv = std.mem.bytesAsSlice(u16, h.bytes);
        const lv = std.mem.bytesAsSlice(u16, logits);
        for (0..x.rows) |r| for (0..h.n) |j| {
            var acc: f32 = 0;
            for (0..h.k) |c| acc += bfToF32(xv[r * h.k + c]) * bfToF32(wv[j * h.k + c]);
            lv[r * h.n + j] = hk.bf(acc);
        };
        try k.last_ids.resize(a, x.rows * kk);
        try k.last_vals.resize(a, x.rows * kk);
        try k.base.topk(.{ .buffer = logits, .offset = 0, .rows = x.rows, .width = h.n, .kind = .bf16 }, kk, k.last_ids.items, k.last_vals.items);
        return true;
    }
    pub fn readHeadTopk(k: *Self, rows: usize, kk: u32, ids: []u32, values: []f32) !void {
        k.read_head_topk_calls += 1;
        if (ids.len != rows * kk or values.len != ids.len) return error.DraftOperatorShape;
        @memcpy(ids, k.last_ids.items[0..ids.len]);
        @memcpy(values, k.last_vals.items[0..values.len]);
    }
};

fn bfToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn putBf16(bytes: []u8, element: usize, bits: u16) void {
    std.mem.writeInt(u16, bytes[element * 2 ..][0..2], bits, .little);
}

fn draftConfig64() @import("qwen27_dflash").config.Config {
    var c = fixtures.toy;
    c.hidden = 256;
    c.target_layers = 2;
    c.taps = .{ 0, 1, 0, 0, 0, 0, 0, 0 };
    c.tap_count = 2;
    return c;
}

fn openFx64(streams: usize) !lt.Fx {
    var arena: std.heap.ArenaAllocator = .init(a);
    errdefer arena.deinit();
    const mem = arena.allocator();
    const base = @embedFile("fixtures/native-dense.json");
    const text = try std.mem.replaceOwned(u8, mem, base, "\"vocab_size\": 32", "\"vocab_size\": 64");
    var p: @import("config.zig").Problem = .{};
    var c = try @import("config.zig").parse(a, text, &p);
    defer c.deinit();
    var tmp = t.tmpDir(.{});
    errdefer tmp.cleanup();
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = text });
    try @import("reader_fixture.zig").writeNonzero(tmp, mem, &c);
    const path = try std.fmt.allocPrint(mem, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const b = try mem.create(n.B);
    b.* = .{};
    const e = try E.open(a, t.io, path, b, .{ .capacity = 48, .window = 8, .streams = streams, .budget = std.math.maxInt(u64) }, &p, n.Loader{});
    return .{ .arena = arena, .tmp = tmp, .b = b, .e = e };
}

test "Qwen4 DFlash2 pruned head: a positive cap wins over the quantized-head hook before allocation" {
    const env_name = "TF_QWEN4_DFLASH_VOCAB";
    const sys = @import("sys");
    const saved = if (sys.getenv(env_name)) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer {
        if (saved) |v| {
            _ = sys.env.setenv(env_name, v, 1);
            a.free(v);
        } else _ = sys.env.unsetenv(env_name);
    }
    var f = try openFx64(1);
    defer f.deinit();
    var store = try fixtures.Store.initConfig(a, draftConfig64());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();

    const QuantOps = ops_.Ops(E, MockQuantKernels);
    var qk = MockQuantKernels.init(f.b);
    defer qk.deinit();
    try t.expectEqual(@as(c_int, 0), sys.env.setenv(env_name, "32", 1));
    const qo = try QuantOps.init(a, f.e, &qk, &graph, 1);
    defer qo.deinit();
    _ = sys.env.unsetenv(env_name);

    try t.expect(!qo.head_quant);
    try t.expect(qk.head_mat == null);
    try t.expect(qo.pruned_head != null);
    try t.expectEqual(@as(u32, 32), qo.pruned_plan.?.width);
    try t.expect(qk.matrices.count() > 0);

    var ops = qo.ops();
    const frame = try ops.vtable.begin(ops.ptr);
    defer ops.vtable.release(ops.ptr, frame);
    const c = graph.config;
    var x = try qo.take(1, c.hidden);
    @memset(x.buffer[x.offset..][0 .. c.hidden * 2], 0);
    putBf16(x.buffer[x.offset..], 0, 0x3f80);
    const xv = try qo.view(x);
    const h = try ops.vtable.head(ops.ptr, frame, xv);
    try t.expect(h.token_ids != null);
    try t.expectEqual(@as(u32, 32), h.logits.width);
    try t.expectEqual(@as(usize, 0), qk.head_topk_calls);
}

test "Qwen4 DFlash2 pruned head: a positive cap refuses a non-BF16 target head before allocation" {
    const env_name = "TF_QWEN4_DFLASH_VOCAB";
    const sys = @import("sys");
    const saved = if (sys.getenv(env_name)) |v| try a.dupeSentinel(u8, v, 0) else null;
    defer {
        if (saved) |v| {
            _ = sys.env.setenv(env_name, v, 1);
            a.free(v);
        } else _ = sys.env.unsetenv(env_name);
    }
    var f = try openFx64(1);
    defer f.deinit();
    var store = try fixtures.Store.initConfig(a, draftConfig64());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();

    const QuantOps = ops_.Ops(E, MockQuantKernels);
    var qk = MockQuantKernels.init(f.b);
    defer qk.deinit();
    f.e.model.head.params.format = .fp8;
    try t.expectEqual(@as(c_int, 0), sys.env.setenv(env_name, "32", 1));
    try t.expectError(error.DFlash2TargetHead, QuantOps.init(a, f.e, &qk, &graph, 1));
    try t.expectEqual(@as(usize, 0), qk.quant_begins);
    try t.expect(qk.head_mat == null);
}

test "Qwen4 DFlash2 Metal 4 ops: OTF-Q8 projections and fused head+topk match BF16 reference and fall back cleanly" {
    var f = try lt.Fx.open(1);
    defer f.deinit();
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();

    const RefOps = ops_.Ops(E, hk.Kernels(n.B));
    var ref_k: hk.Kernels(n.B) = .{ .a = a, .b = f.b };
    const ref_o = try RefOps.init(a, f.e, &ref_k, &graph, 1);
    defer ref_o.deinit();

    const QuantOps = ops_.Ops(E, MockQuantKernels);
    var qk = MockQuantKernels.init(f.b);
    defer qk.deinit();
    const qo = try QuantOps.init(a, f.e, &qk, &graph, 1);
    defer qo.deinit();
    try t.expectEqual(@as(usize, 1), qk.quant_begins);
    try t.expectEqual(@as(usize, 1), qk.quant_finishes);
    try t.expectEqual(@as(usize, 0), qk.quant_aborts);
    try t.expect(qk.matrices.count() > 0);
    try t.expect(qo.head_quant);

    const h_ref = try ref_o.reset(0);
    const h_q = try qo.reset(0);
    const pos = [_]u64{ 0, 1, 2, 3 };
    const view: op.View = .{ .handle = 1, .rows = 4, .width = graph.config.tapWidth(), .stride = graph.config.tapWidth(), .dtype = .bf16 };
    try execution.append(ref_o.ops(), &graph, .{ .mode = .bf16_reference }, .{ .cache = h_ref, .begin = 0, .end = 0 }, view, &pos, .{ .cache = h_ref, .begin = 0, .end = 4 });
    try execution.append(qo.ops(), &graph, .{ .mode = .bf16_reference }, .{ .cache = h_q, .begin = 0, .end = 0 }, view, &pos, .{ .cache = h_q, .begin = 0, .end = 4 });

    var lat_ref = try execution.forwardBlock(ref_o.ops(), &graph, .{ .mode = .bf16_reference }, .{ .cache = h_ref, .begin = 0, .end = 4 }, 3, graph.config.block);
    defer lat_ref.deinit();
    var lat_q = try execution.forwardBlock(qo.ops(), &graph, .{ .mode = .bf16_reference }, .{ .cache = h_q, .begin = 0, .end = 4 }, 3, graph.config.block);
    defer lat_q.deinit();

    try t.expect(qk.project_quant_calls > 0);
    try t.expectEqual(@as(usize, 1), qk.head_topk_calls);
    try t.expectEqual(@as(usize, 1), qk.read_head_topk_calls);
    try t.expectEqual(@as(usize, 0), qk.fallback_topk_calls);
    try t.expectEqualSlices(u32, lat_ref.candidates, lat_q.candidates);
    try t.expectEqualSlices(f32, lat_ref.unary, lat_q.unary);
    try t.expectEqualSlices(f32, lat_ref.projected, lat_q.projected);
    try t.expectEqual(ref_o.digest, qo.digest);

    // Non-Metal-4 / disabled quant path keeps exact #6604 BF16 behavior without touching quant hooks.
    var off_k = MockQuantKernels.init(f.b);
    off_k.active = false;
    defer off_k.deinit();
    const off_o = try QuantOps.init(a, f.e, &off_k, &graph, 1);
    defer off_o.deinit();
    try t.expectEqual(@as(usize, 0), off_k.quant_begins);
    try t.expect(!off_o.head_quant);
    const h_off = try off_o.reset(0);
    try execution.append(off_o.ops(), &graph, .{ .mode = .bf16_reference }, .{ .cache = h_off, .begin = 0, .end = 0 }, view, &pos, .{ .cache = h_off, .begin = 0, .end = 4 });
    var lat_off = try execution.forwardBlock(off_o.ops(), &graph, .{ .mode = .bf16_reference }, .{ .cache = h_off, .begin = 0, .end = 4 }, 3, graph.config.block);
    defer lat_off.deinit();
    try t.expectEqual(@as(usize, 0), off_k.project_quant_calls);
    try t.expectEqual(@as(usize, 0), off_k.head_topk_calls);
    try t.expectEqual(@as(usize, 1), off_k.fallback_topk_calls);
    try t.expectEqual(ref_o.digest, off_o.digest);
}

test "Qwen4 DFlash2 Metal 4 ops: failed OTF quantization aborts session and leaks nothing" {
    var f = try lt.Fx.open(1);
    defer f.deinit();
    var store = try fixtures.Store.initConfig(a, lt.draftConfig());
    defer store.deinit();
    lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();

    const QuantOps = ops_.Ops(E, MockQuantKernels);
    var qk = MockQuantKernels.init(f.b);
    qk.fail_quant_at = 2;
    defer qk.deinit();
    const held_before = f.b.held;
    try t.expectError(error.PlantedQuantFail, QuantOps.init(a, f.e, &qk, &graph, 1));
    try t.expectEqual(@as(usize, 1), qk.quant_begins);
    try t.expectEqual(@as(usize, 0), qk.quant_finishes);
    try t.expectEqual(@as(usize, 1), qk.quant_aborts);
    try t.expectEqual(@as(usize, 1), qk.quant_clears);
    try t.expectEqual(held_before, f.b.held);
}

test "Qwen4 DFlash2 Q8 and NAX Q6 group-64 quantization retain accurate dot products against BF16" {
    var rng: std.Random.DefaultPrng = .init(42);
    var w: [64]f32 = undefined;
    var x: [64]f32 = undefined;
    var amax: f32 = 0;
    for (&w, &x) |*wv, *xv| {
        wv.* = (rng.random().float(f32) - 0.5) * 2.0;
        xv.* = (rng.random().float(f32) - 0.5) * 2.0;
        amax = @max(amax, @abs(wv.*));
    }
    const sc8 = amax / 127.0;
    const inv8 = 127.0 / amax;
    const sc6: f32 = @floatCast(@as(f16, @floatCast(amax / 31.0)));
    const inv6 = 31.0 / amax;
    var ref: f32 = 0;
    var dot8: f32 = 0;
    var dot6: f32 = 0;
    for (w, x) |wv, xv| {
        ref += wv * xv;
        const q8 = std.math.clamp(@round(wv * inv8), -127.0, 127.0);
        dot8 += q8 * sc8 * xv;
        const q6_u: u32 = @intFromFloat(std.math.clamp(@round(wv * inv6), -31.0, 31.0) + 31.0);
        const lo4 = q6_u & 15;
        const hi2 = (q6_u >> 4) & 3;
        const unpacked: f32 = @floatFromInt(lo4 | (hi2 << 4));
        dot6 += (unpacked * sc6 - 31.0 * sc6) * xv;
    }
    try t.expect(@abs(dot8 - ref) < 0.05);
    try t.expect(@abs(dot6 - ref) < 0.20);
}

test "Qwen4 DFlash2 Quant/NaxPipes load: partial failure and limit rejection leak zero pipelines" {
    const Mock = struct {
        pub const State = struct {
            live_pipes: usize = 0,
            pipe_calls: usize = 0,
            opt_calls: usize = 0,
            fail_pipe_at: ?usize = null,
            fail_opt_at: ?usize = null,
            low_threads_at: ?usize = null,
            bad_simd_at: ?usize = null,
            low_opt_at: ?usize = null,
            bad_opt_simd_at: ?usize = null,
            tensor_units: bool = true,
        };
        pub const objc = struct {
            pub const Id = usize;
            pub const Pool = struct {
                pub fn push() @This() {
                    return .{};
                }
                pub fn pop(_: @This()) void {}
            };
            pub fn msg(comptime R: type, id: Id, _: []const u8, _: anytype) R {
                return id;
            }
        };
        pub const ResourceOptions = struct {
            pub const shared: u32 = 0;
        };
        pub const CompileOptions = struct {
            language: u32 = 0,
            math_functions: enum { fast, precise } = .fast,
            pub fn mlx() @This() {
                return .{ .language = 41 };
            }
        };
        pub const Size = struct {
            width: usize,
            height: usize,
            depth: usize,
            pub fn of(w: usize, h: usize, d: usize) @This() {
                return .{ .width = w, .height = h, .depth = d };
            }
        };
        pub const Device = struct {
            id: usize = 1,
            st: *State,
            pub fn tensorUnits(d: @This()) bool {
                return d.st.tensor_units;
            }
        };
        pub const Queue = struct {
            id: usize = 1,
            pub fn commandBuffer(_: @This()) CommandBuffer {
                return .{};
            }
        };
        pub const CommandBuffer = struct {
            pub fn commit(_: @This()) void {}
            pub fn wait(_: @This()) void {}
            pub fn failure(_: @This()) ?usize {
                return null;
            }
        };
        pub const CommandSession = struct {
            queue: Queue = .{},
            pub fn drain(_: *@This()) !void {}
        };
        pub const Buffer = struct {
            pub fn deinit(_: @This()) void {}
        };
        pub const Library = struct {
            pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !@This() {
                return .{};
            }
            pub fn fromSourceNoLog(_: Device, _: []const u8, _: CompileOptions) !@This() {
                return .{};
            }
            pub fn deinit(_: @This()) void {}
        };
        pub const Pipeline = struct {
            st: *State,
            max_t: usize,
            simd_w: usize,
            pub fn init(d: Device, _: Library, _: []const u8, _: bool) !@This() {
                const idx = d.st.pipe_calls;
                d.st.pipe_calls += 1;
                if (d.st.fail_pipe_at) |at| if (idx == at) return error.NoPipe;
                d.st.live_pipes += 1;
                const mt: usize = if (d.st.low_threads_at != null and idx == d.st.low_threads_at.?) 128 else 256;
                const sw: usize = if (d.st.bad_simd_at != null and idx == d.st.bad_simd_at.?) 16 else 32;
                return .{ .st = d.st, .max_t = mt, .simd_w = sw };
            }
            pub fn initOptional(d: Device, _: Library, _: []const u8, _: bool) !@This() {
                const idx = d.st.opt_calls;
                d.st.opt_calls += 1;
                if (d.st.fail_opt_at) |at| if (idx == at) return error.NoOptPipe;
                d.st.live_pipes += 1;
                const mt: usize = if (d.st.low_opt_at != null and idx == d.st.low_opt_at.?) 64 else 256;
                const sw: usize = if (d.st.bad_opt_simd_at != null and idx == d.st.bad_opt_simd_at.?) 16 else 32;
                return .{ .st = d.st, .max_t = mt, .simd_w = sw };
            }
            pub fn simdWidth(p: @This()) usize {
                return p.simd_w;
            }
            pub fn maxThreads(p: @This()) usize {
                return p.max_t;
            }
            pub fn deinit(p: @This()) void {
                p.st.live_pipes -= 1;
            }
        };
        pub const ComputeEncoder = struct {};
    };
    const B = @import("metal_storage.zig").Backend(Mock);
    const Q = @import("metal_dflash2_nax.zig").Quant(Mock);

    // 1. Q8 pipeline failure at index 5 frees all 5 prior pipelines.
    {
        var st: Mock.State = .{ .fail_pipe_at = 5 };
        var b: B = .{ .device = .{ .st = &st }, .queue = .{} };
        try t.expectError(error.NoPipe, Q.load(a, &b));
        try t.expectEqual(@as(usize, 6), st.pipe_calls);
        try t.expectEqual(@as(usize, 0), st.live_pipes);
    }
    // 2. Q8 maxThreads() == 128 on 256-thread q8_head_topk (idx 7) rejects and frees all 8 created pipelines.
    {
        var st: Mock.State = .{ .low_threads_at = 7 };
        var b: B = .{ .device = .{ .st = &st }, .queue = .{} };
        try t.expectError(error.PipelineLimit, Q.load(a, &b));
        try t.expectEqual(@as(usize, 8), st.pipe_calls);
        try t.expectEqual(@as(usize, 0), st.live_pipes);
    }
    // 3. Q8 simdWidth() != 32 rejects and frees prior pipelines.
    {
        var st: Mock.State = .{ .bad_simd_at = 3 };
        var b: B = .{ .device = .{ .st = &st }, .queue = .{} };
        try t.expectError(error.PipelineLimit, Q.load(a, &b));
        try t.expectEqual(@as(usize, 4), st.pipe_calls);
        try t.expectEqual(@as(usize, 0), st.live_pipes);
    }
    // 4. NaxPipes partial init failure on head_topk (opt idx 2) frees bf16_to_f16 and quant, keeping 9 Q8 pipes.
    {
        var st: Mock.State = .{ .fail_opt_at = 2 };
        var b: B = .{ .device = .{ .st = &st }, .queue = .{} };
        var q = try Q.load(a, &b);
        try t.expect(q.nax == null);
        try t.expectEqual(@as(usize, 9), st.live_pipes);
        q.deinit();
        try t.expectEqual(@as(usize, 0), st.live_pipes);
    }
    // 5. NaxPipes maxThreads() < 128 on head_topk (opt idx 2) frees all 3 NAX pipes without leaking.
    {
        var st: Mock.State = .{ .low_opt_at = 2 };
        var b: B = .{ .device = .{ .st = &st }, .queue = .{} };
        var q = try Q.load(a, &b);
        try t.expect(q.nax == null);
        try t.expectEqual(@as(usize, 9), st.live_pipes);
        q.deinit();
        try t.expectEqual(@as(usize, 0), st.live_pipes);
    }
    // 6. NaxPipes simdWidth() != 32 on quant (opt idx 1) frees bf16_to_f16 and quant without leaking.
    {
        var st: Mock.State = .{ .bad_opt_simd_at = 1 };
        var b: B = .{ .device = .{ .st = &st }, .queue = .{} };
        var q = try Q.load(a, &b);
        try t.expect(q.nax == null);
        try t.expectEqual(@as(usize, 9), st.live_pipes);
        q.deinit();
        try t.expectEqual(@as(usize, 0), st.live_pipes);
    }
    // 7. Full load creates 9 Q8 + 3 NAX = 12 pipelines and deinit releases all 12.
    {
        var st: Mock.State = .{};
        var b: B = .{ .device = .{ .st = &st }, .queue = .{} };
        var q = try Q.load(a, &b);
        try t.expect(q.nax != null);
        try t.expectEqual(@as(usize, 12), st.live_pipes);
        q.deinit();
        try t.expectEqual(@as(usize, 0), st.live_pipes);
    }
}
