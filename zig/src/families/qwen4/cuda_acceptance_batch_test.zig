//! Regression tests for Qwen4 CUDA MTP/DFlash2 acceptance fixes and batched FP8/GDN helpers.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const L = @import("core").lanes;
const cfg = @import("config.zig");
const host = @import("mtp_host.zig");
const support = @import("engine_test.zig");
const fx = @import("mtp_drafter_test.zig");
const sf_exp = @import("cuda_safetensors_experts.zig");
const cuda_gdn = @import("cuda_gdn.zig");
const dflash_ops = @import("dflash2_ops.zig");
const dflash_drafter = @import("dflash2_drafter.zig");
const dflash_hk = @import("dflash2_host_kernels.zig");
const dflash_lt = @import("dflash2_lanes_test.zig");
const op = @import("qwen27_dflash").operators;
const fixtures = @import("qwen27_dflash").fixtures;
const execution = @import("qwen27_dflash").execution;
const n_gpu = @import("../../../tests/qwen4/numeric_gpu.zig");

const RmsSpyGpu = struct {
    pub const Storage = support.B;
    pub const kind = @import("native_admission.zig").Backend.cuda;
    pub const projection_rows = @import("core").weight_only.max_rows;
    inner: support.G,
    rms_calls: usize = 0,
    rms_width: usize = 0,
    hc_on_hidden: usize = 0,
    hidden_buf: ?support.B.Buffer = null,
    pub fn usesTfp6(al: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
        return support.G.usesTfp6(al, io, dir);
    }
    pub fn tfp6Bytes(be: anytype, al: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config, rows: usize, p: *cfg.Problem) !usize {
        return support.G.tfp6Bytes(be, al, io, dir, c, rows, p);
    }
    pub fn loadTfp6(g: *RmsSpyGpu, al: std.mem.Allocator, io: std.Io, dir: []const u8, rows: usize, budget: usize, p: *cfg.Problem) !void {
        try g.inner.loadTfp6(al, io, dir, rows, budget, p);
    }
    pub fn sharedExpertForward(g: *RmsSpyGpu, l: usize, x: anytype, acts: anytype, out: anytype) !void {
        try g.inner.sharedExpertForward(l, x, acts, out);
    }
    pub fn expertsForward(g: *RmsSpyGpu, l: usize, x: anytype, lo: anytype, sg: anytype, sh: anytype, pk: anytype, w: anytype, acts: anytype, eo: anytype, y: anytype) !void {
        try g.inner.expertsForward(l, x, lo, sg, sh, pk, w, acts, eo, y);
    }
    pub fn begin(g: *RmsSpyGpu) !void {
        try g.inner.begin();
    }
    pub fn submit(g: *RmsSpyGpu) !void {
        try g.inner.submit();
    }
    pub fn discard(g: *RmsSpyGpu) void {
        g.inner.discard();
    }
    pub fn deinitDrained(g: *RmsSpyGpu) void {
        g.inner.deinitDrained();
    }
    pub fn project(g: *RmsSpyGpu, w: @import("model.zig").Model(support.B).Matrix, x: @import("arena.zig").Arena(support.B).Tensor, y: @import("arena.zig").Arena(support.B).Tensor) !void {
        try g.inner.project(w, x, y);
    }
    pub fn hcNorm(g: *RmsSpyGpu, n: anytype, x: anytype, sums: anytype, y: anytype, eps: f32) !void {
        if (g.hidden_buf) |hb| if (n.buffer.ptr == hb.ptr) {
            g.hc_on_hidden += 1;
        };
        try g.inner.hcNorm(n, x, sums, y, eps);
    }
    pub fn rmsNorm(g: *RmsSpyGpu, _: anytype, x: anytype, y: anytype, _: f32) !void {
        g.rms_calls += 1;
        g.rms_width = x.width;
        @memset(y.buffer[y.offset..][0..try y.bytes()], 0);
    }
    pub fn hcActivation(g: *RmsSpyGpu, x: anytype, y: anytype, s: usize, inj: bool) !void {
        try g.inner.hcActivation(x, y, s, inj);
    }
    pub fn hcMix(g: *RmsSpyGpu, up: anytype, x: anytype, y: anytype, s: anytype) !void {
        try g.inner.hcMix(up, x, y, s);
    }
    pub fn writeback(g: *RmsSpyGpu, x: anytype, b: anytype, inj: anytype, y: anytype) !void {
        try g.inner.writeback(x, b, inj, y);
    }
    pub fn swiglu(g: *RmsSpyGpu, gt: anytype, u: anytype, y: anytype) !void {
        try g.inner.swiglu(gt, u, y);
    }
    pub fn delta(g: *RmsSpyGpu, w: anytype, s: anytype, l: usize, x: anytype, y: anytype, sm: anytype) !void {
        try g.inner.delta(w, s, l, x, y, sm);
    }
    pub fn indexed(g: *RmsSpyGpu, sc: anytype, w: anytype, s: anytype, l: usize, x: anytype, y: anytype) !void {
        try g.inner.indexed(sc, w, s, l, x, y);
    }
    pub fn ple(g: *RmsSpyGpu, sc: anytype, w: anytype, s: anytype, l: usize, p: anytype, h: anytype, gt: anytype, nm: anytype, c: anytype) !void {
        try g.inner.ple(sc, w, s, l, p, h, gt, nm, c);
    }
};

const RmsSpyLoader = struct {
    pub fn load(_: RmsSpyLoader, _: std.mem.Allocator, b: *support.B, _: *const cfg.Config, _: *cfg.Problem) !RmsSpyGpu {
        return .{ .inner = .{ .b = b } };
    }
};

test "Qwen4 MTP hidden norm: GPU with rmsNorm runs single full-width norm instead of per-stream hcNorm" {
    var pack = try fx.Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    const E = @import("engine.zig").Engine(RmsSpyGpu);
    const D = struct {
        rows: usize = 16,
        out: [64]u32 = @splat(0),
        pub fn bytes(_: usize, _: usize, _: usize) !u64 {
            return 0;
        }
        pub fn deinitDrained(_: *@This()) void {}
        pub fn draw(d: *@This(), x: E.Tensor, off: usize, pos: []const u64, _: ?L.Sampling, _: []const u32) !void {
            try t.expectEqual(x.rows, pos.len);
            for (pos, 0..) |_, r| d.out[off / 4 + r] = 0;
        }
        pub fn read(d: *@This(), off: usize, out: []u32) !void {
            @memcpy(out, d.out[off / 4 ..][0..out.len]);
        }
    };
    const A = @import("lanes_adapter.zig").Adapter(E, D, L);
    const M = @import("mtp_drafter.zig").Drafter(E, A, L);
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, RmsSpyLoader{});
    defer e.close() catch unreachable;
    var d: D = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 2, e.o.window, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    e.gpu.hidden_buf = head.head.hidden_norm.buffer;
    try head.lanes[0].state.reset();
    try head.pass(&head.lanes[0], .last, &.{5}, 0, true);
    try t.expectEqual(@as(usize, 1), e.gpu.rms_calls);
    try t.expectEqual(e.c.wide(), e.gpu.rms_width);
    try t.expectEqual(@as(usize, 0), e.gpu.hc_on_hidden);
}

test "Qwen4 MTP hidden norm: full-width norm preserves cross-stream magnitude ratio unlike per-stream hcNorm" {
    const dim: usize = 4;
    const streams: usize = 4;
    const wide = dim * streams;
    var x: [wide]u16 = undefined;
    var w: [wide]f32 = @splat(1.0);
    for (0..streams) |s| {
        const val: f32 = if (s == 0) 10.0 else 1.0;
        for (0..dim) |i| x[s * dim + i] = host.bf16(val);
    }
    var full_out: [wide]u16 = undefined;
    host.norm(&x, &w, 1e-6, &full_out);
    const s0 = host.float(full_out[0]);
    const s1 = host.float(full_out[dim]);
    try t.expectApproxEqRel(@as(f32, 10.0), s0 / s1, 0.02);
    var per_stream: [wide]u16 = undefined;
    for (0..streams) |s| host.norm(x[s * dim ..][0..dim], w[s * dim ..][0..dim], 1e-6, per_stream[s * dim ..][0..dim]);
    try t.expectApproxEqAbs(@as(f32, 1.0), host.float(per_stream[0]) / host.float(per_stream[dim]), 0.02);
}

test "Qwen4 MTP hold: temperature > 0 uses keyed drawer at position + j while greedy stays host argmax" {
    var pack = try fx.Pack.open("\"mtp_num_hidden_layers\": 1", true);
    defer pack.close();
    const E = fx.E;
    const SpyD = struct {
        rows: usize = 16,
        out: [64]u32 = @splat(0),
        calls: usize = 0,
        last_pos: [4]u64 = @splat(0),
        last_temp: f64 = 0,
        pub fn bytes(_: usize, _: usize, _: usize) !u64 {
            return 0;
        }
        pub fn deinitDrained(_: *@This()) void {}
        pub fn draw(d: *@This(), x: E.Tensor, off: usize, pos: []const u64, sm: ?L.Sampling, _: []const u32) !void {
            try t.expectEqual(x.rows, pos.len);
            if (d.calls < d.last_pos.len) d.last_pos[d.calls] = pos[0];
            d.calls += 1;
            d.last_temp = if (sm) |s| s.temperature else 0;
            for (pos, 0..) |q, r| d.out[off / 4 + r] = @intCast(q % 11);
        }
        pub fn read(d: *@This(), off: usize, out: []u32) !void {
            @memcpy(out, d.out[off / 4 ..][0..out.len]);
        }
    };
    const A = @import("lanes_adapter.zig").Adapter(E, SpyD, L);
    const M = @import("mtp_drafter.zig").Drafter(E, A, L);
    var p: cfg.Problem = .{};
    var b: support.B = .{};
    const e = try E.open(a, t.io, pack.path, &b, .{ .capacity = 64, .window = 8, .streams = 1, .budget = std.math.maxInt(u64) }, &p, support.Loader{});
    defer e.close() catch unreachable;
    var d: SpyD = .{};
    var adapter = try A.init(a, e, &d);
    defer adapter.deinitDrained();
    const head = try M.load(a, e, &adapter, 3, e.o.window, std.math.maxInt(u64), &p);
    defer head.deinitDrained();
    var s = try L.Stream.init(a, .{ .id = "s", .prompt = &.{ 5, 6, 7 }, .max_new = 4, .sampling = .{ .temperature = 0.8, .seed = 7 } });
    defer s.deinit(a);
    _ = try adapter.acquire(&s);
    const dr = head.drafter();
    try dr.open(&s);
    try head.pass(&head.lanes[0], .last, &.{5}, 0, true);
    try dr.hold(&.{.{ .stream = &s, .pending = 6, .position = 17, .depth = 3, .sampling = s.sampling }});
    try t.expectEqual(@as(usize, 3), d.calls);
    try t.expectEqualSlices(u64, &.{ 17, 18, 19 }, d.last_pos[0..3]);
    try t.expectEqual(@as(f64, 0.8), d.last_temp);
    var got: [3]u32 = undefined;
    try dr.held(&.{&s}, &.{&got});
    try t.expectEqualSlices(u32, &.{ 6, 7, 8 }, &got);
    d.calls = 0;
    try dr.hold(&.{.{ .stream = &s, .pending = 6, .position = 20, .depth = 2, .sampling = null }});
    try t.expectEqual(@as(usize, 0), d.calls);
    adapter.backend().vtable.release(adapter.backend().ptr, &s);
}

test "Qwen4 DFlash2 ops: causal config still runs bidirectional block attention on single and batched paths" {
    const E = @import("engine.zig").Engine(n_gpu.G);
    const K = struct {
        const Self = @This();
        const HK = dflash_hk.Kernels(n_gpu.B);
        inner: HK,
        calls: usize = 0,
        saw_causal: bool = false,
        pub fn deinit(k: *Self) void {
            k.inner.a.destroy(k);
        }
        pub fn rms(k: *Self, x: anytype, w: anytype, h: u32, dim: u32, eps: f32, y: anytype) !void {
            try k.inner.rms(x, w, h, dim, eps, y);
        }
        pub fn rope(k: *Self, x: anytype, pos: []const u64, h: u32, dim: u32, theta: f64, y: anytype) !void {
            try k.inner.rope(x, pos, h, dim, theta, y);
        }
        pub fn conv(k: *Self, x: anytype, dyn: anytype, base: anytype, res: anytype, br: u32, gr: u32, blk: u32, y: anytype) !void {
            try k.inner.conv(x, dyn, base, res, br, gr, blk, y);
        }
        pub fn attend(k: *Self, s: HK.Attend_, sc: anytype, y: anytype) !void {
            k.calls += 1;
            if (s.causal) k.saw_causal = true;
            try k.inner.attend(s, sc, y);
        }
        pub fn topk(k: *Self, logits: anytype, kk: u32, ids: []u32, vals: []f32) !void {
            try k.inner.topk(logits, kk, ids, vals);
        }
    };
    var f = try dflash_lt.Fx.open(2);
    defer f.deinit();
    var c = dflash_lt.draftConfig();
    c.causal = true;
    var store = try fixtures.Store.initConfig(a, c);
    defer store.deinit();
    dflash_lt.seed(&store);
    var graph = try store.graph(a);
    defer graph.deinit();
    const k = try a.create(K);
    k.* = .{ .inner = .{ .a = a, .b = f.b } };
    defer k.deinit();
    const O = dflash_ops.Ops(E, K);
    const o = try O.init(a, f.e, k, &graph, 2);
    defer o.deinit();
    const h0 = try o.reset(0);
    const h1 = try o.reset(1);
    const c0: op.Context = .{ .cache = h0, .begin = 0, .end = 0 };
    const c1: op.Context = .{ .cache = h1, .begin = 0, .end = 0 };
    var lat = try execution.forwardBlock(o.ops(), &graph, .{ .mode = .bf16_reference }, c0, 1, c.block);
    lat.deinit();
    try t.expect(k.calls == c.layers);
    try t.expect(!k.saw_causal);
    const frame = try o.ops().vtable.begin(o.ops().ptr);
    defer o.ops().vtable.release(o.ops().ptr, frame);
    _ = try execution.encodeStreams(o.ops(), &graph, .{ .mode = .bf16_reference }, &.{ .{ .context = c0, .anchor = 1 }, .{ .context = c1, .anchor = 2 } }, frame, c.block, &.{});
    try t.expect(k.calls == c.layers * 3);
    try t.expect(!k.saw_causal);
}

test "Qwen4 DFlash2 drafter: chain selector applies unit edge weight matching Flash Next walk" {
    const c = dflash_lt.draftConfig();
    var store = try fixtures.Store.initConfig(a, c);
    defer store.deinit();
    const one = host.bf16(1.0);
    var seeded: usize = 0;
    for (store.keys, store.tensors) |key, tensor| {
        const buf: []u8 = @constCast(tensor.bytes);
        if (std.mem.eql(u8, key, "candidate_selector.predecessor_codebook")) {
            std.mem.writeInt(u16, buf[(3 * c.rank + 0) * 2 ..][0..2], one, .little);
            seeded += 1;
        } else if (std.mem.eql(u8, key, "candidate_selector.successor_codebook")) {
            std.mem.writeInt(u16, buf[(5 * c.rank + 0) * 2 ..][0..2], one, .little);
            seeded += 1;
        }
    }
    try t.expectEqual(@as(usize, 2), seeded);
    var graph = try store.graph(a);
    defer graph.deinit();
    const MockOps = struct {
        fn begin(_: *anyopaque) !u64 {
            return 1;
        }
        fn release(_: *anyopaque, _: u64) void {}
        fn view(rows: u32, width: u32) op.View {
            return .{ .handle = 2, .rows = rows, .width = width, .stride = width, .dtype = .bf16 };
        }
        fn project(_: *anyopaque, _: u64, x: op.View, w: @import("qwen27_dflash").checkpoint.Tensor, _: op.Mode) !op.View {
            return view(x.rows, @intCast(w.shape[0]));
        }
        fn same(_: *anyopaque, _: u64, x: op.View, _: anytype) !op.View {
            return view(x.rows, x.width);
        }
        fn norm(p: *anyopaque, f: u64, x: op.View, s: op.Norm) !op.View {
            return same(p, f, x, s);
        }
        fn conv(p: *anyopaque, f: u64, x: op.View, s: op.Conv) !op.View {
            return same(p, f, x, s);
        }
        fn rope(p: *anyopaque, f: u64, x: op.View, s: op.Rotary) !op.View {
            return same(p, f, x, s);
        }
        fn embed(_: *anyopaque, _: u64, _: @import("qwen27_dflash").checkpoint.Linear, ids: []const u32) !op.View {
            return view(@intCast(ids.len), dflash_lt.draftConfig().hidden);
        }
        fn attention(_: *anyopaque, _: u64, s: op.Attention) !op.View {
            return view(s.query.rows, s.config.qWidth());
        }
        fn swiglu(_: *anyopaque, _: u64, x: op.View, _: op.View) !op.View {
            return view(x.rows, x.width);
        }
        fn mask(_: *anyopaque, _: u64, x: op.View, _: u32, count: u32) !op.View {
            return view(count, x.width);
        }
        fn head(_: *anyopaque, _: u64, x: op.View) !op.Head {
            return .{ .logits = view(x.rows, dflash_lt.draftConfig().vocab) };
        }
        fn lattice(_: *anyopaque, _: u64, _: op.Head, projected: op.View, dc: @import("qwen27_dflash").config.Config) !op.Lattice {
            const rows: usize = projected.rows;
            const ids = try a.alloc(u32, rows * dc.topk);
            errdefer a.free(ids);
            const unary = try a.alloc(f32, ids.len);
            errdefer a.free(unary);
            const proj = try a.alloc(f32, rows * dc.rank);
            @memset(proj, 0);
            for (0..rows) |r| {
                ids[r * dc.topk] = 4;
                ids[r * dc.topk + 1] = 5;
                unary[r * dc.topk] = 1.0;
                unary[r * dc.topk + 1] = 0.2;
                proj[r * dc.rank] = 1.0;
            }
            return .{ .gpa = a, .depth = @intCast(rows), .topk = dc.topk, .rank = dc.rank, .candidates = ids, .unary = unary, .projected = proj };
        }
        fn lattices(_: *anyopaque, _: u64, _: op.Head, _: op.View, _: @import("qwen27_dflash").config.Config, _: u32, _: []op.Lattice) !void {
            return error.NotBatched;
        }
        fn ctxBegin(_: *anyopaque, _: op.Context) !u64 {
            return 1;
        }
        fn ctxAppend(_: *anyopaque, _: u64, _: u64, _: u32, _: op.View, _: op.View, _: []const u64) !void {}
        fn ctxCommit(_: *anyopaque, _: u64, _: u64, _: op.Context) !void {}
        fn ctxAbort(_: *anyopaque, _: u64) void {}
        fn streamAppend(_: *anyopaque, _: u64, _: u32, _: u32, _: op.View, _: op.View, _: []const u64) !void {}
        const vt: op.Ops.VTable = .{ .begin = begin, .release = release, .project = project, .norm = norm, .embed = embed, .conv = conv, .rope = rope, .attention = attention, .swiglu = swiglu, .mask_rows = mask, .head = head, .lattice = lattice, .lattices = lattices, .context_begin = ctxBegin, .context_append = ctxAppend, .context_commit = ctxCommit, .context_stage = ctxCommit, .context_abort = ctxAbort, .stream_append = streamAppend };
    };
    const Src = struct {
        fn taps(_: *anyopaque, _: *L.Stream, _: u64, count: u32) !op.View {
            return .{ .handle = 1, .rows = count, .width = 512, .stride = 512, .dtype = .bf16 };
        }
        fn cache(_: *anyopaque, _: *L.Stream) !u64 {
            return 1;
        }
    };
    var mock_ops: MockOps = .{};
    var src: Src = .{};
    var drafter = try dflash_drafter.Drafter(L).init(a, .{ .ptr = &mock_ops, .vtable = &MockOps.vt }, &graph, .{ .ptr = &src, .taps = Src.taps, .cache = Src.cache }, 1, 0.1, 1);
    defer drafter.deinit();
    var s = try L.Stream.init(a, .{ .id = "s", .prompt = &.{ 1, 2 }, .max_new = 4 });
    defer s.deinit(a);
    const dr = drafter.drafter();
    try dr.open(&s);
    try dr.absorb(&.{.{ .stream = &s, .start = 0, .features = .{ .buffer = 0, .rows = 1, .row_bytes = 1024, .space = .device, .dtype = .bf16 }, .follow = &.{2} }});
    try dr.hold(&.{.{ .stream = &s, .pending = 3, .position = 2, .depth = 1 }});
    var picked: [1]u32 = undefined;
    try dr.held(&.{&s}, &.{&picked});
    try t.expectEqual(@as(u32, 5), picked[0]);
}

test "Qwen4 safetensors experts: prompt tile switches at 64 rows and fits decode-sized planLayout" {
    const Format = enum { fp8g, bf16, nvfp4, other };
    for (std.enums.values(Format)) |format| {
        for ([_]usize{ 1, 8, 16, 32, 63 }) |r| try t.expectEqual(@as(usize, 16), sf_exp.selectTile(r, format, 64));
        for ([_]usize{ 64, 65, 96, 128, 2048 }) |r| {
            const expected: usize = if (format == .fp8g or format == .bf16) 64 else 16;
            try t.expectEqual(expected, sf_exp.selectTile(r, format, 64));
        }
    }
    const pairs = 128 * 8;
    const decode_items = @min(pairs, 256) + pairs / sf_exp.tile;
    const prompt_items = @min(pairs, 256) + pairs / 64;
    try t.expect(prompt_items <= decode_items);
    const plan = try sf_exp.planLayout(128, 256, 4096);
    try t.expect(plan.total > plan.items);
}

test "Qwen4 CUDA GDN saveConvCols matches saveConv byte for byte across row counts" {
    const FakeC = struct {
        pub const Function = u8;
        pub const Stream = u8;
        pub const Args = struct {
            vals: [5]u64 = @splat(0),
            len: usize = 0,
            pub fn add(s: *@This(), v: anytype) void {
                s.vals[s.len] = switch (@typeInfo(@TypeOf(v))) {
                    .int => @bitCast(@as(i64, @intCast(v))),
                    else => @compileError("int expected"),
                };
                s.len += 1;
            }
        };
        pub const launch = struct {
            pub fn launch(_: Function, grid: anytype, _: Stream, args: *Args) !void {
                const src: [*]const u16 = @ptrFromInt(args.vals[0]);
                const sp: usize = @intCast(args.vals[1]);
                const dst: [*]u16 = @ptrFromInt(args.vals[2]);
                const dp: usize = @intCast(args.vals[3]);
                const w: usize = @intCast(args.vals[4]);
                for (0..grid.grid.y) |r| @memcpy(dst[r * dp ..][0..w], src[r * sp ..][0..w]);
            }
        };
    };
    const Buf = struct {
        bytes: []u8,
        pub fn at(b: @This(), off: usize) !u64 {
            return @intFromPtr(b.bytes.ptr) + off;
        }
    };
    const Backend = struct {
        stream: u8 = 0,
        pub fn copy(_: *@This(), to: Buf, to_off: usize, from: Buf, from_off: usize, len: usize) !void {
            @memcpy(to.bytes[to_off..][0..len], from.bytes[from_off..][0..len]);
        }
    };
    for ([_]usize{ 1, 2, 3, 8, 16 }) |rows| {
        const p: cuda_gdn.Params = .{ .rows = rows, .keys = 1, .values = 1, .eps = 1e-6, .row_stride = 65536 };
        const z = try cuda_gdn.sizes(p);
        const ext = try cuda_gdn.extent(p, z.conv_state);
        const proj = try a.alloc(u8, z.projection);
        defer a.free(proj);
        const prior = try a.alloc(u8, z.conv_state);
        defer a.free(prior);
        for (proj, 0..) |*x, i| x.* = @truncate(i *% 37 +% 11);
        for (prior, 0..) |*x, i| x.* = @truncate(i *% 53 +% 3);
        const want = try a.alloc(u8, ext);
        defer a.free(want);
        const got = try a.alloc(u8, ext);
        defer a.free(got);
        @memset(want, 0xa5);
        @memset(got, 0xa5);
        var be: Backend = .{};
        try cuda_gdn.saveConv(&be, p, .{ .buffer = Buf{ .bytes = want }, .offset = 0, .len = ext }, .{ .buffer = Buf{ .bytes = proj }, .offset = 0, .len = proj.len }, .{ .buffer = Buf{ .bytes = prior }, .offset = 0, .len = prior.len });
        try cuda_gdn.saveConvCols(FakeC, 1, &be, p, .{ .buffer = Buf{ .bytes = got }, .offset = 0, .len = ext }, .{ .buffer = Buf{ .bytes = proj }, .offset = 0, .len = proj.len }, .{ .buffer = Buf{ .bytes = prior }, .offset = 0, .len = prior.len });
        try t.expectEqualSlices(u8, want, got);
    }
}
