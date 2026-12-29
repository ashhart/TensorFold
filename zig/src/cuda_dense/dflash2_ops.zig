//! DFlash2's operators.Ops on the dense engine: its lane, embedding, head and norms, and the shared draft kernels.
const std = @import("std");
const cuda = @import("cuda");
const df = @import("dflash");
const ck = @import("core").dflash_checkpoint;
const bf16 = @import("bf16_weights.zig");
const nvfp4 = @import("nvfp4_draft.zig");
const mdl = @import("model.zig");
const kern = @import("kernels.zig");

const op = df.operators;
const dw = df.weights;
const dcfg = df.config;
const Weight = cuda.qmmf.Weight;
const Buffer = cuda.DeviceBuffer;

/// Rows one absorb pass takes.
pub const absorb_rows = df.drafter.most_absorb;
const scratch_bytes: usize = 64 << 20;
const Conv = extern struct { rows: u32, width: u32, group: u32, block: u32, branch: u32, residual: u32 };
const Rope = extern struct { rows: u32, heads: u32, dim: u32 };
const Heads = extern struct { n: u32, heads: u32, dim: u32, cap: u32, begin: u64 };
const Topk = extern struct { rows: u32, vocab: u32, k: u32, stride: u32 };
/// The small per-call words: ids and positions i32, the attention table and length, RoPE's table, top-k.
const at_ids = 0;
const at_table = 512;
const at_lens = 528;
const at_pos = 1024;
const at_vals = 3072;
const at_top = 4096;
const at_turns = 5120;
const small_bytes = at_turns + df.rope.max_bytes;

/// Rows a slot's rings hold: a full draft's keep the served context and never wrap, a sliding one's need a pass more.
pub fn ringRows(c: dcfg.Config) usize {
    return @as(usize, c.span()) - 1 + @as(usize, if (c.allFull()) df.drafter.chunk else absorb_rows);
}

/// A view's rows on the device: `stride` columns apart, bf16.
const Rows = struct { ptr: u64, rows: usize, width: usize, stride: usize };
const Bound = union(enum) { lane: Weight, gate: usize, up: usize, vector: u64, base: u64 };

/// What the adapter reads of the target: its stream, kernels, embedding table, head and geometry.
pub const Target = struct { d: *const cuda.Driver, s: cuda.Stream, k: *const kern.Kernels, embed: u64, head: Weight, hidden: usize, vocab: usize };

pub const Ops = struct {
    const Self = @This();
    /// A stream's draft caches: each layer's keys and values, a ring of `cap` rows; rows [begin, end) are kept.
    const Cache = struct { keys: []Buffer = &.{}, values: []Buffer = &.{}, begin: u64 = 0, end: u64 = 0, open: bool = false, pending: bool = false, staged: ?[2]u64 = null };
    a: std.mem.Allocator,
    t: Target,
    c: dcfg.Config,
    mode: op.Mode = .bf16_reference, // the matrices as published; .prepared_q4_reference: in NVFP4
    buffers: bf16.Buffers = .{},
    bound: std.AutoHashMapUnmanaged(usize, Bound) = .empty,
    fused: std.ArrayList(Weight) = .empty, // gate|up stacked: one projection, two views
    last_fused: ?struct { index: usize, input: u64, out: u64, rows: usize } = null,
    mod: ?cuda.Module = null,
    topk_mod: ?cuda.Module = null,
    conv_fn: cuda.Function = undefined,
    rope_fn: cuda.Function = undefined,
    heads_fn: cuda.Function = undefined,
    topk_fn: cuda.Function = undefined,
    attention: ?cuda.block_attention.BlockAttention = null,
    scratch: Buffer = undefined,
    used: usize = 0,
    part: Buffer = undefined,
    small: Buffer = undefined,
    gather: Buffer = undefined, // a layer's kept keys then values, head-major ([kv_heads, kept, dim] each)
    taps: Rows = .{ .ptr = 0, .rows = 0, .width = 0, .stride = 0 },
    views: std.ArrayList(Rows) = .empty,
    caches: []Cache,
    cap: usize,
    /// RoPE's table as last sent.
    turned: struct { positions: [absorb_rows]u64 = undefined, rows: usize = 0, dim: u32 = 0, theta: f64 = 0 } = .{},

    /// The draft's tensors on the device (matrices packed for the lane, norms as f32), its kernels and buffers.
    pub fn init(a: std.mem.Allocator, t: Target, g: *const dw.Graph, streams: usize, mode: op.Mode) !*Self {
        const c = g.config;
        if (c.variant != .dflash2 or c.hidden != t.hidden or c.vocab != t.vocab or t.head.n != c.vocab or streams == 0) return error.DFlash2Target;
        const o = try a.create(Self);
        errdefer a.destroy(o);
        o.* = .{ .a = a, .t = t, .c = c, .mode = mode, .caches = try a.alloc(Cache, streams), .cap = ringRows(c) };
        @memset(o.caches, .{});
        errdefer o.unwind();
        o.mod = try cuda.Module.load(t.d, cuda.kernels.qwen4_dflash2);
        o.topk_mod = try cuda.Module.load(t.d, cuda.kernels.inkling2_dflash2);
        o.attention = try cuda.block_attention.BlockAttention.load(t.d);
        o.conv_fn = try o.mod.?.function("tf_q4d2_conv");
        o.rope_fn = try o.mod.?.function("tf_q4d2_rope");
        o.heads_fn = try o.mod.?.function("tf_q4d2_heads");
        o.topk_fn = try o.topk_mod.?.function("tf_ink2_df2_topk16");
        o.scratch = try o.own(scratch_bytes);
        o.small = try o.own(small_bytes);
        o.gather = try o.own(2 * o.cap * c.kvWidth() * 2);
        try o.upload(g);
        return o;
    }

    pub fn deinit(o: *Self) void {
        o.unwind();
        o.a.destroy(o);
    }

    fn unwind(o: *Self) void {
        cuda.completion.drain(o.t.d, o.t.s, "the dense DFlash2 drafter did not drain before its buffers were freed");
        for (o.caches) |*x| o.dropCache(x);
        o.a.free(o.caches);
        o.buffers.deinit(o.a);
        o.bound.deinit(o.a);
        o.fused.deinit(o.a);
        o.views.deinit(o.a);
        if (o.attention) |*b| b.unload();
        if (o.topk_mod) |*m| m.unload();
        if (o.mod) |*m| m.unload();
    }

    fn own(o: *Self, n: usize) !Buffer {
        try o.buffers.list.ensureUnusedCapacity(o.a, 1);
        const b = try Buffer.alloc(o.t.d, n);
        o.buffers.list.appendAssumeCapacity(b);
        return b;
    }

    fn key(t: dw.Tensor) usize {
        return @intFromPtr(t.bytes.ptr);
    }

    /// Every tensor the graph names: matrices for the lane (gate and up stacked), norms widened, conv bases raw.
    fn upload(o: *Self, g: *const dw.Graph) !void {
        var packer = try cuda.modelopt.Packer.load(o.t.d);
        defer packer.unload();
        var stage = try Buffer.alloc(o.t.d, 2 * @as(usize, o.c.intermediate) * o.c.hidden * 2 + @as(usize, o.c.hidden) * o.c.tapWidth() * 2);
        defer stage.free();
        var rounder: ?nvfp4.Rounder = if (o.mode == .prepared_q4_reference) try nvfp4.Rounder.load(o.t.d) else null;
        defer if (rounder) |*r| r.unload();
        var l: bf16.Loader = .{ .a = o.a, .buffers = &o.buffers, .s = o.t.s, .pack = &packer, .stage = stage };
        defer l.settle();
        try o.lane(l, g.hidden_projection); // the selector's, 1.5 MiB: BF16 at any width, its sums are read back
        if (rounder) |*r| l.round = r;
        try o.lane(l, g.fusion);
        for ([_]dw.Tensor{ g.hidden_norm, g.norm }) |t| try o.vector(t);
        for (g.layers) |ly| {
            for ([_]dw.Tensor{ ly.attention.q, ly.attention.k, ly.attention.v, ly.attention.o, ly.mlp.down, ly.attention_conv.projection, ly.mlp_conv.projection }) |t| try o.lane(l, t);
            for ([_]dw.Tensor{ ly.input_norm, ly.post_norm, ly.attention.q_norm, ly.attention.k_norm }) |t| try o.vector(t);
            for ([_]dw.Tensor{ ly.attention_conv.base, ly.mlp_conv.base }) |t| try o.bound.put(o.a, key(t), .{ .base = try l.raw(&.{t}) });
            try o.fused.append(o.a, try l.lane(&.{ ly.mlp.gate, ly.mlp.up }, o.c.hidden));
            try o.bound.put(o.a, key(ly.mlp.gate), .{ .gate = o.fused.items.len - 1 });
            try o.bound.put(o.a, key(ly.mlp.up), .{ .up = o.fused.items.len - 1 });
        }
        var most: usize = 0; // the lane's split-K partials at any row count a frame projects
        var it = o.bound.valueIterator();
        while (it.next()) |b| if (b.* == .lane) for (1..absorb_rows + 1) |m| {
            most = @max(most, o.t.k.lane.partBytes(m, b.lane));
        };
        for (o.fused.items) |w| for (1..absorb_rows + 1) |m| {
            most = @max(most, o.t.k.lane.partBytes(m, w));
        };
        for (1..o.c.block + 1) |m| most = @max(most, o.t.k.lane.partBytes(m, o.t.head));
        o.part = try o.own(@max(most, 256));
    }

    fn lane(o: *Self, l: bf16.Loader, t: dw.Tensor) !void {
        if (t.rank != 2 or t.dtype != .bf16) return error.DraftOperatorShape;
        try o.bound.put(o.a, key(t), .{ .lane = try l.lane(&.{t}, t.shape[1]) });
    }

    fn vector(o: *Self, t: dw.Tensor) !void {
        if (t.rank != 1 or t.dtype != .bf16) return error.DraftOperatorShape;
        const wide = try o.a.alloc(f32, t.shape[0]);
        defer o.a.free(wide);
        for (wide, 0..) |*w, i| w.* = @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little)) << 16);
        const b = try o.own(wide.len * 4);
        try b.upload(0, std.mem.sliceAsBytes(wide));
        try o.bound.put(o.a, key(t), .{ .vector = b.ptr });
    }

    fn weight(o: *Self, t: dw.Tensor) !Bound {
        return o.bound.get(key(t)) orelse error.DFlash2UnboundWeight;
    }

    fn dropCache(o: *Self, x: *Cache) void {
        for (x.keys) |*b| b.free();
        for (x.values) |*b| b.free();
        if (x.keys.len > 0) o.a.free(x.keys);
        if (x.values.len > 0) o.a.free(x.values);
        x.* = .{};
    }

    /// Device bytes one slot's caches take on first use: K and V, every layer, `ringRows` bf16 rows.
    pub fn slotBytes(c: dcfg.Config) usize {
        return 2 * @as(usize, c.layers) * ringRows(c) * c.kvWidth() * 2;
    }

    /// Cache `index` (its handle is index + 1), emptied: a new stream starts from no kept rows.
    pub fn reset(o: *Self, index: usize) !u64 {
        if (index >= o.caches.len) return error.DFlash2Streams;
        const x = &o.caches[index];
        if (x.keys.len == 0) {
            errdefer o.dropCache(x);
            x.keys = try o.a.alloc(Buffer, o.c.layers);
            @memset(x.keys, .{ .d = o.t.d, .ptr = 0, .len = 0 });
            x.values = try o.a.alloc(Buffer, o.c.layers);
            @memset(x.values, .{ .d = o.t.d, .ptr = 0, .len = 0 });
            const bytes = slotBytes(o.c) / (2 * @as(usize, o.c.layers));
            for (x.keys, x.values) |*k, *v| {
                k.* = try Buffer.alloc(o.t.d, bytes);
                v.* = try Buffer.alloc(o.t.d, bytes);
            }
        }
        x.* = .{ .keys = x.keys, .values = x.values, .open = true };
        return index + 1;
    }

    fn cacheOf(o: *Self, handle: u64) !*Cache {
        if (handle == 0 or handle > o.caches.len or !o.caches[handle - 1].open) return error.BadDraftContext;
        return &o.caches[handle - 1];
    }

    /// The target's tapped rows at `ptr` ([rows, tapWidth] bf16) as the next absorb's input (handle 1).
    pub fn tapView(o: *Self, ptr: u64, rows: u32) !op.View {
        if (rows == 0 or rows > absorb_rows) return error.DFlash2AbsorbRows;
        o.taps = .{ .ptr = ptr, .rows = rows, .width = o.c.tapWidth(), .stride = o.c.tapWidth() };
        return .{ .handle = 1, .rows = rows, .width = o.c.tapWidth(), .stride = o.c.tapWidth(), .dtype = .bf16 };
    }

    fn get(o: *Self, v: op.View) !Rows {
        const r = if (v.handle == 1) o.taps else if (v.handle >= 2 and v.handle - 2 < o.views.items.len) o.views.items[v.handle - 2] else return error.DraftOperatorShape;
        if (r.rows != v.rows or r.width != v.width) return error.DraftOperatorShape;
        return r;
    }

    fn dense(o: *Self, v: op.View) !Rows {
        const r = try o.get(v);
        if (r.stride != r.width) return error.DraftOperatorShape;
        return r;
    }

    fn view(o: *Self, r: Rows) !op.View {
        try o.views.append(o.a, r);
        return .{ .handle = o.views.items.len + 1, .rows = @intCast(r.rows), .width = @intCast(r.width), .stride = @intCast(r.stride), .dtype = .bf16 };
    }

    fn take(o: *Self, rows: usize, width: usize) !Rows {
        const bytes = std.mem.alignForward(usize, rows * width * 2, 256);
        if (o.used + bytes > scratch_bytes) return error.DFlash2Scratch;
        defer o.used += bytes;
        return .{ .ptr = o.scratch.ptr + o.used, .rows = rows, .width = width, .stride = width };
    }

    fn put(o: *Self, at: usize, bytes: []const u8) !void {
        try mdl.put(o.t.d, o.t.s, o.small.ptr + at, bytes);
    }

    fn launch(o: *Self, f: cuda.Function, x: u32, y: u32, threads: u32, args: *cuda.Args) !void {
        try cuda.launch.launch(f, .{ .grid = .{ .x = x, .y = y }, .block = .{ .x = threads } }, o.t.s, args);
    }

    fn matmul(o: *Self, w: Weight, x: Rows, out: u64) !void {
        if (x.width != w.k) return error.DraftOperatorShape;
        if (o.t.k.lane.partBytes(x.rows, w) > o.part.len) return error.LanePartTooSmall;
        try o.t.k.lane.matmul(o.t.s, x.ptr, x.stride, x.rows, w, out, o.part.ptr);
    }

    pub fn ops(o: *Self) op.Ops {
        return .{ .ptr = o, .vtable = &vtable };
    }

    fn of(p: *anyopaque) *Self {
        return @ptrCast(@alignCast(p));
    }

    const vtable: op.Ops.VTable = .{ .begin = begin, .release = release, .project = project, .norm = norm, .embed = embed, .conv = conv, .rope = rope, .attention = attention_, .swiglu = swiglu, .mask_rows = maskRows, .head = head, .lattice = lattice, .lattices = lattices, .context_begin = contextBegin, .context_append = contextAppend, .context_commit = contextCommit, .context_stage = contextStage, .context_abort = contextAbort, .stream_append = streamAppend };

    /// One CUDA stream orders every frame: a frame rewinds the scratch its predecessor's launches already read.
    fn begin(p: *anyopaque) !u64 {
        const o = of(p);
        o.views.clearRetainingCapacity();
        o.used = 0;
        o.last_fused = null;
        return 1;
    }

    fn release(_: *anyopaque, _: u64) void {}

    fn project(p: *anyopaque, _: u64, x: op.View, w: ck.Tensor, mode: op.Mode) !op.View {
        const o = of(p);
        if (mode != o.mode) return error.DraftPreparationUnqualified;
        const in = try o.get(x);
        const bound = try o.weight(w);
        switch (bound) {
            .lane => |m| {
                const y = try o.take(in.rows, m.n);
                try o.matmul(m, in, y.ptr);
                return o.view(y);
            },
            // gate|up in one projection; the second half reads the first's output when it has the same input
            .gate, .up => |i| {
                const f: usize = o.c.intermediate;
                const hit = if (o.last_fused) |lf| lf.index == i and lf.input == in.ptr and lf.rows == in.rows else false;
                const y = if (hit) o.last_fused.?.out else blk: {
                    const gu = try o.take(in.rows, 2 * f);
                    try o.matmul(o.fused.items[i], in, gu.ptr);
                    o.last_fused = .{ .index = i, .input = in.ptr, .out = gu.ptr, .rows = in.rows };
                    break :blk gu.ptr;
                };
                const half: u64 = if (bound == .up) f * 2 else 0;
                return o.view(.{ .ptr = y + half, .rows = in.rows, .width = f, .stride = 2 * f });
            },
            else => return error.DraftOperatorShape,
        }
    }

    fn norm(p: *anyopaque, _: u64, x: op.View, n: op.Norm) !op.View {
        const o = of(p);
        const w = switch (try o.weight(n.weight)) {
            .vector => |v| v,
            else => return error.DraftOperatorShape,
        };
        const in = try o.dense(x);
        if (in.width != @as(usize, n.heads) * n.head_dim) return error.DraftOperatorShape;
        const y = try o.take(in.rows, in.width);
        try o.t.k.norms.rms(o.t.s, in.ptr, .bf16, w, y.ptr, .bf16, in.rows * n.heads, n.head_dim, n.eps);
        return o.view(y);
    }

    /// The target's embedding rows: the draft shares its table.
    fn embed(p: *anyopaque, _: u64, _: ck.Linear, ids: []const u32) !op.View {
        const o = of(p);
        if (ids.len == 0 or ids.len > 128) return error.DraftOperatorShape;
        var words: [128]i32 = undefined;
        for (words[0..ids.len], ids) |*w, id| {
            if (id >= o.t.vocab) return error.DraftCandidateId;
            w.* = @intCast(id);
        }
        try o.put(at_ids, std.mem.sliceAsBytes(words[0..ids.len]));
        const y = try o.take(ids.len, o.t.hidden);
        try o.t.k.embed.bf16(o.t.s, o.small.ptr + at_ids, o.t.embed, y.ptr, ids.len, o.t.hidden);
        return o.view(y);
    }

    fn conv(p: *anyopaque, _: u64, x: op.View, s: op.Conv) !op.View {
        const o = of(p);
        const base = switch (try o.weight(s.base)) {
            .base => |b| b,
            else => return error.DraftOperatorShape,
        };
        const in = try o.dense(x);
        const dyn = try o.dense(s.dynamic);
        const res: ?Rows = if (s.residual) |r| try o.dense(r) else null;
        if (s.group == 0 or in.width % s.group != 0 or s.block == 0 or s.branch > 1 or dyn.width != 4 * (in.width / s.group) or dyn.rows != in.rows) return error.DraftOperatorShape;
        const y = try o.take(in.rows, in.width);
        var args: cuda.Args = .{};
        for ([_]u64{ in.ptr, dyn.ptr, base, if (res) |r| r.ptr else 0 }) |v| args.add(v);
        args.add(Conv{ .rows = @intCast(in.rows), .width = @intCast(in.width), .group = s.group, .block = s.block, .branch = s.branch, .residual = @intFromBool(res != null) });
        args.add(y.ptr);
        try o.launch(o.conv_fn, @intCast((in.width + 255) / 256), @intCast(in.rows), 256, &args);
        return o.view(y);
    }

    fn rope(p: *anyopaque, _: u64, x: op.View, r: op.Rotary) !op.View {
        const o = of(p);
        const in = try o.dense(x);
        if (r.positions.len != in.rows or in.rows > absorb_rows or in.width != @as(usize, r.heads) * r.dim or r.dim % 2 != 0 or r.dim > 512) return error.DraftOperatorShape;
        // a frame's layers turn their queries and keys at the same positions: one table serves them all
        const sent = &o.turned;
        if (sent.dim != r.dim or sent.theta != r.theta or !std.mem.eql(u64, sent.positions[0..sent.rows], r.positions)) {
            sent.rows = 0;
            const words = try df.rope.buildRows(o.a, r.positions, r.dim, r.theta, absorb_rows);
            defer o.a.free(words);
            if (words.len * @sizeOf(f32) > df.rope.max_bytes) return error.DraftOperatorShape;
            var pos: [absorb_rows]i32 = undefined;
            for (pos[0..in.rows], r.positions) |*q, at| q.* = @intCast(at);
            try o.put(at_pos, std.mem.sliceAsBytes(pos[0..in.rows]));
            try o.put(at_turns, std.mem.sliceAsBytes(words));
            @memcpy(sent.positions[0..in.rows], r.positions);
            sent.rows = in.rows;
            sent.dim = r.dim;
            sent.theta = r.theta;
        }
        const y = try o.take(in.rows, in.width);
        var args: cuda.Args = .{};
        for ([_]u64{ in.ptr, o.small.ptr + at_pos, o.small.ptr + at_turns }) |v| args.add(v);
        args.add(Rope{ .rows = @intCast(in.rows), .heads = r.heads, .dim = r.dim });
        args.add(y.ptr);
        try o.launch(o.rope_fn, @intCast(in.rows), r.heads, 64, &args);
        return o.view(y);
    }

    fn heads(o: *Self, src: u64, n: usize, h: u32, cap: usize, first: u64, dst: u64) !void {
        var args: cuda.Args = .{};
        args.add(src);
        args.add(Heads{ .n = @intCast(n), .heads = h, .dim = o.c.head_dim, .cap = @intCast(cap), .begin = first });
        args.add(dst);
        try o.launch(o.heads_fn, @intCast(n), h, 128, &args);
    }

    /// The block's rows over the stream's kept rows (its window, or all of them for a full layer), then the block.
    fn attention_(p: *anyopaque, _: u64, s: op.Attention) !op.View {
        const o = of(p);
        const c = o.c;
        if (s.streams.len != 0 or s.layer >= c.layers or s.mask != .all_slots) return error.BadDraftContext;
        const x = try o.cacheOf(s.context.cache);
        const window: u64 = c.layerWindow(s.layer);
        const first = @max(s.context.begin, s.context.end -| (window - 1));
        if (x.end != s.context.end or first < x.begin) return error.BadDraftContext;
        const q = try o.dense(s.query);
        const k = try o.dense(s.keys);
        const v = try o.dense(s.values);
        const rows = q.rows;
        if (c.head_dim != 128 or rows == 0 or rows > 16 or k.rows != rows or v.rows != rows) return error.DraftOperatorShape;
        const kept: usize = @intCast(s.context.end - first);
        const qh = try o.take(rows * c.heads, c.head_dim);
        const kh = try o.take(rows * c.kv_heads, c.head_dim);
        const vh = try o.take(rows * c.kv_heads, c.head_dim);
        try o.heads(q.ptr, rows, c.heads, rows, 0, qh.ptr);
        try o.heads(k.ptr, rows, c.kv_heads, rows, 0, kh.ptr);
        try o.heads(v.ptr, rows, c.kv_heads, rows, 0, vh.ptr);
        const half = o.cap * @as(usize, c.kvWidth()) * 2;
        if (kept > 0) {
            try o.heads(x.keys[s.layer].ptr, kept, c.kv_heads, o.cap, first, o.gather.ptr);
            try o.heads(x.values[s.layer].ptr, kept, c.kv_heads, o.cap, first, o.gather.ptr + half);
        }
        const table = [2]u64{ o.gather.ptr, o.gather.ptr + half };
        try o.put(at_table, std.mem.sliceAsBytes(&table));
        try o.put(at_lens, std.mem.sliceAsBytes(&[1]i32{@intCast(kept)}));
        const y = try o.take(rows, c.qWidth());
        // a full layer sees every kept row: its window reaches past the oldest from the block's last row
        const reach: usize = if (c.full[s.layer]) kept + rows else @intCast(window - 1);
        try o.attention.?.run(o.t.s, qh.ptr, kh.ptr, vh.ptr, o.small.ptr + at_table, o.small.ptr + at_lens, y.ptr, .{ .h = c.heads, .hk = c.kv_heads, .rows = rows, .block = rows, .window = reach, .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))), .causal = c.causal });
        return o.view(y);
    }

    /// silu(gate) * up from the two halves of one gate|up projection (the target's own kernel).
    fn swiglu(p: *anyopaque, _: u64, gate: op.View, up: op.View) !op.View {
        const o = of(p);
        const g = try o.get(gate);
        const u = try o.get(up);
        const f = g.width;
        if (g.stride != 2 * f or u.stride != 2 * f or u.ptr != g.ptr + f * 2 or u.rows != g.rows) return error.DraftOperatorShape;
        const y = try o.take(g.rows, f);
        try o.t.k.siluMul(o.t.s, g.ptr, y.ptr, g.rows, f);
        return o.view(y);
    }

    fn maskRows(p: *anyopaque, _: u64, x: op.View, first: u32, count: u32) !op.View {
        const o = of(p);
        const r = try o.get(x);
        if (first + count > r.rows) return error.DraftOperatorShape;
        return o.view(.{ .ptr = r.ptr + @as(usize, first) * r.stride * 2, .rows = count, .width = r.width, .stride = r.stride });
    }

    /// The target's own head over the draft's rows.
    fn head(p: *anyopaque, _: u64, x: op.View) !op.Head {
        const o = of(p);
        const in = try o.get(x);
        const y = try o.take(in.rows, o.t.vocab);
        try o.matmul(o.t.head, in, y.ptr);
        return .{ .logits = try o.view(y) };
    }

    /// Each row's top-k and its selector projection, read back after the stream drains.
    fn lattice(p: *anyopaque, _: u64, h: op.Head, projected: op.View, c: dcfg.Config) !op.Lattice {
        const o = of(p);
        const logits = try o.dense(h.logits);
        const hidden = try o.dense(projected);
        const rows = logits.rows;
        if (h.token_ids != null or hidden.width != c.rank or hidden.rows != rows or c.topk > 16 or rows * c.topk > 256) return error.DraftOperatorShape;
        var args: cuda.Args = .{};
        args.add(logits.ptr);
        args.add(Topk{ .rows = @intCast(rows), .vocab = @intCast(logits.width), .k = c.topk, .stride = @intCast(logits.stride) });
        args.add(o.small.ptr + at_vals);
        args.add(o.small.ptr + at_top);
        try o.launch(o.topk_fn, @intCast(rows), 1, 256, &args);
        var out: op.Lattice = .{ .gpa = o.a, .depth = @intCast(rows), .topk = c.topk, .rank = c.rank, .candidates = try o.a.alloc(u32, rows * c.topk), .unary = undefined, .projected = undefined };
        errdefer o.a.free(out.candidates);
        out.unary = try o.a.alloc(f32, out.candidates.len);
        errdefer o.a.free(out.unary);
        out.projected = try o.a.alloc(f32, rows * c.rank);
        errdefer o.a.free(out.projected);
        const raw = try o.a.alloc(u16, out.projected.len);
        defer o.a.free(raw);
        try o.t.s.synchronize();
        try o.small.download(at_vals, std.mem.sliceAsBytes(out.unary));
        try o.small.download(at_top, std.mem.sliceAsBytes(out.candidates));
        const rows_buf: Buffer = .{ .d = o.t.d, .ptr = hidden.ptr, .len = raw.len * 2, .borrowed = true };
        try rows_buf.download(0, std.mem.sliceAsBytes(raw));
        for (o.caches) |*x| x.staged = null; // the frame is read back: a staged range is kept
        for (out.projected, raw) |*f, r| f.* = @bitCast(@as(u32, r) << 16);
        for (out.candidates, out.unary) |id, v| if (id >= logits.width or !std.math.isFinite(v)) return error.DraftLatticeFinite;
        return out;
    }

    fn lattices(_: *anyopaque, _: u64, _: op.Head, _: op.View, _: dcfg.Config, _: u32, _: []op.Lattice) !void {
        return error.DFlash2NotBatched;
    }

    fn streamAppend(_: *anyopaque, _: u64, _: u32, _: u32, _: op.View, _: op.View, _: []const u64) !void {
        return error.DFlash2NotBatched;
    }

    fn contextBegin(p: *anyopaque, context: op.Context) !u64 {
        const o = of(p);
        const x = try o.cacheOf(context.cache);
        if (x.pending or x.staged != null) return error.BadDraftContext;
        // nothing kept: the cache re-bases on the drafter's context
        if (x.begin == x.end and context.begin == context.end) {
            x.begin = context.end;
            x.end = context.end;
        }
        if (x.end != context.end or x.begin > context.begin) return error.BadDraftContext;
        x.pending = true;
        return context.cache;
    }

    /// Rows at `positions` into the layer's ring; a committed context names which of them are kept.
    fn contextAppend(p: *anyopaque, t: u64, _: u64, layer: u32, keys: op.View, values: op.View, positions: []const u64) !void {
        const o = of(p);
        const x = try o.cacheOf(t);
        if (!x.pending or layer >= o.c.layers or positions.len == 0 or positions.len > absorb_rows) return error.BadCommittedTaps;
        for (positions, 0..) |pos, i| if (pos != positions[0] + i) return error.BadCommittedTaps;
        const row = @as(usize, o.c.kvWidth()) * 2;
        const at: usize = @intCast(positions[0] % o.cap);
        const first = @min(positions.len, o.cap - at); // rows before the ring wraps; the rest start at slot 0
        for ([_]op.View{ keys, values }, [_][]Buffer{ x.keys, x.values }) |v, ring| {
            const src = try o.dense(v);
            if (src.rows != positions.len or src.width != o.c.kvWidth()) return error.DraftOperatorShape;
            try o.copy(ring[layer].ptr + at * row, src.ptr, first * row);
            if (first < positions.len) try o.copy(ring[layer].ptr, src.ptr + first * row, (positions.len - first) * row);
        }
    }

    fn copy(o: *Self, to: u64, from: u64, n: usize) !void {
        try o.t.d.check(o.t.d.api.cuMemcpyDtoDAsync_v2(to, from, n, o.t.s.handle), "cuMemcpyDtoDAsync");
    }

    fn ready(o: *Self, t: u64, next: op.Context) !*Cache {
        const x = try o.cacheOf(t);
        if (!x.pending or next.cache != t or next.end < x.end or next.end - next.begin >= o.cap) return error.BadDraftContext;
        return x;
    }

    /// Stream-ordered: the appended rows are kept once committed; later launches read them behind the copies.
    fn contextCommit(p: *anyopaque, t: u64, _: u64, next: op.Context) !void {
        const x = try of(p).ready(t, next);
        x.begin = next.begin;
        x.end = next.end;
        x.pending = false;
    }

    fn contextStage(p: *anyopaque, t: u64, _: u64, next: op.Context) !void {
        const x = try of(p).ready(t, next);
        x.staged = .{ x.begin, x.end };
        x.begin = next.begin;
        x.end = next.end;
        x.pending = false;
    }

    /// An open tx's rows sit past `end`: dropping it keeps the old range, as does an unread stage.
    fn contextAbort(p: *anyopaque, t: u64) void {
        const x = of(p).cacheOf(t) catch return;
        x.pending = false;
        if (x.staged) |old| {
            x.begin = old[0];
            x.end = old[1];
        }
        x.staged = null;
    }
};
