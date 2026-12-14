//! Ling-3.1-flash's TP=1 layer graph on CUDA: the kernels it launches, the launches its blocks share, derived weights.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const weights = @import("weights.zig");

pub const glue = glm.glue;
pub const kda = cuda.kda;
pub const latent = glm.latent;
pub const ops = @import("ops.zig");
const Proj = weights.Proj;
const Config = @import("config.zig").Config;
const rope = @import("rope.zig");
const Split = @import("kv_split.zig").Split;

/// Every module the graph launches from: GLM's glue, KDA and ops, the lane formats, the grouped experts, our glue.
pub const Modules = struct {
    mods: [5]cuda.Module, // glm_glue, glm_kda, glm_ops, experts (the plan kernels), ling_glue
    glue: glue.Kernels,
    ling: ops.Kernels, // the shared moe_glue and mla images, and ling_act (Ling's SwiGLU order)
    kda: kda.Kernels,
    lane: cuda.qmmf.Lane,
    prompt: cuda.nvfp4.Prompt,
    router: cuda.grouped.Router,
    copy_rows: cuda.Function,
    add_i32: cuda.Function,
    add: cuda.Function,
    combine: cuda.Function,
    pattn: cuda.Function, // tf_ling_pattn: MLA prompt rows in the expanded form
    kvb: cuda.Function, // tf_ling_kvb: the expanded form's keys and values on tensor cores
    x3: *Exl3,
    tq: *cuda.tfq6.Kernels, // TFQ6 projections and experts, heap-held like x3

    /// main's shared EXL3 kernels, heap-held (the grouped view points at its kernels): dense rows, grouped experts.
    pub const Exl3 = struct {
        dense: cuda.exl3.Dense,
        experts: cuda.exl3_experts.Experts,
        grouped: cuda.exl3_grouped.Grouped,
        tiles: ?cuda.exl3.Dense, // prompt rows' projections on the tensor-core tiles
    };

    pub fn load(d: *const cuda.Driver, ctx: *const cuda.Context) !Modules {
        const k = cuda.kernels;
        var m: Modules = undefined;
        var n: usize = 0;
        errdefer for (m.mods[0..n]) |*x| x.unload();
        for (&m.mods, [_][]const u8{ k.glm_glue, k.glm_kda, k.glm_ops, k.experts, k.ling_glue }) |*x, image| {
            x.* = try cuda.Module.load(d, image);
            n += 1;
        }
        m.glue = try glue.Kernels.load(m.mods[0]);
        m.kda = try kda.Kernels.load(m.mods[1]);
        m.copy_rows = try m.mods[4].function("tf_ling_copy_rows");
        m.add_i32 = try m.mods[2].function("tf_glm_add_i32");
        m.router = try cuda.grouped.Router.resolve(m.mods[3]);
        m.add = try m.mods[4].function("tf_ling_add");
        m.combine = try m.mods[4].function("tf_ling_combine");
        m.pattn = try m.mods[4].function("tf_ling_pattn");
        try m.pattn.allowDynamicShared(@import("block_mla_prompt.zig").smem);
        m.kvb = try m.mods[4].function("tf_ling_kvb");
        try m.kvb.allowDynamicShared(1024); // sm_120 adds a 1 KiB reserve to the 48 KiB of static tiles
        m.ling = try ops.Kernels.load(d);
        errdefer m.ling.unload();
        m.lane = try cuda.qmmf.Lane.load(d, @intCast(try ctx.attribute(.compute_capability_major)));
        errdefer m.lane.unload();
        m.prompt = try cuda.nvfp4.Prompt.load(d);
        errdefer m.prompt.unload();
        const x3 = try std.heap.page_allocator.create(Exl3);
        errdefer std.heap.page_allocator.destroy(x3);
        x3.dense = try cuda.exl3.Dense.load(d);
        errdefer x3.dense.unload();
        x3.experts = try cuda.exl3_experts.Experts.load(d);
        errdefer x3.experts.unload();
        x3.grouped = .{ .d = d, .kernels = &x3.experts };
        x3.tiles = try cuda.exl3.Dense.load(d);
        x3.tiles.?.implementation = .tiles;
        m.tq = try std.heap.page_allocator.create(cuda.tfq6.Kernels);
        errdefer std.heap.page_allocator.destroy(m.tq);
        m.tq.* = try cuda.tfq6.Kernels.load(d);
        m.x3 = x3;
        return m;
    }

    pub fn deinit(m: *Modules) void {
        for (&m.mods) |*x| x.unload();
        m.ling.unload();
        m.lane.unload();
        m.prompt.unload();
        m.x3.grouped.deinit();
        m.x3.experts.unload();
        if (m.x3.tiles) |*t| t.unload();
        m.x3.dense.unload();
        std.heap.page_allocator.destroy(m.x3);
        m.tq.unload();
        std.heap.page_allocator.destroy(m.tq);
        m.* = undefined;
    }

    pub fn set(m: *const Modules) glue.Set {
        return .{ .glue = &m.glue };
    }

    /// Every lane format's decode rows; nvfp4 prompt rows on the prompt GEMM; EXL3 on main's shared Dense.
    pub fn linear(m: *const Modules) cuda.qlinear.Linear {
        return .{ .lane = &m.lane, .nvfp4_prompt = &m.prompt, .exl3 = &m.x3.dense };
    }

    /// linear(), but EXL3 prompt rows on main's tensor-core tiles (exl3.md, Prompts).
    pub fn promptLinear(m: *const Modules) cuda.qlinear.Linear {
        return .{ .lane = &m.lane, .nvfp4_prompt = &m.prompt, .exl3 = if (m.x3.tiles != null) &m.x3.tiles.? else &m.x3.dense };
    }

    pub fn grouped(m: *const Modules) cuda.experts.Grouped {
        return .{ .exl3 = &m.x3.grouped };
    }
};

/// Decode rows up to this many take TFQ6's split-K partials (engine.shared_rows); more run unsplit.
const tfq_rows = 64;

/// Rows of TFQ6's widest input (16,384) its int8 activations hold at once: a prompt chunk's.
const tfq_a8_rows = 1024;

/// `t` on the bf16-activation kernels: an A8 pack keeps the same weight bytes, the flag only picks the kernel.
fn a16(t: cuda.tfq6.DenseWeight) cuda.tfq6.DenseWeight {
    var w = t;
    w.flags &= ~cuda.tfq6_format.flag_a8_hadamard;
    return w;
}

fn cdiv(a: usize, b: usize) u32 {
    return @intCast((a + b - 1) / b);
}

/// One forward's launches: the modules, the stream, prompt or decode kernels, the lane's split-K partials.
pub const Ops = struct {
    m: *const Modules,
    s: cuda.Stream,
    prompt: bool,
    part: u64,
    kda_wide: bool = true, // decode windows on KDA's three-kernel chain (bit-equal to the fused one, faster)
    // > 0: every MLA attention call runs this many chunks (a graph's; trailing ones merge as nothing)
    nch_fix: usize = 0,

    pub fn set(o: Ops) glue.Set {
        return o.m.set();
    }

    /// out [rows][n] bf16 = x rows (`ldx` apart) through `w` in whatever format it loaded.
    pub fn mm(o: Ops, p: Proj, x: u64, ldx: usize, rows: usize, out: u64) !void {
        const w = switch (p) {
            .ql => |q| q,
            .tfq => |t| return o.tfq(t, x, ldx, rows, out),
        };
        const in: cuda.qlinear.Rows = .{ .x = x, .ldx = ldx, .part = o.part };
        if (o.prompt) return o.m.promptLinear().prompt(o.s, w, in, out, rows) catch |err| switch (err) {
            // a matrix the tiles refuse: 128-row blocks
            error.CandidateFormat => o.m.linear().prompt(o.s, w, in, out, rows),
            else => err,
        };
        return o.m.linear().decode(o.s, w, in, out, rows);
    }

    /// A TFQ6 matrix: a window reads the weights once, and each of its rows equals plain decode's.
    fn tfq(o: Ops, t: cuda.tfq6.DenseWeight, x: u64, ldx: usize, rows: usize, out: u64) !void {
        if (o.prompt and t.prefersA8()) return o.tfqA8(t, x, ldx, rows, out);
        return o.tfqA16(t, x, ldx, rows, out, t.effN());
    }

    /// The A16 lanes of tfq into rows `ldo` apart.
    fn tfqA16(o: Ops, t: cuda.tfq6.DenseWeight, x: u64, ldx: usize, rows: usize, out: u64, ldo: usize) !void {
        const q = o.m.tq;
        if (o.prompt or rows > tfq_rows) return q.matvecDecodeA16(o.s, a16(t), x, ldx, out, ldo, rows, 1, false, false);
        return q.matvecDecodeA16Rows(o.s, a16(t), x, ldx, out, ldo, rows, 0, false, false);
    }

    /// An A8 pack's prompt rows rotated and rounded to int8, a scale per 128 columns, then the int8 tensor-core kernel.
    fn tfqA8(o: Ops, t: cuda.tfq6.DenseWeight, x: u64, ldx: usize, rows: usize, out: u64) !void {
        const q = o.m.tq;
        const xi = (q.x_i8 orelse return error.Tfq6ScratchNotReserved).ptr;
        const xs = (q.x_sc orelse return error.Tfq6ScratchNotReserved).ptr;
        const cap = q.x_i8_elems / t.k;
        if (cap == 0 or (cap < rows and ldx % 4 != 0)) return error.Tfq6ScratchNotReserved;
        const n = t.effN();
        var r: usize = 0;
        while (r < rows) : (r += cap) {
            const take = @min(cap, rows - r);
            try q.launchFwhtA8(o.s, x + r * ldx * 2, t.su, xi, xs, t.k, t.effK(), ldx, take, false);
            try q.prefillA8FromQuant(o.s, t, xi, xs, out + r * n * 2, n, take, false);
        }
    }

    /// `w` on the decode lane whatever the pass, as absorbOf made kv_b's copies: TFQ6 unsplit.
    pub fn lane(o: Ops, w: Proj, x: u64, ldx: usize, rows: usize, out: u64) !void {
        switch (w) {
            .ql => |q| try o.m.linear().decode(o.s, q, .{ .x = x, .ldx = ldx, .part = o.part }, out, rows),
            .tfq => |t| try o.m.tq.matvecDecodeA16(o.s, a16(t), x, ldx, out, t.effN(), rows, 1, false, false),
        }
    }

    /// Bytes [rows][row_bytes] from rows `src_pitch` apart into rows `dst_pitch` apart, as they are.
    pub fn copy(o: Ops, src: u64, src_pitch: usize, dst: u64, dst_pitch: usize, rows: usize, row_bytes: usize) !void {
        var a: cuda.Args = .{};
        inline for (.{ src, @as(c_longlong, @intCast(src_pitch)), dst, @as(c_longlong, @intCast(dst_pitch)), @as(c_int, @intCast(rows)), @as(c_int, @intCast(row_bytes)) }) |v| a.add(v);
        try cuda.launch.launch(o.m.copy_rows, .{ .grid = .{ .x = cdiv(row_bytes, 256 * 16), .y = @intCast(@max(1, @min(rows, 65535))) }, .block = .{ .x = 256 } }, o.s, &a);
    }

    /// A projection into columns col0 .. col0 + n of rows `stride` wide (bf16), through `tmp`.
    pub fn mmCols(o: Ops, w: Proj, x: u64, ldx: usize, rows: usize, tmp: u64, dst: u64, stride: usize, col0: usize) !void {
        switch (w) { // decode rows of a TFQ6 matrix go straight into place, the same bytes the copy would leave
            .tfq => |t| if (!o.prompt) return o.tfqA16(t, x, ldx, rows, dst + col0 * 2, stride),
            else => {},
        }
        const n = w.outputs();
        try o.mm(w, x, ldx, rows, tmp);
        try o.copy(tmp, n * 2, dst + col0 * 2, stride * 2, rows, n * 2);
    }

    /// out = bf16(x + y), n bf16 elements; out may alias either.
    pub fn add(o: Ops, x: u64, y: u64, out: u64, n: usize) !void {
        var a: cuda.Args = .{};
        inline for (.{ x, y, out, @as(i64, @intCast(n)) }) |v| a.add(v);
        try cuda.launch.launch(o.m.add, .{ .grid = .{ .x = cdiv(n, 256) }, .block = .{ .x = 256 } }, o.s, &a);
    }

    /// The head-wise gate: v [rows][heads][dv] times bf16 sigmoid of g [rows][g_stride] column h (cuda.mla).
    pub fn gate(o: Ops, v: u64, g: u64, g_stride: usize, rows: usize, heads: usize, dv: usize) !void {
        try o.m.ling.mla.gate(o.s, v, g, g_stride, rows, heads, dv);
    }

    /// The device i32 at `pos` plus `r` into `out`.
    pub fn addI32(o: Ops, pos: u64, r: usize, out: u64) !void {
        return o.addI32By(pos, @intCast(r), out);
    }

    /// The device i32 at `pos` plus `r`, which may be negative, into `out`.
    pub fn addI32By(o: Ops, pos: u64, r: i64, out: u64) !void {
        var a: cuda.Args = .{};
        inline for (.{ pos, @as(c_int, @intCast(r)), out }) |v| a.add(v);
        try cuda.launch.launch(o.m.add_i32, .{ .grid = .{ .x = 1 }, .block = .{ .x = 32 } }, o.s, &a);
    }
};

/// An MLA layer's kv_b as the absorbed path reads it, bf16: keys wk [heads][nope][lw] and values wv [heads][v][lw].
pub const Absorb = struct { wk: u64, wv: u64 };

/// Chunks a windowed attention's start moves by (Graph.windowBase).
pub const window_step = 8;

/// What the graph derives from the loaded weights: absorbed kv_b, each layer's slot, the rope table, a zero bias.
pub const Graph = struct {
    w: *const weights.Weights,
    store: weights.Store,
    slot: []u32, // loaded layer j's index among the loaded KDA layers, or among the MLA layers
    absorb: []Absorb, // by MLA slot
    kda_layers: usize,
    mla_layers: usize,
    freq: u64, // fp32 [32]: the rope's inv_freq
    rope_scale: f32 = 1, // YaRN's attention factor on cos and sin, 1 for the plain rope
    sm: f64 = 1, // YaRN's softmax scale factor (rope.smFactor), 1 for the plain rope
    split: ?Split = null, // the latent caches split over the ranks (state.zig), set by the engine
    table: u64 = 0, // a split's i32 [chunks]: each chunk's page in this rank's cache, the spare page for others'
    zero_bias: u64, // fp32 [experts]: select's bias without moe_router_enable_expert_bias
    tp: ?*const cuda.tp_group.Group = null, // TP=2: the ranks' group, set by the engine (each block's one reduce)
    window: usize = 0, // --mtp-window: the MTP layer's decode attention reads its newest keys only; 0: all

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *const Modules, s: cuda.Stream, w: *const weights.Weights) !Graph {
        const c = &w.config;
        var g: Graph = .{ .w = w, .store = .{ .gpa = gpa, .d = d }, .slot = try gpa.alloc(u32, w.layers.len), .absorb = &.{}, .kda_layers = 0, .mla_layers = 0, .freq = 0, .zero_bias = 0 };
        errdefer g.drop(weights.drains(s)); // a failed drain leaks the store: a queued decode may still use it
        for (w.layers, g.slot) |l, *x| switch (l.mixer) {
            .kda => {
                x.* = @intCast(g.kda_layers);
                g.kda_layers += 1;
            },
            .mla => {
                x.* = @intCast(g.mla_layers);
                g.mla_layers += 1;
            },
        };
        if (c.rope_dim != ops.rope_width or c.rope_style != .gptj) return error.RopeNotBuilt;
        const f = ops.ropeFreqs(c.rope_theta);
        g.freq = try g.store.keep(std.mem.sliceAsBytes(&f), "ling.rope.inv_freq");
        const zero = try gpa.alloc(u8, @as(usize, c.experts) * 4);
        defer gpa.free(zero);
        @memset(zero, 0);
        g.zero_bias = try g.store.keep(zero, "ling.zero_bias");
        // n x split-K stays under 32,768 floats a row (tfq6.pickSplitK); experts' room for 512 rows, more chunked
        if (w.tfq) try m.tq.reserve(tfq_a8_rows * 16384, tfq_rows * 32768);
        if (w.tfq) try m.tq.reserveMoe(512 * @as(usize, c.topk) * c.moe_inter);
        g.absorb = try gpa.alloc(Absorb, g.mla_layers);
        for (w.layers, g.slot) |l, x| if (l.mixer == .mla) {
            g.absorb[x] = try absorbOf(gpa, &g.store, m, s, c, l.mixer.mla.kv_b, l.index);
        };
        return g;
    }

    pub fn deinit(g: *Graph) void {
        g.drop(true);
    }

    /// YaRN in place of the plain rope: its inv_freq table, attention factor and softmax factor (rope.zig).
    pub fn useYarn(g: *Graph, y: rope.Yarn) !void {
        const f = rope.freqs(g.w.config.rope_theta, y);
        g.freq = try g.store.keep(std.mem.sliceAsBytes(&f), "ling.rope.yarn_inv_freq");
        g.rope_scale = @floatCast(rope.attentionFactor(y));
        g.sm = rope.smFactor(y);
    }

    /// MLA's softmax scale: qk_head_dim^-0.5, times YaRN's factor (exactly Config.smScale when it is 1).
    pub fn smScale(g: *const Graph) f32 {
        return @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(g.w.config.qkDim()))) * g.sm);
    }

    /// Chunks a windowed graph's attention skips at `pos`, in whole steps of `window_step`; 0 without a window.
    pub fn windowBase(g: *const Graph, pos: usize) usize {
        if (g.window == 0 or pos <= g.window) return 0;
        return (pos - g.window) / (latent.chunk * window_step) * window_step;
    }

    /// deinit, but the store's device buffers leaked unless `settled` (nothing queued can still use them).
    pub fn drop(g: *Graph, settled: bool) void {
        const gpa = g.store.gpa;
        gpa.free(g.slot);
        gpa.free(g.absorb);
        g.store.drop(settled);
        g.* = undefined;
    }
};

/// `b` freed, after draining `s` if work is `pending` on it; a failed drain leaks it (the device may still read it).
fn freeDrained(s: cuda.Stream, b: *cuda.DeviceBuffer, pending: bool) void {
    if (!pending or weights.drains(s)) b.free();
}

/// kv_b in its loaded format through the lane on identity rows: W^T [lw][heads (nope + v)], regrouped by head.
fn absorbOf(gpa: std.mem.Allocator, store: *weights.Store, m: *const Modules, s: cuda.Stream, c: *const Config, kv_b: Proj, index: u32) !Absorb {
    const lw: usize = c.kv_lora;
    const h: usize = c.mla_heads;
    const nope: usize = c.nope;
    const dv: usize = c.v_dim;
    const per = nope + dv;
    const n = h * per;
    if (kv_b.outputs() != n or kv_b.inputs() != lw) return error.UnexpectedTensor;
    const eye = try gpa.alloc(u16, lw * lw);
    defer gpa.free(eye);
    @memset(eye, 0);
    for (0..lw) |i| eye[i * lw + i] = 0x3f80; // bf16 1.0
    var pending = false; // the decode queued and not yet drained
    var x = try weights.uploaded(store.d, std.mem.sliceAsBytes(eye));
    defer freeDrained(s, &x, pending);
    var y = try cuda.DeviceBuffer.alloc(store.d, lw * n * 2);
    defer freeDrained(s, &y, pending);
    const lane = switch (kv_b) {
        .ql => |w| switch (w) {
            .fp8g, .nvfp4, .fp8, .bf16 => |q| q,
            else => return error.FormatNotBuilt,
        },
        .tfq => null,
    };
    var part = try cuda.DeviceBuffer.alloc(store.d, if (lane) |q| @max(16, m.lane.partBytes(lw, q)) else 16);
    defer freeDrained(s, &part, pending);
    pending = true;
    switch (kv_b) {
        .ql => |w| try m.linear().decode(s, w, .{ .x = x.ptr, .ldx = lw, .part = part.ptr }, y.ptr, lw),
        .tfq => |t| try m.tq.matvecDecodeA16(s, a16(t), x.ptr, lw, y.ptr, n, lw, 1, false, false),
    }
    try s.synchronize();
    pending = false;
    const t = try gpa.alloc(u16, lw * n);
    defer gpa.free(t);
    try y.download(0, std.mem.sliceAsBytes(t));
    const wk = try gpa.alloc(u16, h * nope * lw);
    defer gpa.free(wk);
    const wv = try gpa.alloc(u16, h * dv * lw);
    defer gpa.free(wv);
    for (0..h) |hd| for (0..per) |j| for (0..lw) |col| {
        const v = t[col * n + hd * per + j];
        if (j < nope) wk[(hd * nope + j) * lw + col] = v else wv[(hd * dv + j - nope) * lw + col] = v;
    };
    var b: [64]u8 = undefined;
    return .{
        .wk = try store.keep(std.mem.sliceAsBytes(wk), try std.fmt.bufPrint(&b, "ling.{d}.absorb.wk", .{index})),
        .wv = try store.keep(std.mem.sliceAsBytes(wv), try std.fmt.bufPrint(&b, "ling.{d}.absorb.wv", .{index})),
    };
}
