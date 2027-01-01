//! Ling-3.1-flash's weights on CUDA (TP=1 or a TP=2 rank's share): EXL3 packs, or bf16 for checks, layer by layer.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const names = @import("names.zig");
const routing = @import("route.zig");
pub const proj = @import("weights_proj.zig");
pub const cuts = @import("weights_cut.zig");
pub const fuse = @import("weights_fuse.zig");
pub const size = @import("weights_size.zig");

const Config = config.Config;
const Role = names.Role;
pub const Proj = proj.Proj;
pub const Mlp = proj.Mlp;
pub const Routed = proj.Routed;
pub const Store = proj.Store;
pub const drains = proj.drains;
pub const uploaded = proj.uploaded;

/// KDA: full-rank projections, optional fused qkv/fg, short convs as #804 chain reads them, decay, norm.
pub const Kda = struct {
    q: Proj,
    k: Proj,
    v: Proj,
    qkv: ?Proj = null, // optional fused [3 * n, D] replacing separate q, k, v launches
    b: Proj, // beta, a row per head
    f: Proj, // the decay's full-rank projection
    g: Proj, // the output gate's full-rank projection
    fg: ?Proj = null, // optional fused [2 * n, D] replacing separate f, g launches
    o: Proj,
    conv: u64, // fp32 [3 heads dk][taps]: q_conv1d | k_conv1d | v_conv1d
    conv_right: u64 = 0, // fp32 [3 heads dk][3]: LLaDA3 right conv1d (0 if absent)
    a_log: u64, // fp32 [heads]
    dt_bias: u64, // fp32 [heads dk]
    o_norm: u64, // bf16 [dk]
};

/// Ling-3.3 CSA indexer weights (replicated on each TP rank, BF16/FP32).
pub const Indexer = struct {
    wq_b: Proj, // [idx_heads * idx_dim, q_lora or hidden]
    wk: Proj, // [idx_dim, hidden]
    weights_proj: Proj, // [idx_heads, hidden]
    k_norm_w: u64, // fp32 [idx_dim]
    k_norm_b: u64, // fp32 [idx_dim] (zeroed if RMSNorm)
    wk_gate: ?Proj = null, // [idx_dim, hidden]
    wk_gate_ape: u64 = 0, // fp32 [ratio, idx_dim] (zeroed if unweighted)
};

/// MLA: q through q_lora pair (or q_proj), latent kv pair, kv_b or w_kc/w_vc, head gate, output, CSA indexer.
pub const Mla = struct {
    q: ?Proj = null, // without q_lora_rank
    q_a: ?Proj = null,
    q_a_norm: u64 = 0, // bf16 [q_lora]
    q_b: ?Proj = null,
    kv_a: Proj, // [kv_lora + rope, hidden]
    kv_a_norm: u64, // bf16 [kv_lora]
    kv_b: ?Proj = null, // [heads (nope + v), kv_lora] (Ling-3.1/3.2)
    wk: u64 = 0, // bf16 [heads][nope][kv_lora] directly from w_kc (Ling-3.3)
    wv: u64 = 0, // bf16 [heads][v][kv_lora] transposed from w_vc (Ling-3.3)
    gate: ?Proj = null, // head_wise: [heads, hidden]
    o: Proj,
    indexer: ?Indexer = null,
};

pub const Mixer = union(config.Kind) { kda: Kda, mla: Mla };

/// A MoE block: bf16 router and its pick bias, routed experts, the shared expert as projections, SwiGLU limits.
pub const Moe = struct {
    router: u64, // bf16 [experts][hidden], as GLM's router kernel reads it
    bias: u64, // fp32 [experts], 0 without moe_router_enable_expert_bias
    routed: Routed,
    shared: ?Mlp,
    experts: usize, // total routed experts in the model (or partial test count)
    e_lo: u32 = 0, // EP start expert on this rank (0 when not EP)
    local_experts: u32 = 0, // EP local expert count (0 or experts when not EP)
    shared_limit: f32,
};

pub const Ffn = union(enum) { dense: Mlp, moe: Moe };

pub const Layer = struct { index: u32, attn_norm: u64, mlp_norm: u64, mixer: Mixer, ffn: Ffn };

pub const Options = struct {
    globals: bool = true, // embedding, final norm and head
    experts: ?usize = null, // the first n routed experts of each MoE layer only (tests on a partial checkpoint)
    rank: u32 = 0, // a TP rank of `world`: heads, widths and the head's vocabulary cut (weights_cut)
    world: u32 = 1,
};

pub const Weights = struct {
    config: Config, // this rank's share (weights_cut.rankConfig): every width the forward runs at
    rank: u32 = 0,
    world: u32 = 1,
    store: Store,
    embed: u64 = 0, // bf16 [vocab][hidden]
    norm: u64 = 0,
    head: ?Proj = null, // null when tied: the embedding's rows
    layers: []Layer = &.{},

    pub fn deinit(w: *Weights) void {
        w.drop(true);
    }

    /// deinit, but the device buffers leaked unless `settled` (nothing queued can still read them).
    pub fn drop(w: *Weights, settled: bool) void {
        w.store.gpa.free(w.layers);
        w.store.drop(settled);
        w.* = undefined;
    }

    /// Layer `i` among the loaded ones.
    pub fn layer(w: *const Weights, i: u32) ?*const Layer {
        for (w.layers) |*l| if (l.index == i) return l;
        return null;
    }
};

const Loader = struct {
    r: proj.Reader,
    c: *const Config, // the checkpoint's whole shapes
    opts: Options,
    buf: [192]u8 = undefined,

    /// This rank's even share of `total`, or null at TP=1 (the uncut path).
    fn share(L: *const Loader, total: usize) ?cuts.Span {
        return if (L.opts.world == 1) null else cuts.even(total, L.opts.rank, L.opts.world);
    }

    /// Linear `role` of layer i, output rows cut to this rank's share (`out`) or its input columns (else).
    fn cutLin(L: *Loader, i: u32, role: Role, out: bool) !Proj {
        const nk = names.dims(L.c, role).linear;
        const s = L.share(if (out) nk[0] else nk[1]) orelse return L.lin(i, role);
        return cuts.linear(&L.r, try L.module(i, role), nk[0], nk[1], if (out) .{ .out = &.{s} } else .{ .in = s });
    }

    fn module(L: *Loader, i: u32, role: Role) ![]const u8 {
        return names.moduleName(&L.buf, i, role, null);
    }

    /// Linear `role` of layer i at names.dims' [n, k].
    fn lin(L: *Loader, i: u32, role: Role) !Proj {
        const nk = names.dims(L.c, role).linear;
        return L.r.linear(try L.module(i, role), nk[0], nk[1]);
    }

    /// A norm (`.weight`) or bare tensor (A_log, dt_bias, expert_bias) of names.numel values, as `to`.
    fn small(L: *Loader, i: u32, role: Role, to: core.checkpoint.DType) !u64 {
        var b: [200]u8 = undefined;
        const m = try L.module(i, role);
        const bare = role == .kda_a_log or role == .kda_dt_bias or role == .router_bias;
        return L.r.small(if (bare) m else try std.fmt.bufPrint(&b, "{s}.weight", .{m}), names.numel(L.c, role), to);
    }

    /// The MLP of gate, up and down `role`s under `prefix`, fusing gate+up when format allows.
    fn mlp(L: *Loader, prefix: []const u8, gate: Role, uncut: bool) !Mlp {
        const nk = names.dims(L.c, gate).linear;
        const s: ?cuts.Span = if (uncut) null else L.share(nk[0]);
        var gb: [192]u8 = undefined;
        var ub: [192]u8 = undefined;
        var db: [192]u8 = undefined;
        var lb: [192]u8 = undefined;
        const gn = try std.fmt.bufPrint(&gb, "{s}gate_proj", .{prefix});
        const un = try std.fmt.bufPrint(&ub, "{s}up_proj", .{prefix});
        const dn = try std.fmt.bufPrint(&db, "{s}down_proj", .{prefix});
        const down = if (s) |sp| try cuts.linear(&L.r, dn, nk[1], nk[0], .{ .in = sp }) else try L.r.linear(dn, nk[1], nk[0]);
        if (try fuse.loadFused(&L.r, try std.fmt.bufPrint(&lb, "{s}gate_up_proj", .{prefix}), &.{ gn, un }, nk[0], nk[1], s)) |gu| {
            return .{ .gate = gu, .up = gu, .down = down, .gate_up = gu };
        }
        const g_w = if (s) |sp| try cuts.linear(&L.r, gn, nk[0], nk[1], .{ .out = &.{sp} }) else try L.r.linear(gn, nk[0], nk[1]);
        const u_w = if (s) |sp| try cuts.linear(&L.r, un, nk[0], nk[1], .{ .out = &.{sp} }) else try L.r.linear(un, nk[0], nk[1]);
        return .{ .gate = g_w, .up = u_w, .down = down };
    }

    fn kda(L: *Loader, i: u32) !Kda {
        const n = names.dims(L.c, .kda_q_conv).conv[0];
        const d: usize = L.c.hidden;
        var b: [96]u8 = undefined;
        var cb: [96]u8 = undefined;
        const qkv_trellis = try std.fmt.bufPrint(&b, "model.layers.{d}.attention.qkv_proj.trellis", .{i});
        if (L.c.quant == .exl3 and L.r.ck.has(qkv_trellis)) return L.kdaFused(i, n);
        const pfx = try std.fmt.bufPrint(&b, "model.layers.{d}.attention.", .{i});
        const cname = try std.fmt.bufPrint(&cb, "model.layers.{d}.attention.conv", .{i});
        var rb: [128]u8 = undefined;
        var crb: [128]u8 = undefined;
        const has_r = L.c.has_soldiff and L.r.ck.has(try std.fmt.bufPrint(&rb, "{s}q_conv1d_right.weight", .{pfx}));
        const crname = try std.fmt.bufPrint(&crb, "model.layers.{d}.attention.conv_right", .{i});
        const s = L.share(n);
        var qb: [192]u8 = undefined;
        var kb: [192]u8 = undefined;
        var vb: [192]u8 = undefined;
        var fb: [192]u8 = undefined;
        var gb: [192]u8 = undefined;
        var lb: [192]u8 = undefined;
        const qn = try names.moduleName(&qb, i, .kda_q, null);
        const kn = try names.moduleName(&kb, i, .kda_k, null);
        const vn = try names.moduleName(&vb, i, .kda_v, null);
        const fn_ = try names.moduleName(&fb, i, .kda_f, null);
        const gn = try names.moduleName(&gb, i, .kda_g, null);
        const qkv = try fuse.loadFused(&L.r, try std.fmt.bufPrint(&lb, "{s}qkv_fused", .{pfx}), &.{ qn, kn, vn }, n, d, s);
        const fg = try fuse.loadFused(&L.r, try std.fmt.bufPrint(&lb, "{s}fg_fused", .{pfx}), &.{ fn_, gn }, n, d, s);
        return .{
            .q = qkv orelse try L.cutLin(i, .kda_q, true),
            .k = qkv orelse try L.cutLin(i, .kda_k, true),
            .v = qkv orelse try L.cutLin(i, .kda_v, true),
            .qkv = qkv,
            .b = try L.cutLin(i, .kda_b, true),
            .f = fg orelse try L.cutLin(i, .kda_f, true),
            .g = fg orelse try L.cutLin(i, .kda_g, true),
            .fg = fg,
            .o = try L.cutLin(i, .kda_o, false),
            .conv = if (s) |sp| try cuts.convsUnfused(&L.r, pfx, n, L.c.conv, sp, cname) else try L.r.convs(pfx, n, cname),
            .conv_right = if (has_r) (if (s) |sp| try cuts.convsUnfusedRight(&L.r, pfx, n, sp, crname) else try L.r.convsRight(pfx, n, crname)) else 0,
            .a_log = if (L.share(L.c.kda_heads)) |sp| try cuts.small(&L.r, try L.module(i, .kda_a_log), names.numel(L.c, .kda_a_log), .f32, sp) else try L.small(i, .kda_a_log, .f32),
            .dt_bias = if (s) |sp| try cuts.small(&L.r, try L.module(i, .kda_dt_bias), n, .f32, sp) else try L.small(i, .kda_dt_bias, .f32),
            .o_norm = try L.small(i, .kda_o_norm, .bf16),
        };
    }

    /// EXL3 KDA layout: q|k|v fused (qkv_proj viewed per head block by columns), conv1d fused q|k|v.
    fn kdaFused(L: *Loader, i: u32, n: usize) !Kda {
        const d: usize = L.c.hidden;
        var b: [96]u8 = undefined;
        const h = n / L.opts.world; // this rank's heads x 128 of each of q, k, v
        const lo = L.opts.rank * h;
        const sp = [3]cuts.Span{ .{ .lo = lo, .hi = lo + h }, .{ .lo = n + lo, .hi = n + lo + h }, .{ .lo = 2 * n + lo, .hi = 2 * n + lo + h } };
        const qkv_name = try std.fmt.bufPrint(&b, "model.layers.{d}.attention.qkv_proj", .{i});
        const qkv = if (L.opts.world == 1) try L.r.linear(qkv_name, 3 * n, d) else try cuts.linear(&L.r, qkv_name, 3 * n, d, .{ .out = &sp });
        const w = switch (qkv) {
            .exl3 => |x| x,
            else => return error.UnexpectedTensor, // a bf16 pack keeps q, k and v apart (the other path)
        };
        const conv = try std.fmt.bufPrint(&b, "model.layers.{d}.attention.conv1d.weight", .{i});
        const t = try L.r.ck.get(conv);
        if (t.numel() != 3 * n * L.c.conv or (t.dtype != .bf16 and t.dtype != .f32 and t.dtype != .f16)) {
            std.log.err("{s}: {t} {any}, expected {d} x {d} values", .{ conv, t.dtype, t.shape[0..t.rank], 3 * n, L.c.conv });
            return error.UnexpectedTensor;
        }
        if (L.opts.world > 1) return .{
            .q = .{ .exl3 = try w.columns(0, @intCast(h)) },
            .k = .{ .exl3 = try w.columns(@intCast(h), @intCast(h)) },
            .v = .{ .exl3 = try w.columns(@intCast(2 * h), @intCast(h)) },
            .qkv = qkv,
            .b = try L.cutLin(i, .kda_b, true),
            .f = try L.cutLin(i, .kda_f, true),
            .g = try L.cutLin(i, .kda_g, true),
            .o = try L.cutLin(i, .kda_o, false),
            .conv = try cuts.convs(&L.r, conv, 3 * n, L.c.conv, &sp),
            .a_log = try cuts.small(&L.r, try L.module(i, .kda_a_log), names.numel(L.c, .kda_a_log), .f32, L.share(L.c.kda_heads).?),
            .dt_bias = try cuts.small(&L.r, try L.module(i, .kda_dt_bias), n, .f32, L.share(n).?),
            .o_norm = try L.small(i, .kda_o_norm, .bf16),
        };
        var host: std.ArrayList(u8) = .empty;
        defer host.deinit(L.r.gpa);
        try proj.append(L.r.gpa, &host, t, .f32);
        return .{
            .q = .{ .exl3 = try w.columns(0, @intCast(n)) },
            .k = .{ .exl3 = try w.columns(@intCast(n), @intCast(n)) },
            .v = .{ .exl3 = try w.columns(@intCast(2 * n), @intCast(n)) },
            .qkv = qkv,
            .b = try L.lin(i, .kda_b),
            .f = try L.lin(i, .kda_f),
            .g = try L.lin(i, .kda_g),
            .o = try L.lin(i, .kda_o),
            .conv = try L.r.store.keep(host.items, conv),
            .a_log = try L.small(i, .kda_a_log, .f32),
            .dt_bias = try L.small(i, .kda_dt_bias, .f32),
            .o_norm = try L.small(i, .kda_o_norm, .bf16),
        };
    }

    /// Load Ling-3.3 absorbed w_kc [H, nope, kv_lora] and w_vc [H, kv_lora, v_dim] -> head-sliced wk, wv^T.
    fn loadWkcWvc(L: *Loader, i: u32) !AbsorbedWkcWvc {
        const hs = L.share(L.c.mla_heads) orelse cuts.Span{ .lo = 0, .hi = L.c.mla_heads };
        return loadAbsorbedWkcWvc(&L.r, i, hs);
    }

    fn loadIndexer(L: *Loader, i: u32) !Indexer {
        const c = L.c;
        const d: usize = c.index_head_dim;
        const wq_b = try L.lin(i, .idx_wq_b);
        const wk = try L.lin(i, .idx_wk);
        const weights_proj = try L.lin(i, .idx_weights_proj);
        const k_norm_w = try L.small(i, .idx_k_norm_w, .f32);
        var b: [128]u8 = undefined;
        const k_norm_b = if (c.index_k_norm_layernorm)
            try L.r.small(try std.fmt.bufPrint(&b, "model.layers.{d}.attention.indexer.k_norm.bias", .{i}), d, .f32)
        else zero_b: {
            const z = try L.r.gpa.alloc(u8, d * 4);
            defer L.r.gpa.free(z);
            @memset(z, 0);
            break :zero_b try L.r.store.keep(z, try std.fmt.bufPrint(&b, "ling.{d}.idx.k_norm_zero", .{i}));
        };
        const wk_gate: ?Proj = if (c.index_weighted_pooling) try L.lin(i, .idx_wk_gate) else null;
        const ape_n: usize = @as(usize, c.index_compress_ratio) * d;
        const wk_gate_ape = if (c.index_weighted_pooling)
            try L.r.small(try std.fmt.bufPrint(&b, "model.layers.{d}.attention.indexer.wk_gate_ape", .{i}), ape_n, .f32)
        else zero_a: {
            const z = try L.r.gpa.alloc(u8, ape_n * 4);
            defer L.r.gpa.free(z);
            @memset(z, 0);
            break :zero_a try L.r.store.keep(z, try std.fmt.bufPrint(&b, "ling.{d}.idx.ape_zero", .{i}));
        };
        return .{
            .wq_b = wq_b,
            .wk = wk,
            .weights_proj = weights_proj,
            .k_norm_w = k_norm_w,
            .k_norm_b = k_norm_b,
            .wk_gate = wk_gate,
            .wk_gate_ape = wk_gate_ape,
        };
    }

    fn mla(L: *Loader, i: u32) !Mla {
        const c = L.c;
        var wb: [96]u8 = undefined;
        const has_wkc = L.r.ck.has(try std.fmt.bufPrint(&wb, "model.layers.{d}.attention.w_kc", .{i}));
        var m: Mla = .{
            .kv_a = try L.lin(i, .mla_kv_a),
            .kv_a_norm = try L.small(i, .mla_kv_a_norm, .bf16),
            .o = try L.cutLin(i, .mla_o, false),
        };
        if (has_wkc) {
            const ab = try L.loadWkcWvc(i);
            m.wk = ab.wk;
            m.wv = ab.wv;
        } else m.kv_b = try L.cutLin(i, .mla_kv_b, true);
        if (c.q_lora > 0) {
            m.q_a = try L.lin(i, .mla_q_a);
            m.q_a_norm = try L.small(i, .mla_q_a_norm, .bf16);
            m.q_b = try L.cutLin(i, .mla_q_b, true);
        } else m.q = try L.cutLin(i, .mla_q, true);
        if (c.head_gate) m.gate = try L.cutLin(i, .mla_gate, true);
        if (c.hasCsaIndexer()) m.indexer = try L.loadIndexer(i);
        return m;
    }

    fn moe(L: *Loader, i: u32) !Moe {
        const c = L.c;
        const route = try L.module(i, .router);
        var rb: [128]u8 = undefined;
        const has_trellis = L.r.ck.has(try std.fmt.bufPrint(&rb, "{s}.trellis", .{route}));
        const has_fp8 = L.r.ck.has(try std.fmt.bufPrint(&rb, "{s}.weight_scale_inv", .{route}));
        if (has_trellis or has_fp8) {
            std.log.err("{s} is quantized: the routing kernels read a bf16 router", .{route});
            return error.QuantizedRouter;
        }
        const count = @min(c.experts, L.opts.experts orelse c.experts);
        const ep = cuts.epRouted(c.*, L.opts.world);
        const local_e: u32 = @intCast(if (ep) count / L.opts.world else count);
        const e_lo: u32 = if (ep) L.opts.rank * local_e else 0;
        const sh_r0 = cuts.sharedRank0Only(c.*, L.opts.world);
        const lim = @import("cuda.zig").limits(c, i);
        var b: [96]u8 = undefined;
        const x = names.dims(c, .expert_gate).linear;
        return .{
            .router = try L.small(i, .router, .bf16),
            .bias = if (c.expert_bias) try routerBias(&L.r, i) else 0,
            .routed = try L.r.experts(i, count, x[0], x[1], lim.routed, if (ep) null else L.share(x[0]), L.opts.rank, L.opts.world),
            .shared = if (c.shared_inter > 0 and (!sh_r0 or L.opts.rank == 0))
                try L.mlp(try std.fmt.bufPrint(&b, "model.layers.{d}.mlp.shared_experts.", .{i}), .shared_gate, sh_r0)
            else
                null,
            .experts = count,
            .e_lo = e_lo,
            .local_experts = local_e,
            .shared_limit = lim.shared,
        };
    }

    fn layer(L: *Loader, i: u32) !Layer {
        const c = L.c;
        var b: [64]u8 = undefined;
        return .{
            .index = i,
            .attn_norm = try L.small(i, .attn_norm, .bf16),
            .mlp_norm = try L.small(i, .mlp_norm, .bf16),
            .mixer = switch (c.kind(i)) {
                .kda => .{ .kda = try L.kda(i) },
                .mla => .{ .mla = try L.mla(i) },
            },
            .ffn = if (c.isMoe(i)) .{ .moe = try L.moe(i) } else .{ .dense = try L.mlp(try std.fmt.bufPrint(&b, "model.layers.{d}.mlp.", .{i}), .dense_gate, false) },
        };
    }
};

/// Layer i's expert bias as fp32, refused by name when a routing group holds +inf and -inf (it scores NaN).
pub fn routerBias(r: *proj.Reader, i: u32) !u64 {
    var b: [96]u8 = undefined;
    const m = try names.moduleName(&b, i, .router_bias, null);
    const t = try r.ck.get(m);
    var v: [routing.max_experts]f32 = undefined;
    if (t.numel() == r.c.experts) { // else small refuses it by name
        for (v[0..r.c.experts], 0..) |*x, e| x.* = proj.value(t, e) catch return r.small(m, r.c.experts, .f32);
        routing.checkBias(v[0..r.c.experts], routing.Shape.of(r.c)) catch |err| {
            if (!@import("builtin").is_test) std.log.err("{s}: a routing group holds both a +inf and a -inf bias, so its score is NaN", .{m});
            return err;
        };
    }
    return r.small(m, r.c.experts, .f32);
}

/// Load backbone `layers` from `ck` in stored format (blocking `stream`); NVFP4 is refused.
pub fn load(gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, pack: *const cuda.modelopt.Packer, ck: *core.Checkpoint, c: Config, layers: []const u32, opts: Options) !Weights {
    if (c.quant == .nvfp4) {
        std.log.err("a {t} checkpoint: Ling on CUDA loads bf16, FP8 block-128, EXL3 and FITQ 2.0 packs; NVFP4 is not loaded yet", .{c.quant});
        return error.LingFormat;
    }
    var why: config.Why = .{};
    const rc = cuts.rankConfig(c, opts.world, &why) catch |err| {
        std.log.err("{s}", .{why.text()});
        return err;
    };
    if (opts.world == 0 or opts.rank >= opts.world) return error.BadRank;
    var w: Weights = .{ .config = rc, .rank = opts.rank, .world = opts.world, .store = .{ .gpa = gpa, .d = d } };
    const full = c; // the loader reads the file's shapes; the forward runs the rank's
    var L: Loader = .{ .r = .{ .gpa = gpa, .stream = stream, .pack = pack, .ck = ck, .c = &full, .store = &w.store }, .c = &full, .opts = opts };
    errdefer w.store.drop(L.r.settled()); // the packers' outputs freed only once nothing queued writes them
    const out = try gpa.alloc(Layer, layers.len);
    errdefer gpa.free(out);
    for (layers, out) |i, *l| {
        if (i >= c.layers) return error.BadLayer;
        l.* = try L.layer(i);
        ck.release(); // a layer's pages out of the cache before the next: the GPU shares this memory
    }
    w.layers = out;
    if (!opts.globals) return w;
    const e = try ck.get("model.word_embeddings.weight");
    const vd = names.dims(&w.config, .embed).linear;
    if (!e.is(.bf16, &vd)) {
        std.log.err("model.word_embeddings: {t} {any}, expected bf16 {any}", .{ e.dtype, e.shape[0..e.rank], vd });
        return error.UnexpectedTensor;
    }
    w.embed = try w.store.keep(e.bytes, "model.word_embeddings.weight");
    w.norm = try L.r.small("model.norm.weight", names.numel(&w.config, .final_norm), .bf16);
    const hd = names.dims(&w.config, .lm_head).linear;
    if (!c.tie) w.head = if (L.share(hd[0])) |s| try cuts.linear(&L.r, "lm_head", hd[0], hd[1], .{ .out = &.{s} }) else try L.r.linear("lm_head", hd[0], hd[1]);
    return w;
}

/// KDA's head_dim (keys and values; v_head_dim is MLA's) and taps against cuda.kda: the one check, at open.
pub fn kdaGeometry(c: *const Config, why: *config.Why) error{KdaGeometry}!void {
    cuda.kda.geometry(c.kda_dim, c.kda_dim, c.conv) catch |err| {
        why.set("head_dim {d}, short_conv_kernel_size {d}: the KDA kernels take {d}-wide heads and {d} taps", .{ c.kda_dim, c.conv, cuda.kda.dk, cuda.kda.taps });
        return err;
    };
}

/// Parse config.json (plus optional hf_quant_config.json) and validate KDA geometry without opening shards.
pub fn readConfig(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, why: *config.Why) !Config {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const cwd = std.Io.Dir.cwd();
    const json = try cwd.readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "config.json" }), a, .limited(64 << 20));
    const hf = cwd.readFileAlloc(io, try std.fs.path.join(a, &.{ dir, "hf_quant_config.json" }), a, .limited(1 << 22)) catch null;
    var c = try config.parseWith(gpa, json, hf, why);
    try kdaGeometry(&c, why);
    return c;
}

pub const Opened = struct { ck: core.Checkpoint, c: Config };

/// Open checkpoint shards for an already-parsed Config and populate `mtp` when omitted in config.json.
pub fn openModel(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, parsed: Config, why: *config.Why) !Opened {
    var c = parsed;
    if (c.quant == .fitq2) {
        var fwhy: core.fitq.Why = .{};
        var ck = core.fitq.v2.openCheckpoint(core.Checkpoint, gpa, io, dir, .{
            .why = &fwhy,
            .verify_payload = false,
        }) catch |err| {
            why.set("FITQ 2.0 checkpoint: {s}", .{fwhy.text()});
            return err;
        };
        if (!c.mtp_given) c.mtp = mtpLayers(&ck, c.layers);
        return .{ .ck = ck, .c = c };
    }
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    if (!c.mtp_given) c.mtp = mtpLayers(&ck, c.layers);
    return .{ .ck = ck, .c = c };
}

/// load() from a checkpoint directory: config.json (and hf_quant_config.json, if any) read there too.
pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, why: *config.Why) !Opened {
    return openModel(gpa, io, dir, try readConfig(gpa, io, dir, why), why);
}

pub const AbsorbedWkcWvc = struct { wk: u64, wv: u64 };

/// Validate and load Ling-3.3 BF16 absorbed w_kc and w_vc for head span `hs`.
pub fn loadAbsorbedWkcWvc(r: *proj.Reader, i: u32, hs: cuts.Span) !AbsorbedWkcWvc {
    const c = r.c;
    const h_full: usize = c.mla_heads;
    const nope: usize = c.nope;
    const lw: usize = c.kv_lora;
    const dv: usize = c.v_dim;
    if (hs.lo > hs.hi or hs.hi > h_full) return error.UnexpectedTensor;
    const h_rank = hs.len();
    var kb: [96]u8 = undefined;
    var vb: [96]u8 = undefined;
    const kname = try std.fmt.bufPrint(&kb, "model.layers.{d}.attention.w_kc", .{i});
    const vname = try std.fmt.bufPrint(&vb, "model.layers.{d}.attention.w_vc", .{i});
    const tk = try r.ck.get(kname);
    const tv = try r.ck.get(vname);
    const kc_bytes = h_full * nope * lw * 2;
    const vc_bytes = h_full * lw * dv * 2;
    if (tk.dtype != .bf16 or tk.rank != 3 or tk.shape[0] != h_full or tk.shape[1] != nope or tk.shape[2] != lw or tk.bytes.len != kc_bytes) {
        std.log.warn("{s}: {t} {any}, expected bf16 [{d}, {d}, {d}]", .{ kname, tk.dtype, tk.shape[0..tk.rank], h_full, nope, lw });
        return error.UnexpectedTensor;
    }
    if (tv.dtype != .bf16 or tv.rank != 3 or tv.shape[0] != h_full or tv.shape[1] != lw or tv.shape[2] != dv or tv.bytes.len != vc_bytes) {
        std.log.warn("{s}: {t} {any}, expected bf16 [{d}, {d}, {d}]", .{ vname, tv.dtype, tv.shape[0..tv.rank], h_full, lw, dv });
        return error.UnexpectedTensor;
    }
    const wk_host = try r.gpa.alloc(u16, h_rank * nope * lw);
    defer r.gpa.free(wk_host);
    const per = nope * lw * 2;
    @memcpy(std.mem.sliceAsBytes(wk_host), tk.bytes[hs.lo * per .. hs.hi * per]);
    const wv_host = try r.gpa.alloc(u16, h_rank * dv * lw);
    defer r.gpa.free(wv_host);
    for (0..h_rank) |hr| {
        const hd = hs.lo + hr;
        const src_h = hd * lw * dv;
        const dst_h = hr * dv * lw;
        for (0..lw) |rr| for (0..dv) |dd| {
            const si = src_h + rr * dv + dd;
            wv_host[dst_h + dd * lw + rr] = std.mem.readInt(u16, tv.bytes[2 * si ..][0..2], .little);
        };
    }
    var nb: [64]u8 = undefined;
    return .{
        .wk = try r.store.keep(std.mem.sliceAsBytes(wk_host), try std.fmt.bufPrint(&nb, "ling.{d}.absorb.wk", .{i})),
        .wv = try r.store.keep(std.mem.sliceAsBytes(wv_host), try std.fmt.bufPrint(&nb, "ling.{d}.absorb.wv", .{i})),
    };
}

/// MTP layers a config that names none leaves out (Ling-3.2-flash ships one): 1 when layer `layers` has enorm.
pub fn mtpLayers(ck: *const core.Checkpoint, layers: u32) u32 {
    if (layers >= config.max_layers) return 0; // the per-layer tables hold no more
    var b: [64]u8 = undefined;
    const name = std.fmt.bufPrint(&b, "model.layers.{d}.enorm.weight", .{layers}) catch return 0;
    return @intFromBool(ck.has(name));
}

test "the MTP layer a config leaves out is found by its enorm, within the layer tables" {
    const io = std.testing.io;
    for ([_][2]u32{ .{ 2, 1 }, .{ config.max_layers - 1, 1 }, .{ config.max_layers, 0 } }) |x| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const head = try std.fmt.allocPrint(std.testing.allocator, "{{\"model.layers.{d}.enorm.weight\":{{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,4]}}}}", .{x[0]});
        defer std.testing.allocator.free(head);
        var len: [8]u8 = undefined;
        std.mem.writeInt(u64, &len, head.len, .little);
        const file = try std.mem.concat(std.testing.allocator, u8, &.{ &len, head, "\x00\x00\x00\x00" });
        defer std.testing.allocator.free(file);
        try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = file });
        const dir = try tmp.dir.realPathFileAlloc(io, ".", std.testing.allocator);
        defer std.testing.allocator.free(dir);
        var ck = try core.Checkpoint.openModel(std.testing.allocator, io, dir);
        defer ck.close();
        try std.testing.expectEqual(x[1], mtpLayers(&ck, x[0]));
        try std.testing.expectEqual(@as(u32, 0), mtpLayers(&ck, x[0] - 1));
    }
}
