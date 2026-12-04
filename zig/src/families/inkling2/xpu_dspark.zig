//! Inkling 2's DSpark drafter on the Intel GPU (dspark.cl): the launch plan of its kernels around the projections.
const std = @import("std");
const config = @import("config.zig");

pub const Ptr = ?*anyopaque;

/// `p` moved `bytes` on.
pub fn at(p: Ptr, bytes: usize) Ptr {
    return @ptrFromInt(@intFromPtr(p) + bytes);
}

/// Rows of a block (the anchor and mask rows) and drafts a block gives: the lane's `Facts.depth` of a fixed block.
pub const block = 8;
pub const gamma = block - 1;
/// Keys one attention work-group reads, and the columns a draft step's chunk holds (dspark.cl KCH, STEPCH).
pub const key_chunk = 256;
pub const step_chunk = 4096;
/// Target taps a row carries: the three tapped visits and the final norm, mixed by the drafter's softmax rows.
pub const taps = 4;
/// Rows of a slot's saved taps: the host's prompt chunk (a verify window is at most 16 of them).
pub const win_rows = 64;
/// The fixed 8-key head of the kernels: dspark.cl's 24 query heads over 8 key heads of 128.
pub const heads = 24;
pub const kv_heads = 8;
pub const head_dim = 128;
/// Room a local ring keeps past the window: a prompt window's tail (the engine's `ring_d` is 1024 + this).
pub const ring_extra = 64;
pub const eps: f32 = 1e-6;

/// What dspark.cl is built for (its C, RANK and VOCAB defines) and the checkpoint's layer layout.
pub const Geometry = struct {
    hidden: u32,
    inter: u32,
    layers: u32,
    rank: u32,
    window: u32,
    vocab: u32,
    unpadded_vocab: u32,
    local: [8]bool,
    tap_ids: [16]u32,
    tap_count: u32,

    /// The compiled drafter: Mini's width, three layers (the middle one global), rank 256.
    pub const compiled_hidden = 2304;
    pub const compiled_vocab = 201024;
    pub const compiled_unpadded = 200058;

    /// The geometry of a config's draft head; refuses a checkpoint without one or one the kernels are not built for.
    pub fn fromConfig(c: *const config.Config) error{Inkling2Drafter}!Geometry {
        const m = c.mtp orelse return error.Inkling2Drafter;
        if (c.text.hidden != compiled_hidden or c.text.vocab != compiled_vocab or c.text.unpadded_vocab != compiled_unpadded) return error.Inkling2Drafter;
        if (m.q_heads != heads or m.kv_heads != kv_heads or m.head_dim != head_dim or m.block != block or m.rank != 256) return error.Inkling2Drafter;
        if (m.layers == 0 or m.layers > 8 or m.inter % 16 != 0 or m.taps_n != taps) return error.Inkling2Drafter;
        // the last tap is the final norm, which has no visit of its own
        if (m.taps[taps - 1] != c.text.visitCount()) return error.Inkling2Drafter;
        return .{
            .hidden = c.text.hidden,
            .inter = m.inter,
            .layers = m.layers,
            .rank = m.rank,
            .window = m.window,
            .vocab = c.text.vocab,
            .unpadded_vocab = c.text.unpadded_vocab,
            .local = m.local,
            .tap_ids = m.taps,
            .tap_count = m.taps_n,
        };
    }

    /// Chunks of draft logits a step scans: dspark.cl STEPCH columns each over the real tokens (padding is masked).
    pub fn chunks(g: Geometry) u32 {
        return (g.unpadded_vocab + step_chunk - 1) / step_chunk;
    }

    /// Keys a local layer's ring holds: the window and the tail room, a multiple of 64.
    pub fn localRing(g: Geometry) u32 {
        return std.mem.alignForward(u32, g.window + ring_extra, 64);
    }

    /// A layer's ring at a context of `cap` tokens: local layers the window ring, a global layer the whole context.
    pub fn ring(g: Geometry, layer: u32, cap: u32) u32 {
        return if (g.local[layer]) g.localRing() else std.mem.alignForward(u32, cap, 64);
    }

    /// Chunks of one attention call over at most `cap` context keys and a block: the splits the partials are sized for.
    pub fn splits(cap: u32) u32 {
        return (cap + block + key_chunk - 1) / key_chunk + 1;
    }

    /// Device bytes of one slot's drafter state: the rings of every layer (K and V), f_rnn and the saved window taps.
    pub fn slotBytes(g: Geometry, cap: u32) u64 {
        var n: u64 = @as(u64, g.hidden) * 2 + @as(u64, taps) * win_rows * g.hidden * 2;
        for (0..g.layers) |l| n += 2 * @as(u64, kv_heads) * g.ring(@intCast(l), cap) * head_dim * 2;
        return n;
    }

    /// Device bytes of the split partials at a context of `cap` tokens (shared by the slots: one draft runs at a time).
    pub fn contextBytes(cap: u32) u64 {
        return @as(u64, kv_heads) * splits(cap) * block * 3 * (head_dim * 4 + 2 * 4);
    }

    /// First position a prompt chunk ending at `end` still keeps in a local ring (older rows can never be read).
    pub fn keepFrom(g: Geometry, layer: u32, end: u32) u32 {
        const reach = g.window + ring_extra / 2; // 1056 with the window of 1024
        return if (g.local[layer] and end > reach) end - reach else 0;
    }

    /// Lowest key a block at position `p` reads in `layer`: a local layer's window back from the anchor.
    pub fn lowKey(g: Geometry, layer: u32, p: u32) u32 {
        return if (g.local[layer] and p > g.window) p - g.window else 0;
    }
};

/// What a launch of the plan is: one of dspark.cl's kernels, or a projection through ink2_proj (X2's GEMMs).
pub const Launch = enum { mix, addnorm, embed, prep, attn, merge, silu, rnn_in, gates, step_a, step_b, gemm };

/// Absorbing committed rows: per layer a mix, the context K and V projection, a prep. Returns the steps (3 a layer).
pub fn absorbPlan(g: Geometry, out: []Launch) usize {
    var i: usize = 0;
    for (0..g.layers) |_| {
        for ([_]Launch{ .mix, .gemm, .prep }) |s| {
            out[i] = s;
            i += 1;
        }
    }
    return i;
}

/// Drafting `steps` tokens: the block pass, the base logits through the target's head, a Markov step a draft.
pub fn draftPlan(g: Geometry, steps: u32, out: []Launch) usize {
    var i: usize = 0;
    const put = struct {
        fn at(o: []Launch, n: *usize, s: Launch) void {
            o[n.*] = s;
            n.* += 1;
        }
    }.at;
    put(out, &i, .embed);
    for (0..g.layers) |_| {
        for ([_]Launch{ .addnorm, .gemm, .prep, .attn, .merge, .gemm, .addnorm, .gemm, .silu, .gemm }) |s| put(out, &i, s);
    }
    put(out, &i, .addnorm); // the final norm
    put(out, &i, .gemm); // base logits of the block's rows through the target's head
    for (0..steps) |_| {
        for ([_]Launch{ .rnn_in, .gemm, .gates, .gemm, .step_a, .step_b }) |s| put(out, &i, s);
    }
    return i;
}

pub const Mix = struct {
    rows: u32,
    taps: Ptr, // bf16, tap t of row r at [(t * tap_stride + r) * hidden]
    tap_stride: u32,
    alpha: Ptr, // fp32 [4]: softmax of one fuse_weight row, rounded to bf16
    w: Ptr, // the layer's dflare norm, bf16 [hidden]
    out: Ptr, // bf16 [rows][hidden]
};

pub const AddNorm = struct {
    rows: u32,
    x: Ptr,
    resid: Ptr,
    w: Ptr,
    out: Ptr,
    add: bool, // false: resid = x
};

pub const Embed = struct { tok: Ptr, table: Ptr, norm: Ptr, mask: Ptr, out: Ptr };

/// A block's (or context's) per-head norms and rope. `nq` 0 is a context pass (K and V only).
pub const Prep = struct {
    rows: u32,
    nq: u32,
    q: Ptr,
    k: Ptr,
    v: Ptr,
    qw: Ptr,
    kw: Ptr,
    q_out: Ptr,
    kc: Ptr,
    vc: Ptr,
    pos0: u32,
    ring: u32,
    keep_from: u32,
};

pub const Attn = struct { q: Ptr, kc: Ptr, vc: Ptr, ring: u32, lo: u32, hi: u32, po: Ptr, pml: Ptr };

pub const Rnn = struct { prev: Ptr, w1: Ptr, state: Ptr, hid: Ptr, f: Ptr, x: Ptr };

pub const Pick = struct { base: Ptr, fold: Ptr, fold_b: Ptr, pv: Ptr, pid: Ptr, ps: Ptr, tok: Ptr, conf: Ptr };

/// Dev: Context, Module, Kernel, Stream; load, unload, kernel, deinit, dispatch(kernel, ...).
pub fn Dspark(comptime Dev: type) type {
    return struct {
        pub const Kernels = struct {
            geometry: Geometry,
            mod: Dev.Module,
            mix: Dev.Kernel,
            addnorm: Dev.Kernel,
            embed: Dev.Kernel,
            prep: Dev.Kernel,
            attn: Dev.Kernel,
            merge: Dev.Kernel,
            silu: Dev.Kernel,
            rnn_in: Dev.Kernel,
            gates: Dev.Kernel,
            step_a: Dev.Kernel,
            step_b: Dev.Kernel,

            const names = .{
                .{ "mix", "dsp_mix", 256 },
                .{ "addnorm", "dsp_addnorm", 256 },
                .{ "embed", "dsp_embed", 256 },
                .{ "prep", "dsp_prep", 64 },
                .{ "attn", "dsp_attn", 128 },
                .{ "merge", "dsp_merge", 128 },
                .{ "silu", "dsp_silu", 256 },
                .{ "rnn_in", "dsp_rnn_in", 256 },
                .{ "gates", "dsp_gates", 256 },
                .{ "step_a", "dsp_step_a", 256 },
                .{ "step_b", "dsp_step_b", 16 },
            };

            pub fn load(ctx: *const Dev.Context, image: []const u8, geometry: Geometry) !Kernels {
                if (image.len == 0) return error.BuiltWithoutKernels;
                var k: Kernels = undefined;
                k.geometry = geometry;
                k.mod = try Dev.load(ctx, image);
                errdefer Dev.unload(&k.mod);
                var made: usize = 0;
                errdefer {
                    inline for (names, 0..) |n, i| {
                        if (i < made) Dev.deinit(&@field(k, n[0]));
                    }
                }
                inline for (names) |n| {
                    @field(k, n[0]) = try Dev.kernel(k.mod, n[1], .{ n[2], 1, 1 });
                    made += 1;
                }
                return k;
            }

            pub fn unload(k: *Kernels) void {
                inline for (names) |n| Dev.deinit(&@field(k, n[0]));
                Dev.unload(&k.mod);
                k.* = undefined;
            }
        };

        fn cdiv(a: u32, b: u32) u32 {
            return (a + b - 1) / b;
        }

        /// A work-group a row: the taps' weighted sum, normed.
        pub fn mix(k: *const Kernels, s: Dev.Stream, m: Mix) !void {
            if (m.rows == 0) return error.Inkling2Rows;
            try Dev.dispatch(k.mix, s, .{ m.rows, 1, 1 }, .{ m.taps, @as(i32, @intCast(m.tap_stride)), m.alpha, m.w, m.out, eps });
        }

        /// A work-group a row: resid = x (or x + resid), out = its norm.
        pub fn addnorm(k: *const Kernels, s: Dev.Stream, a: AddNorm) !void {
            if (a.rows == 0) return error.Inkling2Rows;
            try Dev.dispatch(k.addnorm, s, .{ a.rows, 1, 1 }, .{ a.x, a.resid, a.w, a.out, @as(i32, @intFromBool(a.add)), eps });
        }

        /// The block's input: the anchor's normed embedding then the mask rows.
        pub fn embed(k: *const Kernels, s: Dev.Stream, e: Embed) !void {
            try Dev.dispatch(k.embed, s, .{ block, 1, 1 }, .{ e.tok, e.table, e.norm, e.mask, e.out, eps });
        }

        /// A work-group a (row, head): the queries, the keys, the values stored at position % ring.
        pub fn prep(k: *const Kernels, s: Dev.Stream, p: Prep) !void {
            if (p.rows == 0 or p.ring == 0 or p.nq > heads) return error.Inkling2Rows;
            try Dev.dispatch(k.prep, s, .{ p.rows, p.nq + 2 * kv_heads, 1 }, .{
                p.q,                      p.k,                             p.v,  p.qw,                       p.kw,
                p.q_out,                  p.kc,                            p.vc, @as(i32, @intCast(p.pos0)), @as(i32, @intCast(p.ring)),
                @as(i32, @intCast(p.nq)), @as(i32, @intCast(p.keep_from)), eps,
            });
        }

        /// The block's rows over keys [lo, hi): a group a key head and chunk, the partials folded by `merge`.
        pub fn attn(k: *const Kernels, s: Dev.Stream, a: Attn) !void {
            if (a.hi <= a.lo or a.ring == 0) return error.Inkling2Keys;
            const ns = cdiv(a.hi - a.lo, key_chunk);
            try Dev.dispatch(k.attn, s, .{ kv_heads, ns, 1 }, .{ a.q, a.kc, a.vc, @as(i32, @intCast(a.ring)), @as(i32, @intCast(a.lo)), @as(i32, @intCast(a.hi)), @as(i32, @intCast(ns)), a.po, a.pml });
        }

        /// The chunks' partials folded in order: a group a (row, head); `splits` is what `attn` ran.
        pub fn merge(k: *const Kernels, s: Dev.Stream, po: Ptr, pml: Ptr, splits_: u32, out: Ptr) !void {
            if (splits_ == 0) return error.Inkling2Keys;
            try Dev.dispatch(k.merge, s, .{ block * heads, 1, 1 }, .{ po, pml, @as(i32, @intCast(splits_)), out });
        }

        pub fn silu(k: *const Kernels, s: Dev.Stream, gate: Ptr, up: Ptr, out: Ptr, n: u32) !void {
            if (n == 0) return error.Inkling2Rows;
            try Dev.dispatch(k.silu, s, .{ cdiv(n, 256), 1, 1 }, .{ gate, up, out, @as(i32, @intCast(n)) });
        }

        /// The Markov step's input row.
        pub fn rnnIn(k: *const Kernels, s: Dev.Stream, r: Rnn) !void {
            try Dev.dispatch(k.rnn_in, s, .{ 1, 1, 1 }, .{ r.prev, r.w1, r.state, r.hid, r.f, r.x });
        }

        /// The state and the latent from rnn_proj's output and bias.
        pub fn gates(k: *const Kernels, s: Dev.Stream, pr: Ptr, bias: Ptr, state: Ptr, latent: Ptr) !void {
            try Dev.dispatch(k.gates, s, .{ 1, 1, 1 }, .{ pr, bias, state, latent });
        }

        /// One step's pick: the chunks' bests (`step_a`), then the token and its chance (`step_b`).
        pub fn step(k: *const Kernels, s: Dev.Stream, st: Pick) !void {
            const n = k.geometry.chunks();
            try Dev.dispatch(k.step_a, s, .{ n, 1, 1 }, .{ st.base, st.fold, st.fold_b, st.pv, st.pid, st.ps });
            try Dev.dispatch(k.step_b, s, .{ 1, 1, 1 }, .{ st.pv, st.pid, st.ps, @as(i32, @intCast(n)), st.tok, st.conf });
        }
    };
}

test {
    _ = @import("xpu_dspark_test.zig");
}
