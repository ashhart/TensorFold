//! Muse-Glimmer ViT CUDA graph plan (host only): exact-shape buckets, workspace, keys, an LRU table, the guard.
const std = @import("std");
const vcfg = @import("vision_config.zig");

pub const Error = error{ InvalidVisionGrid, UnsupportedVisionHeadDim, VisionGraphOverflow, VisionGraphSlab };

/// The tower's dimensions as `Vision.validateConfig` admits them: head dim 96, merge 2, out = 4 x hidden.
pub const Geometry = struct {
    hidden: u32,
    inter: u32,
    heads: u32,
    head_dim: u32,
    layers: u32,
    proj: u32,
    out: u32,
    text: u32,
    patch_in: u32,
    grid_t: u32,
    pos_h: u32,
    pos_w: u32,
    use_ij: bool,
    ln_eps: f32,
    norm_eps: f32,
    full: [vcfg.max_vision_layers]bool,

    pub fn of(c: *const vcfg.VisionConfig) Error!Geometry {
        if (c.pos_emb_height == 0 or c.pos_emb_width == 0) return error.InvalidVisionGrid;
        if (c.hidden_size == 0 or c.intermediate_size == 0 or c.num_attention_heads == 0 or c.num_hidden_layers == 0 or
            c.num_hidden_layers > vcfg.max_vision_layers or c.patch_size == 0 or c.patch_temporal == 0 or
            c.projector_hidden_size == 0 or c.text_hidden_size == 0) return error.InvalidVisionGrid;
        if (c.merge_size != 2) return error.InvalidVisionGrid;
        const out = std.math.mul(u32, c.hidden_size, 4) catch return error.InvalidVisionGrid;
        if (c.out_hidden_size != out) return error.InvalidVisionGrid;
        if (c.hidden_size % c.num_attention_heads != 0 or c.headDim() != 96) return error.UnsupportedVisionHeadDim;
        const in = try mul(&.{ c.patch_temporal, 3, c.patch_size, c.patch_size });
        const patch_in = std.math.cast(u32, in) orelse return error.VisionGraphOverflow;
        return .{
            .hidden = c.hidden_size,
            .inter = c.intermediate_size,
            .heads = c.num_attention_heads,
            .head_dim = c.headDim(),
            .layers = c.num_hidden_layers,
            .proj = c.projector_hidden_size,
            .out = out,
            .text = c.text_hidden_size,
            .patch_in = patch_in,
            .grid_t = c.patch_temporal,
            .pos_h = c.pos_emb_height,
            .pos_w = c.pos_emb_width,
            .use_ij = c.use_ij_pos_encoding,
            .ln_eps = c.layer_norm_eps,
            .norm_eps = c.perception_norm_eps,
            .full = c.is_full_layer,
        };
    }
};

/// One encode's grid: patches gh x gw, and pool 2 for a video group pooled 2 x 2 before the pixel shuffle.
pub const Shape = struct {
    gh: u32,
    gw: u32,
    pool: u32 = 1,

    /// The eager encode's refusals: zero or odd grids, a grid the merge and pool do not divide, an unknown pool.
    pub fn check(s: Shape) Error!void {
        if (s.gh == 0 or s.gw == 0 or (s.pool != 1 and s.pool != 2)) return error.InvalidVisionGrid;
        if (s.gh % (2 * s.pool) != 0 or s.gw % (2 * s.pool) != 0) return error.InvalidVisionGrid;
        _ = try s.patches();
    }

    pub fn patches(s: Shape) Error!u32 {
        return std.math.mul(u32, s.gh, s.gw) catch error.VisionGraphOverflow;
    }

    /// Rows after the optional pool, as the pixel shuffle reads them.
    pub fn pooled(s: Shape) [2]u32 {
        return .{ s.gh / s.pool, s.gw / s.pool };
    }

    pub fn outTokens(s: Shape) u32 {
        const p = s.pooled();
        return (p[0] / 2) * (p[1] / 2);
    }
};

/// Device buffers a launch names: the arena's parts, then the weight slab, the caller's output, GEMM workspace.
pub const Buf = enum(u8) { pixels, x_a, x_b, q, k, v, mlp, ad1, ad2, perm, inv_perm, seg, cos, sin, slab, dst, workspace };
pub const arena_parts: usize = @backingInt(Buf.sin) + 1;
pub const arena_align: u64 = 256;

pub fn alignUp(v: u64, a: u64) Error!u64 {
    const sum = std.math.add(u64, v, a - 1) catch return error.VisionGraphOverflow;
    return sum & ~(a - 1);
}

pub fn add(x: u64, y: u64) Error!u64 {
    return std.math.add(u64, x, y) catch error.VisionGraphOverflow;
}

pub fn mul(xs: []const u64) Error!u64 {
    var p: u64 = 1;
    for (xs) |x| p = std.math.mul(u64, p, x) catch return error.VisionGraphOverflow;
    return p;
}

/// One persistent workspace for a bucket: every transient buffer `encode` allocates, at fixed 256-byte offsets.
pub const Arena = struct {
    size: [arena_parts]u64,
    offset: [arena_parts]u64,
    bytes: u64,

    pub fn init(g: *const Geometry, s: Shape) Error!Arena {
        try s.check();
        const n: u64 = try s.patches();
        const cap_tok: u64 = @max(1, n / 4);
        const half: u64 = g.head_dim / 2;
        const row = try mul(&.{ n, g.hidden, 2 });
        var a: Arena = .{ .size = undefined, .offset = undefined, .bytes = 0 };
        a.size[@backingInt(Buf.pixels)] = try mul(&.{ n, g.patch_in, 4 });
        for ([_]Buf{ .x_a, .x_b, .q, .k, .v }) |b| a.size[@backingInt(b)] = row;
        a.size[@backingInt(Buf.mlp)] = @max(try mul(&.{ n, g.inter, 2 }), try mul(&.{ cap_tok, @max(g.out, g.text), 2 }));
        a.size[@backingInt(Buf.ad1)] = try mul(&.{ cap_tok, g.proj, 2 });
        a.size[@backingInt(Buf.ad2)] = a.size[@backingInt(Buf.ad1)];
        a.size[@backingInt(Buf.perm)] = try mul(&.{ n, 4 });
        a.size[@backingInt(Buf.inv_perm)] = a.size[@backingInt(Buf.perm)];
        a.size[@backingInt(Buf.seg)] = try mul(&.{ n, 2, 4 });
        a.size[@backingInt(Buf.cos)] = try mul(&.{ n, half, 4 });
        a.size[@backingInt(Buf.sin)] = a.size[@backingInt(Buf.cos)];
        var at: u64 = 0;
        for (&a.offset, a.size) |*o, sz| {
            o.* = try alignUp(at, arena_align);
            at = std.math.add(u64, o.*, sz) catch return error.VisionGraphOverflow;
        }
        a.bytes = at;
        return a;
    }

    pub fn part(a: *const Arena, b: Buf) struct { offset: u64, size: u64 } {
        std.debug.assert(@backingInt(b) < arena_parts);
        return .{ .offset = a.offset[@backingInt(b)], .size = a.size[@backingInt(b)] };
    }
};

/// Where a captured graph's buffers live; `dst` is the one pointer a replay may change (a patched node parameter).
pub const Bindings = struct { arena: u64, slab: u64, workspace: u64, dst: u64 };

/// A captured graph's identity: the exact shape, the tower width, every fixed address, and the table's epoch.
pub const Key = struct {
    patches: u32,
    grid_t: u32,
    gh: u32,
    gw: u32,
    pool: u32,
    hidden: u32,
    arena: u64,
    slab: u64,
    workspace: u64,
    epoch: u64,

    pub fn of(g: *const Geometry, s: Shape, b: Bindings, epoch: u64) Error!Key {
        try s.check();
        return .{ .patches = try s.patches(), .grid_t = g.grid_t, .gh = s.gh, .gw = s.gw, .pool = s.pool, .hidden = g.hidden, .arena = b.arena, .slab = b.slab, .workspace = b.workspace, .epoch = epoch };
    }

    pub fn eql(a: Key, b: Key) bool {
        return std.meta.eql(a, b);
    }
};

pub const Settings = struct {
    on: bool = false, // off by default: every encode runs eagerly, exactly as without this plan
    max_patches: u32 = 16384, // the largest exact shape a graph holds (4096 image tokens of 4 patches each)
};

/// What a capture needs from the encode's surroundings; either missing sends the encode down the eager path.
pub const Env = struct {
    pinned_weights: bool = false, // the slab's host sources are page-locked, so their copies can be graph nodes
    warm_plans: bool = false, // every GEMM plan of this shape exists, so a capture creates none mid-capture
};

pub const Eager = enum { off, over_cap, pageable_weights, cold_plans };
pub const Route = union(enum) { graph, eager: Eager };

/// The guard: a shape the eager encode refuses is refused here too; every other doubt runs eagerly.
pub fn route(set: Settings, g: *const Geometry, s: Shape, env: Env) Error!Route {
    _ = try Arena.init(g, s);
    if (!set.on) return .{ .eager = .off };
    if (try s.patches() > set.max_patches) return .{ .eager = .over_cap };
    if (!env.pinned_weights) return .{ .eager = .pageable_weights };
    if (!env.warm_plans) return .{ .eager = .cold_plans };
    return .graph;
}

/// Captured graphs by key, `max` at most: a miss takes the first free entry, else the least recently used one.
pub fn Table(comptime Payload: type, comptime max: usize) type {
    return struct {
        const Self = @This();
        pub const Entry = struct { key: Key, used: u64, payload: Payload };
        pub const Miss = struct { slot: usize, evicted: ?Payload };
        pub const Lookup = union(enum) { hit: usize, miss: Miss };

        entries: [max]?Entry = @splat(null),
        tick: u64 = 0,
        epoch: u64 = 0,
        stats: struct { hits: u64 = 0, misses: u64 = 0, evictions: u64 = 0, dropped: u64 = 0 } = .{},

        /// A hit refreshes the entry's age; a miss frees a slot (its evicted payload is the caller's to release).
        pub fn lookup(t: *Self, key: Key) Lookup {
            t.tick += 1;
            for (&t.entries, 0..) |*e, i| if (e.*) |*x| if (x.key.eql(key)) {
                x.used = t.tick;
                t.stats.hits += 1;
                return .{ .hit = i };
            };
            t.stats.misses += 1;
            var slot: usize = 0;
            var oldest: u64 = std.math.maxInt(u64);
            for (t.entries, 0..) |e, i| {
                const x = e orelse return .{ .miss = .{ .slot = i, .evicted = null } };
                if (x.used < oldest) {
                    oldest = x.used;
                    slot = i;
                }
            }
            const evicted = t.entries[slot].?.payload;
            t.entries[slot] = null;
            t.stats.evictions += 1;
            return .{ .miss = .{ .slot = slot, .evicted = evicted } };
        }

        /// Holds a capture in the slot its miss freed; a failed capture fills nothing and the slot stays free.
        pub fn fill(t: *Self, slot: usize, key: Key, payload: Payload) void {
            std.debug.assert(t.entries[slot] == null);
            t.entries[slot] = .{ .key = key, .used = t.tick, .payload = payload };
        }

        pub fn get(t: *Self, slot: usize) *Payload {
            return &t.entries[slot].?.payload;
        }

        pub fn count(t: *const Self) usize {
            var n: usize = 0;
            for (t.entries) |e| n += @intFromBool(e != null);
            return n;
        }

        /// A new epoch (weights, workspace or GEMM plans changed): held payloads go to `out` and are dropped.
        pub fn advance(t: *Self, out: *[max]Payload) []Payload {
            var n: usize = 0;
            for (&t.entries) |*e| if (e.*) |x| {
                out[n] = x.payload;
                n += 1;
                e.* = null;
            };
            t.epoch += 1;
            t.stats.dropped += n;
            return out[0..n];
        }
    };
}
