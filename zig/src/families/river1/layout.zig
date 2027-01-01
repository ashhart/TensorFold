//! River-1 safetensors layout and Engram metadata admission, derived from `config.zig`.
const std = @import("std");
const st = @import("safetensors");
const config = @import("config.zig");

pub const DType = st.DType;

/// Exact byte size of `riverai-org/River-1-Base` across all 2,949 tensors (254 shards).
pub const base_total_bytes: u64 = 5_323_221_972_324;
pub const base_tensor_count: usize = 2949;

pub const Group = enum { global, attention, sconv, moe, shared, engram };

pub const Tensor = struct {
    name: []const u8,
    group: Group,
    dtype: DType,
    rank: u8,
    shape: [3]u64,

    pub fn dims(self: *const Tensor) []const u64 {
        return self.shape[0..self.rank];
    }

    pub fn byteSize(self: *const Tensor) !u64 {
        var elems: u64 = 1;
        for (self.dims()) |d| elems = std.math.mul(u64, elems, d) catch return error.River1SizeOverflow;
        const bpe: u64 = switch (self.dtype) {
            .bf16 => 2,
            .f32 => 4,
            else => return error.River1TensorDtype,
        };
        return std.math.mul(u64, elems, bpe) catch return error.River1SizeOverflow;
    }
};

pub const Found = struct {
    dtype: DType,
    rank: u8,
    shape: [3]u64,
};

pub const Diag = struct {
    buf: [160]u8 = undefined,
    len: usize = 0,

    pub fn name(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }

    fn set(self: *Diag, text: []const u8) void {
        self.len = @min(text.len, self.buf.len);
        @memcpy(self.buf[0..self.len], text[0..self.len]);
    }
};

const Builder = struct {
    a: std.mem.Allocator,
    list: std.ArrayList(Tensor) = .empty,

    fn add(self: *Builder, group: Group, prefix: []const u8, suffix: []const u8, dtype: DType, shape: []const u64) !void {
        if (shape.len == 0 or shape.len > 3) return error.River1TensorShape;
        var t: Tensor = .{ .name = undefined, .group = group, .dtype = dtype, .rank = @intCast(shape.len), .shape = @splat(0) };
        @memcpy(t.shape[0..shape.len], shape);
        t.name = try std.fmt.allocPrint(self.a, "{s}{s}", .{ prefix, suffix });
        try self.list.append(self.a, t);
    }

    fn addGatedNorm(self: *Builder, group: Group, prefix: []const u8, hidden: u64, rank: u64) !void {
        try self.add(group, prefix, "norm.weight", .bf16, &.{hidden});
        try self.add(group, prefix, "gated_norm.w_down", .bf16, &.{ hidden, rank });
        try self.add(group, prefix, "gated_norm.w_up", .bf16, &.{ rank, hidden });
    }

    fn addMhc(self: *Builder, group: Group, prefix: []const u8, streams: u64, proj_rows: u64, proj_cols: u64) !void {
        try self.add(group, prefix, "mhc.projection", .f32, &.{ proj_rows, proj_cols });
        try self.add(group, prefix, "mhc.pre_bias", .f32, &.{streams});
        try self.add(group, prefix, "mhc.post_bias", .f32, &.{streams});
        try self.add(group, prefix, "mhc.residual_bias", .f32, &.{ streams, streams });
        try self.add(group, prefix, "mhc.scale", .f32, &.{3});
    }

    fn addSconv(self: *Builder, group: Group, prefix: []const u8, kind: []const u8, kernel: usize, width: u64) !void {
        for (0..kernel) |k| {
            var suf: [48]u8 = undefined;
            const s = try std.fmt.bufPrint(&suf, "{s}.weight.{d}", .{ kind, k });
            try self.add(group, prefix, s, .bf16, &.{width});
        }
    }
};

/// Every tensor `cfg` implies in deterministic order; names and slice live in `a`.
pub fn expected(a: std.mem.Allocator, cfg: config.Config) ![]Tensor {
    try config.consistent(cfg);
    var b: Builder = .{ .a = a };
    const h: u64 = @intCast(cfg.hidden);
    const v: u64 = @intCast(cfg.vocab);
    const gr: u64 = @intCast(cfg.gated_norm_rank);
    const s: u64 = @intCast(cfg.mhc.streams);
    const mhc_cols = std.math.mul(u64, s, h) catch return error.River1SizeOverflow;
    const mhc_rows = std.math.mul(u64, s, s + 2) catch return error.River1SizeOverflow;

    try b.add(.global, "", "token_embed", .bf16, &.{ v, h });
    try b.add(.global, "", "output_proj", .bf16, &.{ h, v });
    try b.addGatedNorm(.global, "embed.", h, gr);
    try b.addGatedNorm(.global, "final.", h, gr);
    try b.add(.global, "final.", "mhc.projection", .f32, &.{ s, mhc_cols });
    try b.add(.global, "final.", "mhc.bias", .f32, &.{s});
    try b.add(.global, "final.", "mhc.scale", .f32, &.{1});

    const nq: u64 = @intCast(cfg.attn.heads);
    const q_dim = std.math.mul(u64, nq, @as(u64, @intCast(cfg.attn.head_dim))) catch return error.River1SizeOverflow;
    const local_kv = std.math.mul(u64, @as(u64, @intCast(cfg.attn.local_kv_heads)), @as(u64, @intCast(cfg.attn.head_dim))) catch return error.River1SizeOverflow;
    const g_lat: u64 = @intCast(cfg.attn.global_mla_latent_dim);
    const g_kv = std.math.mul(u64, @as(u64, @intCast(cfg.attn.global_mla_kv_heads)), @as(u64, @intCast(cfg.attn.global_mla_head_dim))) catch return error.River1SizeOverflow;
    const lat: u64 = @intCast(cfg.moe.latent_dim);
    const ne: u64 = @intCast(cfg.moe.num_experts);
    const ei: u64 = @intCast(cfg.moe.expert_intermediate);
    const si: u64 = @intCast(cfg.moe.shared_intermediate);
    const e_dim: u64 = @intCast(cfg.engram.dim);
    const e_wkv_rows = std.math.mul(u64, e_dim, @as(u64, @intCast((cfg.engram.max_ngram - 1) * cfg.engram.heads))) catch return error.River1SizeOverflow;
    const e_wkv_cols = std.math.mul(u64, s + 1, h) catch return error.River1SizeOverflow;

    for (0..cfg.layers) |i| {
        var lp_buf: [32]u8 = undefined;
        const lp = try std.fmt.bufPrint(&lp_buf, "layers.{d}.", .{i});
        var ap_buf: [40]u8 = undefined;
        const ap = try std.fmt.bufPrint(&ap_buf, "{s}attn.", .{lp});
        var mp_buf: [40]u8 = undefined;
        const mp = try std.fmt.bufPrint(&mp_buf, "{s}mlp.", .{lp});

        try b.addGatedNorm(.attention, ap, h, gr);
        try b.addMhc(.attention, ap, s, mhc_rows, mhc_cols);
        try b.add(.attention, ap, "attn_gate", .bf16, &.{ h, nq });
        try b.add(.attention, ap, "w_q", .bf16, &.{ h, q_dim });
        try b.add(.attention, ap, "w_o", .bf16, &.{ q_dim, h });
        if (cfg.isGlobalLayer(i)) {
            try b.add(.attention, ap, "w_c", .bf16, &.{ h, g_lat });
            try b.add(.attention, ap, "w_k", .bf16, &.{ g_lat, g_kv });
            try b.add(.attention, ap, "w_v", .bf16, &.{ g_lat, g_kv });
            try b.addSconv(.sconv, ap, "sconv_c", cfg.attn.short_conv_kernel, g_lat);
        } else {
            try b.add(.attention, ap, "w_k", .bf16, &.{ h, local_kv });
            try b.add(.attention, ap, "w_v", .bf16, &.{ h, local_kv });
            try b.addSconv(.sconv, ap, "sconv_k", cfg.attn.short_conv_kernel, local_kv);
        }
        try b.addSconv(.sconv, lp, "sconv_attn", cfg.attn.short_conv_kernel, h);
        try b.addSconv(.sconv, lp, "sconv_mlp", cfg.attn.short_conv_kernel, h);

        try b.addGatedNorm(.moe, mp, h, gr);
        try b.addMhc(.moe, mp, s, mhc_rows, mhc_cols);
        const router_dt: DType = if (i < cfg.moe.router_fp32_first_layers) .f32 else .bf16;
        try b.add(.moe, mp, "router", router_dt, &.{ h, ne });
        try b.add(.moe, mp, "router_bias", .f32, &.{ne});
        try b.add(.moe, mp, "w_latent_down", .bf16, &.{ h, lat });
        try b.add(.moe, mp, "latent_norm.weight", .bf16, &.{lat});
        try b.add(.moe, mp, "w_latent_up", .bf16, &.{ lat, h });
        try b.add(.moe, mp, "expert_mlp.w_gate", .bf16, &.{ ne, lat, ei });
        try b.add(.moe, mp, "expert_mlp.w_up", .bf16, &.{ ne, lat, ei });
        try b.add(.moe, mp, "expert_mlp.w_down", .bf16, &.{ ne, ei, lat });

        for (0..cfg.moe.num_shared_experts) |sh| {
            var sp_buf: [48]u8 = undefined;
            const sp = try std.fmt.bufPrint(&sp_buf, "{s}shared.{d}.", .{ lp, sh });
            try b.add(.shared, sp, "w_gate", .bf16, &.{ h, si });
            try b.add(.shared, sp, "w_up", .bf16, &.{ h, si });
            try b.add(.shared, sp, "w_down", .bf16, &.{ si, h });
        }

        if (cfg.engramSlot(i)) |slot| {
            var ep_buf: [48]u8 = undefined;
            const ep = try std.fmt.bufPrint(&ep_buf, "{s}engram.", .{lp});
            try b.add(.engram, ep, "table", .bf16, &.{ cfg.engram.table_rows[slot], e_dim });
            try b.add(.engram, ep, "wkv", .bf16, &.{ e_wkv_rows, e_wkv_cols });
            try b.add(.engram, ep, "q", .bf16, &.{ s, h });
            try b.add(.engram, ep, "k", .bf16, &.{ s, h });
        }
    }
    return b.list.toOwnedSlice(a);
}

/// Checked total safetensors payload bytes implied by `cfg`.
pub fn totalBytes(gpa: std.mem.Allocator, cfg: config.Config) !u64 {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const list = try expected(arena.allocator(), cfg);
    var sum: u64 = 0;
    for (list) |*t| sum = std.math.add(u64, sum, try t.byteSize()) catch return error.River1SizeOverflow;
    return sum;
}

/// Verifies `source` (`find(name) !?Found` and `keys()`) holds exactly the tensors, shapes, and dtypes of `cfg`.
pub fn check(gpa: std.mem.Allocator, cfg: config.Config, source: anytype, diag: ?*Diag) !void {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const want = try expected(a, cfg);
    var names: std.StringHashMapUnmanaged(void) = .empty;
    try names.ensureTotalCapacity(a, @intCast(want.len));
    for (want) |*t| {
        if (names.fetchPutAssumeCapacity(t.name, {}) != null) unreachable;
        errdefer note(diag, t.name);
        const found = (try source.find(t.name)) orelse return error.MissingRiver1Tensor;
        if (found.rank != t.rank or !std.mem.eql(u64, found.shape[0..found.rank], t.dims()))
            return error.River1TensorShape;
        if (found.dtype != t.dtype) return error.River1TensorDtype;
    }
    var it = source.keys();
    while (it.next()) |name| if (!names.contains(name)) {
        note(diag, name);
        return error.UnexpectedRiver1Tensor;
    };
}

pub const EngramLayerMeta = struct {
    layer: usize,
    multipliers: []const u64,
    offsets: []const u64,
    primes: []const u64,
    rows: u64,
};

pub const EngramMeta = struct {
    schema_version: u32,
    hash_algorithm: []const u8,
    heads: usize,
    max_ngram: usize,
    pad_token_id: u32,
    layers: []const EngramLayerMeta,
};

/// Validates `engram.json` header metadata against `cfg` (prefix-sum offsets and prime totals).
pub fn checkEngramMeta(cfg: config.Config, meta: EngramMeta) !void {
    if (meta.schema_version != 1) return error.UnsupportedRiver1Engram;
    if (!std.mem.eql(u8, meta.hash_algorithm, "splitmix64-multiplicative-xor-v1")) return error.UnsupportedRiver1Engram;
    if (meta.heads != cfg.engram.heads or meta.max_ngram != cfg.engram.max_ngram or meta.pad_token_id != cfg.tokens.pad)
        return error.BadRiver1EngramMeta;
    if (meta.layers.len != cfg.engram.layers.len) return error.BadRiver1EngramMeta;
    const expected_slots = (cfg.engram.max_ngram - 1) * cfg.engram.heads;
    for (meta.layers, 0..) |lm, idx| {
        if (lm.layer != cfg.engram.layers[idx] or lm.rows != cfg.engram.table_rows[idx]) return error.BadRiver1EngramMeta;
        if (lm.multipliers.len != cfg.engram.max_ngram) return error.BadRiver1EngramMeta;
        if (lm.offsets.len != expected_slots or lm.primes.len != expected_slots) return error.BadRiver1EngramMeta;
        var cursor: u64 = 0;
        for (lm.offsets, lm.primes) |off, prime| {
            if (prime == 0 or off != cursor) return error.BadRiver1EngramMeta;
            cursor = std.math.add(u64, cursor, prime) catch return error.BadRiver1EngramMeta;
        }
        if (cursor != lm.rows) return error.BadRiver1EngramMeta;
    }
}

fn note(diag: ?*Diag, name: []const u8) void {
    if (diag) |d| d.set(name);
}
