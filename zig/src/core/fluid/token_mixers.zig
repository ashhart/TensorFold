//! The five token mixers as data: each names the planes its layer keeps, and all code past that reads only planes.
const std = @import("std");

pub const state = @import("mixer_state.zig");
pub const skip = @import("skip_envelope.zig");

/// A shape with a zero or parts that contradict each other, and one whose bytes overflow.
pub const Refusal = error{ BadMixer, MixerTooLarge };

/// An element as a plane stores it.
pub const Elem = enum {
    bf16,
    f32,

    pub fn bytes(e: Elem) u32 {
        return switch (e) {
            .bf16 => 2,
            .f32 => 4,
        };
    }
};

/// How a committed token changes a plane: all that freeze, thaw, fork and rollback need to know about it.
pub const Growth = enum {
    append, // one row a token, on the stream's pages
    slide, // the last `rows` rows, oldest first
    fold, // every token rewrites the whole plane
};

pub const Role = enum { keys, values, latent, index_key, recurrence, conv_tail };

/// One buffer of a layer: `heads` runs of rows, each row `width` elements.
pub const Plane = struct {
    role: Role,
    growth: Growth,
    elem: Elem,
    heads: u32 = 1,
    rows: u32 = 1, // rows a head keeps at any length; an append plane keeps one a token instead
    width: u32,

    /// One head's row.
    pub fn stride(p: Plane) u32 {
        return p.width * p.elem.bytes();
    }

    /// What every head together adds a token (append) or holds at any length (slide, fold).
    pub fn bytes(p: Plane) u64 {
        return @as(u64, p.heads) * p.rows * p.stride();
    }
};

/// A layer's planes in image order. The longest list is a DSA layer's over GQA rows.
pub const Planes = struct {
    at: [3]Plane = undefined,
    n: usize = 0,

    pub fn slice(p: *const Planes) []const Plane {
        return p.at[0..p.n];
    }

    /// A plane joins only once its stride and bytes are known to fit, so neither accessor can overflow.
    fn add(p: *Planes, plane: Plane) Refusal!void {
        if (plane.heads == 0 or plane.rows == 0 or plane.width == 0) return error.BadMixer;
        const row = std.math.mul(u32, plane.width, plane.elem.bytes()) catch return error.MixerTooLarge;
        _ = std.math.mul(u64, @as(u64, plane.heads) * plane.rows, row) catch return error.MixerTooLarge;
        p.at[p.n] = plane;
        p.n += 1;
    }
};

/// Grouped-query attention: a key row and a value row a token for each KV head.
pub const Gqa = struct {
    kv_heads: u32,
    head_dim: u32,

    fn planes(m: Gqa, out: *Planes) Refusal!void {
        for ([_]Role{ .keys, .values }) |role| {
            try out.add(.{ .role = role, .growth = .append, .elem = .bf16, .heads = m.kv_heads, .width = m.head_dim });
        }
    }
};

/// Latent attention: one row a token, the compressed latent all heads share and then the decoupled RoPE key.
pub const Mla = struct {
    latent: u32,
    rope: u32,

    fn planes(m: Mla, out: *Planes) Refusal!void {
        if (m.latent == 0 or m.rope == 0) return error.BadMixer;
        const width = std.math.add(u32, m.latent, m.rope) catch return error.MixerTooLarge;
        try out.add(.{ .role = .latent, .growth = .append, .elem = .bf16, .width = width });
    }
};

/// Gated DeltaNet: an FP32 recurrence [value_heads][value_dim][key_dim] and the short conv's last taps - 1 inputs.
pub const Gdn = struct {
    key_heads: u32,
    value_heads: u32,
    key_dim: u32,
    value_dim: u32,
    taps: u32,

    fn planes(m: Gdn, out: *Planes) Refusal!void {
        if (m.key_heads == 0 or m.value_heads % m.key_heads != 0 or m.taps < 2) return error.BadMixer;
        const inputs = 2 * @as(u128, m.key_heads) * m.key_dim + @as(u128, m.value_heads) * m.value_dim; // q, k, v
        const width = std.math.cast(u32, inputs) orelse return error.MixerTooLarge;
        try out.add(.{ .role = .recurrence, .growth = .fold, .elem = .f32, .heads = m.value_heads, .rows = m.value_dim, .width = m.key_dim });
        try out.add(.{ .role = .conv_tail, .growth = .slide, .elem = .bf16, .rows = m.taps - 1, .width = width });
    }
};

/// Mamba-2: an FP32 state [heads][head_dim][state_dim] and the short conv's last taps - 1 inputs (x, B and C).
pub const Mamba = struct {
    heads: u32,
    head_dim: u32,
    state_dim: u32,
    groups: u32, // of B and C, each state_dim wide
    taps: u32,

    fn planes(m: Mamba, out: *Planes) Refusal!void {
        if (m.groups == 0 or m.heads % m.groups != 0 or m.taps < 2) return error.BadMixer;
        const inputs = @as(u128, m.heads) * m.head_dim + 2 * @as(u128, m.groups) * m.state_dim; // x, B, C
        const width = std.math.cast(u32, inputs) orelse return error.MixerTooLarge;
        try out.add(.{ .role = .recurrence, .growth = .fold, .elem = .f32, .heads = m.heads, .rows = m.head_dim, .width = m.state_dim });
        try out.add(.{ .role = .conv_tail, .growth = .slide, .elem = .bf16, .rows = m.taps - 1, .width = width });
    }
};

/// Sparse attention: a base's rows, and an index key a token whose scores pick the `topk` rows a query reads.
pub const Dsa = struct {
    base: Base,
    topk: u32,
    index: ?Index, // null: the layer reads an earlier layer's picks, so it keeps no index keys

    pub const Base = union(enum) { gqa: Gqa, mla: Mla };
    pub const Index = struct {
        dim: u32,
        block: u32, // tokens one skip summary covers
    };

    fn planes(m: Dsa, out: *Planes) Refusal!void {
        if (m.topk == 0) return error.BadMixer;
        switch (m.base) {
            inline else => |b| try b.planes(out),
        }
        const x = m.index orelse return;
        if (x.block == 0) return error.BadMixer;
        try out.add(.{ .role = .index_key, .growth = .append, .elem = .bf16, .width = x.dim });
    }
};

/// A layer's token mixer. A sixth one needs a struct that names its planes, and one arm here.
pub const TokenMixerSpec = union(enum) {
    gqa: Gqa,
    mla: Mla,
    gdn: Gdn,
    mamba: Mamba,
    dsa: Dsa,

    /// What one layer keeps: the only question the paged state ever asks a mixer.
    pub fn planes(spec: TokenMixerSpec) Refusal!Planes {
        var out: Planes = .{};
        switch (spec) {
            inline else => |m| try m.planes(&out),
        }
        return out;
    }
};

/// `layers` layers alike. A stream's stack is its groups in order (Qwen3.8-27B: 48 GDN layers and 16 GQA layers).
pub const Group = struct { spec: TokenMixerSpec, layers: u32 };

/// A stream's state bytes: `fixed` at any length, and `token` more for each committed token.
pub const Footprint = struct {
    fixed: u64 = 0,
    token: u64 = 0,

    /// The state at `tokens`, to the byte: the size of its kept image.
    pub fn at(f: Footprint, tokens: u64) Refusal!u64 {
        const rows = std.math.mul(u64, f.token, tokens) catch return error.MixerTooLarge;
        return std.math.add(u64, f.fixed, rows) catch return error.MixerTooLarge;
    }
};

pub fn footprint(stack: []const Group) Refusal!Footprint {
    var f: Footprint = .{};
    for (stack) |g| {
        const layer = try g.spec.planes();
        for (layer.slice()) |p| {
            const n = std.math.mul(u64, p.bytes(), g.layers) catch return error.MixerTooLarge;
            const sum = if (p.growth == .append) &f.token else &f.fixed;
            sum.* = std.math.add(u64, sum.*, n) catch return error.MixerTooLarge;
        }
    }
    return f;
}
