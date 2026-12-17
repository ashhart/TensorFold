//! The weights the CPU reference and oracle read: BF16 values held as float64, row-major [out, in] like the checkpoint.
const std = @import("std");
const cfg = @import("config.zig");

pub const Mlp = struct { gate: []const f64, up: []const f64, down: []const f64, inter: usize };

/// A routed layer: the router [experts, hidden], its float32 correction bias, the experts and the shared MLP.
pub const Moe = struct { router: []const f64, bias: []const f64, experts: []const Mlp, shared: ?Mlp };

pub const Ffn = union(enum) { dense: Mlp, moe: Moe };

/// q is [heads * head_dim * (gated ? 2 : 1), hidden]: each head's query rows, then its gate rows when gated.
pub const Layer = struct {
    in_norm: []const f64,
    post_norm: []const f64,
    q: []const f64,
    k: []const f64,
    v: []const f64,
    o: []const f64,
    ffn: Ffn,
};

pub const Weights = struct {
    c: cfg.Config,
    embed: []const f64,
    layers: []const Layer,
    norm: []const f64,
    /// The untied head, or the embedding itself when tie_word_embeddings is true.
    head: []const f64,
};
