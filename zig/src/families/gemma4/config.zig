//! Admission for Gemma 4 MLX affine checkpoints (31B, 12B and E4B): pinned geometries and widths, each refusal named.
const base = @import("config_base.zig");

pub const WidthPolicy = enum {
    metal,
    cuda,
};

pub const For = struct {
    fn select(comptime policy: WidthPolicy) type {
        return switch (policy) {
            .metal => base.WithWidths(@import("widths.zig")),
            .cuda => base.WithWidths(@import("cuda_widths.zig")),
        };
    }
}.select;

pub const WithWidths = base.WithWidths;

pub const vocab = base.vocab;
pub const sliding_dim = base.sliding_dim;
pub const global_dim = base.global_dim;
pub const window = base.window;
pub const eps = base.eps;
pub const softcap = base.softcap;
pub const sliding_theta = base.sliding_theta;
pub const global_theta = base.global_theta;
pub const global_rotated = base.global_rotated;

pub const Geometry = base.Geometry;
pub const fusedRows = base.fusedRows;
pub const dense31b = base.dense31b;
pub const unified12b = base.unified12b;
pub const e4b = base.e4b;
pub const moe26b = base.moe26b;
pub const max_layers = base.max_layers;

pub const global = base.global;
pub const cacheOwner = base.cacheOwner;
pub const headDim = base.headDim;
pub const inverseFrequencies = base.inverseFrequencies;

const default = For(.metal);
pub const widths = default.widths;
pub const group = default.group;
pub const Error = default.Error;
pub const Config = default.Config;
pub const parse = default.parse;
pub const parseExlr8 = default.parseExlr8;
