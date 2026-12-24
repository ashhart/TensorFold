//! Re-export facade over the SiOQ v0.9.8 core reader, types, and validator modules.
const t = @import("sioq_v098_types.zig");
const r = @import("sioq_v098_reader.zig");

pub const INT8_K_MAX = t.INT8_K_MAX;
pub const MAX_SHARDS = t.MAX_SHARDS;
pub const CUDA_STREAM_CHUNK_BYTES = t.CUDA_STREAM_CHUNK_BYTES;
pub const Tier = t.Tier;
pub const ActMode = t.ActMode;
pub const ScaleMode = t.ScaleMode;
pub const LayoutAbi = t.LayoutAbi;
pub const TensorDesc = t.TensorDesc;
pub const TensorViews = t.TensorViews;
pub const SioqLoader = r.SioqLoader;
