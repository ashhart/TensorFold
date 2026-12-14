//! Backend descriptors keep original EXLR8 tables separate from the existing affine layouts.
const mtl = @import("metal");
const pack = @import("../../core/exlr8_pack.zig");
const xp = @import("../../core/exlr8_projection.zig");
pub const Weight = union(enum) {
    trellis: struct { layout: pack.Trellis, tables: xp.Tables },
    bf16: struct { buf: mtl.Buffer, off: usize = 0, n: u32, k: u32 },
};
pub const Lookup = struct { weights: mtl.Buffer, job: @import("../../core/exlr8_job.zig").DenseJob };
