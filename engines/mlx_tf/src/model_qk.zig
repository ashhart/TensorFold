//! model: dispatchQkOpt, dispatchQk4Opt, dispatchRmsNorm1 in their own module.
const owner_mod = @import("model.zig");
const BufferRef = owner_mod.BufferRef;
const LinearWeight = owner_mod.LinearWeight;
const Model = owner_mod.Model;
const NormParams = owner_mod.NormParams;
const Pipeline = owner_mod.Pipeline;
const QkMatrix = owner_mod.QkMatrix;
const QkParams = owner_mod.QkParams;
const mtl = owner_mod.mtl;
const dispatchAffine = owner_mod.Model.dispatchAffine;
const dispatchBf16 = owner_mod.Model.dispatchBf16;
const dispatchTfq3 = owner_mod.Model.dispatchTfq3;
const dispatchTfq3FwhtX = owner_mod.Model.dispatchTfq3FwhtX;
const dispatchTfq3Rotated = owner_mod.Model.dispatchTfq3Rotated;
const dispatchTfq5 = owner_mod.Model.dispatchTfq5;

pub const Methods = struct {
    pub fn dispatchQkOpt(self: *const Model, enc: *mtl.Encoder, x: BufferRef, lw: LinearWeight, sums: BufferRef, y: BufferRef, rows: u32, parts: u32, add_residual: bool) void {
        switch (lw) {
            .qk4 => |w| self.dispatchQk4Opt(enc, x, w, sums, y, rows, parts, add_residual),
            .affine => |m| self.dispatchAffine(enc, x, m, y, m.k, m.n, rows, add_residual),
            .bf16 => |m| self.dispatchBf16(enc, x, m, y, m.k, m.n, rows, add_residual),
            .tfq3 => |m| self.dispatchTfq3(enc, x, m, y, m.k, m.n, rows, add_residual),
            .tfq5 => |m| self.dispatchTfq5(enc, x, m, y, m.orig_k, m.orig_n, rows, add_residual),
            .concat => |cat| {
                var has_tfq3 = false;
                for (0..cat.count) |i| {
                    if (cat.parts[i] == .tfq3) {
                        has_tfq3 = true;
                        break;
                    }
                }
                if (has_tfq3) self.dispatchTfq3FwhtX(enc, x, cat.k, cat.k, rows);
                for (0..cat.count) |i| {
                    const y_sub = y.at(@as(usize, cat.col_offs[i]) * 2);
                    switch (cat.parts[i]) {
                        .affine => |m| self.dispatchAffine(enc, x, m, y_sub, cat.k, cat.n, rows, add_residual),
                        .bf16 => |m| self.dispatchBf16(enc, x, m, y_sub, cat.k, cat.n, rows, add_residual),
                        .tfq3 => |m| {
                            const used_yr = self.dispatchTfq3Rotated(enc, m, y_sub, cat.n, rows, add_residual);
                            if (used_yr and i + 1 < cat.count) enc.barrier();
                        },
                        .tfq5 => |m| self.dispatchTfq5(enc, x, m, y_sub, cat.k, cat.n, rows, add_residual),
                    }
                }
            },
        }
    }



    pub fn dispatchRmsNorm1(self: *const Model, enc: *mtl.Encoder, x: BufferRef, weight: BufferRef, out: BufferRef) void {
        const use_sg = (self.c.hidden_size <= 1024);
        enc.setPipeline(if (use_sg) self.p.rms_norm_1_sg else self.p.rms_norm_1_wide);
        enc.setRef(x, 0);
        enc.setRef(weight, 1);
        enc.setRef(out, 2);
        enc.setValue(NormParams{
            .rows = 1,
            .hidden = @intCast(self.c.hidden_size),
            .sums_stride = 0,
            .eps = self.c.rms_eps,
        }, 3);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = if (use_sg) 32 else 128, .height = 1, .depth = 1 });
    }
};
