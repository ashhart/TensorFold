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
        dispatchRmsNorm1On(self, enc, x, weight, out);
    }
};

/// rms_norm_1_wide keeps 16 float4 registers in each of its 128 threads, so a row wider than this overruns them.
pub const rms_norm_1_wide_max: usize = 128 * 16 * 4;

pub const Norm1Route = enum { sg, wide, sums };

pub fn norm1Route(hidden: usize) Norm1Route {
    if (hidden <= 1024) return .sg;
    if (hidden <= rms_norm_1_wide_max) return .wide;
    return .sums;
}

fn dispatchRmsNorm1On(self: anytype, enc: anytype, x: BufferRef, weight: BufferRef, out: BufferRef) void {
    const route = norm1Route(self.c.hidden_size);
    const params = NormParams{
        .rows = 1,
        .hidden = @intCast(self.c.hidden_size),
        .sums_stride = if (route == .sums) self.sums_stride else 0,
        .eps = self.c.rms_eps,
    };
    if (route == .sums) {
        // rms_norm_sums always stores group g's sum at g * sums_stride: a zero stride races all groups on sums[0].
        enc.setPipeline(self.p.rms_norm_sums);
        enc.setRef(x, 0);
        enc.setRef(weight, 1);
        enc.setRef(out, 2);
        enc.setBuffer(self.sums_buf, 0, 3);
        enc.setValue(params, 4);
        enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
        return;
    }
    const use_sg = route == .sg;
    enc.setPipeline(if (use_sg) self.p.rms_norm_1_sg else self.p.rms_norm_1_wide);
    enc.setRef(x, 0);
    enc.setRef(weight, 1);
    enc.setRef(out, 2);
    enc.setValue(params, 3);
    enc.dispatchGroups(.{ .width = 1, .height = 1, .depth = 1 }, .{ .width = if (use_sg) 32 else 128, .height = 1, .depth = 1 });
}

test "one-row RMSNorm past the wide kernel's 8192 registers falls back to rms_norm_sums with a distinct sums slot per group" {
    const std = @import("std");
    const Pipe = enum { none, rms_norm_1_sg, rms_norm_1_wide, rms_norm_sums };
    const FakeEnc = struct {
        pipe: Pipe = .none,
        threads: usize = 0,
        sums_slot: ?u32 = null,
        params_slot: ?u32 = null,
        params: NormParams = undefined,
        fn setPipeline(e: *@This(), p: Pipe) void {
            e.pipe = p;
        }
        fn setRef(_: *@This(), _: BufferRef, _: u32) void {}
        fn setBuffer(e: *@This(), _: u8, _: usize, slot: u32) void {
            e.sums_slot = slot;
        }
        fn setValue(e: *@This(), v: NormParams, slot: u32) void {
            e.params = v;
            e.params_slot = slot;
        }
        fn dispatchGroups(e: *@This(), _: mtl.Size, tg: mtl.Size) void {
            e.threads = tg.width;
        }
    };
    const FakeModel = struct {
        c: struct { hidden_size: usize, rms_eps: f32 = 1e-5 },
        p: struct { rms_norm_1_sg: Pipe = .rms_norm_1_sg, rms_norm_1_wide: Pipe = .rms_norm_1_wide, rms_norm_sums: Pipe = .rms_norm_sums } = .{},
        sums_buf: u8 = 0,
        sums_stride: u32 = 16,
    };
    const ref = BufferRef{ .buf_id = @ptrFromInt(8), .offset = 0, .gpu_addr = 0, .ptr = @ptrFromInt(8) };
    const Case = struct { hidden: usize, pipe: Pipe, threads: usize, params_slot: u32 };
    const cases = [_]Case{
        .{ .hidden = 1024, .pipe = .rms_norm_1_sg, .threads = 32, .params_slot = 3 },
        .{ .hidden = 4096, .pipe = .rms_norm_1_wide, .threads = 128, .params_slot = 3 },
        .{ .hidden = 8192, .pipe = .rms_norm_1_wide, .threads = 128, .params_slot = 3 },
        .{ .hidden = 12288, .pipe = .rms_norm_sums, .threads = 256, .params_slot = 4 },
        .{ .hidden = 16384, .pipe = .rms_norm_sums, .threads = 256, .params_slot = 4 },
    };
    for (cases) |cs| {
        var m = FakeModel{ .c = .{ .hidden_size = cs.hidden } };
        var enc = FakeEnc{};
        dispatchRmsNorm1On(&m, &enc, ref, ref, ref);
        try std.testing.expectEqual(cs.pipe, enc.pipe);
        try std.testing.expectEqual(cs.threads, enc.threads);
        try std.testing.expectEqual(cs.params_slot, enc.params_slot.?);
        try std.testing.expectEqual(@as(?u32, if (cs.pipe == .rms_norm_sums) 3 else null), enc.sums_slot);
        try std.testing.expectEqual(@as(u32, @intCast(cs.hidden)), enc.params.hidden);
        try std.testing.expectEqual(@as(u32, 1), enc.params.rows);
        if (cs.pipe != .rms_norm_sums) {
            try std.testing.expectEqual(@as(u32, 0), enc.params.sums_stride);
            continue;
        }
        const groups = cs.hidden / 64;
        const stored = try std.testing.allocator.alloc(bool, groups * m.sums_stride);
        defer std.testing.allocator.free(stored);
        @memset(stored, false);
        for (0..groups) |g| {
            const slot = g * enc.params.sums_stride;
            try std.testing.expect(slot < stored.len and !stored[slot]);
            stored[slot] = true;
        }
    }
    var hidden: usize = 64;
    while (hidden <= 65536) : (hidden += 64) {
        if (norm1Route(hidden) == .wide) try std.testing.expect(hidden <= rms_norm_1_wide_max);
    }
}
