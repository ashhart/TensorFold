//! 0-ULP bit-exact GPU sampling pipelines matching lanes.gpu_full.sample() and greedy().
const std = @import("std");
const mtl = @import("metal");
const abi = @import("kernels_abi.zig");

pub const Ref = abi.Ref;

pub const SampleRowMeta = extern struct {
    seed: u64 = 0,
    pos: u32 = 0,
    top_k: u32 = 0,
    inv_t: f32 = 0.0,
    top_p: f32 = 1.0,
    near: f32 = 20.0,
    min_log: f32 = -std.math.inf(f32),
    has_mask: u32 = 0,
    _pad: u32 = 0,
};

comptime {
    if (@sizeOf(SampleRowMeta) != 40 or @offsetOf(SampleRowMeta, "inv_t") != 16 or @offsetOf(SampleRowMeta, "has_mask") != 32)
        @compileError("SampleRowMeta ABI mismatch with sample.metal");
}

pub const Plan = struct {
    any_mask: bool = false,
    any_sampled: bool = false,
    need_full: bool = false,

    pub fn merge(a: Plan, b: Plan) Plan {
        return .{
            .any_mask = a.any_mask or b.any_mask,
            .any_sampled = a.any_sampled or b.any_sampled,
            .need_full = a.need_full or b.need_full,
        };
    }
};

pub const Pipelines = struct {
    apply_mask: mtl.Pipeline,
    fast_max: mtl.Pipeline,
    fast_max_join: mtl.Pipeline,
    fast_race: mtl.Pipeline,
    fast_join: mtl.Pipeline,
    full_f32: mtl.Pipeline,

    pub fn load(device: mtl.Device, lib: mtl.Library) !Pipelines {
        return .{
            .apply_mask = try mtl.Pipeline.init(device, lib, "nc_apply_mask_f32", false),
            .fast_max = try mtl.Pipeline.init(device, lib, "nc_sample_fast_max", false),
            .fast_max_join = try mtl.Pipeline.init(device, lib, "nc_sample_fast_max_join", false),
            .fast_race = try mtl.Pipeline.init(device, lib, "nc_sample_fast_race", false),
            .fast_join = try mtl.Pipeline.init(device, lib, "nc_sample_fast_join", false),
            .full_f32 = try mtl.Pipeline.init(device, lib, "nc_sample_full_f32", false),
        };
    }

    pub fn deinit(p: *Pipelines) void {
        p.apply_mask.deinit();
        p.fast_max.deinit();
        p.fast_max_join.deinit();
        p.fast_race.deinit();
        p.fast_join.deinit();
        p.full_f32.deinit();
    }

    pub fn encode(
        p: *const Pipelines,
        e: mtl.ComputeEncoder,
        logits: Ref,
        masks: Ref,
        meta: Ref,
        max_part: Ref,
        row_max: Ref,
        race_part: Ref,
        out_tok: Ref,
        rows: u32,
        V: u32,
        plan: Plan,
    ) void {
        const concurrent = (e.dispatchType() == .concurrent);
        if (plan.any_mask) {
            e.setPipeline(p.apply_mask);
            e.setBuffer(logits.buf, logits.off, 0);
            e.setBuffer(masks.buf, masks.off, 1);
            e.setBuffer(meta.buf, meta.off, 2);
            e.setValue(V, 3);
            e.dispatchGroups(mtl.Size.of((V + 1023) / 1024, rows, 1), mtl.Size.of(256, 1, 1));
            if (concurrent) e.barrier();
        }
        if (plan.need_full) {
            e.setPipeline(p.full_f32);
            e.setBuffer(logits.buf, logits.off, 0);
            e.setBuffer(meta.buf, meta.off, 1);
            e.setBuffer(out_tok.buf, out_tok.off, 2);
            e.setValue(V, 3);
            e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
            return;
        }
        e.setPipeline(p.fast_max);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBuffer(meta.buf, meta.off, 1);
        e.setBuffer(max_part.buf, max_part.off, 2);
        e.setValue(V, 3);
        e.dispatchGroups(mtl.Size.of(64, rows, 1), mtl.Size.of(256, 1, 1));
        if (concurrent) e.barrier();

        e.setPipeline(p.fast_max_join);
        e.setBuffer(max_part.buf, max_part.off, 0);
        e.setBuffer(meta.buf, meta.off, 1);
        e.setBuffer(row_max.buf, row_max.off, 2);
        e.setBuffer(out_tok.buf, out_tok.off, 3);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(64, 1, 1));
        if (!plan.any_sampled) return;
        if (concurrent) e.barrier();

        e.setPipeline(p.fast_race);
        e.setBuffer(logits.buf, logits.off, 0);
        e.setBuffer(meta.buf, meta.off, 1);
        e.setBuffer(row_max.buf, row_max.off, 2);
        e.setBuffer(race_part.buf, race_part.off, 3);
        e.setValue(V, 4);
        e.dispatchGroups(mtl.Size.of(64, rows, 1), mtl.Size.of(256, 1, 1));
        if (concurrent) e.barrier();

        e.setPipeline(p.fast_join);
        e.setBuffer(race_part.buf, race_part.off, 0);
        e.setBuffer(meta.buf, meta.off, 1);
        e.setBuffer(out_tok.buf, out_tok.off, 2);
        e.setValue(V, 3);
        e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(64, 1, 1));
    }
};

test "Plan.merge combines flags cleanly" {
    const a = Plan{ .any_mask = true };
    const b = Plan{ .any_sampled = true, .need_full = true };
    const m = a.merge(b);
    try std.testing.expect(m.any_mask and m.any_sampled and m.need_full);
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(SampleRowMeta));
}
