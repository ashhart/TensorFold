//! Day-0 autotuner candidate sweep tables, target heat scoring, and evolutionary genome mutations.
const open = @import("open_kernels.zig");
const cg = @import("day0_codegen.zig");

pub const CandidateOrigin = enum(u8) {
    cache = 0,
    transfer = 1,
    sweep = 2,
    mutate = 3,

    pub fn verb(o: CandidateOrigin) []const u8 {
        return switch (o) {
            .cache => "Cache hot-swap",
            .transfer => "Cross-model transfer",
            .sweep => "Auto-tuned",
            .mutate => "Evolved",
        };
    }

    pub fn compilePrefix(o: CandidateOrigin) []const u8 {
        return switch (o) {
            .cache => "Warm-starting cached Day-0",
            .transfer => "Transferring chip-cached Day-0",
            .sweep => "Synthesizing Day-0",
            .mutate => "Mutating Day-0",
        };
    }
};

pub const SuggestedCandidate = struct {
    genome: cg.Day0Genome,
    origin: CandidateOrigin,
};

pub fn targetHeat(key: open.OpenKey, calls: u64) f64 {
    const c: f64 = @floatFromInt(@max(calls, 1));
    const kf: f64 = @floatFromInt(@max(key.k, 1));
    const nf: f64 = @floatFromInt(@max(key.n, 1));
    const work: f64 = switch (key.kind) {
        .day0_gemm_gate_up => 5.0 * kf * nf / 1e6,
        .day0_gemm => 4.0 * kf * nf / 1e6,
        .day0_qmm => 3.5 * kf * nf / 1e6,
        .day0_gqa_prefill => 3.0 * kf * nf / 1e3,
        .day0_gate_up, .day0_qmv_gate_up => 2.0 * kf * nf / 1e6,
        .day0_moe_bf16 => 1.5 * kf * nf / 1e6,
        .day0_gemv, .day0_qmv => 1.0 * kf * nf / 1e6,
        .day0_add_norm => 0.15 * kf / 1e3,
        .day0_silu_mul => 0.10 * kf / 1e3,
        else => 0.01,
    };
    return c * @max(work, 0.01);
}

pub fn pushUnique(out: []SuggestedCandidate, count: usize, cand: SuggestedCandidate, key: open.OpenKey, has_tensor_units: bool) usize {
    if (count >= out.len) return count;
    if (!cand.genome.isValid(key, has_tensor_units)) return count;
    for (out[0..count]) |ex| if (ex.genome.eql(cand.genome)) return count;
    out[count] = cand;
    return count + 1;
}

pub fn appendCuratedSweep(out: []SuggestedCandidate, start: usize, key: open.OpenKey, has_tensor_units: bool) usize {
    var count = start;
    switch (key.kind) {
        .day0_gemv => {
            const list = [_]cg.Day0Genome{
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 2, .cols_per_sg = 2, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 2, .cols_per_sg = 4, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 2, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 1, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 2, .cols_per_sg = 1, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 2, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 2, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .tg_x_cache = true, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 1, .tg_x_cache = true, .vec_load = 8 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 2, .unroll = 1, .tg_x_cache = true, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .vec_load = 4 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 4, .vec_load = 8 },
            };
            for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, has_tensor_units);
        },
        .day0_gate_up => {
            const list = [_]cg.Day0Genome{
                .{ .sgs_per_tg = 4, .cols_per_sg = 1, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 2, .cols_per_sg = 2, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 1, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 2, .cols_per_sg = 4, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 2, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .tg_x_cache = true, .vec_load = 8 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 2, .unroll = 1, .tg_x_cache = true, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .vec_load = 4 },
            };
            for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, has_tensor_units);
        },
        .day0_qmv => {
            const list = [_]cg.Day0Genome{
                .{ .sgs_per_tg = 4, .cols_per_sg = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 2, .cols_per_sg = 2, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 2, .cols_per_sg = 4, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 2, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 2, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 2, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .vec_load = 2 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 1, .vec_load = 2 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .tg_x_cache = true, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 1, .tg_x_cache = true, .vec_load = 1 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 2, .unroll = 1, .tg_x_cache = true, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 4, .vec_load = 1 },
            };
            for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, has_tensor_units);
        },
        .day0_qmv_gate_up => {
            const list = [_]cg.Day0Genome{
                .{ .sgs_per_tg = 2, .cols_per_sg = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 2, .cols_per_sg = 2, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 2, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .vec_load = 2 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .tg_x_cache = true, .vec_load = 1 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 2, .unroll = 1, .tg_x_cache = true, .vec_load = 1 },
            };
            for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, has_tensor_units);
        },
        .day0_gemm, .day0_gemm_gate_up => {
            const list = [_]cg.Day0Genome{
                .{ .sgs_per_tg = 4, .tile_m = 64, .tile_n = 64, .tile_mode = .nax },
                .{ .sgs_per_tg = 8, .tile_m = 64, .tile_n = 64, .tile_mode = .nax },
                .{ .sgs_per_tg = 4, .tile_m = 32, .tile_n = 128, .tile_mode = .nax },
                .{ .sgs_per_tg = 8, .tile_m = 32, .tile_n = 128, .tile_mode = .nax },
                .{ .sgs_per_tg = 4, .tile_m = 64, .tile_n = 128, .tile_mode = .nax },
                .{ .sgs_per_tg = 8, .tile_m = 64, .tile_n = 128, .tile_mode = .nax },
                .{ .sgs_per_tg = 8, .tile_m = 32, .tile_n = 64, .tile_mode = .nax },
                .{ .sgs_per_tg = 4, .tile_m = 32, .tile_n = 64, .unroll = 2, .tile_mode = .sgmm },
                .{ .sgs_per_tg = 4, .tile_m = 32, .tile_n = 32, .unroll = 1, .tile_mode = .sgmm },
                .{ .sgs_per_tg = 4, .tile_m = 16, .tile_n = 32, .unroll = 2, .tile_mode = .sgmm },
            };
            for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, has_tensor_units);
        },
        .day0_gqa_prefill => {
            const list = [_]cg.Day0Genome{
                .{ .sgs_per_tg = 4, .unroll = 2, .tg_x_cache = true, .vec_load = 4 },
                .{ .sgs_per_tg = 8, .unroll = 1, .tg_x_cache = true, .vec_load = 4 },
                .{ .sgs_per_tg = 8, .unroll = 2, .tg_x_cache = true, .vec_load = 4 },
                .{ .sgs_per_tg = 2, .unroll = 2, .tg_x_cache = true, .vec_load = 4 },
            };
            for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, has_tensor_units);
        },
        .day0_moe_bf16 => {
            const list = [_]cg.Day0Genome{
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 1, .vec_load = 8 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 2, .unroll = 2, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .unroll = 2, .tg_x_cache = true, .vec_load = 8 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 4, .unroll = 2, .tg_x_cache = true, .vec_load = 8 },
            };
            for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, has_tensor_units);
        },
        .day0_qmm => {
            const list = [_]cg.Day0Genome{
                .{ .sgs_per_tg = 4, .cols_per_sg = 1, .tile_m = 4, .tile_n = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 1, .tile_m = 8, .tile_n = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .tile_m = 4, .tile_n = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .tile_m = 8, .tile_n = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 2, .cols_per_sg = 1, .tile_m = 8, .tile_n = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 2, .cols_per_sg = 2, .tile_m = 8, .tile_n = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 1, .tile_m = 8, .tile_n = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 8, .cols_per_sg = 2, .tile_m = 4, .tile_n = 1, .unroll = 1, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 2, .tile_m = 8, .tile_n = 1, .unroll = 2, .vec_load = 1 },
                .{ .sgs_per_tg = 4, .cols_per_sg = 1, .tile_m = 8, .tile_n = 1, .unroll = 2, .vec_load = 1 },
            };
            for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, has_tensor_units);
        },
        .day0_add_norm => {
            const list = [_]cg.Day0Genome{
                .{ .sgs_per_tg = 8, .vec_load = 4, .unroll = 2 },
                .{ .sgs_per_tg = 8, .vec_load = 1, .unroll = 2 },
            };
            for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, has_tensor_units);
        },
        .day0_silu_mul => {
            const list = [_]cg.Day0Genome{
                .{ .sgs_per_tg = 4, .vec_load = 1 },
                .{ .sgs_per_tg = 16, .vec_load = 1 },
            };
            for (list) |g| count = pushUnique(out, count, .{ .genome = g, .origin = .sweep }, key, has_tensor_units);
        },
        else => {},
    }
    return count;
}

pub fn appendMutations(out: []SuggestedCandidate, start: usize, key: open.OpenKey, best: cg.Day0Genome, has_tensor_units: bool) usize {
    var count = start;
    // 1-gene perturbations around the current champion
    for ([_]u8{ 2, 4, 8, 16 }) |sgs| {
        var c = best;
        c.sgs_per_tg = sgs;
        count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, has_tensor_units);
    }
    for ([_]u8{ 1, 2, 4 }) |cols| {
        var c = best;
        c.cols_per_sg = cols;
        count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, has_tensor_units);
    }
    for ([_]u8{ 1, 2, 4 }) |u| {
        var c = best;
        c.unroll = u;
        count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, has_tensor_units);
    }
    {
        var c = best;
        c.tg_x_cache = !best.tg_x_cache;
        count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, has_tensor_units);
    }
    for ([_]u8{ 1, 2, 4, 8 }) |vl| {
        var c = best;
        c.vec_load = vl;
        count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, has_tensor_units);
    }
    // 2-gene combinations around best (sgs x unroll, cols x tg_x_cache)
    for ([_]u8{ 2, 4, 8 }) |sgs| {
        for ([_]u8{ 2, 4 }) |u| {
            var c = best;
            c.sgs_per_tg = sgs;
            c.unroll = u;
            count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, has_tensor_units);
        }
    }
    for ([_]u8{ 2, 4 }) |cols| {
        var c = best;
        c.cols_per_sg = cols;
        c.tg_x_cache = !best.tg_x_cache;
        count = pushUnique(out, count, .{ .genome = c, .origin = .mutate }, key, has_tensor_units);
    }
    return count;
}
