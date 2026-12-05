//! GLM latent launches changed in #6251. Source geometry is known; nvcc resource receipts are not.
const std = @import("std");
const registry = @import("registry.zig");
const limits = @import("limits.zig");

pub const chunk_smem = [2]u32{ 83328, 101120 };
pub const mma_smem = [2]u32{ 56832, 61440 };

fn pending(comptime symbol: []const u8, shared: u32) registry.CudaRecord {
    return .{
        .launch = .{
            .name = "glm_glue " ++ symbol,
            .symbol = symbol,
            .image = "glm_glue",
            .threads = 256,
            .dynamic = shared,
            .opt_in = true,
            .min_sm = 80,
        },
        .usage = registry.none,
        .later_pending = true,
    };
}

// New symbols only. The changed FP8 symbols below replace their old records; never register both copies.
pub const records = [_]registry.CudaRecord{
    pending("tf_glm_latent_mma_kn", mma_smem[0]),
    pending("tf_glm_latent_mma_nk", mma_smem[1]),
    pending("tf_glm_chunks_16_fused", chunk_smem[0]),
    pending("tf_glm_chunks_32_fused", chunk_smem[1]),
    pending("tf_glm_chunks_16_fp8_fused", chunk_smem[0]),
    pending("tf_glm_chunks_32_fp8_fused", chunk_smem[1]),
};

// fetch8 changes the compiled body. Old source's register counts cannot qualify this source.
pub const changed_fp8 = [_]registry.CudaRecord{
    pending("tf_glm_chunks_16_fp8", chunk_smem[0]),
    pending("tf_glm_chunks_32_fp8", chunk_smem[1]),
};

pub const all = records ++ changed_fp8;

// This shared BF16 instantiation previously had only a Metal record; CUDA must be recorded separately.
pub const shared_records = [_]registry.CudaRecord{.{
    .launch = .{
        .name = "hy4_mla_attention tf_hy4_attend_chunks",
        .symbol = "tf_hy4_attend_chunks",
        .image = "hy4_mla_attention",
        .threads = 256,
        .dynamic = 93568,
        .opt_in = true,
        .min_sm = 80,
    },
    .usage = registry.none,
    .later_pending = true,
}};

/// These source bodies have no matching compiler receipt; old same-named rows must not requalify them.
pub fn owns(name: []const u8) bool {
    for (all ++ shared_records) |record| if (std.mem.eql(u8, name, record.launch.name)) return true;
    return false;
}

fn baseline(comptime symbol: []const u8, threads: u32, shared: u32) registry.CudaRecord {
    var record = pending(symbol, shared);
    record.launch.name = "contract_glm6251 " ++ symbol;
    record.launch.image = "contract_glm6251";
    record.launch.threads = threads;
    record.launch.opt_in = shared != 0;
    return record;
}

// Frozen pre-PR chunks and merge used by the device replacement checks; these compiles are also unmeasured.
pub const baselines = [_]registry.CudaRecord{
    baseline("tf_ref_glm6251_chunks_16", 256, chunk_smem[0]),
    baseline("tf_ref_glm6251_chunks_32", 256, chunk_smem[1]),
    baseline("tf_ref_glm6251_chunks_16_fp8", 256, chunk_smem[0]),
    baseline("tf_ref_glm6251_chunks_32_fp8", 256, chunk_smem[1]),
    baseline("tf_ref_glm6251_merge", 128, 0),
    baseline("tf_ref_glm6251_chunks_r16", 256, 93568),
    baseline("tf_ref_glm6251_chunks_split_r16", 256, 93568),
};

test "GLM latent records: source launch geometry is complete, unique and explicitly unmeasured" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 8), all.len);
    for (all, 0..) |record, i| {
        try t.expectEqual(@as(u32, 256), record.launch.threads);
        try t.expectEqualStrings("glm_glue", record.launch.image);
        try t.expectEqual(@as(u32, 80), record.launch.min_sm);
        try t.expect(record.launch.opt_in);
        try t.expect(!record.geometry_pending);
        try t.expect(record.later_pending);
        for (record.usage) |usage| try t.expectEqual(@as(u32, 0), usage.regs);
        try t.expect(owns(record.launch.name));
        for ([_]u32{ 0, 2, 3, 4 }) |minor| {
            try t.expect(std.meta.eql(registry.none, registry.usageFor(record, .{ .major = 13, .minor = minor })));
        }
        for (all[0..i]) |earlier| try t.expect(!std.mem.eql(u8, earlier.launch.name, record.launch.name));
    }
    // Unknown resources must fail gate 5 rather than silently turning a missing compiler receipt green.
    try t.expectEqual(all.len * limits.sms.len, try registry.checkCuda(t.allocator, &all, true));
    try t.expect(!owns("glm_glue tf_glm_lat_write_fp8"));
    try t.expect(!owns("glm_glue tf_glm_chunks_16"));
    try t.expect(!owns("mla tf_mla_chunks_r16"));
}

test "GLM latent records: frozen replacement controls need their own explicit compiler receipts" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 7), baselines.len);
    for (baselines, 0..) |record, i| {
        try t.expectEqualStrings("contract_glm6251", record.launch.image);
        try t.expectEqual(@as(u32, if (i == 4) 128 else 256), record.launch.threads);
        try t.expectEqual(i != 4, record.launch.opt_in);
        for (record.usage) |usage| try t.expectEqual(@as(u32, 0), usage.regs);
        for (baselines[0..i]) |earlier| try t.expect(!std.mem.eql(u8, earlier.launch.name, record.launch.name));
    }
    try t.expectEqual(baselines.len * limits.sms.len, try registry.checkCuda(t.allocator, &baselines, true));
}

test "GLM latent records: shared Hy4 CUDA chunks cannot borrow a Metal or older compiler receipt" {
    const t = std.testing;
    const record = shared_records[0];
    try t.expectEqualStrings("hy4_mla_attention", record.launch.image);
    try t.expectEqual(@as(u32, 256), record.launch.threads);
    try t.expectEqual(@as(u32, 93568), record.launch.dynamic);
    try t.expect(owns(record.launch.name));
    for ([_]u32{ 0, 2, 3, 4 }) |minor| {
        try t.expect(std.meta.eql(registry.none, registry.usageFor(record, .{ .major = 13, .minor = minor })));
    }
    try t.expectEqual(limits.sms.len, try registry.checkCuda(t.allocator, &shared_records, true));
}
