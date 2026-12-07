//! Latent contract preconditions through real launchers and a recording driver, without a CUDA device.
const std = @import("std");
const cuda = @import("cuda");
const glue = @import("cuda_glue.zig");
const latent = @import("cuda_latent.zig");
const pdl = @import("cuda_pdl.zig");
const t = std.testing;

const Seen = struct { id: usize, grid: [3]u32, block: [3]u32, shared: u32 };

// This sink records launches only. It never dereferences a device address or executes a kernel.
const Sink = struct {
    var count: usize = 0;
    var calls: [4]Seen = undefined;

    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        if (count == calls.len) return cuda.abi.error_not_ready;
        calls[count] = .{ .id = @intFromPtr(f), .grid = .{ gx, gy, gz }, .block = .{ bx, by, bz }, .shared = shared };
        count += 1;
        return 0;
    }
};

const Fake = struct {
    driver: cuda.Driver,
    kernels: glue.Kernels,

    fn init(f: *Fake) void {
        f.driver = undefined;
        f.driver.api.cuLaunchKernel = Sink.launch;
        f.driver.api.cuLaunchKernelEx = pdl.forwardEx(Sink.launch);
        inline for (@typeInfo(glue.Kernels).@"struct".field_names, 1..) |name, i| {
            @field(f.kernels, name) = .{ .d = &f.driver, .handle = @ptrFromInt(i) };
        }
        Sink.count = 0;
    }

    fn set(f: *Fake) glue.Set {
        return .{ .glue = &f.kernels };
    }

    fn stream(f: *Fake) cuda.Stream {
        return .{ .d = &f.driver, .handle = null };
    }
};

fn id(comptime name: []const u8) usize {
    inline for (@typeInfo(glue.Kernels).@"struct".field_names, 1..) |field, i| {
        if (comptime std.mem.eql(u8, field, name)) return i;
    }
    @compileError("unknown GLM glue function");
}

const partials: latent.Partials = .{ .po = 0x7000, .pm = 0x8000, .pl = 0x9000, .rows = 2560 };

fn dense(f: *Fake, cache: u64, rows: usize) !void {
    try latent.attentionFormat(f.set(), f.stream(), 0x1000, cache, 0x3000, .{}, 0x4000, partials, 0xa000, 0xb000, rows, 32, 512, 4, 0.0625, latent.headBlock(rows));
}

fn sparse(f: *Fake, cache: u64, scales: u64, p: latent.Partials, rows: usize) !void {
    try latent.sparseAttentionFormat(f.set(), f.stream(), 0x1000, cache, scales, .{}, 0x4000, 0x5000, 2048, p, 0xa000, rows, 32, 512, 0.0625);
}

test "GLM latent contract: fetch8 refuses each misaligned cache before dense, sparse or fused dispatch" {
    const saved = latent.contract_checks.setFused(true); // TF_GLM_FUSED_SPARSE=1 for this test
    defer _ = latent.contract_checks.setFused(saved);
    var f: Fake = undefined;
    for ([_]usize{ 1, 64, 641 }) |rows| {
        for (1..8) |offset| {
            f.init();
            try t.expectError(error.LatentShape, dense(&f, 0x2000 + offset, rows));
            try t.expectEqual(@as(usize, 0), Sink.count);
            f.init();
            try t.expectError(error.LatentShape, sparse(&f, 0x2000 + offset, 0x3000, partials, rows));
            try t.expectEqual(@as(usize, 0), Sink.count);
        }
    }
    // Aligned positive calls prove the controls reach a launchable path, rather than a blanket refusal.
    f.init();
    try dense(&f, 0x2000, 64);
    try t.expectEqual(@as(usize, 2), Sink.count);
    try t.expectEqual(id("chunks_32_fp8"), Sink.calls[0].id);
    f.init();
    try sparse(&f, 0x2000, 0x3000, partials, 641);
    try t.expectEqual(@as(usize, 1), Sink.count);
    try t.expectEqual(id("chunks_32_fp8_fused"), Sink.calls[0].id);
}

test "GLM latent contract: partials capacity boundary cannot launch an overflowing nonfused call" {
    const saved = latent.contract_checks.setFused(true); // TF_GLM_FUSED_SPARSE=1 for this test
    defer _ = latent.contract_checks.setFused(saved);
    var f: Fake = undefined;
    for ([_]u64{ 0, 0x3000 }) |scales| {
        f.init();
        try sparse(&f, 0x2000, scales, partials, 640);
        try t.expectEqual(@as(usize, 2), Sink.count);
        try t.expectEqual(if (scales == 0) id("chunks_32") else id("chunks_32_fp8"), Sink.calls[0].id);
        try t.expectEqual(id("merge"), Sink.calls[1].id);
        try t.expectEqual([3]u32{ 640, 1, 4 }, Sink.calls[0].grid);
        f.init();
        try sparse(&f, 0x2000, scales, partials, 641);
        try t.expectEqual(@as(usize, 1), Sink.count);
        try t.expectEqual(if (scales == 0) id("chunks_32_fused") else id("chunks_32_fp8_fused"), Sink.calls[0].id);
        try t.expectEqual([3]u32{ 641, 1, 1 }, Sink.calls[0].grid);
        try t.expectEqual([3]u32{ 256, 1, 1 }, Sink.calls[0].block);
        try t.expectEqual(glue.chunksSmem(32), Sink.calls[0].shared);
    }
    // Four chunks times 641 rows need 2564 partial rows; the allocation only holds 2560.
    try t.expect(4 * @as(usize, 641) > partials.rows);
    try t.expect(!latent.fuses(partials, 4, 640));
    try t.expect(latent.fuses(partials, 4, 641));
    var unbounded = partials;
    unbounded.rows = 0;
    try t.expect(!latent.fuses(unbounded, 4, 641));
    try t.expect(!latent.fuses(partials, 0, 641));
    try t.expect(latent.fuses(partials, 4, std.math.maxInt(usize)));
}

test "GLM latent contract: TF_GLM_FUSED_SPARSE is off by default; off keeps main's partials and chunks + merge" {
    const env = @import("sys").env;
    const saved = latent.contract_checks.setFused(null);
    defer _ = latent.contract_checks.setFused(saved);
    _ = env.unsetenv("TF_GLM_FUSED_SPARSE");
    defer _ = env.unsetenv("TF_GLM_FUSED_SPARSE");
    try t.expect(!latent.fusedSparse());
    for ([_][:0]const u8{ "0", "1" }) |raw| {
        _ = latent.contract_checks.setFused(null);
        _ = env.setenv("TF_GLM_FUSED_SPARSE", raw, 1);
        try t.expectEqual(raw[0] == '1', latent.fusedSparse());
    }
    // Main's 512-wide prefill partials: four 512-row dense chunks or one sparse call of a 1024-row segment.
    const dense_rows: usize = 4 * 512;
    const sparse_rows = latent.chunksFor(2048) * 1024;
    try t.expectEqual(@max(dense_rows, sparse_rows), latent.partialRows(dense_rows, sparse_rows, false));
    try t.expectEqual(dense_rows, latent.partialRows(dense_rows, sparse_rows, true));
    var main_p = partials;
    main_p.rows = latent.partialRows(dense_rows, sparse_rows, false);
    var f: Fake = undefined;
    _ = latent.contract_checks.setFused(false);
    for ([_]u64{ 0, 0x3000 }) |scales| {
        for ([_]usize{ 641, 1024 }) |rows| {
            f.init();
            try sparse(&f, 0x2000, scales, main_p, rows);
            try t.expectEqual(@as(usize, 2), Sink.count);
            try t.expectEqual(if (scales == 0) id("chunks_32") else id("chunks_32_fp8"), Sink.calls[0].id);
            try t.expectEqual([3]u32{ @intCast(rows), 1, 4 }, Sink.calls[0].grid);
            try t.expectEqual(id("merge"), Sink.calls[1].id);
        }
        // Off, a call past a smaller allocation is refused before any launch, never fused or overflowed.
        f.init();
        try t.expectError(error.PartialsOverflow, sparse(&f, 0x2000, scales, partials, 641));
        try t.expectEqual(@as(usize, 0), Sink.count);
    }
    _ = latent.contract_checks.setFused(true);
    f.init();
    try sparse(&f, 0x2000, 0, partials, 641);
    try t.expectEqual(@as(usize, 1), Sink.count);
    try t.expectEqual(id("chunks_32_fused"), Sink.calls[0].id);
}

test "GLM latent contract: fused sparse grids and shared bounds cover both head tiles and cache formats" {
    const saved = latent.contract_checks.setFused(true); // TF_GLM_FUSED_SPARSE=1 for this test
    defer _ = latent.contract_checks.setFused(saved);
    var f: Fake = undefined;
    var p = partials;
    p.rows = 1;
    for ([_]usize{ 1, 63, 64, 129 }) |rows| {
        for ([_]u64{ 0, 0x3000 }) |scales| {
            f.init();
            try sparse(&f, 0x2000, scales, p, rows);
            const wide = rows >= 64;
            const want = if (wide)
                (if (scales == 0) id("chunks_32_fused") else id("chunks_32_fp8_fused"))
            else
                (if (scales == 0) id("chunks_16_fused") else id("chunks_16_fp8_fused"));
            try t.expectEqual(@as(usize, 1), Sink.count);
            try t.expectEqual(want, Sink.calls[0].id);
            try t.expectEqual([3]u32{ @intCast(rows), if (wide) 1 else 2, 1 }, Sink.calls[0].grid);
            try t.expectEqual([3]u32{ 256, 1, 1 }, Sink.calls[0].block);
            try t.expectEqual(if (wide) glue.chunksSmem(32) else glue.chunksSmem(16), Sink.calls[0].shared);
        }
    }
}

test "GLM latent contract: MMA selection requires opt-in, 64 rows and each 16-byte pointer" {
    const checks = latent.contract_checks;
    const ptrs = [3]u64{ 0x1000, 0x2000, 0x3000 };
    try t.expect(!checks.rowsEnabled(64, ptrs, false));
    try t.expect(!checks.rowsEnabled(63, ptrs, true));
    for ([_]usize{ 64, 127, 128, 129, 4096 }) |rows| try t.expect(checks.rowsEnabled(rows, ptrs, true));
    for (0..ptrs.len) |i| {
        for (1..16) |offset| {
            var bad = ptrs;
            bad[i] += offset;
            try t.expect(!checks.rowsEnabled(64, bad, true));
        }
    }
}

test "GLM latent contract: real headsMma refuses invalid strides and tile shapes before dispatch" {
    const Shape = struct { n: usize = 512, k: usize = 256, xr: usize = 2048, orow: usize = 4096 };
    const bad = [_]Shape{
        .{ .n = 511 },
        .{ .k = 255 },
        .{ .xr = 2049 },
        .{ .orow = 4097 },
        .{ .n = 3, .k = 3 },
    };
    var f: Fake = undefined;
    for (bad) |shape| {
        f.init();
        try t.expectError(error.LatentShape, latent.contract_checks.heads(f.kernels.latent_mma_kn, glue.latent_mma_smem[0], f.stream(), 0x1000, shape.xr, 0x2000, 0x3000, shape.orow, 129, 8, shape.n, shape.k));
        try t.expectEqual(@as(usize, 0), Sink.count);
    }
    // n*k modulo 8 follows from the valid n/k tiles; its malformed witness also violates those tiles.
    try t.expect((@as(usize, 3) * 3) % 8 != 0);
}

test "GLM latent contract: both MMA launches retain their grid, block and shared-memory envelope" {
    var f: Fake = undefined;
    for ([_]usize{ 64, 127, 128, 129, 257 }) |rows| {
        for ([_]usize{ 1, 8, 32 }) |heads| {
            for ([_]bool{ false, true }) |nk| {
                f.init();
                const n: usize = if (nk) 256 else 512;
                const k: usize = if (nk) 512 else 256;
                const which: usize = @intFromBool(nk);
                const function = if (nk) f.kernels.latent_mma_nk else f.kernels.latent_mma_kn;
                try latent.contract_checks.heads(function, glue.latent_mma_smem[which], f.stream(), 0x1000, heads * k, 0x2000, 0x3000, heads * n, rows, heads, n, k);
                try t.expectEqual(@as(usize, 1), Sink.count);
                try t.expectEqual(if (nk) id("latent_mma_nk") else id("latent_mma_kn"), Sink.calls[0].id);
                try t.expectEqual([3]u32{ @intCast(n / 128), @intCast((rows + 127) / 128), @intCast(heads) }, Sink.calls[0].grid);
                try t.expectEqual([3]u32{ 256, 1, 1 }, Sink.calls[0].block);
                try t.expectEqual(glue.latent_mma_smem[which], Sink.calls[0].shared);
            }
        }
    }
}
