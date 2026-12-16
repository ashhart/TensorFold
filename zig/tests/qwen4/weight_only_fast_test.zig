//! Byte-for-byte host equivalence between baseline weight-only projection and the fast/fused-argmax paths.
const std = @import("std");
const wo = @import("core").weight_only;
const t = std.testing;
const a = t.allocator;

extern fn tf_weight_only_cpu(x: [*]const u16, w: [*]const u8, s: [*]const u8, b: [*]const u8, out: [*]u16, p: wo.Params, control: c_int, repetition: c_int) void;
extern fn tf_weight_only_fast_cpu(x: [*]const u16, w: [*]const u8, s: [*]const u8, b: [*]const u8, out: [*]u16, p: wo.Params, control: c_int, repetition: c_int, force_step: c_int) void;
extern fn tf_weight_only_argmax_metal_ref_cpu(logits: [*]const u16, out: [*]u32, rows: c_int, n: c_int) void;
extern fn tf_weight_only_argmax_metal_fused_cpu(x: [*]const u16, w: [*]const u8, out: [*]u32, p: wo.Params, cols_per_tg: c_int) void;
extern fn tf_weight_only_argmax_cuda_ref_cpu(logits: [*]const u16, out: [*]i32, rows: c_int, n: c_int) void;
extern fn tf_weight_only_argmax_cuda_fused_cpu(x: [*]const u16, w: [*]const u8, out: [*]i32, p: wo.Params, cols_per_tg: c_int) void;

fn randomBf16(rng: std.Random) u16 {
    const pick = rng.uintLessThan(u8, 32);
    if (pick == 0) return 0x0000; // +0.0
    if (pick == 1) return 0x8000; // -0.0
    if (pick == 2) return rng.int(u16) & 0x807f; // subnormal
    // Arbitrary finite BF16 exponent in [0x38..0x44] to produce rich rounding & cancellation.
    const sign: u16 = @as(u16, rng.int(u1)) << 15;
    const exp: u16 = @as(u16, rng.intRangeAtMost(u8, 0x38, 0x44)) << 7;
    const mant: u16 = rng.int(u7);
    return sign | exp | mant;
}

fn fillBf16Bytes(buf: []u8, rng: std.Random) void {
    for (0..buf.len / 2) |i| std.mem.writeInt(u16, buf[2 * i ..][0..2], randomBf16(rng), .little);
}

fn fillBf16Words(buf: []u16, rng: std.Random) void {
    for (buf) |*v| v.* = randomBf16(rng);
}

fn checkFastCase(p: wo.Params, seed: u64, w_unaligned_shift: usize, force_step: c_int) !void {
    const sizes = try wo.validate(p);
    const x = try a.alignedAlloc(u16, .@"16", sizes.x / 2);
    defer a.free(x);
    const w_raw = try a.alignedAlloc(u8, .@"16", sizes.weight + w_unaligned_shift);
    defer a.free(w_raw);
    const w = w_raw[w_unaligned_shift..][0..sizes.weight];
    const s = try a.alignedAlloc(u8, .@"16", @max(@as(usize, 16), sizes.scales));
    defer a.free(s);
    const b = try a.alignedAlloc(u8, .@"16", @max(@as(usize, 16), sizes.biases));
    defer a.free(b);
    const base_out = try a.alloc(u16, sizes.out / 2);
    defer a.free(base_out);
    const fast_out = try a.alloc(u16, sizes.out / 2);
    defer a.free(fast_out);

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    fillBf16Words(x, rng);
    switch (p.format) {
        .bf16 => fillBf16Bytes(w, rng),
        .f16 => for (0..w.len / 2) |i| {
            const v: f16 = @as(f16, @floatFromInt(rng.intRangeAtMost(i32, -16, 16))) / 16.0;
            std.mem.writeInt(u16, w[2 * i ..][0..2], @bitCast(v), .little);
        },
        .fp8 => for (w) |*v| {
            v.* = rng.int(u8);
        },
        .nvfp4 => {
            for (w) |*v| v.* = rng.int(u8);
            for (s[0..sizes.scales]) |*v| v.* = rng.uintLessThan(u8, 0x60);
        },
        .mlx4, .mlx8 => {
            for (w) |*v| v.* = rng.int(u8);
            switch (p.scale_kind) {
                .bf16 => {
                    fillBf16Bytes(s[0..sizes.scales], rng);
                    fillBf16Bytes(b[0..sizes.biases], rng);
                },
                .f16 => {
                    for (0..sizes.scales / 2) |i| {
                        const sv: f16 = @floatFromInt(rng.intRangeAtMost(i32, -8, 8));
                        const bv: f16 = @floatFromInt(rng.intRangeAtMost(i32, -8, 8));
                        std.mem.writeInt(u16, s[2 * i ..][0..2], @bitCast(sv / 16.0), .little);
                        std.mem.writeInt(u16, b[2 * i ..][0..2], @bitCast(bv / 16.0), .little);
                    }
                },
                .f32 => {
                    for (0..sizes.scales / 4) |i| {
                        const sv: f32 = @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -16, 16))) / 32.0;
                        const bv: f32 = @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -16, 16))) / 32.0;
                        std.mem.writeInt(u32, s[4 * i ..][0..4], @bitCast(sv), .little);
                        std.mem.writeInt(u32, b[4 * i ..][0..4], @bitCast(bv), .little);
                    }
                },
            }
        },
    }

    // Exercise every control mode (0=production, 1=nan, 2=repeat, 3=tail, 4=sums) byte-for-byte.
    for ([_]c_int{ 0, 1, 2, 3, 4 }) |control| {
        const rep: c_int = if (control == 2) 7 else 0;
        if (control == 1) x[0] = 0x7fc0; // inject NaN on row 0 to exercise control 1
        @memset(base_out, 0xaaaa);
        @memset(fast_out, 0x5555);
        tf_weight_only_cpu(x.ptr, w.ptr, s.ptr, b.ptr, base_out.ptr, p, control, rep);
        tf_weight_only_fast_cpu(x.ptr, w.ptr, s.ptr, b.ptr, fast_out.ptr, p, control, rep, force_step);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(base_out), std.mem.sliceAsBytes(fast_out));
        if (control == 1) x[0] = randomBf16(rng);
    }
}

test "weight-only fast host: BF16 M=1,2,4,8,16 across representative K widths and every control mode" {
    var seed: u64 = 0x9e3779b97f4a7c15;
    for ([_]c_int{ 1, 2, 4, 8, 16 }) |rows| {
        for ([_]c_int{ 256, 512, 2048, 4096, 8192 }) |k| {
            const n: c_int = if (k >= 4096) 5 else 9;
            const p: wo.Params = .{ .rows = rows, .n = n, .k = k, .format = .bf16, .group = 64, .scale_kind = .bf16 };
            try checkFastCase(p, seed, 0, 0);
            // Also verify the k256 path explicitly on K >= 512 shapes and k512 on K >= 512.
            if (k == 512) try checkFastCase(p, seed ^ 0x55, 0, 256);
            seed +%= 0x100000001b3;
        }
    }
}

test "weight-only fast host: BF16 odd K tails, odd M/N, unaligned weights, and nonfinite inputs" {
    var seed: u64 = 0x42463136;
    for ([_]c_int{ 1, 3, 7, 15, 31, 32, 33, 63, 64, 65, 95, 127, 128, 129, 255, 257, 383, 511, 513, 768, 1025 }) |k| {
        for ([_]c_int{ 1, 3, 5, 16 }) |rows| {
            const p: wo.Params = .{ .rows = rows, .n = 7, .k = k, .format = .bf16, .group = 64, .scale_kind = .bf16 };
            try checkFastCase(p, seed, 0, 0);
            seed +%= 0x9e3779b9;
        }
    }
    // Unaligned weight buffer offsets (+1, +2, +4, +8 bytes) must stay bit-for-byte identical.
    for ([_]usize{ 1, 2, 4, 8 }) |shift| {
        const p: wo.Params = .{ .rows = 4, .n = 7, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        try checkFastCase(p, seed ^ shift, shift, 0);
    }
    // Explicit nonfinite & signed-zero stress on BF16 k512 and k256 paths.
    for ([_]c_int{ 256, 512 }) |k| {
        const p: wo.Params = .{ .rows = 4, .n = 5, .k = k, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const sizes = try wo.validate(p);
        const x = try a.alignedAlloc(u16, .@"16", sizes.x / 2);
        defer a.free(x);
        const w = try a.alignedAlloc(u8, .@"16", sizes.weight);
        defer a.free(w);
        const empty: [0]u8 = .{};
        const base_out = try a.alloc(u16, sizes.out / 2);
        defer a.free(base_out);
        const fast_out = try a.alloc(u16, sizes.out / 2);
        defer a.free(fast_out);
        @memset(x, 0x8000); // -0.0 everywhere
        for (0..sizes.weight / 2) |i| std.mem.writeInt(u16, w[2 * i ..][0..2], if (i % 2 == 0) 0x3f80 else 0x8000, .little);
        x[0] = 0x7f80; // +Inf
        x[@intCast(k)] = 0xff80; // -Inf
        x[@intCast(2 * k)] = 0x7fc0; // qNaN
        x[@intCast(3 * k)] = 0x7f80;
        x[@intCast(3 * k + 1)] = 0xff80; // +Inf + -Inf -> NaN
        for ([_]c_int{ 0, 1, 2, 3, 4 }) |control| {
            tf_weight_only_cpu(x.ptr, w.ptr, &empty, &empty, base_out.ptr, p, control, 3);
            tf_weight_only_fast_cpu(x.ptr, w.ptr, &empty, &empty, fast_out.ptr, p, control, 3, 0);
            try t.expectEqualSlices(u8, std.mem.sliceAsBytes(base_out), std.mem.sliceAsBytes(fast_out));
        }
    }
}

test "weight-only fast host: all quantized formats, group sizes 32/64/128, M=1,2,4,8,16, every control" {
    var seed: u64 = 0x517cc1b727220a95;
    for ([_]c_int{ 1, 2, 4, 8, 16 }) |rows| {
        try checkFastCase(.{ .rows = rows, .n = 7, .k = 129, .format = .fp8, .group = 64, .scale_kind = .bf16, .global_scale = 0.375 }, seed, 0, 0);
        try checkFastCase(.{ .rows = rows, .n = 7, .k = 80, .format = .nvfp4, .group = 64, .scale_kind = .bf16, .global_scale = 0.25 }, seed + 1, 0, 0);
        for ([_]wo.Format{ .mlx4, .mlx8 }) |fmt| {
            for ([_]c_int{ 32, 64, 128 }) |group| {
                for (std.enums.values(wo.Scale)) |kind| {
                    try checkFastCase(.{ .rows = rows, .n = 5, .k = group * 3, .format = fmt, .group = group, .scale_kind = kind }, seed, 0, 0);
                    seed +%= 0x9e3779b97f4a7c15;
                }
            }
        }
    }
}

test "weight-only fused argmax host: exact Metal (fz_argmax) and CUDA (argmax_order) parity on random, ties, NaNs, and -Inf" {
    var prng = std.Random.DefaultPrng.init(0xdeadbeefcafebabe);
    const rng = prng.random();
    const empty: [0]u8 = .{};
    for ([_]c_int{ 1, 2, 4, 8, 16 }) |rows| {
        for ([_]struct { n: c_int, k: c_int }{
            .{ .n = 1, .k = 1 },
            .{ .n = 7, .k = 65 },
            .{ .n = 32, .k = 256 },
            .{ .n = 257, .k = 512 },
            .{ .n = 520, .k = 1024 },
        }) |shape| {
            const p: wo.Params = .{ .rows = rows, .n = shape.n, .k = shape.k, .format = .bf16, .group = 64, .scale_kind = .bf16 };
            const sizes = try wo.validate(p);
            const x = try a.alignedAlloc(u16, .@"16", sizes.x / 2);
            defer a.free(x);
            const w = try a.alignedAlloc(u8, .@"16", sizes.weight);
            defer a.free(w);
            const logits = try a.alloc(u16, sizes.out / 2);
            defer a.free(logits);
            const m_ref = try a.alloc(u32, @intCast(rows));
            defer a.free(m_ref);
            const m_got = try a.alloc(u32, @intCast(rows));
            defer a.free(m_got);
            const c_ref = try a.alloc(i32, @intCast(rows));
            defer a.free(c_ref);
            const c_got = try a.alloc(i32, @intCast(rows));
            defer a.free(c_got);

            fillBf16Words(x, rng);
            fillBf16Bytes(w, rng);
            tf_weight_only_cpu(x.ptr, w.ptr, &empty, &empty, logits.ptr, p, 0, 0);
            tf_weight_only_argmax_metal_ref_cpu(logits.ptr, m_ref.ptr, rows, shape.n);
            tf_weight_only_argmax_metal_fused_cpu(x.ptr, w.ptr, m_got.ptr, p, 256);
            try t.expectEqualSlices(u32, m_ref, m_got);

            tf_weight_only_argmax_cuda_ref_cpu(logits.ptr, c_ref.ptr, rows, shape.n);
            tf_weight_only_argmax_cuda_fused_cpu(x.ptr, w.ptr, c_got.ptr, p, 256);
            try t.expectEqualSlices(i32, c_ref, c_got);
        }
    }

    // Explicit tie-breaking and edge cases (each in its own isolated matrix so NaNs cannot leak across rows).
    {
        const p: wo.Params = .{ .rows = 1, .n = 300, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const sizes = try wo.validate(p);
        const x = try a.alignedAlloc(u16, .@"16", sizes.x / 2);
        defer a.free(x);
        const w = try a.alignedAlloc(u8, .@"16", sizes.weight);
        defer a.free(w);
        const logits = try a.alloc(u16, sizes.out / 2);
        defer a.free(logits);
        var m_ref: [1]u32 = undefined;
        var m_got: [1]u32 = undefined;
        var c_ref: [1]i32 = undefined;
        var c_got: [1]i32 = undefined;

        // BF16 rounding must precede the tie decision.
        @memset(x, 0);
        @memset(w, 0);
        x[0] = 0x3f80; // 1.0
        x[1] = 0x3a80; // 2^-10 = 1/1024
        std.mem.writeInt(u16, w[2 * (17 * 512 + 0) ..][0..2], 0x3f80, .little);
        std.mem.writeInt(u16, w[2 * (17 * 512 + 1) ..][0..2], 0x3f80, .little);
        std.mem.writeInt(u16, w[2 * (270 * 512 + 0) ..][0..2], 0x3f80, .little);
        std.mem.writeInt(u16, w[2 * (270 * 512 + 1) ..][0..2], 0x4040, .little);
        tf_weight_only_cpu(x.ptr, w.ptr, &empty, &empty, logits.ptr, p, 0, 0);
        tf_weight_only_argmax_metal_ref_cpu(logits.ptr, &m_ref, 1, 300);
        tf_weight_only_argmax_metal_fused_cpu(x.ptr, w.ptr, &m_got, p, 256);
        try t.expectEqual(@as(u32, 17), m_ref[0]);
        try t.expectEqual(m_ref[0], m_got[0]);
        tf_weight_only_argmax_cuda_ref_cpu(logits.ptr, &c_ref, 1, 300);
        tf_weight_only_argmax_cuda_fused_cpu(x.ptr, w.ptr, &c_got, p, 256);
        try t.expectEqual(@as(i32, 17), c_ref[0]);
        try t.expectEqual(c_ref[0], c_got[0]);

        // Case 2: All zero tie -> col 0 must win.
        @memset(x, 0x8000);
        @memset(w, 0);
        tf_weight_only_cpu(x.ptr, w.ptr, &empty, &empty, logits.ptr, p, 0, 0);
        tf_weight_only_argmax_metal_ref_cpu(logits.ptr, &m_ref, 1, 300);
        tf_weight_only_argmax_metal_fused_cpu(x.ptr, w.ptr, &m_got, p, 256);
        try t.expectEqual(@as(u32, 0), m_ref[0]);
        try t.expectEqual(m_ref[0], m_got[0]);
        tf_weight_only_argmax_cuda_ref_cpu(logits.ptr, &c_ref, 1, 300);
        tf_weight_only_argmax_cuda_fused_cpu(x.ptr, w.ptr, &c_got, p, 256);
        try t.expectEqual(@as(i32, 0), c_ref[0]);
        try t.expectEqual(c_ref[0], c_got[0]);

        // Case 3: NaN at col 5 vs +2.0 at col 260 -> Metal ignores NaN (260), CUDA picks first NaN (5).
        @memset(x, 0);
        @memset(w, 0);
        x[0] = 0x3f80;
        std.mem.writeInt(u16, w[2 * (5 * 512) ..][0..2], 0x7fc0, .little);
        std.mem.writeInt(u16, w[2 * (260 * 512) ..][0..2], 0x4000, .little);
        tf_weight_only_cpu(x.ptr, w.ptr, &empty, &empty, logits.ptr, p, 0, 0);
        tf_weight_only_argmax_metal_ref_cpu(logits.ptr, &m_ref, 1, 300);
        tf_weight_only_argmax_metal_fused_cpu(x.ptr, w.ptr, &m_got, p, 256);
        try t.expectEqual(@as(u32, 260), m_ref[0]);
        try t.expectEqual(m_ref[0], m_got[0]);
        tf_weight_only_argmax_cuda_ref_cpu(logits.ptr, &c_ref, 1, 300);
        tf_weight_only_argmax_cuda_fused_cpu(x.ptr, w.ptr, &c_got, p, 256);
        try t.expectEqual(@as(i32, 5), c_ref[0]);
        try t.expectEqual(c_ref[0], c_got[0]);

        // Case 4: All -Inf -> Metal returns 0xffffffffu (matching fz_argmax), CUDA returns 0 (matching argmax_order).
        @memset(x, 0);
        @memset(w, 0);
        x[0] = 0xff80;
        for (0..300) |col| std.mem.writeInt(u16, w[2 * (col * 512) ..][0..2], 0x3f80, .little);
        tf_weight_only_cpu(x.ptr, w.ptr, &empty, &empty, logits.ptr, p, 0, 0);
        tf_weight_only_argmax_metal_ref_cpu(logits.ptr, &m_ref, 1, 300);
        tf_weight_only_argmax_metal_fused_cpu(x.ptr, w.ptr, &m_got, p, 256);
        try t.expectEqual(@as(u32, 0xffffffff), m_ref[0]);
        try t.expectEqual(m_ref[0], m_got[0]);
        tf_weight_only_argmax_cuda_ref_cpu(logits.ptr, &c_ref, 1, 300);
        tf_weight_only_argmax_cuda_fused_cpu(x.ptr, w.ptr, &c_got, p, 256);
        try t.expectEqual(@as(i32, 0), c_ref[0]);
        try t.expectEqual(c_ref[0], c_got[0]);
    }
}

test "weight-only fast plan: Qwen4 shapes select vector tiles and shared opt-ins default off" {
    if (@import("sys").getenv("TF_QWEN4_FAST_PROJ") == null) try t.expect(!(try wo.fastProjEnabled()));
    if (@import("sys").getenv("TF_QWEN4_FUSED_ARGMAX") == null) try t.expect(!(try wo.fusedArgmaxEnabled()));
    const env = @import("sys").environment;
    inline for (.{ "TF_QWEN4_FAST_PROJ", "TF_QWEN4_FUSED_ARGMAX", "TF_QWEN4_Q8_BACKBONE" }) |name| {
        try t.expect(!try env.value(bool, name, null, false));
        try t.expect(!try env.value(bool, name, "0", false));
        try t.expect(try env.value(bool, name, "1", false));
        try t.expectError(error.InvalidEnvironment, env.value(bool, name, "invalid", false));
        try t.expectError(error.InvalidEnvironment, env.value(bool, name, "bogus", false));
    }
    const r_aligned: wo.Range = .{ .address = 0x10000, .len = 1 << 30 };
    const r_unaligned: wo.Range = .{ .address = 0x10002, .len = 1 << 30 };
    // lm_head / qkv (wide N, K=2048, M=1) -> bf16_k512_m1_n2 (8 cols/TG, 128 threads)
    const wide = (wo.fastPlan(.{ .rows = 1, .n = 248320, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 }, r_aligned, r_aligned)).?;
    try t.expectEqual(wo.FastKind.bf16_k512_m1_n2, wide.kind);
    try t.expectEqual(@as(usize, 128), wide.threads);
    try t.expectEqual(@as(usize, 248320 / 8), wide.grid_x);
    // hc.down (narrow N=256, K=8192, M=1) -> bf16_k512_m1 (1 col/TG, 32 threads -> 256 TGs!)
    const down = (wo.fastPlan(.{ .rows = 1, .n = 256, .k = 8192, .format = .bf16, .group = 64, .scale_kind = .bf16 }, r_aligned, r_aligned)).?;
    try t.expectEqual(wo.FastKind.bf16_k512_m1, down.kind);
    try t.expectEqual(@as(usize, 32), down.threads);
    try t.expectEqual(@as(usize, 256), down.grid_x);
    // hc.up (wide N=8192, K=256, M=1) -> bf16_k256_m1 (8 cols/TG, 128 threads)
    const up = (wo.fastPlan(.{ .rows = 1, .n = 8192, .k = 256, .format = .bf16, .group = 64, .scale_kind = .bf16 }, r_aligned, r_aligned)).?;
    try t.expectEqual(wo.FastKind.bf16_k256_m1, up.kind);
    try t.expectEqual(@as(usize, 128), up.threads);
    try t.expectEqual(@as(usize, 1024), up.grid_x);
    // Multi-row M=16 -> single row-tile of 16 rows
    const m16 = (wo.fastPlan(.{ .rows = 16, .n = 8192, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 }, r_aligned, r_aligned)).?;
    try t.expectEqual(wo.FastKind.bf16_k512_m16, m16.kind);
    try t.expectEqual(@as(usize, 1), m16.grid_y);
    // Unaligned weight -> bf16_gen_m4
    const unal = (wo.fastPlan(.{ .rows = 4, .n = 256, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 }, r_aligned, r_unaligned)).?;
    try t.expectEqual(wo.FastKind.bf16_gen_m4, unal.kind);
    try t.expectEqual(@as(?wo.FastPlan, null), wo.fastPlan(.{ .rows = 1, .n = 64, .k = 64, .format = .f16, .group = 64, .scale_kind = .bf16 }, r_aligned, r_aligned));
}

// Exercise the real load and dispatch decisions without requiring a driver.
const Mock = struct {
    const Self = @This();
    pub const Driver = struct { missing: ?[]const u8 = null, broken: bool = false, threads: c_int = 128, small: ?[]const u8 = null };
    pub const Stream = struct { d: *const Driver, selected: *?[]const u8 };
    pub const DeviceBuffer = struct { d: *const Driver, ptr: usize, len: usize };
    pub const Function = struct {
        symbol: []const u8,
        threads: c_int,
        pub fn attribute(f: Function, _: anytype) !c_int {
            return f.threads;
        }
    };
    pub const Module = struct {
        d: *const Driver,
        pub fn load(d: *const Driver, _: []const u8) !Module {
            return .{ .d = d };
        }
        pub fn unload(_: *Module) void {}
        pub fn function(m: Module, name: [:0]const u8) !Function {
            if (m.d.missing) |bad| if (std.mem.eql(u8, name, bad)) return error.NoSymbol;
            const small = if (m.d.small) |bad| std.mem.eql(u8, name, bad) else false;
            return .{ .symbol = name, .threads = if (small) 64 else 128 };
        }
        pub fn optionalFunction(m: Module, name: [:0]const u8) !?Function {
            if (m.d.broken) return error.DriverFailure;
            var f = m.function(name) catch return null;
            f.threads = @min(f.threads, m.d.threads);
            return f;
        }
    };
    pub const Args = struct {
        pub fn add(_: *Args, _: anytype) void {}
    };
    pub const launch = struct {
        const Dim = struct { x: u32, y: u32 = 1 };
        pub fn launch(f: Function, _: struct { grid: Dim, block: Dim }, stream: Stream, _: *Args) !void {
            try t.expect(stream.selected.* == null);
            stream.selected.* = f.symbol;
        }
    };
    const Api = @import("core").weight_only_cuda_adapter(wo, Self);
    fn open(d: *const Driver, raw: ?[]const u8) !Api.Kernels {
        const fast = try Api.Kernels.fastOverride(raw);
        return Api.Kernels.loadWithOptions(d, "", false, .{ .fast = fast });
    }
    fn check(k: *const Api.Kernels, p: wo.Params, shift: usize, want: []const u8) !void {
        return checkPhase(k, p, shift, want, false);
    }
    fn checkPhase(k: *const Api.Kernels, p: wo.Params, shift: usize, want: []const u8, comptime verify: bool) !void {
        const d = k.module.d;
        var selected: ?[]const u8 = null;
        const x: DeviceBuffer = .{ .d = d, .ptr = 0x10000, .len = 65536 };
        const w: DeviceBuffer = .{ .d = d, .ptr = 0x20000 + shift, .len = 16777216 };
        const y: DeviceBuffer = .{ .d = d, .ptr = 0x3000000, .len = 65536 };
        const empty: Api.View = .{ .buffer = &x, .len = 0 };
        const encode = if (verify) Api.Kernels.encodeVerify else Api.Kernels.encode;
        try encode(k, .{ .d = d, .selected = &selected }, p, .{ .buffer = &x, .len = x.len }, .{ .buffer = &w, .len = w.len }, empty, empty, .{ .buffer = &y, .len = y.len });
        try t.expectEqualStrings(want, selected.?);
    }
};

test "weight-only fast CUDA override distinguishes 0, unset and strict 1 on eligible weights" {
    const api = Mock.Api;
    const d: Mock.Driver = .{};
    var p: wo.Params = .{ .rows = 1, .n = 2048, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    var disabled = try Mock.open(&d, "0");
    try t.expect(!try disabled.prepareBf16Decode());
    try Mock.check(&disabled, p, 0, api.names[0]);
    var auto = try Mock.open(&d, null);
    try Mock.check(&auto, p, 0, api.names[0]); // unqualified
    try t.expect(try auto.prepareBf16Decode());
    try t.expect(!auto.fast_enabled);
    try Mock.check(&auto, p, 0, api.fast_bases[0]);
    try Mock.check(&auto, p, 2, api.names[0]);
    p.n = 512;
    try Mock.check(&auto, p, 0, api.fast_bases[1]);
    p.k = 256;
    try Mock.check(&auto, p, 0, api.names[0]);
    p.k = 2048;
    p.format = .f16;
    try Mock.check(&auto, p, 0, api.names[0]);
    p.format = .bf16;
    p.rows = 2;
    try Mock.check(&auto, p, 0, api.names[0]);
    var strict = try Mock.open(&d, "1");
    try t.expect(!try strict.prepareBf16Decode());
    try Mock.check(&strict, p, 0, api.fast_bases[2]);
    for ([_][]const u8{ "", " " }) |blank| {
        var k = try Mock.open(&d, blank);
        try t.expect(!try k.prepareBf16Decode());
        try Mock.check(&k, p, 0, api.names[0]);
    }
    for ([_][]const u8{ "auto", "00", "01", "true", " 0", "1 ", "2", "-1" }) |bad| try t.expectError(error.InvalidEnvironment, Mock.open(&d, bad));
}

test "weight-only fast CUDA partial image falls back atomically, driver failure propagates" {
    const api = Mock.Api;
    for ([_]Mock.Driver{ .{ .missing = api.fast_bases[0] }, .{ .missing = api.fast_bases[1] }, .{ .threads = 64 } }) |d| {
        var k = try Mock.open(&d, null);
        try t.expect(!try k.prepareBf16Decode());
        try t.expectEqual(@as(usize, 0), k.fast_count);
        try Mock.check(&k, .{ .rows = 1, .n = 2048, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 }, 0, api.names[0]);
        if (d.missing != null) try t.expectError(error.NoSymbol, Mock.open(&d, "1"));
    }
    var broken = try Mock.open(&.{ .broken = true }, null);
    try t.expectError(error.DriverFailure, broken.prepareBf16Decode());
}

test "weight-only fast CUDA auto is limited to GB10 block FP8 35B geometry" {
    const policy = @import("../../src/families/qwen4/cuda_fast_projection.zig");
    const Device = struct {
        cc: u32 = 121,
        label: []const u8 = "NVIDIA GB10",
        pub fn capability(self: @This()) !u32 {
            return self.cc;
        }
        pub fn name(self: @This(), _: []u8) ![]const u8 {
            return self.label;
        }
    };
    var c: @import("../../src/families/qwen4/config.zig").Config = undefined;
    c.hidden = 2048;
    c.vocab = 248320;
    c.layers = 40;
    c.streams = 4;
    c.lowrank = 256;
    c.experts = 256;
    c.top_k = 8;
    c.intermediate = 512;
    c.quant.mode = .fp8_block;
    try t.expect(try policy.qualified(&c, Device{}));
    try t.expect(!try policy.qualified(&c, Device{ .cc = 120 }));
    try t.expect(!try policy.qualified(&c, Device{ .label = "other" }));
    inline for (.{ "hidden", "vocab", "layers", "streams", "lowrank", "experts", "top_k", "intermediate" }) |field| {
        @field(c, field) -= 1;
        try t.expect(!try policy.qualified(&c, Device{}));
        @field(c, field) += 1;
    }
    c.quant.mode = .exl3;
    try t.expect(!try policy.qualified(&c, Device{}));
}

test "weight-only fast CUDA GB10 auto selects aligned K512 plans only for 2-16 verifier rows" {
    const api = Mock.Api;
    const d: Mock.Driver = .{};
    var auto = try Mock.open(&d, null);
    const off = try Mock.open(&d, "0");
    const strict = try Mock.open(&d, "1");
    var p: wo.Params = .{ .rows = 2, .n = 2048, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
    try Mock.checkPhase(&auto, p, 0, api.names[0], true);
    try t.expect(try auto.prepareBf16Decode());
    try t.expect(auto.verifyFastReady() and auto.verifyM16Ready() and !auto.fast_enabled);
    for ([_]c_int{ 1, 512, 640, 2048 }) |n| {
        p.n = n;
        for ([_]c_int{ 512, 2048 }) |k| {
            p.k = k;
            for (2..17) |m| {
                p.rows = @intCast(m);
                const index: usize = if (m == 2) 2 else if (m <= 4) 3 else if (m <= 8) 4 else 5;
                try Mock.checkPhase(&auto, p, 0, api.fast_bases[index], true);
                try Mock.checkPhase(&auto, p, 2, api.names[0], true);
                try Mock.checkPhase(&off, p, 0, api.names[0], true);
                try Mock.checkPhase(&strict, p, 0, api.fast_bases[index], true);
                try Mock.check(&auto, p, 0, api.names[0]);
            }
        }
    }
    p.rows = 1;
    try Mock.checkPhase(&auto, p, 0, api.fast_bases[0], true);
    p.k = 512;
    p.n = 512;
    p.rows = 17;
    try Mock.checkPhase(&auto, p, 0, api.names[0], true);
    try Mock.checkPhase(&strict, p, 0, api.fast_bases[5], true);
    p.rows = 16;
    p.k = 256;
    try Mock.checkPhase(&auto, p, 0, api.names[0], true);
    try Mock.checkPhase(&strict, p, 0, api.fast_bases[10], true);
    p.k = 513;
    try Mock.checkPhase(&auto, p, 0, api.names[0], true);
    p.rows = 3;
    p.k = 256;
    try Mock.checkPhase(&auto, p, 0, api.names[0], true);
    try Mock.checkPhase(&strict, p, 0, api.fast_bases[8], true);
    p.k = 513;
    try Mock.checkPhase(&auto, p, 0, api.names[0], true);
    p.k = 512;
    p.format = .fp8;
    try Mock.checkPhase(&auto, p, 0, api.names[0], true);
}

test "weight-only fast CUDA missing or undersized verifier group preserves only M1" {
    const api = Mock.Api;
    for (api.fast_bases[2..5]) |symbol| {
        for ([_]Mock.Driver{ .{ .missing = symbol }, .{ .small = symbol } }) |d| {
            var auto = try Mock.open(&d, null);
            try t.expect(try auto.prepareBf16Decode());
            try t.expect(!auto.verifyFastReady() and !auto.verifyM16Ready());
            try t.expectEqual(2, auto.fast_count);
            var p: wo.Params = .{ .rows = 1, .n = 2048, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
            try Mock.check(&auto, p, 0, api.fast_bases[0]);
            p.n = 512;
            try Mock.check(&auto, p, 0, api.fast_bases[1]);
            for (2..17) |m| {
                p.rows = @intCast(m);
                try Mock.checkPhase(&auto, p, 0, api.names[0], true);
            }
            if (d.missing != null) try t.expectError(error.NoSymbol, Mock.open(&d, "1"));
        }
    }
}

test "weight-only fast CUDA missing or undersized M16 preserves M1 through M8" {
    const api = Mock.Api;
    const symbol = api.fast_bases[5];
    for ([_]Mock.Driver{ .{ .missing = symbol }, .{ .small = symbol } }) |d| {
        var auto = try Mock.open(&d, null);
        try t.expect(try auto.prepareBf16Decode());
        try t.expect(auto.verifyFastReady() and !auto.verifyM16Ready());
        try t.expectEqual(5, auto.fast_count);
        var p: wo.Params = .{ .rows = 1, .n = 2048, .k = 2048, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        try Mock.check(&auto, p, 0, api.fast_bases[0]);
        p.n = 512;
        try Mock.check(&auto, p, 0, api.fast_bases[1]);
        for (2..17) |m| {
            p.rows = @intCast(m);
            const want = switch (m) {
                2 => api.fast_bases[2],
                3...4 => api.fast_bases[3],
                5...8 => api.fast_bases[4],
                else => api.names[0],
            };
            try Mock.checkPhase(&auto, p, 0, want, true);
        }
        try t.expectError(if (d.missing != null) error.NoSymbol else error.WeightOnlyThreads, Mock.open(&d, "1"));
    }
}
