//! Compare baseline, fast projection and fused greedy picks byte for byte on Metal.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");
const wo = tf.weight_only;
const api = tf.weight_only_metal_adapter(wo, mtl);

const label = "metal weight-only fast";

fn randomBf16(rng: std.Random) u16 {
    const pick = rng.uintLessThan(u8, 32);
    if (pick == 0) return 0x0000;
    if (pick == 1) return 0x8000;
    if (pick == 2) return rng.int(u16) & 0x807f;
    const sign: u16 = @as(u16, rng.int(u1)) << 15;
    const exp: u16 = @as(u16, rng.intRangeAtMost(u8, 0x38, 0x44)) << 7;
    const mant: u16 = rng.int(u7);
    return sign | exp | mant;
}

fn fillBf16Bytes(buf: []u8, rng: std.Random) void {
    for (0..buf.len / 2) |i| std.mem.writeInt(u16, buf[2 * i ..][0..2], randomBf16(rng), .little);
}

fn fillCase(a: std.mem.Allocator, p: wo.Params, rng: std.Random) !struct { x: []u8, w: []u8, s: []u8, b: []u8 } {
    const sizes = try wo.validate(p);
    const x = try a.alloc(u8, sizes.x);
    errdefer a.free(x);
    const w = try a.alloc(u8, sizes.weight);
    errdefer a.free(w);
    const s = try a.alloc(u8, @max(@as(usize, 4), sizes.scales));
    errdefer a.free(s);
    const b = try a.alloc(u8, @max(@as(usize, 4), sizes.biases));
    errdefer a.free(b);
    fillBf16Bytes(x, rng);
    @memset(s, 0);
    @memset(b, 0);
    switch (p.format) {
        .bf16 => fillBf16Bytes(w, rng),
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
                .f16 => for (0..sizes.scales / 2) |i| {
                    const sv: f16 = @floatFromInt(rng.intRangeAtMost(i32, -8, 8));
                    const bv: f16 = @floatFromInt(rng.intRangeAtMost(i32, -8, 8));
                    std.mem.writeInt(u16, s[2 * i ..][0..2], @bitCast(sv / 16.0), .little);
                    std.mem.writeInt(u16, b[2 * i ..][0..2], @bitCast(bv / 16.0), .little);
                },
                .f32 => for (0..sizes.scales / 4) |i| {
                    const sv: f32 = @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -16, 16))) / 32.0;
                    const bv: f32 = @as(f32, @floatFromInt(rng.intRangeAtMost(i32, -16, 16))) / 32.0;
                    std.mem.writeInt(u32, s[4 * i ..][0..4], @bitCast(sv), .little);
                    std.mem.writeInt(u32, b[4 * i ..][0..4], @bitCast(bv), .little);
                },
            }
        },
    }
    return .{ .x = x, .w = w, .s = s, .b = b };
}

fn viewOf(ref: rig_.Ref, shift: usize, len: usize) api.View {
    return .{ .buffer = ref.buf, .offset = ref.off + shift, .len = len };
}

fn checkProjectionCase(a: std.mem.Allocator, r: *rig_.Rig, kernels: *const api.Kernels, p: wo.Params, rng: std.Random, w_shift: usize) !bool {
    const sizes = try wo.validate(p);
    const data = try fillCase(a, p, rng);
    defer a.free(data.x);
    defer a.free(data.w);
    defer a.free(data.s);
    defer a.free(data.b);

    const w_padded = try a.alloc(u8, data.w.len + w_shift);
    defer a.free(w_padded);
    @memset(w_padded[0..w_shift], 0);
    @memcpy(w_padded[w_shift..], data.w);

    for (std.enums.values(api.Control)) |control| {
        const rep: c_int = if (control == .repeat) 5 else 0;
        const saved0 = data.x[0];
        const saved1 = data.x[1];
        if (control == .nan) {
            data.x[0] = 0xc0;
            data.x[1] = 0x7f;
        }
        defer if (control == .nan) {
            data.x[0] = saved0;
            data.x[1] = saved1;
        };

        r.reset();
        const rx = try r.input(data.x);
        const rw = try r.input(w_padded);
        const rs = try r.input(data.s);
        const rb = try r.input(data.b);
        const out_base = try r.output(sizes.out);
        const out_fast = try r.output(sizes.out);
        const pass = r.begin();
        try kernels.testEncode(pass.e, p, viewOf(rx, 0, data.x.len), viewOf(rw, w_shift, data.w.len), viewOf(rs, 0, data.s.len), viewOf(rb, 0, data.b.len), viewOf(out_base, 0, sizes.out), control, rep);
        try kernels.testEncodeFast(pass.e, p, viewOf(rx, 0, data.x.len), viewOf(rw, w_shift, data.w.len), viewOf(rs, 0, data.s.len), viewOf(rb, 0, data.b.len), viewOf(out_fast, 0, sizes.out), control, rep);
        try r.finish(pass);
        if (!try r.intact()) return false;
        if (!std.mem.eql(u8, r.bytes(out_base, sizes.out), r.bytes(out_fast, sizes.out))) {
            std.debug.print("FAIL {s}: fmt={t} rows={d} n={d} k={d} g={d} scale={t} ctl={t} shift={d}\n", .{ label, p.format, p.rows, p.n, p.k, p.group, p.scale_kind, control, w_shift });
            return false;
        }
    }
    return true;
}

fn checkArgmaxCase(a: std.mem.Allocator, r: *rig_.Rig, kernels: *const api.Kernels, fz_argmax: mtl.Pipeline, p: wo.Params, x_bytes: []const u8, w_bytes: []const u8) !bool {
    const sizes = try wo.validate(p);
    const dummy = [_]u8{ 0, 0, 0, 0 };
    const rows: usize = @intCast(p.rows);
    const n_u32: u32 = @intCast(p.n);
    const num_parts = (@as(usize, @intCast(p.n)) + 255) / 256;
    const parts_bytes = rows * num_parts * 2 * 4;
    const out_bytes = rows * 4;

    r.reset();
    const rx = try r.input(x_bytes);
    const rw = try r.input(w_bytes);
    const rs = try r.input(&dummy);
    const logits = try r.scratch(sizes.out);
    const parts = try r.scratch(parts_bytes);
    const ref_out = try r.output(out_bytes);
    const fused_out = try r.output(out_bytes);

    const pass = r.begin();
    try kernels.testEncode(pass.e, p, viewOf(rx, 0, x_bytes.len), viewOf(rw, 0, w_bytes.len), viewOf(rs, 0, dummy.len), viewOf(rs, 0, dummy.len), viewOf(logits, 0, sizes.out), .production, 0);
    pass.e.setPipeline(fz_argmax);
    pass.e.setBuffer(logits.buf, logits.off, 0);
    pass.e.setBuffer(ref_out.buf, ref_out.off, 1);
    pass.e.setBytes(std.mem.asBytes(&n_u32), 2);
    pass.e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
    pass.e.barrier();
    try kernels.encodeArgmax(pass.e, p, viewOf(rx, 0, x_bytes.len), viewOf(rw, 0, w_bytes.len), viewOf(parts, 0, parts_bytes), viewOf(fused_out, 0, out_bytes));
    try r.finish(pass);
    if (!try r.intact()) return false;
    if (!std.mem.eql(u8, r.bytes(ref_out, out_bytes), r.bytes(fused_out, out_bytes))) {
        std.debug.print("FAIL {s} argmax: rows={d} n={d} k={d}\n", .{ label, p.rows, p.n, p.k });
        return false;
    }
    _ = a;
    return true;
}

pub fn run(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, only: ?[]const u8) !usize {
    if (only) |needle| if (std.mem.indexOf(u8, label, needle) == null) return 0;
    const text = try api.source(a, sources.core_weight_only_body, sources.core_weight_only, true);
    defer a.free(text);
    var kernels = try api.Kernels.loadWithOptions(device, text, true, .{ .fast = true, .fused_argmax = true });
    defer kernels.deinit();
    const fz_argmax = try rig_.pipeline(device, tf.flashnext_replay.glue_source, "fz_argmax");
    defer fz_argmax.deinit();
    var r: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer r.deinit();

    var prng = std.Random.DefaultPrng.init(0x9e3779b97f4a7c15);
    const rng = prng.random();
    var ok = true;
    var checked: usize = 0;

    // 1. BF16 M=1,2,4,8,16 across all Qwen4 K widths and narrow/wide/odd N.
    for ([_]c_int{ 1, 2, 4, 8, 16 }) |rows| {
        for ([_]c_int{ 256, 512, 2048, 4096, 8192 }) |k| {
            const n: c_int = if (rows == 1 and k == 512) 520 else 9;
            const p: wo.Params = .{ .rows = rows, .n = n, .k = k, .format = .bf16, .group = 64, .scale_kind = .bf16 };
            if (!try checkProjectionCase(a, &r, &kernels, p, rng, 0)) ok = false;
            checked += 1;
        }
    }
    // 2. BF16 odd K tails and unaligned weights.
    for ([_]c_int{ 1, 3, 7, 31, 33, 63, 65, 127, 129, 255, 257, 511, 513 }) |k| {
        for ([_]c_int{ 1, 4, 16 }) |rows| {
            const p: wo.Params = .{ .rows = rows, .n = 7, .k = k, .format = .bf16, .group = 64, .scale_kind = .bf16 };
            if (!try checkProjectionCase(a, &r, &kernels, p, rng, 0)) ok = false;
            checked += 1;
        }
    }
    for ([_]usize{ 1, 2, 4 }) |shift| {
        const p: wo.Params = .{ .rows = 4, .n = 7, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        if (!try checkProjectionCase(a, &r, &kernels, p, rng, shift)) ok = false;
        checked += 1;
    }
    // 3. Quantized formats (fp8, nvfp4, mlx4/mlx8 x g32/64/128 x bf16/f16/f32) for M=1,2,4,8,16.
    for ([_]c_int{ 1, 2, 4, 8, 16 }) |rows| {
        if (!try checkProjectionCase(a, &r, &kernels, .{ .rows = rows, .n = 7, .k = 129, .format = .fp8, .group = 64, .scale_kind = .bf16, .global_scale = 0.375 }, rng, 0)) ok = false;
        if (!try checkProjectionCase(a, &r, &kernels, .{ .rows = rows, .n = 7, .k = 80, .format = .nvfp4, .group = 64, .scale_kind = .bf16, .global_scale = 0.25 }, rng, 0)) ok = false;
        checked += 2;
        for ([_]wo.Format{ .mlx4, .mlx8 }) |fmt| {
            for ([_]c_int{ 32, 64, 128 }) |group| {
                const kind: wo.Scale = if (group == 32) .bf16 else if (group == 64) .f16 else .f32;
                if (!try checkProjectionCase(a, &r, &kernels, .{ .rows = rows, .n = 5, .k = group * 3, .format = fmt, .group = group, .scale_kind = kind }, rng, 0)) ok = false;
                checked += 1;
            }
        }
    }
    // 4. Fused greedy argmax vs baseline + fz_argmax across random, odd shapes, and ties/NaNs/-Inf.
    for ([_]c_int{ 1, 2, 4, 8, 16 }) |rows| {
        for ([_]struct { n: c_int, k: c_int }{
            .{ .n = 7, .k = 65 },
            .{ .n = 257, .k = 512 },
            .{ .n = 520, .k = 2048 },
        }) |shape| {
            const p: wo.Params = .{ .rows = rows, .n = shape.n, .k = shape.k, .format = .bf16, .group = 64, .scale_kind = .bf16 };
            const data = try fillCase(a, p, rng);
            defer a.free(data.x);
            defer a.free(data.w);
            defer a.free(data.s);
            defer a.free(data.b);
            if (!try checkArgmaxCase(a, &r, &kernels, fz_argmax, p, data.x, data.w)) ok = false;
            checked += 1;
        }
    }
    // Explicit BF16 rounding tie across parts (col 17 vs col 270).
    {
        const p: wo.Params = .{ .rows = 1, .n = 300, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        const sizes = try wo.validate(p);
        const x = try a.alloc(u8, sizes.x);
        defer a.free(x);
        const w = try a.alloc(u8, sizes.weight);
        defer a.free(w);
        @memset(x, 0);
        @memset(w, 0);
        std.mem.writeInt(u16, x[0..2], 0x3f80, .little);
        std.mem.writeInt(u16, x[2..4], 0x3a80, .little);
        std.mem.writeInt(u16, w[2 * (17 * 512 + 0) ..][0..2], 0x3f80, .little);
        std.mem.writeInt(u16, w[2 * (17 * 512 + 1) ..][0..2], 0x3f80, .little);
        std.mem.writeInt(u16, w[2 * (270 * 512 + 0) ..][0..2], 0x3f80, .little);
        std.mem.writeInt(u16, w[2 * (270 * 512 + 1) ..][0..2], 0x4040, .little);
        if (!try checkArgmaxCase(a, &r, &kernels, fz_argmax, p, x, w)) ok = false;
        checked += 1;
        // Mixed NaNs span different parts; the backend's existing argmax supplies the reference.
        for ([_]usize{ 33, 271 }) |col| std.mem.writeInt(u16, w[2 * col * 512 ..][0..2], 0x7fc0, .little);
        if (!try checkArgmaxCase(a, &r, &kernels, fz_argmax, p, x, w)) ok = false;
        checked += 1;
        // All-ineligible Metal rows retain their sentinel; CUDA retains its own first-column policy.
        for ([_]u16{ 0xff80, 0x7fc0, 0x0000 }) |value| {
            @memset(w, 0);
            for (0..300) |col| std.mem.writeInt(u16, w[2 * col * 512 ..][0..2], value, .little);
            if (!try checkArgmaxCase(a, &r, &kernels, fz_argmax, p, x, w)) ok = false;
            checked += 1;
        }
    }

    std.debug.print("{s} {s}: {d} byte-for-byte projection and fused-argmax cases across M=1..16, Qwen4 K/groups, odd tails and controls 0..4\n", .{ if (ok) "PASS" else "FAIL", label, checked });
    return @intFromBool(!ok);
}
