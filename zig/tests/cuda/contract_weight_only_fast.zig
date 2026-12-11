//! Byte-for-byte CUDA GPU parity between baseline tf_qwen4_projection, the fast kernels, and fused greedy argmax.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const wo = core.weight_only;
const api = core.weight_only_cuda_adapter(wo, cuda);
const argmax = core.weight_only_contract.argmax;
const rig_ = @import("contract_rig.zig");

/// The fused pick on guarded contract buffers; it replaces the baseline projection then the served greedy kernel.
const Fused = struct {
    pub const name = "cuda";
    pub const Rig = rig_.Rig;
    pub const rule: argmax.Rule = .cuda;
    pub const replaces = "cuda weight-only projection then tf_argmax_rows_i32_kernel";
    kernels: *const api.Kernels,
    greedy: cuda.Function,
    shift: argmax.Shift = .{},
    // x, w, picks, parts, baseline logits, replaced picks
    buffers: [6]cuda.DeviceBuffer = undefined,
    fn view(b: *const Fused, i: usize, offset: usize) api.View {
        return .{ .buffer = &b.buffers[i], .offset = offset, .len = b.buffers[i].len - offset };
    }
    pub fn bind(b: *Fused, r: *Rig, f: argmax.Fixture) !void {
        const rows = f.rows();
        const parts = rows * ((f.n() + 255) / 256) * 16;
        const lens = [_]usize{ f.xb.len, f.wb.len, rows * 4, parts, rows * f.n() * 2, rows * 4 };
        const ptrs = [_]u64{
            try r.input(f.xb),      try r.input(f.wb),      try r.output(lens[2]),
            try r.scratch(lens[3]), try r.scratch(lens[4]), try r.scratch(lens[5]),
        };
        for (&b.buffers, ptrs, lens) |*buf, ptr, len| buf.* = .{ .d = r.gpu.d, .ptr = ptr, .len = len };
        b.shift = f.shift;
    }
    /// The column control reads weights one column late over n - 1 ids.
    pub fn fused(b: *Fused, r: *Rig, p: wo.Params, late: bool) !void {
        var q = p;
        if (late) q.n -= 1;
        const skip: usize = if (late) 2 * @as(usize, @intCast(p.k)) else 0;
        const x = b.view(0, b.shift.x);
        try b.kernels.encodeArgmax(r.s, q, x, b.view(1, b.shift.w + skip), b.view(3, 0), b.view(2, 0));
        try r.s.synchronize();
    }
    pub fn oracle(b: *Fused, r: *Rig, p: wo.Params, sums: bool, into_output: bool) !void {
        const none: api.View = .{ .buffer = &b.buffers[5], .len = 0 };
        const control: api.Control = if (sums) .sums else .production;
        const x = b.view(0, b.shift.x);
        try b.kernels.testEncode(r.s, p, x, b.view(1, b.shift.w), none, none, b.view(4, 0), control, 0);
        var args: cuda.Args = .{};
        args.add(@as(u64, @intCast(b.buffers[4].ptr)));
        args.add(@as(u64, @intCast(b.buffers[if (into_output) 2 else 5].ptr)));
        args.add(@as(i64, p.rows));
        args.add(@as(i64, p.n));
        args.add(@as(i64, p.n));
        args.add(@as(i32, 0));
        try cuda.launch.launch(b.greedy, .{ .grid = .{ .x = @intCast(p.rows) }, .block = .{ .x = 256 } }, r.s, &args);
        try r.s.synchronize();
    }
    pub fn oracleBytes(b: *Fused, r: *Rig) ![]const u8 {
        return r.bytes(b.buffers[5].ptr, b.buffers[5].len);
    }
    pub fn logits(b: *Fused, r: *Rig) ![]const u8 {
        return r.bytes(b.buffers[4].ptr, b.buffers[4].len);
    }
    /// The guard control writes the byte after the picks, inside the rig's guard.
    pub fn spoil(b: *Fused, _: *Rig) !void {
        const end = b.buffers[2].ptr + @as(u64, b.buffers[2].len);
        const past: cuda.DeviceBuffer = .{ .d = b.buffers[2].d, .ptr = end, .len = 1 };
        try past.upload(0, &[_]u8{0});
    }
};
pub const ArgmaxCase = argmax.Case(core.contract, Fused);
pub const argmax_count = argmax.case_count;

/// Registers the three alignments and four planted controls with the contract runner's gates.
pub fn collect(
    a: std.mem.Allocator,
    gpu: check.Gpu,
    stream: cuda.Stream,
    kernels: *const api.Kernels,
    greedy: cuda.Function,
    cases: *[argmax_count]ArgmaxCase,
    out: *std.ArrayList(core.contract.gates.Kernel),
) !void {
    for (cases, argmax.variants) |*case, v| case.* = .{
        .a = a,
        .rig = .{ .gpu = gpu, .s = stream },
        .backend = .{ .kernels = kernels, .greedy = greedy },
        .shift = v.shift,
        .control = v.control,
    };
    for (cases) |*case| try out.append(a, case.kernel());
}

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
    const s = try a.alloc(u8, @max(@as(usize, 16), sizes.scales));
    errdefer a.free(s);
    const b = try a.alloc(u8, @max(@as(usize, 16), sizes.biases));
    errdefer a.free(b);
    fillBf16Bytes(x, rng);
    @memset(s, 0);
    @memset(b, 0);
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

fn checkProjectionCase(gpu: check.Gpu, stream: cuda.Stream, kernels: *const api.Kernels, p: wo.Params, rng: std.Random, w_shift: usize) !void {
    const a = gpu.gpa;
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

    const got_base = try a.alloc(u8, sizes.out);
    defer a.free(got_base);
    const got_fast = try a.alloc(u8, sizes.out);
    defer a.free(got_fast);

    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, w_padded);
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, data.s);
    defer ds.free();
    var db = try cuda.DeviceBuffer.fromHost(gpu.d, data.b);
    defer db.free();
    var d_base = try cuda.DeviceBuffer.alloc(gpu.d, sizes.out);
    defer d_base.free();
    var d_fast = try cuda.DeviceBuffer.alloc(gpu.d, sizes.out);
    defer d_fast.free();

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
        var dx = try cuda.DeviceBuffer.fromHost(gpu.d, data.x);
        defer dx.free();
        const xv: api.View = .{ .buffer = &dx, .len = data.x.len };
        const wv: api.View = .{ .buffer = &dw, .offset = w_shift, .len = data.w.len };
        const sv: api.View = .{ .buffer = &ds, .len = data.s.len };
        const bv: api.View = .{ .buffer = &db, .len = data.b.len };
        try kernels.testEncode(stream, p, xv, wv, sv, bv, .{ .buffer = &d_base, .len = sizes.out }, control, rep);
        try kernels.testEncodeFast(stream, p, xv, wv, sv, bv, .{ .buffer = &d_fast, .len = sizes.out }, control, rep);
        try stream.synchronize();
        try d_base.download(0, got_base);
        try d_fast.download(0, got_fast);
        try check.expect(std.mem.eql(u8, got_base, got_fast), "cuda weight-only fast mismatch: fmt={t} rows={d} n={d} k={d} g={d} scale={t} ctl={t} shift={d}", .{ p.format, p.rows, p.n, p.k, p.group, p.scale_kind, control, w_shift });
    }
}

fn checkArgmaxCase(gpu: check.Gpu, stream: cuda.Stream, kernels: *const api.Kernels, greedy: cuda.Function, p: wo.Params, x_bytes: []const u8, w_bytes: []const u8) !void {
    const a = gpu.gpa;
    const sizes = try wo.validate(p);
    const rows: usize = @intCast(p.rows);
    const num_parts = (@as(usize, @intCast(p.n)) + 255) / 256;
    const parts_bytes = rows * num_parts * 4 * 4;
    const out_bytes = rows * 4;
    const dummy = [_]u8{ 0, 0, 0, 0 };

    var dx = try cuda.DeviceBuffer.fromHost(gpu.d, x_bytes);
    defer dx.free();
    var dw = try cuda.DeviceBuffer.fromHost(gpu.d, w_bytes);
    defer dw.free();
    var ds = try cuda.DeviceBuffer.fromHost(gpu.d, &dummy);
    defer ds.free();
    var d_logits = try cuda.DeviceBuffer.alloc(gpu.d, sizes.out);
    defer d_logits.free();
    var d_parts = try cuda.DeviceBuffer.alloc(gpu.d, parts_bytes);
    defer d_parts.free();
    var d_ref = try cuda.DeviceBuffer.alloc(gpu.d, out_bytes);
    defer d_ref.free();
    var d_fused = try cuda.DeviceBuffer.alloc(gpu.d, out_bytes);
    defer d_fused.free();

    try kernels.testEncode(stream, p, .{ .buffer = &dx, .len = x_bytes.len }, .{ .buffer = &dw, .len = w_bytes.len }, .{ .buffer = &ds, .len = dummy.len }, .{ .buffer = &ds, .len = dummy.len }, .{ .buffer = &d_logits, .len = sizes.out }, .production, 0);
    var args: cuda.Args = .{};
    args.add(@as(u64, @intCast(d_logits.ptr)));
    args.add(@as(u64, @intCast(d_ref.ptr)));
    args.add(@as(i64, @intCast(p.rows)));
    args.add(@as(i64, @intCast(p.n)));
    args.add(@as(i64, @intCast(p.n)));
    args.add(@as(i32, 0));
    try cuda.launch.launch(greedy, .{ .grid = .{ .x = @intCast(rows) }, .block = .{ .x = 256 } }, stream, &args);
    try kernels.encodeArgmax(stream, p, .{ .buffer = &dx, .len = x_bytes.len }, .{ .buffer = &dw, .len = w_bytes.len }, .{ .buffer = &d_parts, .len = parts_bytes }, .{ .buffer = &d_fused, .len = out_bytes });
    try stream.synchronize();

    const ref_bytes = try a.alloc(u8, out_bytes);
    defer a.free(ref_bytes);
    const fused_bytes = try a.alloc(u8, out_bytes);
    defer a.free(fused_bytes);
    try d_ref.download(0, ref_bytes);
    try d_fused.download(0, fused_bytes);
    try check.expect(std.mem.eql(u8, ref_bytes, fused_bytes), "cuda weight-only fused argmax mismatch: rows={d} n={d} k={d}", .{ p.rows, p.n, p.k });
}

pub fn run(gpu: check.Gpu) !void {
    if (!cuda.kernels.available) return error.BuiltWithoutKernels;
    const a = gpu.gpa;
    var stream = try cuda.Stream.init(gpu.d, true);
    defer stream.deinit();
    var kernels = try api.Kernels.loadWithOptions(gpu.d, cuda.kernels.qwen4_projection, true, .{ .fast = true, .fused_argmax = true });
    defer kernels.close(stream) catch {};
    var arg_mod = try cuda.Module.load(gpu.d, cuda.kernels.torch_argmax);
    defer arg_mod.unload();
    const greedy = try arg_mod.function("tf_argmax_rows_i32_kernel");

    var prng = std.Random.DefaultPrng.init(0x9e3779b97f4a7c15);
    const rng = prng.random();
    var checked: usize = 0;

    for ([_]c_int{ 1, 2, 4, 8, 16 }) |rows| {
        for ([_]c_int{ 256, 512, 2048, 4096, 8192 }) |k| {
            const n: c_int = if (rows == 1 and k == 512) 520 else 9;
            try checkProjectionCase(gpu, stream, &kernels, .{ .rows = rows, .n = n, .k = k, .format = .bf16, .group = 64, .scale_kind = .bf16 }, rng, 0);
            checked += 1;
        }
    }
    for ([_]c_int{ 1, 3, 7, 31, 33, 63, 65, 127, 129, 255, 257, 511, 513 }) |k| {
        for ([_]c_int{ 1, 4, 16 }) |rows| {
            try checkProjectionCase(gpu, stream, &kernels, .{ .rows = rows, .n = 7, .k = k, .format = .bf16, .group = 64, .scale_kind = .bf16 }, rng, 0);
            checked += 1;
        }
    }
    for ([_]usize{ 1, 2, 4 }) |shift| {
        try checkProjectionCase(gpu, stream, &kernels, .{ .rows = 4, .n = 7, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 }, rng, shift);
        checked += 1;
    }
    for ([_]c_int{ 1, 2, 4, 8, 16 }) |rows| {
        try checkProjectionCase(gpu, stream, &kernels, .{ .rows = rows, .n = 7, .k = 129, .format = .fp8, .group = 64, .scale_kind = .bf16, .global_scale = 0.375 }, rng, 0);
        try checkProjectionCase(gpu, stream, &kernels, .{ .rows = rows, .n = 7, .k = 80, .format = .nvfp4, .group = 64, .scale_kind = .bf16, .global_scale = 0.25 }, rng, 0);
        checked += 2;
        for ([_]wo.Format{ .mlx4, .mlx8 }) |fmt| {
            for ([_]c_int{ 32, 64, 128 }) |group| {
                const kind: wo.Scale = if (group == 32) .bf16 else if (group == 64) .f16 else .f32;
                try checkProjectionCase(gpu, stream, &kernels, .{ .rows = rows, .n = 5, .k = group * 3, .format = fmt, .group = group, .scale_kind = kind }, rng, 0);
                checked += 1;
            }
        }
    }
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
            try checkArgmaxCase(gpu, stream, &kernels, greedy, p, data.x, data.w);
            checked += 1;
        }
    }
    // Explicit BF16 tie & NaN cases.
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
        try checkArgmaxCase(gpu, stream, &kernels, greedy, p, x, w);
        checked += 1;
        // Mixed NaNs span different parts; the backend's existing argmax supplies the reference.
        for ([_]usize{ 33, 271 }) |col| std.mem.writeInt(u16, w[2 * col * 512 ..][0..2], 0x7fc0, .little);
        try checkArgmaxCase(gpu, stream, &kernels, greedy, p, x, w);
        checked += 1;
        // All-ineligible Metal rows retain their sentinel; CUDA retains its own first-column policy.
        for ([_]u16{ 0xff80, 0x7fc0, 0x0000 }) |value| {
            @memset(w, 0);
            for (0..300) |col| std.mem.writeInt(u16, w[2 * col * 512 ..][0..2], value, .little);
            try checkArgmaxCase(gpu, stream, &kernels, greedy, p, x, w);
            checked += 1;
        }
    }
    check.pass("cuda weight-only fast: {d} byte-for-byte projection and fused-argmax cases across M=1..16, Qwen4 K/groups, odd tails and controls 0..4", .{checked});
}
