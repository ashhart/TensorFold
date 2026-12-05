//! Byte-for-byte CUDA projection parity on identical buffers, including controls, alignment and row tiles.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const wo = core.weight_only;
const api = core.weight_only_cuda_adapter(wo, cuda);

fn checkProjectionCase(gpu: check.Gpu, stream: cuda.Stream, kernels: *const api.Kernels, p: wo.Params, rng: std.Random, w_shift: usize) !void {
    const a = gpu.gpa;
    const sizes = try wo.validate(p);
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const fixture = try core.weight_only_contract.Fixture.init(arena.allocator(), p, core.contract.gates.Fill.random, rng.int(u64));
    const data = .{ .x = std.mem.sliceAsBytes(fixture.x), .w = fixture.weight, .s = fixture.scales, .b = fixture.biases };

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
        try kernels.testEncodeScalar(stream, p, xv, wv, sv, bv, .{ .buffer = &d_base, .len = sizes.out }, control, rep);
        try kernels.testEncode(stream, p, xv, wv, sv, bv, .{ .buffer = &d_fast, .len = sizes.out }, control, rep);
        try stream.synchronize();
        try d_base.download(0, got_base);
        try d_fast.download(0, got_fast);
        try check.expect(std.mem.eql(u8, got_base, got_fast), "cuda weight-only fast mismatch: fmt={t} rows={d} n={d} k={d} g={d} scale={t} ctl={t} shift={d}", .{ p.format, p.rows, p.n, p.k, p.group, p.scale_kind, control, w_shift });
    }
}

pub fn run(gpu: check.Gpu) !void {
    if (!cuda.kernels.available) return error.BuiltWithoutKernels;
    return runImage(gpu, cuda.kernels.qwen4_projection);
}

pub fn runImage(gpu: check.Gpu, image: []const u8) !void {
    var stream = try cuda.Stream.init(gpu.d, true);
    defer stream.deinit();
    var kernels = try api.Kernels.load(gpu.d, image, true);
    defer kernels.close(stream) catch {};
    var prng = std.Random.DefaultPrng.init(0x9e3779b97f4a7c15);
    const rng = prng.random();
    var checked: usize = 0;
    for ([_]c_int{ 1, 2, 3, 4, 7, 8, 9, 16, 17 }) |rows| {
        for ([_]c_int{ 248, 256, 264, 320, 504, 512, 520, 576, 1016, 2048, 4096, 8192 }) |k| {
            const n: c_int = if (rows == 1) 521 else 9;
            try checkProjectionCase(gpu, stream, &kernels, .{ .rows = rows, .n = n, .k = k, .format = .bf16, .group = 64, .scale_kind = .bf16 }, rng, 0);
            checked += 1;
        }
        for (core.weight_only_contract.variants) |v| {
            try checkProjectionCase(gpu, stream, &kernels, .{ .rows = rows, .n = 7, .k = 256, .format = v.format, .group = v.group, .scale_kind = v.scale_kind }, rng, 0);
            checked += 1;
        }
    }
    for ([_]c_int{ 1, 3, 7, 31, 33, 63, 65, 127, 129, 255, 257, 511, 513 }) |k| {
        for ([_]core.weight_only.Format{ .bf16, .fp8 }) |fmt| {
            try checkProjectionCase(gpu, stream, &kernels, .{ .rows = 3, .n = 7, .k = k, .format = fmt, .group = 64, .scale_kind = .bf16 }, rng, 0);
            checked += 1;
        }
    }
    for ([_]usize{ 1, 2, 4, 7 }) |shift| {
        try checkProjectionCase(gpu, stream, &kernels, .{ .rows = 3, .n = 521, .k = 512, .format = .bf16, .group = 64, .scale_kind = .bf16 }, rng, shift);
        checked += 1;
    }
    check.pass("cuda weight-only wide: {d} exact projection cases, each controls 0..4", .{checked});
}
