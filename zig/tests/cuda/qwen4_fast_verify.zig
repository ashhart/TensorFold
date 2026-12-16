//! tf-cuda-test qwen4-fast-verify checks all BF16 outputs, including every vocabulary logit.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const wo = core.weight_only;
const api = core.weight_only_cuda_adapter(wo, ObservedCuda);

// Record the real launch. Byte equality alone cannot distinguish verify dispatch from scalar fallback.
const ObservedCuda = struct {
    pub const Driver = cuda.Driver;
    pub const DeviceBuffer = cuda.DeviceBuffer;
    pub const Stream = cuda.Stream;
    pub const Module = cuda.Module;
    pub const Function = cuda.Function;
    pub const Args = cuda.Args;
    threadlocal var launched: ?Function = null;

    pub const launch = struct {
        pub fn launch(f: Function, cfg: cuda.launch.Config, stream: Stream, args: *Args) !void {
            if (launched != null) return error.UnexpectedExtraProjection;
            try cuda.launch.launch(f, cfg, stream, args);
            launched = f;
        }
    };

    fn require(module: Module, symbol: [:0]const u8, path: []const u8) !void {
        const actual = launched orelse return error.MissingProjectionLaunch;
        launched = null;
        const expected = try module.function(symbol);
        try check.expect(actual.handle == expected.handle, "qwen4-fast-verify {s} expected {s}, wrong kernel or scalar fallback", .{ path, symbol });
    }
};

const shapes = [_]struct { n: c_int, k: c_int }{
    .{ .n = 1, .k = 2048 },
    .{ .n = 4, .k = 8192 },
    .{ .n = 32, .k = 2048 },
    .{ .n = 256, .k = 2048 },
    .{ .n = 512, .k = 2048 },
    .{ .n = 640, .k = 2048 },
    .{ .n = 2048, .k = 512 },
    .{ .n = 2048, .k = 2048 },
    .{ .n = 2048, .k = 4096 },
    .{ .n = 4096, .k = 2048 },
    .{ .n = 8192, .k = 2048 },
    .{ .n = 248320, .k = 2048 },
};

// Normal BF16 values with both signs, all mantissas and biased exponents 120..127.
fn fill(bytes: []u8, rng: std.Random) void {
    rng.bytes(bytes);
    for (0..bytes.len / 2) |i| bytes[2 * i + 1] = (bytes[2 * i + 1] & 0x83) | 0x3c;
}

fn uploadWeights(a: std.mem.Allocator, w: cuda.DeviceBuffer, rng: std.Random) !void {
    const chunk = try a.alloc(u8, @min(w.len, 4 * 1024 * 1024));
    defer a.free(chunk);
    var offset: usize = 0;
    while (offset < w.len) {
        const bytes = chunk[0..@min(chunk.len, w.len - offset)];
        fill(bytes, rng);
        try w.upload(offset, bytes);
        offset += bytes.len;
    }
}

fn compare(path: []const u8, n: usize, scalar: []const u8, got: []const u8) !void {
    const byte = std.mem.findDiff(u8, scalar, got) orelse return;
    const i = byte / 2;
    const want = std.mem.readInt(u16, scalar[2 * i ..][0..2], .little);
    const actual = std.mem.readInt(u16, got[2 * i ..][0..2], .little);
    std.debug.print("FAIL {s} row={d} col={d} scalar=0x{x:0>4} got=0x{x:0>4}\n", .{ path, i / n, i % n, want, actual });
    return error.TestFailed;
}

fn checkRows(gpu: check.Gpu, stream: cuda.Stream, k: *const api.Kernels, strict: *const api.Kernels, p: wo.Params, x: api.View, w: api.View) !void {
    const symbol: [:0]const u8 = switch (p.rows) {
        2 => "tf_qwen4_fast_bf16_k512_m2",
        3, 4 => "tf_qwen4_fast_bf16_k512_m4",
        5...8 => "tf_qwen4_fast_bf16_k512_m8",
        9...16 => "tf_qwen4_fast_bf16_k512_m16",
        else => unreachable,
    };
    const n: usize = @intCast(p.n);
    const len = (try wo.validate(p)).out;
    // Back padded M16 slots outside the view, so a bad store to a repeated row fails even when live logits match.
    const capacity = if (p.rows >= 9) 16 * n * 2 else len;
    var out = try cuda.DeviceBuffer.alloc(gpu.d, capacity);
    defer out.free();
    const scalar = try gpu.gpa.alloc(u8, len);
    defer gpu.gpa.free(scalar);
    const got = try gpu.gpa.alloc(u8, capacity);
    defer gpu.gpa.free(got);
    const y: api.View = .{ .buffer = &out, .len = len };
    const none: api.View = .{ .buffer = x.buffer, .len = 0 };
    errdefer stream.synchronize() catch {};

    // Use different initial bytes so missed writes cannot inherit the preceding result.
    try out.fill8(0x55, stream.handle);
    try k.testEncode(stream, p, x, w, none, none, y, .production, 0);
    try ObservedCuda.require(k.module, "tf_qwen4_projection", "scalar");
    try stream.synchronize();
    try out.download(0, scalar);

    try out.fill8(0xaa, stream.handle);
    try k.encodeVerify(stream, p, x, w, none, none, y);
    try ObservedCuda.require(k.module, symbol, "verify-auto");
    try stream.synchronize();
    try out.download(0, got);
    try compare("verify-auto", n, scalar, got[0..len]);
    try check.expect(std.mem.allEqual(u8, got[len..], 0xaa), "verify-auto wrote padded rows", .{});

    try out.fill8(0xff, stream.handle);
    try strict.encodeVerify(stream, p, x, w, none, none, y);
    try ObservedCuda.require(strict.module, symbol, "explicit-fast");
    try stream.synchronize();
    try out.download(0, got);
    try compare("explicit-fast", n, scalar, got[0..len]);
    try check.expect(std.mem.allEqual(u8, got[len..], 0xff), "explicit-fast wrote padded rows", .{});
}

pub fn run(gpu: check.Gpu) !void {
    if (!cuda.kernels.available) return error.BuiltWithoutKernels;
    var stream = try cuda.Stream.init(gpu.d, true);
    defer stream.deinit();
    const image = cuda.kernels.qwen4_projection;
    var k = try api.Kernels.loadWithOptions(gpu.d, image, false, .{ .fast = null });
    defer k.close(stream) catch {};
    try check.expect(try k.prepareBf16Decode(), "qwen4-fast-verify BF16 decode unavailable", .{});
    try check.expect(k.verifyFastReady() and k.verifyM16Ready(), "qwen4-fast-verify missing fast verify kernels", .{});
    var strict = try api.Kernels.loadWithOptions(gpu.d, image, false, .{ .fast = true });
    defer strict.close(stream) catch {};

    var prng = std.Random.DefaultPrng.init(0x35b_a3b);
    const rng = prng.random();
    // Preserve the original M2..8 inputs and weights across all shapes.
    var extra = std.Random.DefaultPrng.init(0x35b_a3b_16);
    var checked: usize = 0;
    for (shapes) |shape| {
        var p: wo.Params = .{ .rows = 16, .n = shape.n, .k = shape.k, .format = .bf16, .group = 64, .scale_kind = .bf16 };
        errdefer std.debug.print("FAIL qwen4-fast-verify N={d} K={d}\n", .{ shape.n, shape.k });
        const sizes = try wo.validate(p);
        var w = try cuda.DeviceBuffer.alloc(gpu.d, sizes.weight);
        defer w.free();
        try uploadWeights(gpu.gpa, w, rng);
        const x = try gpu.gpa.alloc(u8, sizes.x);
        defer gpu.gpa.free(x);
        const stride = sizes.x / 16;
        fill(x[0 .. 8 * stride], rng);
        fill(x[8 * stride ..], extra.random());
        for (0..16) |row| std.mem.writeInt(u16, x[row * stride ..][0..2], 0x3f80 + @as(u16, @intCast(row)), .little);
        var dx = try cuda.DeviceBuffer.fromHost(gpu.d, x);
        defer dx.free();
        for (2..17) |m| {
            errdefer std.debug.print("FAIL qwen4-fast-verify M={d}\n", .{m});
            p.rows = @intCast(m);
            try checkRows(gpu, stream, &k, &strict, p, .{ .buffer = &dx, .len = stride * m }, .{ .buffer = &w, .len = w.len });
            checked += 1;
        }
        std.debug.print("RESULT qwen4-fast-verify N={d} K={d} M=2..16 scalar=verify-auto=explicit-fast BF16 byte-exact\n", .{ p.n, p.k });
    }
    try check.expect(checked == 180, "qwen4-fast-verify expected 180 cases, got {d}", .{checked});
    check.pass("qwen4-fast-verify {d} cases, {d} shapes including full head logits, m2/m4/m8/m16 launches checked", .{ checked, shapes.len });
}
