//! Exercise the real prompt launch owners on recording buffers and check the isolated CUDA specialization.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const flashnext_sources = @import("flashnext_sources");
const gdn = @import("src/families/qwen4/cuda_gdn.zig");
const ple = @import("src/families/qwen4/cuda_ple.zig");
const prompt = @import("src/families/qwen4/cuda_prompt_state.zig");
const Config = @import("src/families/qwen4/config.zig").Config;
const Range = @import("core").weight_only.Range;
const cases = [_]usize{ 1, 2, 3, 8, 9, 10, 15, 16, 17, 63, 64, 65, 127, 128, 129, 512, 1024, 2048, 4096, 8192 };

test "prompt recurrence retains the entire production loop and has exactly one post-loop state store" {
    const source = try prompt.cuda(a);
    defer a.free(source);
    const base = try flashnext_sources.hybrid.Gdn.cuda(a, @embedFile("kernels/cuda/flashnext_gdn.cu"));
    defer a.free(base);
    const edit = flashnext_sources.geometry;
    const loop = "for (int r = 0; r < rows; ++r)";
    const original = try edit.function(base, loop);
    const fallback = try edit.function(source, "qwen4_gdn_prompt(");
    const body = try edit.function(fallback, loop);
    for ([_][]const u8{ "qwen4_gdn_prepare(", "qwen4_gdn_recur(", "qwen4_gdn_finish(" }) |name|
        _ = try edit.function(source, name);
    const recur = try edit.function(source, "qwen4_gdn_recur(");
    try t.expect(std.mem.indexOf(u8, recur, "__syncthreads") == null);
    try t.expectEqual(1, std.mem.count(u8, recur, "update(s, kk, value, 0, gb.x, gb.y)"));
    const cut = std.mem.indexOf(u8, original, "        if (state_out").?;
    try t.expectEqualStrings(original[0..cut], body[0..cut]);
    try t.expectEqualStrings("    }", body[cut..]);
    try t.expectEqual(1, std.mem.count(u8, source, "qwen4_gdn_prompt("));
    try t.expectEqual(0, std.mem.count(u8, source, "STATE_STRIDE"));
    try t.expectEqual(1, std.mem.count(u8, source, "state_out["));
    try t.expect(std.mem.indexOf(u8, source, "state_out[sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];") != null);
    const bad = try edit.once(a, base, "(size_t)r * STATE_STRIDE", "(size_t)(r+1) * STATE_STRIDE");
    defer a.free(bad);
    try t.expectError(error.HybridGeometrySourceChanged, prompt.specialize(a, bad));
}

const Fake = struct {
    pub const DeviceBuffer = struct { d: usize = 1, ptr: usize, len: usize };
    pub const Module = struct { d: usize = 1 };
    pub const Function = enum { prompt, gate, conv };
    pub const Stream = struct { d: usize = 1 };
    pub const Args = struct {
        n: usize = 0,
        pub fn add(self: *Args, _: anytype) void {
            self.n += 1;
        }
    };
    var launches: usize = 0;
    var expected_rows: usize = 0;
    pub const launch = struct {
        pub fn launch(f: Function, shape: struct { grid: struct { x: u32, y: u32 = 1 }, block: struct { x: u32 } }, _: Stream, args: *Args) !void {
            try t.expectEqual(if (f == .prompt) 2 else expected_rows, @as(usize, shape.grid.x));
            try t.expectEqual(@as(usize, if (f == .prompt) 1024 else 512), shape.block.x);
            try t.expectEqual(@as(usize, switch (f) {
                .prompt => 16,
                .gate => 10,
                .conv => 13,
            }), args.n);
            launches += 1;
        }
    };
    stream: Stream = .{},
    copies: usize = 0,
    pub fn copy(self: *Fake, dst: DeviceBuffer, d: usize, src: DeviceBuffer, s: usize, n: usize) !void {
        self.copies += 1;
        try t.expect(d + n <= dst.len and s + n <= src.len);
        const to: [*]u8 = @ptrFromInt(dst.ptr);
        const from: [*]const u8 = @ptrFromInt(src.ptr);
        @memcpy(to[d..][0..n], from[s..][0..n]);
    }
};
const View = struct { buffer: Fake.DeviceBuffer, offset: usize = 0, len: usize };
fn view(bytes: []u8) View {
    return .{ .buffer = .{ .ptr = @intFromPtr(bytes.ptr), .len = bytes.len }, .len = bytes.len };
}

test "GDN single frame launch, whole raw history suffix, verified mode refusal and guards" {
    var k: gdn.Kernels(Fake) = .{ .module = .{}, .function = .prompt, .final_only = true };
    var prng = std.Random.DefaultPrng.init(704);
    for (cases) |rows| {
        var p: gdn.Params = .{ .rows = rows, .keys = 1, .values = 2, .eps = 1e-6, .row_stride = 131088, .final_only = true };
        const z = try gdn.sizes(p);
        try t.expectEqual(z.state, z.snapshots);
        var ranges: [10]Range = undefined;
        for (&ranges, [_]usize{ z.projection, z.conv_state, z.conv_weight, z.state, z.scalar, z.scalar, z.norm, z.output, z.sums, z.snapshots }, 0..) |*r, n, i|
            r.* = .{ .address = (i + 1) << 28, .len = n };
        Fake.launches = 0;
        try k.encode(.{}, p, ranges);
        p.final_only = false;
        try t.expectError(error.Qwen4GdnMode, k.encode(.{}, p, ranges));
        if (rows > 1) try t.expectError(error.Qwen4GdnBuffer, gdn.validate(p, ranges));
        p.final_only = true;
        ranges[9].len -= 1;
        try t.expectError(error.Qwen4GdnBuffer, k.encode(.{}, p, ranges));
        ranges[9] = ranges[3];
        try t.expectError(error.Qwen4GdnAlias, k.encode(.{}, p, ranges));
        try t.expectEqual(1, Fake.launches);
        const x = try a.alloc(u8, z.projection);
        defer a.free(x);
        const prior = try a.alloc(u8, z.conv_state);
        defer a.free(prior);
        const dest = try a.alloc(u8, z.conv_state + 16);
        defer a.free(dest);
        @memset(dest, 0xab);
        const w = z.conv_state / 3;
        const stride = z.projection / rows;
        prng.random().bytes(prior);
        prng.random().bytes(x[(rows -| 4) * stride ..]);
        var b: Fake = .{};
        try gdn.saveConv(&b, p, view(dest), view(x), view(prior));
        var bad = view(dest);
        bad.offset = std.math.maxInt(usize);
        try t.expectError(error.Qwen4GdnBuffer, gdn.saveConv(&b, p, bad, view(x), view(prior)));
        bad.offset = 0;
        bad.len = z.conv_state - 1;
        try t.expectError(error.Qwen4GdnBuffer, gdn.saveConv(&b, p, bad, view(x), view(prior)));
        try t.expectEqual(3, b.copies);
        for (0..3) |back| {
            const src = if (back < rows) x[(rows - 1 - back) * stride ..] else prior[(2 - (back - rows)) * w ..];
            try t.expectEqualSlices(u8, src[0..w], dest[(2 - back) * w ..][0..w]);
        }
        try t.expect(std.mem.allEqual(u8, dest[z.conv_state..], 0xab));
        const stale = if (rows == 1) prior[2 * w ..] else x[(rows - 2) * stride ..][0..w];
        try t.expect(!std.mem.eql(u8, stale, dest[2 * w ..][0..w]));
        p.row_stride -= 1;
        try t.expectError(error.Qwen4GdnShape, gdn.sizes(p));
    }
}

test "PLE tail equals full concatenated suffix, including old rows, and shifted control differs" {
    var c: Config = undefined;
    c.hidden = 16;
    c.streams = 2;
    c.ple_conv = 4;
    c.ngram = 3;
    c.eps = 1e-6;
    const K = ple.Kernels(Fake);
    const k: K = .{ .module = .{}, .f = .{ .gate, .conv }, .c = &c };
    const w = c.wide() * 2;
    const tail = w * 9;
    const stride = tail + 16;
    var prng = std.Random.DefaultPrng.init(764);
    for (cases) |rows| {
        const needs = try ple.sizes(&c, rows, stride, true);
        try t.expectEqual(tail, needs[11]);
        try t.expectEqual(0, needs[10]);
        var buffers: [12]Fake.DeviceBuffer = undefined;
        var views: [12]K.View = undefined;
        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const all = try arena.allocator().alloc(u8, tail + rows * w);
        prng.random().bytes(all);
        for (&buffers, &views, needs, 0..) |*buf, *v, n, i| {
            const bytes = try arena.allocator().alignedAlloc(u8, .@"16", n + 32);
            @memset(bytes, 0xad);
            if (i == 9) @memcpy(bytes[16..][0..n], all[0..tail]);
            if (i == 6) @memcpy(bytes[16..][0..n], all[tail..]);
            buf.* = view(bytes).buffer;
            v.* = .{ .buffer = buf, .offset = 16, .len = n };
        }
        var b: Fake = .{};
        Fake.expected_rows = rows;
        Fake.launches = 0;
        try k.encodePrompt(&b, rows, views, stride);
        try t.expectEqual(@as(usize, if (rows < 9) 2 else 1), b.copies);
        const ptr: [*]const u8 = @ptrFromInt(buffers[11].ptr);
        const actual = ptr[16..][0..tail];
        try t.expectEqualSlices(u8, all[rows * w ..], actual);
        try t.expect(!std.mem.eql(u8, all[(rows - 1) * w ..][0..tail], actual));
        try t.expect(std.mem.allEqual(u8, ptr[0..16], 0xad) and std.mem.allEqual(u8, ptr[16 + tail ..][0..16], 0xad));
        views[11].len -= 1;
        try t.expectError(error.Qwen4PleBuffer, k.encodePrompt(&b, rows, views, stride));
        views[11] = views[9];
        try t.expectError(error.Qwen4PleAlias, k.encodePrompt(&b, rows, views, stride));
        if (rows > 128) try t.expectError(error.Qwen4PleGeometry, k.encode(&b, rows, views, stride));
        try t.expectEqual(2, Fake.launches);
    }
    for ([_]usize{ 0, 8193 }) |n| try t.expectError(error.Qwen4PleGeometry, ple.sizes(&c, n, stride, true));
    try t.expectError(error.Qwen4PleGeometry, ple.sizes(&c, 16, tail - 16, true));
    try t.expectError(error.Overflow, ple.sizes(&c, 16, std.math.maxInt(usize) - 15, false));
    c.ngram = std.math.maxInt(usize);
    try t.expectError(error.Overflow, ple.sizes(&c, 1, stride, true));
}

test {
    _ = @import("src/families/qwen4/gdn_copy_test.zig");
}
