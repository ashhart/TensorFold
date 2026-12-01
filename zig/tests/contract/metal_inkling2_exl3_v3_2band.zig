//! Metal GPU byte-equality and planted-control checks for EXL3 v3 2-band single-weight-read path.
const std = @import("std");
const mtl = @import("metal");
const fmt = @import("exl3_format");
const src = @import("inkling2_exl3_metal");
const rig_ = @import("rig.zig");

const K: u32 = 256;
const N: u32 = 64;
const cap: u32 = 64;
const num_experts: u32 = 2;

const Exl3UnitsArgs = extern struct { k: u32, n: u32, cap: u32, experts: u32 };

const ExpertDescriptor = extern struct {
    trellis: u64,
    suh: u64,
    svh: u64,
    bias: u64,
    tile_k_stride: u64,
    tile_n_stride: u64,
    halves: u32,
    codebook: u32,
    suh_signs: u32,
    svh_signs: u32,
    has_bias: u32,
    reserved: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(Exl3UnitsArgs) == 16 and @sizeOf(ExpertDescriptor) == 72);
}

const FormatCase = struct {
    label: []const u8,
    halves: u32,
    codebook: u32,
    defines: []const u8,
};

const format_cases = [_]FormatCase{
    .{
        .label = "K=2 h4 static_fast cb0",
        .halves = 4,
        .codebook = 0,
        .defines = "#define TF_INK_UNITS_V3 1\n#define TF_INK_K2_FAST 1\n#define TF_INK_UNITS_HALVES 4u\n#define TF_INK_UNITS_CODEBOOK 0u\n#define TF_INK_PAR_REDUCE 1\n",
    },
    .{
        .label = "K=3 h6 static_fast cb1",
        .halves = 6,
        .codebook = 1,
        .defines = "#define TF_INK_UNITS_V3 1\n#define TF_INK_K6_FAST 1\n#define TF_INK_UNITS_HALVES 6u\n#define TF_INK_UNITS_CODEBOOK 1u\n#define TF_INK_PAR_REDUCE 1\n",
    },
    .{
        .label = "K=4 h8 static_fast cb2",
        .halves = 8,
        .codebook = 2,
        .defines = "#define TF_INK_UNITS_V3 1\n#define TF_INK_K4_FAST 1\n#define TF_INK_UNITS_HALVES 8u\n#define TF_INK_UNITS_CODEBOOK 2u\n#define TF_INK_PAR_REDUCE 1\n",
    },
    .{
        .label = "K=2 h4 generic lut",
        .halves = 4,
        .codebook = 0,
        .defines = "#define TF_INK_UNITS_V3 1\n#define TF_INK_PAR_REDUCE 1\n",
    },
};

const sk_wrappers =
    \\
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void tf_test_exl3_v3_sk1(
    \\    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    \\    const device TfExl3Expert* descriptors [[buffer(2)]],
    \\    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    \\    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]],
    \\    constant Exl3UnitsArgs& a [[buffer(7)]],
    \\    uint2 tg [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\  exl3_v3_body<1u>(X, lut, descriptors, counts, members, active, sums, a, tg, sg, lane, nullptr);
    \\}
    \\
    \\[[kernel, max_total_threads_per_threadgroup(128)]] void tf_test_exl3_v3_sk4(
    \\    device const half* X [[buffer(0)]], device const half* lut [[buffer(1)]],
    \\    const device TfExl3Expert* descriptors [[buffer(2)]],
    \\    device const uint* counts [[buffer(3)]], device const uint* members [[buffer(4)]],
    \\    device const uint* active [[buffer(5)]], device float* sums [[buffer(6)]],
    \\    constant Exl3UnitsArgs& a [[buffer(7)]],
    \\    uint2 tg [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\  threadgroup float part[1024];
    \\  exl3_v3_body<4u>(X, lut, descriptors, counts, members, active, sums, a, tg, sg, lane, part);
    \\}
    \\
;

const skip_band1_needle = "      finish_band(acc1, band + 16u, p2, p3, live2, live3);";
const skip_band1_patch = "      (void)acc1;";

const bitflip_band1_needle = "        op.run(left, right, acc1);\n      }\n      finish_band(acc0, band, p0, p1, true, true);";
const bitflip_band1_patch = "        left[0] = as_type<half>(ushort(as_type<ushort>(left[0]) ^ 1u));\n        op.run(left, right, acc1);\n      }\n      finish_band(acc0, band, p0, p1, true, true);";

const Control = enum { none, skip_band1, bitflip_band1 };

fn replaceUnique(a: std.mem.Allocator, haystack: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const first = std.mem.indexOf(u8, haystack, needle) orelse return error.ControlNotPlanted;
    const last = std.mem.lastIndexOf(u8, haystack, needle).?;
    if (first != last) return error.AmbiguousControlNeedle;
    return std.mem.concat(a, u8, &.{ haystack[0..first], replacement, haystack[first + needle.len ..] });
}

fn buildSource(a: std.mem.Allocator, defines: []const u8, with_sk_wrappers: bool, control: Control) ![]u8 {
    const body: []const u8 = switch (control) {
        .none => src.experts_exl3_units,
        .skip_band1 => try replaceUnique(a, src.experts_exl3_units, skip_band1_needle, skip_band1_patch),
        .bitflip_band1 => try replaceUnique(a, src.experts_exl3_units, bitflip_band1_needle, bitflip_band1_patch),
    };
    defer if (control != .none) a.free(body);
    return std.mem.concat(a, u8, &.{ defines, body, if (with_sk_wrappers) sk_wrappers else "" });
}

fn buildLut(a: std.mem.Allocator) ![]u16 {
    const lut = try a.alloc(u16, 3 * 65536);
    const books = [_]fmt.Codebook{ .inst3, .mcg, .mul1 };
    for (lut, 0..) |*slot, i| {
        slot.* = @bitCast(fmt.codebookValue(books[i / 65536], @intCast(i % 65536)));
    }
    return lut;
}

const CaseBuffers = struct {
    x: rig_.Ref,
    lut: rig_.Ref,
    trellis: [num_experts]rig_.Ref,
    descs: rig_.Ref,
    counts: rig_.Ref,
    members: rig_.Ref,
    active: rig_.Ref,
    sums: rig_.Ref,
    total_pairs: u32,
    expert_counts: [num_experts]u32,
    host_members: [num_experts * cap]u32,
};

fn setupCase(
    rig: *rig_.Rig,
    lut_host: []const u16,
    fc: FormatCase,
    c0: u32,
    c1: u32,
    seed: u64,
) !CaseBuffers {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const total_pairs = c0 + c1;

    const x_host = try rig.a.alloc(u16, @as(usize, total_pairs) * K);
    defer rig.a.free(x_host);
    for (x_host) |*v| {
        const mag = 0.25 + rng.float(f32) * 1.25;
        const val: f32 = if (rng.boolean()) mag else -mag;
        const h: f16 = @floatCast(val);
        v.* = @bitCast(h);
    }
    const x_ref = try rig.input(std.mem.sliceAsBytes(x_host));
    const lut_ref = try rig.input(std.mem.sliceAsBytes(lut_host));

    const tile_bytes: usize = 16 * fc.halves;
    const n_tiles: usize = N / 16;
    const k_tiles: usize = K / 16;
    const trellis_bytes = k_tiles * n_tiles * tile_bytes;
    const t_host = try rig.a.alloc(u32, trellis_bytes / 4);
    defer rig.a.free(t_host);

    var trellis_refs: [num_experts]rig_.Ref = undefined;
    var descs_host: [num_experts]ExpertDescriptor = undefined;
    for (0..num_experts) |e| {
        for (t_host) |*w| w.* = rng.int(u32);
        trellis_refs[e] = try rig.input(std.mem.sliceAsBytes(t_host));
        descs_host[e] = .{
            .trellis = trellis_refs[e].buf.gpuAddress() + trellis_refs[e].off,
            .suh = 0,
            .svh = 0,
            .bias = 0,
            .tile_k_stride = n_tiles * tile_bytes,
            .tile_n_stride = tile_bytes,
            .halves = fc.halves,
            .codebook = fc.codebook,
            .suh_signs = 0,
            .svh_signs = 0,
            .has_bias = 0,
        };
    }
    const descs_ref = try rig.input(std.mem.sliceAsBytes(&descs_host));

    var perm: [2 * cap]u32 = undefined;
    for (0..total_pairs) |i| perm[i] = @intCast(i);
    rng.shuffle(u32, perm[0..total_pairs]);

    var members_host: [num_experts * cap]u32 = @splat(0xdeadbeef);
    for (0..c0) |i| members_host[i] = perm[i];
    for (0..c1) |i| members_host[cap + i] = perm[c0 + i];

    const counts_host = [num_experts]u32{ c0, c1 };
    const active_host = [num_experts]u32{ 1, 0 };
    const counts_ref = try rig.input(std.mem.sliceAsBytes(&counts_host));
    const members_ref = try rig.input(std.mem.sliceAsBytes(&members_host));
    const active_ref = try rig.input(std.mem.sliceAsBytes(&active_host));
    const sums_ref = try rig.output(@as(usize, total_pairs) * N * @sizeOf(f32));

    return .{
        .x = x_ref,
        .lut = lut_ref,
        .trellis = trellis_refs,
        .descs = descs_ref,
        .counts = counts_ref,
        .members = members_ref,
        .active = active_ref,
        .sums = sums_ref,
        .total_pairs = total_pairs,
        .expert_counts = .{ c0, c1 },
        .host_members = members_host,
    };
}

fn dispatchOne(
    rig: *rig_.Rig,
    pipe: mtl.Pipeline,
    threads: usize,
    cb: CaseBuffers,
    counts_ref: rig_.Ref,
    members_ref: rig_.Ref,
    active_ref: rig_.Ref,
    sums_ref: rig_.Ref,
    active_n: usize,
    x_div: u32,
) !void {
    const pass = rig.begin();
    pass.e.setPipeline(pipe);
    for (cb.trellis) |tr| pass.e.useResource(tr.buf, mtl.ResourceUsage.read);
    pass.e.setBuffer(cb.x.buf, cb.x.off, 0);
    pass.e.setBuffer(cb.lut.buf, cb.lut.off, 1);
    pass.e.setBuffer(cb.descs.buf, cb.descs.off, 2);
    pass.e.setBuffer(counts_ref.buf, counts_ref.off, 3);
    pass.e.setBuffer(members_ref.buf, members_ref.off, 4);
    pass.e.setBuffer(active_ref.buf, active_ref.off, 5);
    pass.e.setBuffer(sums_ref.buf, sums_ref.off, 6);
    const experts_word: u32 = num_experts | (if (x_div > 1) (x_div << 16) else 0);
    pass.e.setValue(Exl3UnitsArgs{ .k = K, .n = N, .cap = cap, .experts = experts_word }, 7);
    pass.e.dispatchGroups(mtl.Size.of(N / 32, active_n, 1), mtl.Size.of(threads, 1, 1));
    try rig.finish(pass);
}

fn runChunkedReference(
    rig: *rig_.Rig,
    pipe: mtl.Pipeline,
    threads: usize,
    cb: CaseBuffers,
    x_div: u32,
    chunk: u32,
    out_bytes: []u8,
) !void {
    const ref_sums = try rig.scratch(out_bytes.len);
    @memset(rig.bytes(ref_sums, out_bytes.len), 0xff);
    const sub_counts_ref = try rig.scratch(num_experts * @sizeOf(u32));
    const sub_members_ref = try rig.scratch(num_experts * cap * @sizeOf(u32));
    const sub_active_ref = try rig.scratch(@sizeOf(u32));

    for (0..num_experts) |e| {
        const cnt = cb.expert_counts[e];
        var off: u32 = 0;
        while (off < cnt) : (off += chunk) {
            const sub: u32 = @min(chunk, cnt - off);
            var ch = [num_experts]u32{ 0, 0 };
            ch[e] = sub;
            @memcpy(rig.bytes(sub_counts_ref, num_experts * 4), std.mem.sliceAsBytes(&ch));

            var mh: [num_experts * cap]u32 = @splat(0xdeadbeef);
            for (0..sub) |i| mh[e * cap + i] = cb.host_members[e * cap + off + i];
            @memcpy(rig.bytes(sub_members_ref, num_experts * cap * 4), std.mem.sliceAsBytes(&mh));

            const ah = [1]u32{@intCast(e)};
            @memcpy(rig.bytes(sub_active_ref, 4), std.mem.sliceAsBytes(&ah));

            try dispatchOne(rig, pipe, threads, cb, sub_counts_ref, sub_members_ref, sub_active_ref, ref_sums, 1, x_div);
        }
    }
    @memcpy(out_bytes, rig.bytes(ref_sums, out_bytes.len));
}

fn countByteDiffs(a: []const u8, b: []const u8) usize {
    std.debug.assert(a.len == b.len);
    var diffs: usize = 0;
    for (a, b) |x, y| {
        if (x != y) diffs += 1;
    }
    return diffs;
}

fn checkCaseExact(
    rig: *rig_.Rig,
    pipe: mtl.Pipeline,
    gu_pipe: ?mtl.Pipeline,
    threads: usize,
    lut_host: []const u16,
    fc: FormatCase,
    c0: u32,
    c1: u32,
    x_div: u32,
    seed: u64,
    check_serial: bool,
) !void {
    defer rig.reset();
    const cb = try setupCase(rig, lut_host, fc, c0, c1, seed);
    const out_len = @as(usize, cb.total_pairs) * N * @sizeOf(f32);

    const ref_1band = try rig.a.alloc(u8, out_len);
    defer rig.a.free(ref_1band);
    try runChunkedReference(rig, pipe, threads, cb, x_div, 16, ref_1band);

    const first = try rig.a.alloc(u8, out_len);
    defer rig.a.free(first);
    for (0..3) |rep| {
        @memset(rig.bytes(cb.sums, out_len), 0xff);
        try dispatchOne(rig, pipe, threads, cb, cb.counts, cb.members, cb.active, cb.sums, num_experts, x_div);
        const got = try rig.outputBytes();
        if (rep == 0) {
            @memcpy(first, got);
            if (countByteDiffs(got, ref_1band) != 0) return error.TwoBandDiffersFromOneBand;
        } else if (!std.mem.eql(u8, first, got)) {
            return error.TwoBandNonDeterministic;
        }
        try std.testing.expect(try rig.intact());
    }

    if (check_serial) {
        const ref_serial = try rig.a.alloc(u8, out_len);
        defer rig.a.free(ref_serial);
        try runChunkedReference(rig, pipe, threads, cb, x_div, 1, ref_serial);
        if (countByteDiffs(first, ref_serial) != 0) return error.TwoBandDiffersFromSerial;
    }

    if (gu_pipe) |gp| {
        const gu_sums = try rig.scratch(out_len);
        @memset(rig.bytes(gu_sums, out_len), 0xff);
        try dispatchOne(rig, gp, 256, cb, cb.counts, cb.members, cb.active, gu_sums, num_experts, x_div);
        if (countByteDiffs(first, rig.bytes(gu_sums, out_len)) != 0) return error.TwoBandDiffersFromGuUnits;
    }
    try std.testing.expect(try rig.intact());
}

fn requireTensorUnitsDevice() !mtl.Device {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    if (!device.tensorUnits()) {
        device.deinit();
        return error.SkipZigTest;
    }
    return device;
}

test "inkling2 exl3 v3 2-band: planted control needles are unique in production source" {
    const a = std.testing.allocator;
    const p1 = try buildSource(a, format_cases[0].defines, false, .skip_band1);
    defer a.free(p1);
    try std.testing.expect(std.mem.indexOf(u8, p1, skip_band1_needle) == null);
    try std.testing.expect(std.mem.indexOf(u8, p1, skip_band1_patch) != null);
    const p2 = try buildSource(a, format_cases[0].defines, false, .bitflip_band1);
    defer a.free(p2);
    try std.testing.expect(std.mem.indexOf(u8, p2, bitflip_band1_patch) != null);
    try std.testing.expect(std.mem.indexOf(u8, src.experts_exl3_units, bitflip_band1_patch) == null);
}

test "inkling2 exl3 v3 2-band: SK=8 production tf_exl3_units_v3_8kb matches 1-band, serial and gu_units 0-ULP" {
    const device = try requireTensorUnitsDevice();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    const a = std.testing.allocator;
    const lut_host = try buildLut(a);
    defer a.free(lut_host);
    var rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer rig.deinit();

    const counts = [_][2]u32{
        .{ 17, 9 },
        .{ 24, 16 },
        .{ 25, 17 },
        .{ 32, 24 },
        .{ 33, 32 },
        .{ 41, 33 },
        .{ 49, 25 },
    };

    for (format_cases, 0..) |fc, fi| {
        const text = try buildSource(a, fc.defines, false, .none);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pipe = try mtl.Pipeline.init(device, lib, "tf_exl3_units_v3_8kb", false);
        defer pipe.deinit();
        const gu = try mtl.Pipeline.init(device, lib, "tf_exl3_gu_units", false);
        defer gu.deinit();
        try std.testing.expect(pipe.maxThreads() >= 256);
        try std.testing.expectEqual(@as(usize, 8192), rig_.tgMemory(pipe));

        for (counts, 0..) |pair, ci| {
            const x_div: u32 = if ((ci & 1) == 0) 1 else 8;
            const check_serial = pair[0] == 17 or pair[0] == 32 or pair[0] == 33;
            const seed = 0x5EED_2B08_0000_0000 ^ (@as(u64, fi) << 16) ^ @as(u64, ci);
            try checkCaseExact(&rig, pipe, gu, 256, lut_host, fc, pair[0], pair[1], x_div, seed, check_serial);
        }
    }
}

test "inkling2 exl3 v3 2-band: SK=1 and SK=4 template paths match 1-band and serial reference 0-ULP" {
    const device = try requireTensorUnitsDevice();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    const a = std.testing.allocator;
    const lut_host = try buildLut(a);
    defer a.free(lut_host);
    var rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer rig.deinit();

    const counts = [_][2]u32{
        .{ 17, 16 },
        .{ 24, 17 },
        .{ 25, 24 },
        .{ 32, 25 },
        .{ 33, 32 },
        .{ 41, 17 },
        .{ 49, 33 },
    };
    const sk_specs = [_]struct { name: [:0]const u8, threads: usize }{
        .{ .name = "tf_test_exl3_v3_sk1", .threads = 32 },
        .{ .name = "tf_test_exl3_v3_sk4", .threads = 128 },
    };

    for (format_cases[0..3], 0..) |fc, fi| {
        const text = try buildSource(a, fc.defines, true, .none);
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        for (sk_specs, 0..) |sk, si| {
            const pipe = try mtl.Pipeline.init(device, lib, sk.name, false);
            defer pipe.deinit();
            try std.testing.expect(pipe.maxThreads() >= sk.threads);
            for (counts, 0..) |pair, ci| {
                const x_div: u32 = if ((ci & 1) == 0) 1 else 8;
                const check_serial = pair[0] == 17 or pair[0] == 33;
                const seed = 0x5EED_2B01_0000_0000 ^ (@as(u64, fi) << 24) ^ (@as(u64, si) << 16) ^ @as(u64, ci);
                try checkCaseExact(&rig, pipe, null, sk.threads, lut_host, fc, pair[0], pair[1], x_div, seed, check_serial);
            }
        }
    }
}

test "inkling2 exl3 v3 2-band: planted controls (skipped band 1 and 1-bit flip) fail byte equality" {
    const device = try requireTensorUnitsDevice();
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();

    const a = std.testing.allocator;
    const lut_host = try buildLut(a);
    defer a.free(lut_host);
    var rig: rig_.Rig = .{ .a = a, .device = device, .queue = queue };
    defer rig.deinit();

    const fc = format_cases[0];
    const clean_text = try buildSource(a, fc.defines, true, .none);
    defer a.free(clean_text);
    const clean_lib = try mtl.Library.fromSource(device, clean_text, mtl.CompileOptions.mlx());
    defer clean_lib.deinit();

    const targets = [_]struct { name: [:0]const u8, threads: usize }{
        .{ .name = "tf_exl3_units_v3_8kb", .threads = 256 },
        .{ .name = "tf_test_exl3_v3_sk4", .threads = 128 },
        .{ .name = "tf_test_exl3_v3_sk1", .threads = 32 },
    };

    for ([_]Control{ .skip_band1, .bitflip_band1 }) |ctl| {
        const bad_text = try buildSource(a, fc.defines, true, ctl);
        defer a.free(bad_text);
        const bad_lib = try mtl.Library.fromSource(device, bad_text, mtl.CompileOptions.mlx());
        defer bad_lib.deinit();

        for (targets, 0..) |tgt, ti| {
            const clean_pipe = try mtl.Pipeline.init(device, clean_lib, tgt.name, false);
            defer clean_pipe.deinit();
            const bad_pipe = try mtl.Pipeline.init(device, bad_lib, tgt.name, false);
            defer bad_pipe.deinit();

            for ([_][2]u32{ .{ 16, 16 }, .{ 17, 16 }, .{ 32, 17 } }) |pair| {
                defer rig.reset();
                const cb = try setupCase(&rig, lut_host, fc, pair[0], pair[1], 0xBAD0_2B00 ^ (@as(u64, ti) << 8) ^ pair[0]);
                const out_len = @as(usize, cb.total_pairs) * N * @sizeOf(f32);
                const ref = try a.alloc(u8, out_len);
                defer a.free(ref);
                try runChunkedReference(&rig, clean_pipe, tgt.threads, cb, 1, 16, ref);

                @memset(rig.bytes(cb.sums, out_len), 0xff);
                try dispatchOne(&rig, bad_pipe, tgt.threads, cb, cb.counts, cb.members, cb.active, cb.sums, num_experts, 1);
                const got = try rig.outputBytes();
                if (pair[0] <= 16 and pair[1] <= 16) {
                    try std.testing.expectEqual(@as(usize, 0), countByteDiffs(got, ref));
                } else {
                    try std.testing.expect(countByteDiffs(got, ref) > 0);
                }
            }
        }
    }
}
