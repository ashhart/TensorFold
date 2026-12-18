//! The chunked Gated DeltaNet scan without a device: 0-ULP host parity, planted faults and shared-arithmetic SPIR-V.
const std = @import("std");
const spv = @import("spv.zig");
const ref = @import("gdn_scan_ref.zig");
const kgdn = @import("kernels_gdn.zig");
const kchunk = @import("kernels_gdn_chunk.zig");
const verifyKernelModule = @import("kernels_ops_verify.zig").verifyKernelModule;

const Case = struct { nk: usize, nv: usize, dk: usize, dv: usize, seq: usize, pad_qkv: usize = 0, pad_gate: usize = 0, l2: bool = true };

const Fixture = struct {
    shape: ref.Shape,
    qkv: []f32,
    a: []f32,
    b: []f32,
    a_log: []f32,
    dt_bias: []f32,
    state: []f32,

    fn init(alloc: std.mem.Allocator, c: Case, seed: u64) !Fixture {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        var shape = ref.Shape{ .nk = c.nk, .nv = c.nv, .dk = c.dk, .dv = c.dv, .seq_len = c.seq, .qkv_stride = 0, .a_stride = c.nv + c.pad_gate, .b_stride = c.nv + c.pad_gate, .l2 = c.l2 };
        shape.qkv_stride = shape.packedQkvStride() + c.pad_qkv;
        const f = Fixture{
            .shape = shape,
            .qkv = try alloc.alloc(f32, c.seq * shape.qkv_stride),
            .a = try alloc.alloc(f32, c.seq * shape.a_stride),
            .b = try alloc.alloc(f32, c.seq * shape.b_stride),
            .a_log = try alloc.alloc(f32, c.nv),
            .dt_bias = try alloc.alloc(f32, c.nv),
            .state = try alloc.alloc(f32, c.nv * c.dv * c.dk),
        };
        const scale: f32 = if (c.l2) 1.0 else 0.15;
        for (f.qkv) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * scale;
        for (f.a) |*v| v.* = r.float(f32) * 6.0 - 3.0;
        for (f.b) |*v| v.* = r.float(f32) * 6.0 - 3.0;
        for (f.a_log, f.dt_bias) |*al, *db| {
            al.* = r.float(f32) * 2.0 - 1.5;
            db.* = r.float(f32) - 0.5;
        }
        for (f.state) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * 0.1;
        return f;
    }

    fn deinit(f: Fixture, alloc: std.mem.Allocator) void {
        inline for (.{ "qkv", "a", "b", "a_log", "dt_bias", "state" }) |name| alloc.free(@field(f, name));
    }

    fn inputs(f: Fixture) ref.Inputs {
        return .{ .qkv = f.qkv, .a = f.a, .b = f.b, .a_log = f.a_log, .dt_bias = f.dt_bias };
    }

    fn outLen(f: Fixture) usize {
        return f.shape.seq_len * f.shape.nv * f.shape.dv;
    }
};

const Run = struct {
    state: []f32,
    out: []f32,

    fn deinit(run: Run, alloc: std.mem.Allocator) void {
        alloc.free(run.state);
        alloc.free(run.out);
    }
};

fn runScan(alloc: std.mem.Allocator, f: Fixture, chunked: bool, fault: ref.Fault) !Run {
    const run = Run{ .state = try alloc.dupe(f32, f.state), .out = try alloc.alloc(f32, f.outLen()) };
    @memset(run.out, std.math.nan(f32));
    if (chunked) ref.scanChunked(f.shape, f.inputs(), run.state, run.out, fault) else ref.scanSingleRow(f.shape, f.inputs(), run.state, run.out);
    return run;
}

fn sameBits(a: []const f32, b: []const f32) bool {
    return std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

const cases = [_]Case{
    .{ .nk = 2, .nv = 4, .dk = 128, .dv = 128, .seq = 1 },
    .{ .nk = 2, .nv = 4, .dk = 128, .dv = 128, .seq = 15 },
    .{ .nk = 2, .nv = 2, .dk = 128, .dv = 128, .seq = 16 },
    .{ .nk = 1, .nv = 2, .dk = 128, .dv = 64, .seq = 17, .pad_qkv = 8, .pad_gate = 3 },
    .{ .nk = 2, .nv = 4, .dk = 64, .dv = 6, .seq = 33 },
    .{ .nk = 1, .nv = 1, .dk = 100, .dv = 10, .seq = 100, .pad_qkv = 5 },
    .{ .nk = 2, .nv = 2, .dk = 128, .dv = 8, .seq = 48, .l2 = false },
    .{ .nk = 1, .nv = 3, .dk = 32, .dv = 5, .seq = 31, .pad_gate = 1 },
};

test "GDN chunk scan: chunked outputs and final state match the single-row scan at 0 ULP" {
    const alloc = std.testing.allocator;
    for (cases, 0..) |c, i| {
        const f = try Fixture.init(alloc, c, 0x6d0 + i);
        defer f.deinit(alloc);
        const single = try runScan(alloc, f, false, .none);
        defer single.deinit(alloc);
        const chunked = try runScan(alloc, f, true, .none);
        defer chunked.deinit(alloc);
        for (single.out) |v| try std.testing.expect(std.math.isFinite(v));
        try std.testing.expect(sameBits(single.out, chunked.out));
        try std.testing.expect(sameBits(single.state, chunked.state));
    }
}

test "GDN chunk scan: every planted schedule fault is caught by the parity check" {
    const alloc = std.testing.allocator;
    const f = try Fixture.init(alloc, .{ .nk = 1, .nv = 2, .dk = 128, .dv = 8, .seq = 40 }, 0xfa);
    defer f.deinit(alloc);
    const single = try runScan(alloc, f, false, .none);
    defer single.deinit(alloc);
    for (std.enums.values(ref.Fault)) |fault| {
        if (fault == .none) continue;
        const bad = try runScan(alloc, f, true, fault);
        defer bad.deinit(alloc);
        if (sameBits(single.out, bad.out) and sameBits(single.state, bad.state)) {
            std.debug.print("planted fault {s} went unnoticed\n", .{@tagName(fault)});
            return error.FaultNotDetected;
        }
    }
}

test "GDN chunk scan: the lane model agrees with a plain f64 Gated DeltaNet recurrence" {
    const alloc = std.testing.allocator;
    for ([_]Case{ cases[3], cases[5], cases[6] }, 0..) |c, i| {
        const f = try Fixture.init(alloc, c, 0xf64 + i);
        defer f.deinit(alloc);
        const single = try runScan(alloc, f, false, .none);
        defer single.deinit(alloc);
        const state64 = try alloc.alloc(f64, f.state.len);
        defer alloc.free(state64);
        for (state64, f.state) |*d, s| d.* = s;
        const out64 = try alloc.alloc(f64, f.outLen());
        defer alloc.free(out64);
        try ref.scanF64(alloc, f.shape, f.inputs(), state64, out64);
        for (single.out, out64) |got, want| try std.testing.expectApproxEqAbs(want, @as(f64, got), 2e-5 + 2e-4 * @abs(want));
        for (single.state, state64) |got, want| try std.testing.expectApproxEqAbs(want, @as(f64, got), 2e-5 + 2e-4 * @abs(want));
    }
}

test "GDN chunk scan: an empty sequence leaves the state untouched" {
    const alloc = std.testing.allocator;
    const f = try Fixture.init(alloc, .{ .nk = 1, .nv = 1, .dk = 64, .dv = 4, .seq = 0 }, 1);
    defer f.deinit(alloc);
    const run = try runScan(alloc, f, true, .none);
    defer run.deinit(alloc);
    try std.testing.expect(sameBits(f.state, run.state));
}

test "GDN chunk scan: only 1 selects the chunked kernel" {
    try std.testing.expect(kchunk.requested("1"));
    try std.testing.expect(kchunk.requested(" 1\n"));
    for ([_]?[]const u8{ null, "", "0", "2", "true", "yes", "11" }) |raw| try std.testing.expect(!kchunk.requested(raw));
}

const float_ext = [_]u32{ spv.Glsl.f_abs, spv.Glsl.exp, spv.Glsl.log, spv.Glsl.sqrt, spv.Glsl.inverse_sqrt, spv.Glsl.f_min, spv.Glsl.f_max, spv.Glsl.fma };

const Arith = struct {
    ext: [float_ext.len]u32 = @splat(0),
    f_ops: [8]u32 = @splat(0),
    sg_fadd: u32 = 0,
    barriers: u32 = 0,
    wg_floats: u32 = 0,
};

fn arith(words: []const u32) Arith {
    const f_ops = [_]u16{ spv.Op.f_add, spv.Op.f_sub, spv.Op.f_mul, spv.Op.f_div, spv.Op.f_negate };
    var res = Arith{};
    var pos: usize = 5;
    while (pos < words.len) {
        const wc: usize = words[pos] >> 16;
        const op: u16 = @truncate(words[pos]);
        if (op == spv.Op.ext_inst) {
            for (float_ext, 0..) |e, i| {
                if (words[pos + 4] == e) res.ext[i] += 1;
            }
        }
        if (op == spv.Op.group_non_uniform_f_add) res.sg_fadd += 1;
        if (op == spv.Op.control_barrier) res.barriers += 1;
        for (f_ops, 0..) |fo, i| {
            if (op == fo) res.f_ops[i] += 1;
        }
        pos += wc;
    }
    return res;
}

test "GDN chunk scan: the chunked kernel validates and emits exactly the single-row arithmetic" {
    const alloc = std.testing.allocator;
    const single = try kgdn.buildGdnRecurrence(alloc);
    defer alloc.free(single);
    const chunked = try kchunk.buildGdnRecurrenceChunked(alloc);
    defer alloc.free(chunked);
    try spv.validateModule(chunked);
    try verifyKernelModule(chunked);
    const s = arith(single);
    const c = arith(chunked);
    try std.testing.expectEqualSlices(u32, &s.ext, &c.ext);
    try std.testing.expectEqualSlices(u32, &s.f_ops, &c.f_ops);
    try std.testing.expectEqual(s.sg_fadd, c.sg_fadd);
    try std.testing.expectEqual(@as(u32, 10), c.sg_fadd);
    try std.testing.expectEqual(s.barriers + 2, c.barriers);
}

test "GDN chunk scan: sharing the row emitters leaves buildGdnRecurrence byte-identical" {
    const alloc = std.testing.allocator;
    const words = try kgdn.buildGdnRecurrence(alloc);
    defer alloc.free(words);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(words), &digest, .{});
    const pinned = "832882871709ff62d802e397e22a2d3f63ed8ef9a4d7aa1753469288968b9516";
    var hex: [64]u8 = undefined;
    _ = std.fmt.bufPrint(&hex, "{x}", .{digest}) catch unreachable;
    try std.testing.expectEqualStrings(pinned, &hex);
}
