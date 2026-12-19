//! Metal 4 NAX EXL3 MoE pipeline loader and fused 1-row launchers (gate/up+SwiGLU+rot_in and down+combine).
const std = @import("std");
const cfg = @import("config.zig");

const Args = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, use_buckets: u32 };

fn align16(v: usize) usize {
    return std.mem.alignForward(usize, v, 16);
}

/// Byte offset of the down-combine atomic counters inside the zero-initialized counter buffer.
pub fn counterDownOffset(c: *const cfg.Config) usize {
    return align16(c.top_k * (c.intermediate / 128) * 4);
}

/// Total bytes required for the auto-resetting 1-row fused MoE atomic counter buffer.
pub fn counterBytes(c: *const cfg.Config) usize {
    return @max(@as(usize, 16), counterDownOffset(c) + align16((c.hidden / 128) * 4));
}

pub fn NaxPipes(comptime M: type) type {
    return struct {
        const Self = @This();
        pub const R1Pipes = struct {
            gu_swiglu: [3]M.Pipeline,
            down_comb: [3]M.Pipeline,
            /// All six fused pipelines, or none: a missing one or a narrow thread limit releases those loaded.
            fn load(device: M.Device, lib: M.Library) ?R1Pipes {
                return loadAll(device, lib) catch null;
            }
            fn loadAll(device: M.Device, lib: M.Library) !R1Pipes {
                const cbs = [_][]const u8{ "mcg", "mul1", "mul1_8bpw" };
                var out: R1Pipes = undefined;
                var loaded: usize = 0;
                errdefer for (0..loaded) |i| {
                    if (i < 3) out.gu_swiglu[i].deinit() else out.down_comb[i - 3].deinit();
                };
                inline for (cbs, 0..) |cb, c| {
                    const gp = try M.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_nax_gu_swiglu_m1_" ++ cb, false);
                    if (gp.maxThreads() < 256) {
                        gp.deinit();
                        return error.NaxR1Threads;
                    }
                    out.gu_swiglu[c] = gp;
                    loaded += 1;
                }
                inline for (cbs, 0..) |cb, c| {
                    const dp = try M.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_nax_down_comb_m1_" ++ cb, false);
                    if (dp.maxThreads() < 128) {
                        dp.deinit();
                        return error.NaxR1Threads;
                    }
                    out.down_comb[c] = dp;
                    loaded += 1;
                }
                return out;
            }
            fn deinit(p: *R1Pipes) void {
                for (0..3) |c| {
                    p.down_comb[c].deinit();
                    p.gu_swiglu[c].deinit();
                }
            }
        };
        bucket: M.Pipeline,
        route_bucket: M.Pipeline,
        gu: [4][5]M.Pipeline,
        down: [4][5]M.Pipeline,
        gu_fused: ?[4][2]M.Pipeline = null,
        r1_fused: ?R1Pipes = null,

        pub fn load(device: M.Device, nax_source: []const u8, metal4: bool) ?Self {
            return loadInner(device, nax_source, metal4) catch null;
        }
        fn loadInner(device: M.Device, nax_source: []const u8, metal4: bool) !Self {
            if (!metal4 or !device.tensorUnits()) return error.NaxUnsupported;
            const lib = try M.Library.fromSourceNoLog(device, nax_source, M.CompileOptions.mlx());
            defer lib.deinit();
            const cbs = [_][]const u8{ "mcg", "mul1", "mul1_8bpw", "mul1_2p5bpw" };
            const shs = [_][]const u8{ "m1", "m8", "m16", "p32", "p64" };
            var out: Self = undefined;
            out.gu_fused = null;
            out.r1_fused = null;
            out.bucket = try M.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_bucket", false);
            errdefer out.bucket.deinit();
            out.route_bucket = try M.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_route_bucket", false);
            var loaded: usize = 0;
            errdefer {
                for (0..loaded) |i| if (i < 20) out.gu[i / 5][i % 5].deinit() else out.down[(i - 20) / 5][(i - 20) % 5].deinit();
                out.route_bucket.deinit();
            }
            inline for (cbs, 0..) |cb, c| inline for (shs, 0..) |sh, m| {
                const gp = try M.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_nax_gu_" ++ sh ++ "_" ++ cb, false);
                out.gu[c][m] = gp;
                loaded += 1;
                if (gp.maxThreads() < (if (m < 3) @as(usize, 256) else 128)) return error.NaxThreads;
            };
            inline for (cbs, 0..) |cb, c| inline for (shs, 0..) |sh, m| {
                const dp = try M.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_nax_down_" ++ sh ++ "_" ++ cb, false);
                out.down[c][m] = dp;
                loaded += 1;
                if (dp.maxThreads() < 128) return error.NaxThreads;
            };
            if (out.bucket.maxThreads() < 256 or out.route_bucket.maxThreads() < 256) return error.NaxThreads;
            var gf: [4][2]M.Pipeline = undefined;
            var lgf: usize = 0;
            const fused_ok = blk: {
                inline for (cbs, 0..) |cb, c| inline for ([_][]const u8{ "p32", "p64" }, 0..) |sh, m| {
                    const pipe = M.Pipeline.initOptional(device, lib, "qwen4_moe_exl3_nax_gu_" ++ sh ++ "_" ++ cb ++ "_fused", false) catch break :blk false;
                    if (pipe.maxThreads() < 128) {
                        pipe.deinit();
                        break :blk false;
                    }
                    gf[c][m] = pipe;
                    lgf += 1;
                };
                break :blk true;
            };
            if (fused_ok) out.gu_fused = gf else for (0..lgf) |i| gf[i / 2][i % 2].deinit();
            out.r1_fused = R1Pipes.load(device, lib);
            return out;
        }
        pub fn deinit(n: *Self) void {
            if (n.r1_fused) |*r1| r1.deinit();
            if (n.gu_fused) |*f| for (0..4) |c| for (0..2) |m| f[c][m].deinit();
            for (0..4) |c| for (0..5) |m| {
                n.down[c][m].deinit();
                n.gu[c][m].deinit();
            };
            n.route_bucket.deinit();
            n.bucket.deinit();
        }
    };
}

/// Dispatches fused 1-row gate/up NAX matmul + SwiGLU + down input rotation.
pub fn encodeGuSwiglu(
    comptime M: type,
    pipe: M.Pipeline,
    enc: M.ComputeEncoder,
    c: *const cfg.Config,
    layer: anytype,
    scratch: M.Buffer,
    off: anytype,
    cnt: M.Buffer,
    picks: anytype,
    with_barrier: bool,
) void {
    const nargs: Args = .{ .rows = 1, .hidden = @intCast(c.hidden), .num_experts = @intCast(c.experts), .top_k = @intCast(c.top_k), .moe_inter = @intCast(c.intermediate), .use_buckets = 0 };
    enc.useResource(layer.slab, M.ResourceUsage.read);
    enc.setPipeline(pipe);
    inline for (.{ .{ scratch, off.xrg }, .{ scratch, off.xru }, .{ layer.gate, 0 }, .{ layer.up, 0 }, .{ layer.down, 0 }, .{ picks.buffer, picks.offset }, .{ scratch, off.sg }, .{ scratch, off.su }, .{ scratch, off.act }, .{ cnt, 0 } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
    enc.setBytes(std.mem.asBytes(&nargs), 10);
    enc.dispatchGroups(.{ .width = c.intermediate / 32, .height = c.top_k, .depth = 2 }, .{ .width = 256, .height = 1, .depth = 1 });
    if (with_barrier) enc.barrier();
}

/// Dispatches fused 1-row down NAX matmul + H128 + weighted top-k combine + optional shared expert gate.
pub fn encodeDownComb(
    comptime M: type,
    pipe: M.Pipeline,
    enc: M.ComputeEncoder,
    c: *const cfg.Config,
    layer: anytype,
    scratch: M.Buffer,
    off: anytype,
    cnt: M.Buffer,
    shared_gate: anytype,
    shared: anytype,
    picks: anytype,
    weights: anytype,
    y: anytype,
    with_shared: bool,
) void {
    const nargs: Args = .{ .rows = 1, .hidden = @intCast(c.hidden), .num_experts = @intCast(c.experts), .top_k = @intCast(c.top_k), .moe_inter = @intCast(c.intermediate), .use_buckets = @intFromBool(with_shared) };
    enc.useResource(layer.slab, M.ResourceUsage.read);
    enc.setPipeline(pipe);
    inline for (.{ .{ scratch, off.act }, .{ layer.down, 0 }, .{ picks.buffer, picks.offset }, .{ weights.buffer, weights.offset }, .{ shared.buffer, shared.offset }, .{ shared_gate.buffer, shared_gate.offset }, .{ scratch, off.sd }, .{ y.buffer, y.offset }, .{ cnt, counterDownOffset(c) } }, 0..) |b, i| enc.setBuffer(b[0], b[1], i);
    enc.setBytes(std.mem.asBytes(&nargs), 9);
    enc.dispatchGroups(.{ .width = c.hidden / 32, .height = c.top_k, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
    enc.barrier();
}

/// Pipelines that count their live handles; one call may fail or report a narrow thread limit.
const FakeMetal = struct {
    var live: usize = 0;
    var calls: usize = 0;
    var fail_at: ?usize = null;
    var narrow_at: ?usize = null;
    pub const Device = struct {};
    pub const Library = struct {};
    pub const Pipeline = struct {
        threads: usize,
        pub fn initOptional(_: Device, _: Library, _: []const u8, _: bool) !Pipeline {
            defer calls += 1;
            if (fail_at == calls) return error.MissingFunction;
            live += 1;
            return .{ .threads = if (narrow_at == calls) 64 else 1024 };
        }
        pub fn maxThreads(p: Pipeline) usize {
            return p.threads;
        }
        pub fn deinit(_: Pipeline) void {
            live -= 1;
        }
    };
};

test "qwen4 nax r1 pipes: any missing or narrow pipeline releases those loaded and leaves the old stages" {
    const t = std.testing;
    const R1 = NaxPipes(FakeMetal).R1Pipes;
    for (0..6) |k| for ([_]bool{ false, true }) |narrow| {
        FakeMetal.calls = 0;
        FakeMetal.fail_at = if (narrow) null else k;
        FakeMetal.narrow_at = if (narrow) k else null;
        try t.expect(R1.load(.{}, .{}) == null);
        try t.expectEqual(@as(usize, 0), FakeMetal.live);
    };
    FakeMetal.calls = 0;
    FakeMetal.fail_at = null;
    FakeMetal.narrow_at = null;
    var all = R1.load(.{}, .{}).?;
    try t.expectEqual(@as(usize, 6), FakeMetal.live);
    all.deinit();
    try t.expectEqual(@as(usize, 0), FakeMetal.live);
}
