//! DeepSeek V4.1 opt-in Metal 4 NAX CSA2 prompt attention (16 heads x 512 dims per threadgroup).
const std = @import("std");
const mtl = @import("metal");
const sources = @import("kernel_sources");

/// TF_DSV41_CSA2_NAX=1 enables opt-in Metal 4 NAX CSA2 prompt attention (default 0; changes rounding order).
pub const env_name = "TF_DSV41_CSA2_NAX";
pub const head_dim: u32 = 512;
pub const heads_per_group: u32 = 16;
pub const threads: u32 = 128;

pub const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
pub const Out = enum { f32, bf16 };
pub const Call = struct { rows: u32, heads: u32, out: Out = .bf16 };
pub const Bind = struct { q: Ref, w: Ref, c: Ref, i: Ref, m: Ref, sk: Ref, cs: Ref, o: Ref };

const Args = extern struct { rows: u32, heads: u32, scale: f32, pad: u32 = 0 };
const names = [_][:0]const u8{ "tf_dsv41_attn_pre_nax_f32", "tf_dsv41_attn_pre_nax_bf16" };

/// Whether the opt-in Metal 4 NAX CSA2 prompt path is enabled; malformed values are refused.
pub fn chosen() !bool {
    return @import("sys").environment.read(bool, env_name, false);
}

/// Device capability gate: Metal 4 tensor units.
pub fn available(device: anytype) bool {
    return device.tensorUnits();
}

/// Metal compiler options shared by the runtime loader and runtime_sources registry.
pub fn compileOptions(comptime M: type) M.CompileOptions {
    return M.CompileOptions.mlx();
}

/// Head count eligibility for the 16-head NAX prompt kernel.
pub fn eligible(heads: u32) bool {
    return heads >= heads_per_group and heads % heads_per_group == 0;
}

pub fn check(c: Call) !void {
    if (c.rows == 0 or !eligible(c.heads)) return error.BadAttnShape;
}

/// Softmax scale head_dim^-0.5 in fp32.
pub fn scale() f32 {
    return 1.0 / @sqrt(@as(f32, head_dim));
}

pub const Pipelines = struct {
    pre: [2]mtl.Pipeline,

    pub fn load(device: mtl.Device) !Pipelines {
        if (!available(device)) return error.Unsupported;
        return loadSource(device, sources.dsv41.csa2_nax);
    }

    pub fn loadSource(device: mtl.Device, text: []const u8) !Pipelines {
        const lib = try mtl.Library.fromSource(device, text, compileOptions(mtl));
        defer lib.deinit();
        const f32_pipe = try mtl.Pipeline.init(device, lib, names[0], false);
        errdefer f32_pipe.deinit();
        const bf16_pipe = try mtl.Pipeline.init(device, lib, names[1], false);
        return .{ .pre = .{ f32_pipe, bf16_pipe } };
    }

    pub fn deinit(p: *Pipelines) void {
        for (p.pre) |x| x.deinit();
    }
};

pub fn encodePrompt(p: *const Pipelines, e: mtl.ComputeEncoder, b: Bind, c: Call) !void {
    try check(c);
    e.setPipeline(p.pre[@backingInt(c.out)]);
    const refs = [_]Ref{ b.q, b.w, b.c, b.i, b.m, b.sk, b.cs, b.o };
    for (refs, 0..) |r, n| e.setBuffer(r.buf, r.off, n);
    e.setValue(Args{ .rows = c.rows, .heads = c.heads, .scale = scale() }, 8);
    e.dispatchGroups(mtl.Size.of(c.heads / heads_per_group, c.rows, 1), mtl.Size.of(threads, 1, 1));
}

test "dsv41 csa2 nax defaults off and validates 16-head prompt geometry" {
    try std.testing.expectEqual(false, try chosen());
    try std.testing.expect(!eligible(0));
    try std.testing.expect(!eligible(8));
    try std.testing.expect(eligible(16));
    try std.testing.expect(eligible(64));
    try std.testing.expectError(error.BadAttnShape, check(.{ .rows = 0, .heads = 64 }));
    try std.testing.expectError(error.BadAttnShape, check(.{ .rows = 4, .heads = 12 }));
    try check(.{ .rows = 4, .heads = 64 });
    const MockM = struct {
        pub const CompileOptions = struct {
            tag: u32 = 0,
            pub fn mlx() @This() {
                return .{ .tag = 41 };
            }
        };
    };
    try std.testing.expectEqual(@as(u32, 41), compileOptions(MockM).tag);
}
