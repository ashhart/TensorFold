//! NemoChonk bytes on one HIP card: trunk, head, drafter and caches on it, as many routed experts as room allows.
const std = @import("std");
const config = @import("../config.zig");
const admit = @import("admit.zig");

const Config = config.Config;
const GiB: u64 = 1 << 30;

pub const Budget = struct {
    vram: u64, // the card's bytes
    reserve: u64 = 3 * GiB / 2, // runtime, scratch and allocator slack: an estimate until a load measures it
    context: u64, // tokens a stream holds
    streams: u32 = 1,
};

pub const Plan = struct {
    device_weights: u64, // trunk, head and drafter without routed experts
    kv: u64, // every stream's sparse-attention cache
    recurrent: u64, // every stream's GDP state and convolution tail
    expert_room: u64, // what is left for routed experts
    layers: u32, // routed-expert layers: the trunk's MoE layers and the drafter's
    resident: u32, // experts a layer keeps on the device (the same count for every layer)
    host_expert_bytes: u64,
    miss_bytes_per_token: u64, // trunk layers only, with routing spread evenly over the experts

    pub fn residentFraction(p: Plan, c: *const Config) f64 {
        return @as(f64, @floatFromInt(p.resident)) / @as(f64, @floatFromInt(c.experts));
    }
};

/// One token's sparse-attention cache bytes over every DSA layer, the drafter's included.
pub fn kvBytesPerToken(c: *const Config) u64 {
    const kv_elem: u64 = if (c.fp8_kv_cache) 1 else 2;
    const ix_elem: u64 = if (c.fp8_indexer) 1 else 2;
    const per_layer = 2 * @as(u64, c.kv_heads) * c.head_dim * kv_elem + @as(u64, c.ix_dim) * ix_elem + 4; // + ix scale
    const layers: u64 = c.num_dsa + @as(u64, if (c.mtp != null) 1 else 0);
    return layers * per_layer;
}

/// One stream's GDP state (fp32 [heads, qk, v]) and convolution tail (fp32, kernel - 1 columns) over every GDP layer.
pub fn recurrentBytes(c: *const Config) u64 {
    const state = @as(u64, c.gdp_heads) * c.gdp_qk_dim * c.gdp_v_dim * 4;
    const conv = @as(u64, c.gdpQDim() + c.gdpKDim() + c.gdpVDim()) * (c.gdp_conv - 1) * 4;
    return @as(u64, c.num_gdp) * (state + conv);
}

pub fn plan(c: *const Config, r: *const admit.Report, b: Budget) !Plan {
    const weights = r.of(.trunk) + r.of(.head) + r.of(.mtp);
    const kv = kvBytesPerToken(c) * b.context * b.streams;
    const recurrent = recurrentBytes(c) * b.streams;
    const fixed = weights + kv + recurrent + b.reserve;
    if (fixed >= b.vram) return error.NemochonkDoesNotFit;
    const room = b.vram - fixed;
    const layers: u32 = c.num_moe + @as(u32, if (c.mtp != null) 1 else 0);
    const expert = r.expertBytes(c);
    if (expert == 0) return error.NemochonkDoesNotFit;
    const resident: u32 = @intCast(@min(@as(u64, c.experts), room / (expert * layers)));
    const cold: u64 = c.experts - resident;
    return .{
        .device_weights = weights,
        .kv = kv,
        .recurrent = recurrent,
        .expert_room = room,
        .layers = layers,
        .resident = resident,
        .host_expert_bytes = cold * expert * layers,
        .miss_bytes_per_token = @as(u64, c.num_moe) * c.topk * expert * cold / c.experts,
    };
}

fn testReport(c: *const Config) admit.Report {
    var r: admit.Report = .{};
    const expert: u64 = 2_383_000; // the 3.12 bpw quant's w1 + w2, scales and markers, rounded
    r.bytes[@backingInt(@import("names.zig").Role.routed_expert)] = expert * c.num_moe * c.experts;
    r.bytes[@backingInt(@import("names.zig").Role.trunk)] = 2 * GiB;
    r.bytes[@backingInt(@import("names.zig").Role.head)] = GiB / 2;
    r.bytes[@backingInt(@import("names.zig").Role.mtp)] = GiB / 4;
    return r;
}

test "NemoChonk HIP placement: cache sizes, a longer context leaves fewer resident experts, a full card refuses" {
    const c = try @import("../config_hf.zig").parse(std.testing.allocator, @import("../config_hf.zig").sample_for_tests);
    try std.testing.expectEqual(@as(u64, 9 * 644), kvBytesPerToken(&c)); // FP8 K and V, FP8 indexer and its scale
    const r = testReport(&c);
    const short = try plan(&c, &r, .{ .vram = 32 * GiB, .context = 131072 });
    const long = try plan(&c, &r, .{ .vram = 32 * GiB, .context = 262144 });
    const two = try plan(&c, &r, .{ .vram = 32 * GiB, .context = 131072, .streams = 2 });
    try std.testing.expect(short.resident > long.resident and long.resident >= two.resident);
    try std.testing.expect(short.resident < c.experts and short.host_expert_bytes > 0);
    try std.testing.expectEqual(@as(u64, 0), (try plan(&c, &r, .{ .vram = 80 * GiB, .context = 8192 })).host_expert_bytes);
    try std.testing.expectError(error.NemochonkDoesNotFit, plan(&c, &r, .{ .vram = 4 * GiB, .context = 8192 }));
}

test "NemoChonk HIP placement: the real 3.12 bpw quant on a 32 GiB R9700, when TF_NEMOCHONK_EXL3 names its folder" {
    const dir = std.mem.span(std.c.getenv("TF_NEMOCHONK_EXL3") orelse return error.SkipZigTest);
    const gpa = std.testing.allocator;
    const c = try @import("../config_hf.zig").loadFromDir(gpa, std.testing.io, dir);
    var problem: admit.Problem = .{};
    const r = try admit.check(gpa, std.testing.io, dir, &c, &problem);
    const vram: u64 = 34_208_743_424; // the R9700's mem_info_vram_total
    const cases = [_]struct { ctx: u64, streams: u32 }{ .{ .ctx = 131072, .streams = 1 }, .{ .ctx = 262144, .streams = 1 }, .{ .ctx = 131072, .streams = 2 } };
    for (cases) |k| {
        const p = try plan(&c, &r, .{ .vram = vram, .context = k.ctx, .streams = k.streams });
        const mib = 1024.0 * 1024.0;
        std.debug.print("{d}K x {d}: device weights {d:.0} MiB, kv {d:.0} MiB, recurrent {d:.0} MiB, {d}/{d} experts resident" ++
            " ({d:.1}%), host experts {d:.0} MiB, uniform miss {d:.1} MiB a token\n", .{
            k.ctx / 1024,                                       k.streams,                                             @as(f64, @floatFromInt(p.device_weights)) / mib, @as(f64, @floatFromInt(p.kv)) / mib,
            @as(f64, @floatFromInt(p.recurrent)) / mib,         p.resident,                                            c.experts,                                       100 * p.residentFraction(&c),
            @as(f64, @floatFromInt(p.host_expert_bytes)) / mib, @as(f64, @floatFromInt(p.miss_bytes_per_token)) / mib,
        });
    }
}
