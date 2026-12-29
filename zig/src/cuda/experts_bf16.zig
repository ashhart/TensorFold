//! BF16 experts in MMA fragment blocks, with ReLU squared or SwiGLU up and FP32 or BF16 down.
const std = @import("std");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");
const kernels = @import("kernels.zig");
const grouped = @import("grouped.zig");
const driver = @import("driver.zig");
const experts = @import("experts.zig");

const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;
const Plan = grouped.Plan;
const Epi = experts.Epi;
const Rows = experts.Rows;
const Layer = experts.Layer;

pub const Bf16Experts = struct {
    mod: Module,
    fns: [2][4]Function, // decode, prompt; the three Epi entries, then SwiGLU up
    lim_fns: [2]?Function = .{ null, null }, // decode, prompt clamped SwiGLU up (Hy4)
    resident: [4]usize, // decode blocks the grid may hold: per SM times SMs
    lim_resident: usize = 1,
    pack_fn: Function,

    pub const cols = 32; // output columns a block
    pub const warps = 4;
    /// Bytes of a (32 columns, 32 inputs) block.
    pub const block = 32 * 32 * 2;

    pub const symbols = struct {
        pub const decode = [4][:0]const u8{ "tf_bf16_experts_up", "tf_bf16_experts_down_f32", "tf_bf16_experts_down_bf16", "tf_bf16_experts_swiglu" };
        pub const prompt = [4][:0]const u8{ "tf_bf16_experts_prompt_up", "tf_bf16_experts_prompt_down_f32", "tf_bf16_experts_prompt_down_bf16", "tf_bf16_experts_prompt_swiglu" };
        pub const swiglu_lim = [2][:0]const u8{ "tf_bf16_experts_swiglu_lim", "tf_bf16_experts_prompt_swiglu_lim" };
        pub const pack = "tf_bf16_experts_pack";
    };

    pub fn load(d: *const driver.Driver, sms: usize) !Bf16Experts {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.experts_bf16);
        errdefer mod.unload();
        var e: Bf16Experts = .{ .mod = mod, .fns = undefined, .resident = undefined, .pack_fn = try mod.function(symbols.pack) };
        for (symbols.decode, symbols.prompt, 0..) |dn, pn, i| {
            e.fns[0][i] = try mod.function(dn);
            e.fns[1][i] = try mod.function(pn);
            e.resident[i] = @max(1, try e.fns[0][i].occupancy(warps * 32, 0)) * sms;
        }
        e.lim_fns[0] = mod.function(symbols.swiglu_lim[0]) catch null;
        e.lim_fns[1] = mod.function(symbols.swiglu_lim[1]) catch null;
        if (e.lim_fns[0]) |f| e.lim_resident = @max(1, try f.occupancy(warps * 32, 0)) * sms;
        return e;
    }

    pub fn unload(e: *Bf16Experts) void {
        e.mod.unload();
    }

    /// One call on a plan of at most `items` items: 16 pairs an item in decode, 64 in a prompt.
    pub fn run(e: *const Bf16Experts, s: Stream, prompt: bool, epi: Epi, in: Rows, l: Layer, p: Plan, out: u64, items: usize, skip: i32) !void {
        if (l.relu2 == l.swiglu or !std.math.isFinite(l.limit) or l.limit < 0 or (l.limit != 0 and !l.swiglu)) return error.OptionNotBuilt;
        if (l.width % 32 != 0 or l.dims % 32 != 0) return error.UnexpectedShape; // whole blocks, as pack takes
        const up = epi == .up;
        const clamped = up and l.swiglu and l.limit > 0;
        const kg = (if (up) l.dims else l.width) / 32;
        const nb = (if (up) l.width else l.dims) / cols;
        const ei: usize = if (up and l.swiglu) 3 else @backingInt(epi);
        const f = if (clamped) (e.lim_fns[@intFromBool(prompt)] orelse return error.OptionNotBuilt) else e.fns[@intFromBool(prompt)][ei];
        const res = if (clamped) e.lim_resident else e.resident[ei];
        const units = items * nb;
        const grid = if (prompt) (units + warps - 1) / warps else @min((units + warps - 1) / warps, res);
        if (grid < 1) return;
        var a: launch_.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (up) in.slots else 0)));
        a.add(if (up) l.up else l.down);
        a.add(@as(i32, @intCast(kg)));
        a.add(@as(i32, @intCast(nb)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(if (up) l.width else l.dims)));
        if (clamped) a.add(l.limit);
        a.add(skip);
        try launch_.launch(f, .{ .grid = .{ .x = @intCast(grid), .y = 1, .z = 1 }, .block = .{ .x = warps * 32, .y = 1, .z = 1 } }, s, &a);
    }

    /// Host repack matching tf_bf16_experts_pack (nn.Linear [n][k] row-major slice) into MMA fragment blocks.
    pub fn packOne(out: []u32, src: []const u8, ld: usize, n0: usize, k0: usize, n: usize, k: usize) void {
        std.debug.assert(n % cols == 0 and k % 32 == 0 and out.len == n * k / 2);
        const nb = n / cols;
        const kg = k / 32;
        for (0..nb) |cb| for (0..kg) |g| {
            const b = cb * kg + g;
            for (0..4) |j| for (0..32) |lane| {
                const q = b * 128 + 32 * j + lane;
                const row = n0 + cb * 32 + 8 * j + (lane >> 2);
                const col = k0 + g * 32 + 4 * (lane & 3);
                var h: [8]u16 = undefined;
                for (0..8) |i| {
                    const c = col + (i & 3) + 16 * (i >> 2);
                    h[i] = std.mem.readInt(u16, src[(row * ld + c) * 2 ..][0..2], .little);
                }
                out[4 * q + 0] = @as(u32, h[0]) | (@as(u32, h[1]) << 16);
                out[4 * q + 1] = @as(u32, h[2]) | (@as(u32, h[3]) << 16);
                out[4 * q + 2] = @as(u32, h[4]) | (@as(u32, h[5]) << 16);
                out[4 * q + 3] = @as(u32, h[6]) | (@as(u32, h[7]) << 16);
            };
        };
    }

    /// Bytes of `count` experts' blocks for n outputs from k inputs.
    pub fn bytes(count: usize, n: usize, k: usize) usize {
        return count * (n / cols) * (k / 32) * block;
    }

    /// A source matrix: experts `stride` apart, rows of `ld`, its first output and input, [k][n] (x @ W) or [n][k].
    pub const Source = struct { stride: usize = 0, ld: usize, n0: usize = 0, k0: usize = 0, in_out: bool };

    /// `count` bf16 matrices of n outputs from k inputs at `src` into their blocks at `dst` (bytes(count, n, k)).
    pub fn pack(e: *const Bf16Experts, s: Stream, src: u64, from: Source, dst: u64, count: usize, n: usize, k: usize) !void {
        if (n % cols != 0 or k % 32 != 0) return error.UnexpectedShape;
        const per = bytes(1, n, k) / 16;
        var a: launch_.Args = .{};
        a.add(src);
        a.add(@as(i64, @intCast(from.stride)));
        for ([_]usize{ from.ld, from.n0, from.k0, @intFromBool(from.in_out), n, k }) |v| a.add(@as(i32, @intCast(v)));
        a.add(dst);
        try launch_.launch(e.pack_fn, .{ .grid = .{ .x = @intCast((per + 255) / 256), .y = @intCast(count), .z = 1 }, .block = .{ .x = 256, .y = 1, .z = 1 } }, s, &a);
    }
};

test "Bf16Experts.packOne matches tf_bf16_experts_pack fragment coordinates" {
    const n = 64;
    const k = 64;
    const ld = 96;
    var src: [96 * ld]u16 = undefined;
    for (&src, 0..) |*v, i| v.* = @truncate(i * 19 + 5);
    var out: [n * k / 2]u32 = undefined;
    Bf16Experts.packOne(&out, std.mem.sliceAsBytes(&src), ld, 16, 8, n, k);
    // Block (cb=1, g=1), j=2, lane=13 (gq=3, t=1): row = 16 + 32 + 16 + 3 = 67, col = 8 + 32 + 4 = 44.
    const q = (1 * 2 + 1) * 128 + 32 * 2 + 13;
    try std.testing.expectEqual(@as(u32, src[67 * ld + 44]) | (@as(u32, src[67 * ld + 45]) << 16), out[4 * q + 0]);
    try std.testing.expectEqual(@as(u32, src[67 * ld + 46]) | (@as(u32, src[67 * ld + 47]) << 16), out[4 * q + 1]);
    try std.testing.expectEqual(@as(u32, src[67 * ld + 60]) | (@as(u32, src[67 * ld + 61]) << 16), out[4 * q + 2]);
    try std.testing.expectEqual(@as(u32, src[67 * ld + 62]) | (@as(u32, src[67 * ld + 63]) << 16), out[4 * q + 3]);
}
