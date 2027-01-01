//! Strict MXFP4 expert and BF16 dense launch bindings for gfx1151.
const std = @import("std");
const hip = @import("hip");
pub const abi = @import("abi.zig");
pub const plan = @import("plan.zig");
pub const testing = if (@import("builtin").is_test) @import("mock.zig") else void;
const Stream = hip.Stream;
const Config = hip.launch.Config;
const Group = hip.kernels.Group;
const groups = [_]Group{ .nemochonk_mxfp4, .nemochonk_dense };

pub const Kernel = enum {
    nc_router_topk,
    nc_route_plan,
    nc_xp_gather_x,
    nc_xp_w1,
    nc_xp_w2,
    nc_xp_w1_wmma,
    nc_xp_w2_wmma,
    nc_xp_w1_swiglu,
    nc_xp_w2_combine,
    nc_dense_bf16,
    nc_dense_f32,
    nc_dense_bf16_wmma,
    nc_dense_f32_wmma,
    nc_lm_head,
    nc_rms_norm,
    nc_embed_wide,
    nc_wide_read_norm,
    nc_wide_write_read,
    nc_wide_write,

    fn image(k: Kernel) usize {
        const name = @tagName(k);
        if (std.mem.startsWith(u8, name, "nc_xp_") or std.mem.startsWith(u8, name, "nc_route")) return 0;
        return 1;
    }

    pub fn group(k: Kernel) Group {
        return groups[k.image()];
    }

    pub fn threads(k: Kernel) u32 {
        return switch (k) {
            .nc_router_topk => 32,
            .nc_route_plan, .nc_dense_bf16_wmma, .nc_dense_f32_wmma => 512,
            .nc_xp_w1,
            .nc_xp_w2,
            .nc_xp_gather_x,
            .nc_dense_bf16,
            .nc_dense_f32,
            .nc_lm_head,
            => 128,
            else => 256,
        };
    }

    /// The explicit kernarg segment, without trailing padding or the compiler's hidden arguments.
    pub fn bytes(k: Kernel) u16 {
        return switch (k) {
            .nc_router_topk, .nc_dense_bf16, .nc_dense_f32, .nc_dense_bf16_wmma, .nc_dense_f32_wmma => 48,
            .nc_route_plan, .nc_xp_w1, .nc_xp_w2 => 52,
            .nc_xp_gather_x, .nc_xp_w1_wmma, .nc_xp_w2_wmma => 60,
            .nc_xp_w1_swiglu, .nc_embed_wide => 32,
            .nc_xp_w2_combine => 64,
            .nc_lm_head => 56,
            .nc_rms_norm => 40,
            .nc_wide_read_norm => 104,
            .nc_wide_write_read => 120,
            .nc_wide_write => 88,
        };
    }
};

/// Tuple types force pointer widths and the C scalar types even at call sites using literals or null addresses.
pub fn Signature(comptime k: Kernel) type {
    return switch (k) {
        .nc_router_topk => struct { u64, u64, u64, u64, abi.RouteArgs },
        .nc_route_plan, .nc_xp_w1, .nc_xp_w2 => struct { u64, u64, u64, u64, abi.XpArgs },
        .nc_xp_gather_x, .nc_xp_w1_wmma, .nc_xp_w2_wmma => struct { u64, u64, u64, u64, u64, abi.XpArgs },
        .nc_xp_w1_swiglu => struct { u64, u64, u64, u64 },
        .nc_xp_w2_combine => struct { u64, u64, u64, u64, u64, abi.XpArgs, f32 },
        .nc_dense_bf16, .nc_dense_f32, .nc_dense_bf16_wmma, .nc_dense_f32_wmma => struct { u64, u64, u64, abi.DenseArgs },
        .nc_lm_head => struct { u64, u64, u64, u64, abi.DenseArgs },
        .nc_rms_norm => struct { u64, u64, u64, abi.NormArgs },
        .nc_embed_wide => struct { u64, u64, u64, u32, u32 },
        .nc_wide_read_norm => struct { u64, u64, u64, u64, u64, abi.WideFastArgs },
        .nc_wide_write_read => struct { u64, u64, u64, u64, u64, u64, u64, abi.WideFastArgs },
        .nc_wide_write => struct { u64, u64, u64, abi.WideFastArgs },
    };
}

const kernels = std.enums.values(Kernel);
comptime {
    @setEvalBranchQuota(10000);
    for (kernels) |k| {
        var bytes = 0;
        for (@typeInfo(Signature(k)).@"struct".field_types) |T| {
            bytes = std.mem.alignForward(usize, bytes, @alignOf(T)) + @sizeOf(T);
        }
        if (bytes != k.bytes()) @compileError("bad HIP kernarg segment for " ++ @tagName(k));
    }
}

pub const Ops = struct {
    modules: [groups.len]hip.Module,
    functions: [kernels.len]hip.Function,

    pub fn load(r: *hip.Runtime, device: c_int) !Ops {
        var buf: [64]u8 = undefined;
        const full = try hip.Device.archName(r, device, &buf);
        const arch = full[0 .. std.mem.indexOfScalar(u8, full, ':') orelse full.len];
        return loadImages(r, arch, hip.kernels.arch, &hip.kernels.images);
    }

    fn loadImages(r: *const hip.Runtime, arch: []const u8, built: []const u8, images: *const [hip.kernels.group_count][]align(8) const u8) !Ops {
        if (!std.mem.eql(u8, arch, "gfx1151") or !std.mem.eql(u8, built, arch)) return error.UnsupportedArchitecture;
        var o: Ops = undefined;
        var loaded: usize = 0;
        errdefer for (o.modules[0..loaded]) |*m| m.unload();
        for (groups, &o.modules) |group, *m| {
            m.* = try hip.Module.loadForArchitecture(r, &.{.{ .arch = built, .bytes = images[@backingInt(group)] }}, arch);
            loaded += 1;
        }
        for (kernels, &o.functions) |k, *f| f.* = try o.modules[k.image()].function(@tagName(k));
        return o;
    }

    pub fn unload(o: *Ops) void {
        for (&o.modules) |*m| m.unload();
        o.* = undefined;
    }

    fn submit(o: *const Ops, k: Kernel, s: Stream, cfg: Config, args: *hip.launch.Args) !void {
        if (args.used != k.bytes() or cfg.block.x != k.threads() or cfg.block.y != 1 or cfg.block.z != 1)
            return error.Invalid;
        try hip.launch.launch(o.functions[@backingInt(k)], cfg, s, args);
    }

    pub fn run(o: *const Ops, comptime k: Kernel, s: Stream, cfg: Config, values: Signature(k)) !void {
        var args: hip.launch.Args = .{};
        inline for (values) |v| try args.add(v);
        try o.submit(k, s, cfg, &args);
    }
};

test "the selected architecture loads each image once and every failure releases its prefix" {
    const Mock = struct {
        var live: usize = 0;
        var found: usize = 0;
        var failed_load: usize = 99;
        var failed_symbol: usize = 99;
        fn load(out: *hip.abi.Module, _: [*]const u8) callconv(.c) c_int {
            if (live == failed_load) return 1;
            live += 1;
            out.* = @ptrFromInt(live * 16);
            return 0;
        }
        fn unload(_: hip.abi.Module) callconv(.c) c_int {
            live -= 1;
            return 0;
        }
        fn get(f: *hip.abi.Function, m: hip.abi.Module, name: [*:0]const u8) callconv(.c) c_int {
            if (found == failed_symbol) return 1;
            const k = kernels[found];
            if (!std.mem.eql(u8, std.mem.span(name), @tagName(k)) or @intFromPtr(m) != 16 * (1 + k.image())) return 1;
            found += 1;
            f.* = @ptrFromInt(found * 16);
            return 0;
        }
    };
    var r: hip.Runtime = undefined;
    r.api.hipModuleLoadData = Mock.load;
    r.api.hipModuleUnload = Mock.unload;
    r.api.hipModuleGetFunction = Mock.get;
    const bytes align(8) = [_]u8{1};
    const images: [hip.kernels.group_count][]align(8) const u8 = @splat(&bytes);
    const expect = std.testing.expectEqual;
    try expect(38, @backingInt(Group.nemochonk_mxfp4));
    try expect(39, @backingInt(Group.nemochonk_dense));
    try expect(19, kernels.len);
    try std.testing.expectError(error.UnsupportedArchitecture, Ops.loadImages(&r, "gfx1150", "gfx1151", &images));
    try std.testing.expectError(error.UnsupportedArchitecture, Ops.loadImages(&r, "gfx1151", "gfx1100", &images));
    for (0..groups.len) |i| {
        Mock.failed_load = i;
        try std.testing.expectError(error.HipFailed, Ops.loadImages(&r, "gfx1151", "gfx1151", &images));
        try expect(0, Mock.live);
    }
    Mock.failed_load = 99;
    for (0..kernels.len) |i| {
        Mock.failed_symbol = i;
        Mock.found = 0;
        try std.testing.expectError(error.HipFailed, Ops.loadImages(&r, "gfx1151", "gfx1151", &images));
        try expect(0, Mock.live);
    }
    Mock.failed_symbol = 99;
    Mock.found = 0;
    var o = try Ops.loadImages(&r, "gfx1151", "gfx1151", &images);
    try expect(groups.len, Mock.live);
    try expect(kernels.len, Mock.found);
    o.unload();
    try expect(0, Mock.live);
}
