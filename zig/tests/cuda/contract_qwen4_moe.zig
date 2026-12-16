//! Use the same image and launch geometry as the serving router and gated mixer.
const std = @import("std");
const cuda = @import("cuda");
const ct = @import("core").contract;
const common = @import("qwen4").family.moe_contract;
const check = @import("check.zig");
const Backend = struct {
    pub const name = "cuda";
    pub const Rig = @import("contract_rig.zig").Rig;
    function: cuda.Function,
    expert_size: usize = 2,
    buffers: [5]u64 = undefined,

    pub fn bind(b: *@This(), r: *Rig, f: common.Fixture) !void {
        switch (f) {
            .route => |v| {
                b.buffers[0] = try r.input(std.mem.sliceAsBytes(v.logits));
                b.buffers[1] = try r.output(v.ids.len * 4);
                b.buffers[2] = try r.output(v.ids.len * 2);
            },
            .mix => |v| {
                b.buffers[0] = if (v.wide) |w| try r.input(std.mem.sliceAsBytes(w)) else try r.input(std.mem.sliceAsBytes(v.values));
                for ([_][]const u16{ v.weights, v.shared, v.gate }, 1..) |input, i| b.buffers[i] = try r.input(std.mem.sliceAsBytes(input));
                b.buffers[4] = try r.output(v.shared.len * 2);
            },
        }
    }

    pub fn launch(b: *@This(), r: *Rig, kind: common.Kind, shape: ct.spec.Shape, control: common.Control, repeat: u32) !void {
        // Each fixture payload is a separate guarded allocation. Reject a grid that cannot fit any binding.
        if (shape.rows == 0 or shape.n == 0 or shape.k != common.top or (kind == .route and shape.n != common.experts)) return error.Qwen4RouterShape;
        const row_bytes = try std.math.mul(usize, shape.rows, 2);
        const cells = try std.math.mul(usize, row_bytes, shape.n);
        const slots = try std.math.mul(usize, row_bytes, common.top);
        const mix_sizes = [_]usize{ try std.math.mul(usize, cells, common.top * b.expert_size / 2), slots, cells, row_bytes, cells };
        const route_sizes = [_]usize{ cells, try std.math.mul(usize, slots, 2), slots };
        const sizes: []const usize = if (kind == .mix) &mix_sizes else &route_sizes;
        if (sizes.len != r.slots.items.len) return error.Qwen4RouterExtent;
        for (r.slots.items, sizes) |slot, bytes| if (slot.len != bytes) return error.Qwen4RouterExtent;
        var args: cuda.Args = .{};
        for (b.buffers[0..if (kind == .mix) @as(usize, 5) else 3]) |v| args.add(v);
        if (kind == .mix) args.add(@as(u32, @intCast(shape.n)));
        if (control != .production) args.add(repeat);
        if (kind == .mix) {
            try cuda.launch.launch(b.function, .{ .grid = .{ .x = @intCast((shape.n + 127) / 128), .y = @intCast(shape.rows) }, .block = .{ .x = 128 } }, r.s, &args);
        } else try cuda.launch.launch(b.function, .{ .grid = .{ .x = @intCast(shape.rows) }, .block = .{ .x = 256 } }, r.s, &args);
        try r.s.synchronize();
    }
};
fn checkShortBuffers(b: *Backend, r: *Backend.Rig, kind: common.Kind) !void {
    const shape: ct.spec.Shape = .{ .rows = 2, .n = if (kind == .mix) 16 else common.experts, .k = common.top };
    const mix = [_]usize{ 2 * 16 * common.top * b.expert_size, 2 * common.top * 2, 2 * 16 * 2, 2 * 2, 2 * 16 * 2 };
    const route = [_]usize{ 2 * common.experts * 2, 2 * common.top * 4, 2 * common.top * 2 };
    const expected: []const usize = if (kind == .mix) &mix else &route;
    for (0..expected.len) |short| {
        defer r.reset();
        for (expected, 0..) |len, i| b.buffers[i] = try r.output(len - @intFromBool(i == short));
        try std.testing.expectError(error.Qwen4RouterExtent, b.launch(r, kind, shape, .production, 0));
        for (try r.outputBytes()) |byte| if (byte != 0xff) return error.Qwen4RouterWroteTruncatedDispatch;
        if (!try r.intact()) return error.Qwen4RouterGuard;
    }
}
const Case = common.Case(ct, Backend);
pub const Suite = struct {
    module: cuda.Module,
    stream: cuda.Stream,
    cases: [3 * std.enums.values(common.Control).len]Case = undefined,
    made: usize = 0,
    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(ct.gates.Kernel)) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        s.* = .{ .module = try cuda.Module.load(gpu.d, cuda.kernels.qwen4_hc), .stream = stream };
        errdefer s.module.unload();
        // A one-thread launcher must fail to resolve the ranked image before it can issue a partial block.
        var legacy: cuda.abi.Function = null;
        const rc = gpu.d.api.cuModuleGetFunction(&legacy, s.module.handle, "q4_route");
        if (rc == cuda.abi.success) return error.LegacyQwen4RouteSymbol;
        if (rc != cuda.abi.error_not_found) try gpu.d.check(rc, "cuModuleGetFunction");
        errdefer for (s.cases[0..s.made]) |*case| case.deinit();
        inline for (std.enums.values(common.Control)) |control| {
            inline for (.{ "route_ranked", "mix", "mix_exl3" }) |symbol| {
                const wide = comptime std.mem.eql(u8, symbol, "mix_exl3");
                const kind: common.Kind = if (comptime std.mem.eql(u8, symbol, "route_ranked")) .route else .mix;
                const suffix = if (control == .production) "" else "_" ++ @tagName(control);
                const function = try s.module.function("q4_" ++ symbol ++ suffix);
                const case = &s.cases[s.made];
                case.* = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{ .function = function, .expert_size = if (wide) 4 else 2 }, .kind = kind, .control = control, .fp32_experts = wide };
                s.made += 1;
                if (control == .production) try checkShortBuffers(&case.backend, &case.rig, kind);
                try out.append(a, case.kernel());
            }
        }
        return s;
    }
    pub fn destroy(s: *Suite, a: std.mem.Allocator) void {
        s.stream.synchronize() catch return;
        for (s.cases[0..s.made]) |*x| x.deinit();
        s.module.unload();
        a.destroy(s);
    }
};
