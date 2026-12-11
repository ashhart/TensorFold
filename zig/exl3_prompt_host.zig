//! GLM's actual common EXL3 dispatch with recording driver calls, no device or image.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm");
const lanes = @import("lanes");
const ex = cuda.exl3_experts;
const Capture = struct {
    const Call = struct { id: usize, grid: [3]u32, block: u32, args: [24]u64 = @splat(0) };
    var calls: [256]Call = undefined;
    var count: usize = 0;
    var copies: [16]cuda.abi.Memcpy2D = undefined;
    var copied: usize = 0;
    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        calls[count] = .{ .id = @intFromPtr(f), .grid = .{ gx, gy, gz }, .block = bx };
        const sizes: []const u8 = switch (@intFromPtr(f)) {
            2, 29 => &.{ 8, 4, 4, 8, 8, 8, 8, 8, 4, 4, 4 },
            3, 32, 33 => &.{ 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4 },
            5 => &.{ 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4 },
            11 => &.{ 8, 4, 8, 8, 4 },
            12, 14, 30 => &.{ 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4 },
            13, 15, 31 => &.{ 8, 8, 8, 8, 8, 8, 8, 4, 4, 4 },
            16, 17, 18 => &.{ 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 4, 4, 4, 8 }, // the mixed: then the widths
            19, 27, 28 => &.{ 8, 8, 8, 8, 8, 8, 8, 4, 4, 4, 8 },
            else => &.{},
        };
        for (sizes, 0..) |size, j| {
            const bytes: [*]const u8 = @ptrCast(args.?[j].?);
            calls[count].args[j] = if (size == 8) std.mem.readInt(u64, bytes[0..8], .little) else std.mem.readInt(u32, bytes[0..4], .little);
        }
        count += 1;
        return cuda.abi.success;
    }
    fn copy(m: *const cuda.abi.Memcpy2D, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        copies[copied] = m.*;
        copied += 1;
        return cuda.abi.success;
    }
    fn reset() void {
        count = 0;
        copied = 0;
    }
    fn by(id: usize) []const Call {
        var first: usize = count;
        var last: usize = count;
        for (calls[0..count], 0..) |c, i| if (c.id == id) {
            if (first == count) first = i;
            last = i + 1;
        };
        return calls[first..last];
    }
};
fn function(d: *const cuda.Driver, id: usize) cuda.Function {
    return .{ .d = d, .handle = @ptrFromInt(id) };
}
fn run(rows: usize, prompt: bool, shared: bool) !void {
    Capture.reset();
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Capture.launch;
    d.api.cuLaunchKernelEx = glm.pdl.forwardEx(Capture.launch);
    d.api.cuMemcpy2DAsync_v2 = Capture.copy;
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    var k: ex.Experts = .{ .mod = undefined, .group = function(&d, 1), .rot_in = function(&d, 2), .grouped = @splat(function(&d, 3)), .gateup = function(&d, 4), .down_combine = function(&d, 5) };
    if (comptime @hasField(ex.Experts, "prompt")) k.prompt = .{ .rotate = function(&d, 11), .gateup = function(&d, 12), .down = function(&d, 13), .gateup_k6 = function(&d, 14), .down_k6 = function(&d, 15), .gateup_m = @splat(function(&d, 16)), .down_m = @splat(function(&d, 17)) };
    const ek: glm.experts.Kernels = .{ .nvfp4 = undefined, .b32 = null, .router = .{ .plan_small = function(&d, 20), .plan_rank = function(&d, 21), .plan_offsets = function(&d, 22), .plan_scatter = function(&d, 23), .plan_rows = function(&d, 24), .plan_rank_rows = function(&d, 25), .plan_scatter_rows = function(&d, 26) } };
    const w: glm.exl3.Experts = .{ .gt = 100, .ut = 200, .dt = 300, .k2 = 400, .suh_g = 500, .suh_u = 600, .svh_g = 700, .svh_u = 800, .suh_d = 900, .svh_d = 1000, .shx = shared };
    const sc: glm.exl3.Scratch = .{ .picks = 0x100000000, .xg = 0, .xu = 0, .z = 0 };
    const plan: cuda.grouped.Plan = .{ .items = 10000, .members = 20000, .counts = 30000, .rank = 40000, .hist = 50000 };
    try glm.exl3.run(&k, &ek, s, w, sc, plan, 0x200000000, 520, 0x300000000, 9, rows, 9, 512, 256, 10, prompt, 0x400000000, 0);
}

test "exl3 prompt: dispatch rotates once per row only with verified shared scales, with fused full-K kernels" {
    for ([_]bool{ true, false }) |shared| {
        try run(40, true, shared);
        try std.testing.expect(Capture.by(12).len > 0);
        try std.testing.expect(Capture.by(13).len > 0);
        try std.testing.expectEqual(@as(usize, 0), Capture.by(3).len);
        const rot = Capture.by(if (shared) 11 else 2);
        try std.testing.expect(rot.len > 0);
        try std.testing.expectEqual(@as(u32, if (shared) 40 else 360), rot[0].grid[0]);
        try std.testing.expectEqual(@as(u32, if (shared) 1 else 2), rot[0].grid[2]);
        try std.testing.expectEqual(@as(u32, 256), Capture.by(12)[0].block);
        try std.testing.expectEqual(@as(u32, 15), Capture.by(12)[0].grid[1]);
        try std.testing.expectEqual(@as(u64, if (shared) 9 else 1), Capture.by(12)[0].args[13]);
        try std.testing.expectEqual(@as(u64, 9), Capture.by(12)[0].args[16]);
        try std.testing.expectEqual(@as(u64, 9), Capture.by(13)[0].args[9]);
        try std.testing.expectEqual(@as(u64, 0x400000000), Capture.by(13)[0].args[6]);
        try std.testing.expectEqual(@as(usize, 0), Capture.copied);
    }
}

test "exl3 prompt: scratch omits global split partials and shared rotation storage is independent of pick count" {
    const shared = glm.exl3.scratchBytes(1024, 512, 256, true, true)[0];
    const separate = glm.exl3.scratchBytes(1024, 512, 256, true, false)[0];
    const decode = glm.exl3.scratchBytes(1024, 512, 256, false, false)[0];
    try std.testing.expect(shared < separate and separate < decode);
    if (comptime @hasDecl(ex, "prompt")) {
        const l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .dims = 512, .width = 256, .experts = 9, .codebook = .mcg, .uniform_k2 = 8, .shared_input = true };
        const bytes = try ex.prompt.bytes(l, 1024, 8);
        const sc = try ex.prompt.scratch(0x1000, l, 1024, 8);
        try std.testing.expectEqual(@as(u64, sc.xg), sc.xu);
        try std.testing.expectEqual(@as(u64, 0x1000 + bytes), sc.xd + 1024 * 8 * 256 * 2);
        try std.testing.expectError(error.Exl3Shape, ex.prompt.bytes(l, std.math.maxInt(usize), 8));
    } else try std.testing.expect(false);
}

test "exl3 prompt: 4096-row calls keep input and output offsets on both sides of the boundary" {
    try run(4102, true, true);
    try std.testing.expectEqual(@as(usize, 0), Capture.copied);
    var rotations: usize = 0;
    var outputs: usize = 0;
    for (Capture.calls[0..Capture.count]) |call| {
        if (call.id == 11) {
            const at: u64 = if (rotations == 0) 0 else 4096;
            try std.testing.expectEqual(@as(u64, 0x200000000 + at * 520 * 2), call.args[0]);
            rotations += 1;
        }
        if (call.id == 13) {
            const at: u64 = if (outputs == 0) 0 else 4096;
            try std.testing.expectEqual(@as(u64, 0x400000000 + at * 9 * 512 * 4), call.args[6]);
            try std.testing.expectEqual(@as(u64, 9), call.args[9]);
            outputs += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 2), rotations);
    try std.testing.expectEqual(@as(usize, 2), outputs);
}

test "exl3 prompt: decode uses item plans and keeps slot and input offsets across chunks" {
    for ([_]usize{ 4, 1030 }) |rows| {
        try run(rows, false, true);
        try std.testing.expectEqual(@as(usize, 0), Capture.copied);
        try std.testing.expectEqual(@as(usize, 0), Capture.by(1).len);
        try std.testing.expectEqual(@as(usize, 0), Capture.by(12).len);
        var rotations: usize = 0;
        var projections: usize = 0;
        var outputs: usize = 0;
        for (Capture.calls[0..Capture.count]) |call| {
            if (call.id == 2) {
                const at = rotations * 1024;
                const n: usize = @min(rows - at, 1024);
                try std.testing.expectEqual(@as(u64, 0x200000000 + at * 520 * 2), call.args[0]);
                try std.testing.expectEqual(@as(u64, 0x300000000 + at * 9 * 4), call.args[3]);
                try std.testing.expectEqual(@as(u32, @intCast(n * 9)), call.grid[0]);
                rotations += 1;
            }
            if (call.id == 3) {
                try std.testing.expectEqual(@as(u64, 10000), call.args[6]);
                try std.testing.expectEqual(@as(u64, 30000), call.args[7]);
                try std.testing.expectEqual(@as(u64, 20000), call.args[8]);
                try std.testing.expectEqual(@as(u64, 16), call.args[14]);
                try std.testing.expectEqual(@as(u64, 9), call.args[15]);
                try std.testing.expectEqual(@as(u64, 1), call.args[19]);
                try std.testing.expectEqual(@as(u64, 9), call.args[20]);
                projections += 1;
            }
            if (call.id == 5) {
                const at = outputs * 1024;
                const n: usize = @min(rows - at, 1024);
                try std.testing.expectEqual(@as(u64, 0x300000000 + at * 9 * 4), call.args[1]);
                try std.testing.expectEqual(@as(u64, 0x400000000 + at * 9 * 512 * 4), call.args[3]);
                try std.testing.expectEqual(@as(u64, n * 9), call.args[6]);
                try std.testing.expectEqual(@as(u64, 9), call.args[10]);
                outputs += 1;
            }
        }
        const chunks = (rows + 1023) / 1024;
        try std.testing.expectEqual(chunks, rotations);
        try std.testing.expectEqual(chunks * 2, projections);
        try std.testing.expectEqual(chunks, outputs);
    }
}

test "exl3 prompt: the common dispatch requires verified mcg3 or mcg4 geometry and keeps every fallback" {
    const P = ex.prompt;
    var l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .dims = 512, .width = 256, .experts = 9, .codebook = .mcg, .uniform_k2 = 8 };
    try std.testing.expect(P.eligible(l));
    l.uniform_k2 = 0;
    try std.testing.expect(!P.eligible(l));
    l.uniform_k2 = 6;
    try std.testing.expect(P.eligible(l));
    for ([_]u32{ 4, 5, 7, 10 }) |k2| {
        l.uniform_k2 = k2;
        try std.testing.expect(!P.eligible(l));
    }
    l.uniform_k2 = 0;
    for ([_][2]u32{ .{ 6, 0 }, .{ 0, 8 }, .{ 4, 8 }, .{ 6, 10 } }) |w| {
        l.uniform_k2_gu = w[0];
        l.uniform_k2_d = w[1];
        try std.testing.expect(!P.eligible(l));
    }
    l.uniform_k2_gu = 0;
    l.uniform_k2_d = 0;
    l.uniform_k2 = 8;
    l.codebook = .inst3;
    try std.testing.expect(!P.eligible(l));
    l.codebook = .mul1;
    try std.testing.expect(P.eligible(l));
    l.uniform_k2 = 6;
    try std.testing.expect(!P.eligible(l));
    l.uniform_k2 = 8;
    l.codebook = .mcg;
    l.gu_stride = 16;
    try std.testing.expect(!P.eligible(l));
    l.gu_stride = 0;
    l.dims = 128;
    try std.testing.expect(!P.eligible(l));
    l.dims = 512;
    l.act_mode = 2;
    try std.testing.expect(!P.eligible(l));
    l.act_mode = 1;
    for ([_]usize{ 1, 7, 8, 15, 16, 17, 63, 64, 65, 1023, 1024 }) |rows| for ([_]usize{ 1, 3, 8, 32 }) |slots| for ([_]bool{ false, true }) |shared| {
        l.shared_input = shared;
        const size = try P.bytes(l, rows, slots);
        const sc = try P.scratch(4096, l, rows, slots);
        try std.testing.expect(sc.xg + rows * (if (shared) @as(usize, 1) else slots) * l.dims * 2 <= sc.xd);
        try std.testing.expect(sc.xd + rows * slots * l.width * 2 <= 4096 + size);
        for ([_]u64{ sc.xg, sc.xu, sc.xd }) |p| try std.testing.expectEqual(@as(u64, 0), p % 256);
    };
    try std.testing.expectError(error.Exl3Shape, P.bytes(l, 1, 0));
    try std.testing.expectError(error.Exl3Shape, P.bytes(l, 1, 33));
    try std.testing.expectError(error.Exl3Shape, P.scratch(std.math.maxInt(u64) - 255, l, 1, 1));
}

test "exl3 prompt: the common entry takes as many experts as the grouped router counts, and refuses one more" {
    const P = ex.prompt;
    var l: ex.Layer = .{ .gate = 0, .up = 0, .down = 0, .gate_k2 = 0, .up_k2 = 0, .down_k2 = 0, .suh_g = 0, .suh_u = 0, .svh_g = 0, .svh_u = 0, .suh_d = 0, .svh_d = 0, .dims = 512, .width = 256, .experts = cuda.grouped.max_experts, .codebook = .mcg, .uniform_k2 = 8 };
    try std.testing.expectEqual(@as(usize, 1024), cuda.grouped.max_experts);
    for ([_]usize{ 1, 1024, 2048 }) |rows| {
        l.experts = cuda.grouped.max_experts;
        _ = try P.scratch(4096, l, rows, 8);
        l.experts = cuda.grouped.max_experts + 1;
        try std.testing.expectError(error.Exl3Shape, P.bytes(l, rows, 8));
        try std.testing.expectError(error.Exl3Shape, P.scratch(4096, l, rows, 8));
    }
}

fn reply(drafts: bool, neighbors: usize, seed: ?u64) ![32]u32 {
    const a = std.testing.allocator;
    var model: glm.engine.Engine = undefined;
    model.mtp = true;
    var adapter: glm.lanes.Lanes = .{ .x = .{ .e = &model, .link = undefined } };
    var cfg = try lanes.Config.init(a, adapter.facts(), glm.lanes.max_rows, glm.engine.max_drafts);
    defer cfg.deinit(a);
    cfg.timed = false;
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var engine = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var streams: [8]lanes.Stream = undefined;
    var made: usize = 0;
    defer for (streams[0..made]) |*s| s.deinit(a);
    for (streams[0 .. neighbors + 1], 0..) |*s, i| {
        s.* = try lanes.Stream.init(a, .{ .id = "GLM EXL3", .prompt = &.{ 3, 1, 4, 1, 5, 9, 2, 6 }, .max_new = 32, .drafts = drafts, .sampling = if (seed) |v| .{ .seed = v + i, .temperature = 0.8 } else null, .loop_guard = false });
        made += 1;
        try engine.addStream(s);
    }
    while (engine.activeCount() > 0) try engine.step();
    var out: [32]u32 = undefined;
    @memcpy(&out, streams[0].emitted());
    if (drafts) try std.testing.expect(streams[0].drafted > 0);
    return out;
}

test "exl3 prompt: GLM admission facts through shared lanes keep drafted plain and concurrent solo identities" {
    for ([_]?u64{ null, 17, 91 }) |seed| {
        const plain = try reply(false, 0, seed);
        for ([_]bool{ false, true }) |drafts| for ([_]usize{ 0, 1, 3, 7 }) |others| try std.testing.expectEqual(plain, try reply(drafts, others, seed));
    }
}

test "exl3 prompt: each projection group launches the kernel of its own verified width, with the same arguments" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Capture.launch;
    d.api.cuLaunchKernelEx = glm.pdl.forwardEx(Capture.launch);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    var k: ex.Experts = .{ .mod = undefined, .group = function(&d, 1), .rot_in = function(&d, 2), .grouped = @splat(function(&d, 3)), .gateup = function(&d, 4), .down_combine = function(&d, 5) };
    k.prompt = .{ .rotate = function(&d, 11), .gateup = function(&d, 12), .down = function(&d, 13), .gateup_k6 = function(&d, 14), .down_k6 = function(&d, 15), .gateup_m = @splat(function(&d, 16)), .down_m = @splat(function(&d, 17)) };
    const router: cuda.grouped.Router = .{ .plan_small = function(&d, 20), .plan_rank = function(&d, 21), .plan_offsets = function(&d, 22), .plan_scatter = function(&d, 23), .plan_rows = function(&d, 24), .plan_rank_rows = function(&d, 25), .plan_scatter_rows = function(&d, 26) };
    const plan: cuda.grouped.Plan = .{ .items = 10000, .members = 20000, .counts = 30000, .rank = 40000, .hist = 50000 };
    var l: ex.Layer = .{ .gate = 100, .up = 200, .down = 300, .gate_k2 = 400, .up_k2 = 400, .down_k2 = 400, .suh_g = 500, .suh_u = 600, .svh_g = 700, .svh_u = 800, .suh_d = 900, .svh_d = 1000, .dims = 512, .width = 256, .experts = 9, .codebook = .mcg, .limit = 10, .shared_input = true };
    var want: [2]Capture.Call = undefined; // the 4-bit gate/up and down launches
    for ([_][3]u32{ .{ 8, 0, 0 }, .{ 0, 6, 8 }, .{ 0, 6, 6 }, .{ 0, 8, 6 }, .{ 6, 0, 0 }, .{ 8, 8, 8 }, .{ 6, 6, 0 } }) |w| {
        l.uniform_k2 = w[0];
        l.uniform_k2_gu = w[1];
        l.uniform_k2_d = w[2];
        const sc = try ex.prompt.scratch(0x1000, l, 40, 8);
        Capture.reset();
        try k.prompt.run(&k, router, s, l, 0x200000000, 520, 0x300000000, 40, sc, plan, 0x400000000, 9);
        const gu: usize = if ((if (w[1] != 0) w[1] else w[0]) == 6) 14 else 12;
        const dn: usize = if ((if (w[2] != 0) w[2] else w[0]) == 6) 15 else 13;
        try std.testing.expectEqual(@as(usize, 1), Capture.by(gu).len);
        try std.testing.expectEqual(@as(usize, 1), Capture.by(dn).len);
        try std.testing.expectEqual(@as(usize, 1), Capture.by(11).len);
        for ([_]usize{ 12, 13, 14, 15 }) |id| if (id != gu and id != dn) try std.testing.expectEqual(@as(usize, 0), Capture.by(id).len);
        const got = [2]Capture.Call{ Capture.by(gu)[0], Capture.by(dn)[0] };
        if (w[0] == 8 and w[1] == 0) want = got;
        for (got, want) |g, x| {
            try std.testing.expectEqual(x.grid, g.grid);
            try std.testing.expectEqual(x.block, g.block);
            try std.testing.expectEqual(x.args, g.args);
        }
    }
    l.uniform_k2 = 8;
    l.uniform_k2_gu = 6; // disagrees with every projection's 8: not verified, so no prompt launch
    l.uniform_k2_d = 0;
    try std.testing.expect(!ex.prompt.eligible(l));
    try std.testing.expectError(error.Exl3Shape, ex.prompt.scratch(0x1000, l, 40, 8));
}

test "exl3 prompt: mixed widths launch each width's kernel the layer has, the 4-bit arguments then the width table" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Capture.launch;
    d.api.cuLaunchKernelEx = glm.pdl.forwardEx(Capture.launch);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    var k: ex.Experts = .{ .mod = undefined, .group = function(&d, 1), .rot_in = function(&d, 2), .grouped = @splat(function(&d, 3)), .gateup = function(&d, 4), .down_combine = function(&d, 5) };
    k.prompt = .{ .rotate = function(&d, 11), .gateup = function(&d, 12), .down = function(&d, 13), .gateup_k6 = function(&d, 14), .down_k6 = function(&d, 15), .gateup_m = .{ function(&d, 16), function(&d, 17), function(&d, 18) }, .down_m = .{ function(&d, 19), function(&d, 27), function(&d, 28) } };
    const router: cuda.grouped.Router = .{ .plan_small = function(&d, 20), .plan_rank = function(&d, 21), .plan_offsets = function(&d, 22), .plan_scatter = function(&d, 23), .plan_rows = function(&d, 24), .plan_rank_rows = function(&d, 25), .plan_scatter_rows = function(&d, 26) };
    const plan: cuda.grouped.Plan = .{ .items = 10000, .members = 20000, .counts = 30000, .rank = 40000, .hist = 50000 };
    var l: ex.Layer = .{ .gate = 100, .up = 200, .down = 300, .gate_k2 = 400, .up_k2 = 400, .down_k2 = 450, .suh_g = 500, .suh_u = 600, .svh_g = 700, .svh_u = 800, .suh_d = 900, .svh_d = 1000, .dims = 512, .width = 256, .experts = 9, .codebook = .mcg, .limit = 10, .shared_input = true, .uniform_k2 = 8 };
    const sc = try ex.prompt.scratch(0x1000, l, 40, 8);
    Capture.reset();
    try k.prompt.run(&k, router, s, l, 0x200000000, 520, 0x300000000, 40, sc, plan, 0x400000000, 9);
    const want = [2]Capture.Call{ Capture.by(12)[0], Capture.by(13)[0] };
    l.uniform_k2 = 0;
    l.mixed_gu = 1 << 4 | 1 << 8;
    l.mixed_d = 1 << 6;
    Capture.reset();
    try k.prompt.run(&k, router, s, l, 0x200000000, 520, 0x300000000, 40, sc, plan, 0x400000000, 9);
    for ([_]usize{ 12, 13, 14, 15, 17, 19, 28 }) |id| try std.testing.expectEqual(@as(usize, 0), Capture.by(id).len);
    for ([_]usize{ 16, 18, 27 }, [_]usize{ 0, 0, 1 }, [_]u64{ 400, 400, 450 }) |id, x, table| {
        const got = Capture.by(id);
        try std.testing.expectEqual(@as(usize, 1), got.len);
        const n: usize = if (x == 0) 17 else 10;
        try std.testing.expectEqual(want[x].grid, got[0].grid);
        try std.testing.expectEqualSlices(u64, want[x].args[0..n], got[0].args[0..n]);
        try std.testing.expectEqual(table, got[0].args[n]);
    }
}

test "exl3 prompt: mul1 4-bit dispatches mul1 prompt kernels and rot_in_fused when dims and stride align" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Capture.launch;
    d.api.cuLaunchKernelEx = glm.pdl.forwardEx(Capture.launch);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    var k: ex.Experts = .{ .mod = undefined, .group = function(&d, 1), .rot_in = function(&d, 2), .grouped = @splat(function(&d, 3)), .gateup = function(&d, 4), .down_combine = function(&d, 5) };
    k.prompt = .{ .rotate = function(&d, 11), .rot_in_fused = function(&d, 29), .gateup = function(&d, 12), .down = function(&d, 13), .gateup_mul1 = function(&d, 30), .down_mul1 = function(&d, 31), .gateup_k6 = function(&d, 14), .down_k6 = function(&d, 15), .gateup_m = .{ function(&d, 16), function(&d, 17), function(&d, 18) }, .down_m = .{ function(&d, 19), function(&d, 27), function(&d, 28) } };
    const router: cuda.grouped.Router = .{ .plan_small = function(&d, 20), .plan_rank = function(&d, 21), .plan_offsets = function(&d, 22), .plan_scatter = function(&d, 23), .plan_rows = function(&d, 24), .plan_rank_rows = function(&d, 25), .plan_scatter_rows = function(&d, 26) };
    const plan: cuda.grouped.Plan = .{ .items = 10000, .members = 20000, .counts = 30000, .rank = 40000, .hist = 50000 };
    var l: ex.Layer = .{ .gate = 100, .up = 200, .down = 300, .gate_k2 = 400, .up_k2 = 400, .down_k2 = 450, .suh_g = 500, .suh_u = 600, .svh_g = 700, .svh_u = 800, .suh_d = 900, .svh_d = 1000, .dims = 1024, .width = 256, .experts = 9, .codebook = .mul1, .act_mode = 1, .uniform_k2 = 8 };
    const sc = try ex.prompt.scratch(0x1000, l, 40, 8);
    Capture.reset();
    try k.prompt.run(&k, router, s, l, 0x200000000, 1024, 0x300000000, 40, sc, plan, 0x400000000, 9);
    try std.testing.expectEqual(@as(usize, 1), Capture.by(29).len);
    try std.testing.expectEqual(@as(usize, 0), Capture.by(2).len);
    try std.testing.expectEqual(@as(usize, 0), Capture.by(11).len);
    try std.testing.expectEqual([3]u32{ 320, 1, 1 }, Capture.by(29)[0].grid);
    try std.testing.expectEqual(@as(u32, 256), Capture.by(29)[0].block);
    try std.testing.expectEqual(@as(usize, 1), Capture.by(30).len);
    try std.testing.expectEqual(@as(usize, 1), Capture.by(31).len);
    try std.testing.expectEqual(@as(usize, 0), Capture.by(12).len);
    try std.testing.expectEqual(@as(usize, 0), Capture.by(13).len);
    try std.testing.expectEqual(@as(u32, 2), Capture.by(30)[0].grid[0]);
    try std.testing.expectEqual(@as(u32, @intCast(cuda.grouped.maxItems(320, 10, ex.prompt.mul1_tile))), Capture.by(30)[0].grid[1]);
    try std.testing.expectEqual(@as(u32, @intCast(cuda.grouped.maxItems(320, 10, ex.prompt.mul1_tile))), Capture.by(31)[0].grid[1]);
    try std.testing.expectEqual(@as(u32, 4), Capture.by(31)[0].grid[0]);
    try std.testing.expectEqual(@as(u64, 1), Capture.by(30)[0].args[13]);
    // Unaligned stride falls back to rot_in while keeping mul1 prompt GEMMs.
    Capture.reset();
    try k.prompt.run(&k, router, s, l, 0x200000000, 1026, 0x300000000, 40, sc, plan, 0x400000000, 9);
    try std.testing.expectEqual(@as(usize, 0), Capture.by(29).len);
    try std.testing.expectEqual(@as(usize, 1), Capture.by(2).len);
    try std.testing.expectEqual([3]u32{ 320, 8, 2 }, Capture.by(2)[0].grid);
    try std.testing.expectEqual(@as(usize, 1), Capture.by(30).len);
    try std.testing.expectEqual(@as(usize, 1), Capture.by(31).len);
    // Shared input takes tf_exl3_prompt_rotate once per row with xdiv == slots.
    l.shared_input = true;
    const sc_sh = try ex.prompt.scratch(0x1000, l, 40, 8);
    Capture.reset();
    try k.prompt.run(&k, router, s, l, 0x200000000, 1024, 0x300000000, 40, sc_sh, plan, 0x400000000, 9);
    try std.testing.expectEqual(@as(usize, 1), Capture.by(11).len);
    try std.testing.expectEqual(@as(usize, 0), Capture.by(29).len);
    try std.testing.expectEqual(@as(u64, 8), Capture.by(30)[0].args[13]);
}

test "exl3 experts: narrow k8 decode tiles require >= 96 SMs and stay off on 48-SM GPUs" {
    var d: cuda.Driver = undefined;
    d.api.cuLaunchKernel = Capture.launch;
    d.api.cuLaunchKernelEx = glm.pdl.forwardEx(Capture.launch);
    const s: cuda.Stream = .{ .d = &d, .handle = null };
    var k: ex.Experts = .{ .mod = undefined, .group = function(&d, 1), .rot_in = function(&d, 2), .grouped = @splat(function(&d, 3)), .gateup = function(&d, 4), .down_combine = function(&d, 5), .k8_nt4 = function(&d, 32), .k8_nt2 = function(&d, 33), .sm_count = 48 };
    const router: cuda.grouped.Router = .{ .plan_small = function(&d, 20), .plan_rank = function(&d, 21), .plan_offsets = function(&d, 22), .plan_scatter = function(&d, 23), .plan_rows = function(&d, 24), .plan_rank_rows = function(&d, 25), .plan_scatter_rows = function(&d, 26) };
    const plan: cuda.grouped.Plan = .{ .items = 10000, .members = 20000, .counts = 30000, .rank = 40000, .hist = 50000 };
    var l: ex.Layer = .{ .gate = 100, .up = 200, .down = 300, .gate_k2 = 400, .up_k2 = 400, .down_k2 = 450, .suh_g = 500, .suh_u = 600, .svh_g = 700, .svh_u = 800, .suh_d = 900, .svh_d = 1000, .dims = 2048, .width = 512, .experts = 256, .codebook = .mul1, .act_mode = 1, .uniform_k2 = 8 };
    const sc = try ex.fusedScratch(0x10000, l, 4, 8);
    // 48-SM GPU (e.g. GB10) stays on 128-col grouped_2.
    Capture.reset();
    try k.runWith(s, l, 0x200000000, 2048, .bf16, 0x300000000, 0, 1, 0, sc, 0x400000000, .{ .router = &router, .plan = plan, .tile = 16 });
    try std.testing.expectEqual(@as(usize, 2), Capture.by(3).len);
    try std.testing.expectEqual(@as(usize, 0), Capture.by(32).len);
    try std.testing.expectEqual(@as(usize, 0), Capture.by(33).len);
    // >= 96-SM GPU dispatches nt4 for gate/up and nt2 for down at rows <= 2, nt4 for down at rows > 2.
    k.sm_count = 170;
    Capture.reset();
    try k.runWith(s, l, 0x200000000, 2048, .bf16, 0x300000000, 0, 1, 0, sc, 0x400000000, .{ .router = &router, .plan = plan, .tile = 16 });
    try std.testing.expectEqual(@as(usize, 0), Capture.by(3).len);
    try std.testing.expectEqual(@as(usize, 1), Capture.by(32).len);
    try std.testing.expectEqual(@as(usize, 1), Capture.by(33).len);
    try std.testing.expectEqual(@as(u32, 512 / 64), Capture.by(32)[0].grid[1]);
    try std.testing.expectEqual(@as(u32, 2048 / 32), Capture.by(33)[0].grid[1]);
    Capture.reset();
    try k.runWith(s, l, 0x200000000, 2048, .bf16, 0x300000000, 0, 4, 0, sc, 0x400000000, .{ .router = &router, .plan = plan, .tile = 16 });
    try std.testing.expectEqual(@as(usize, 2), Capture.by(32).len);
    try std.testing.expectEqual(@as(usize, 0), Capture.by(33).len);
    // Shared input skips z=1 rotation and passes sc.xg to both gate and up inputs.
    l.shared_input = true;
    Capture.reset();
    try k.runWith(s, l, 0x200000000, 2048, .bf16, 0x300000000, 0, 1, 0, sc, 0x400000000, .{ .router = &router, .plan = plan, .tile = 16 });
    try std.testing.expectEqual(@as(u32, 1), Capture.by(2)[0].grid[2]);
    try std.testing.expectEqual(sc.xg, Capture.by(32)[0].args[0]);
    try std.testing.expectEqual(sc.xg, Capture.by(32)[0].args[1]);
}
