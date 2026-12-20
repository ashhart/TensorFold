//! Flash Next FP8 expert 64-row switch: dispatch parity, host decode-vs-prompt bit equality, and planted fault.
const std = @import("std");
const cuda = @import("cuda");
const shape = @import("cuda_shape.zig");
const moe_fn = @import("cuda_moe_native.zig").NS(shape.flashnext);
const moe_q4 = @import("cuda_moe_native.zig").NS(shape.qwen4_moe);
const KernelsFn = @import("cuda_batch_kernels.zig").NS(shape.flashnext).Kernels;
const KernelsQ4 = @import("cuda_batch_kernels.zig").NS(shape.qwen4_moe).Kernels;

const route_small_id = 1;
const route_wm_id = 2;
const route_rank_id = 3;
const route_off_id = 4;
const route_scat_id = 5;

const Call = struct { id: usize, grid: u32, block: u32, args: [14]u64 };

const Rec = struct {
    var calls: [8]Call = undefined;
    var n: usize = 0;

    fn launch(f: cuda.abi.Function, gx: c_uint, _: c_uint, _: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
        const id = @intFromPtr(f.?);
        var args: [14]u64 = @splat(0);
        if (id == route_small_id or id == route_wm_id) {
            for (0..7) |i| args[i] = switch (i) {
                0, 5, 6 => @as(*const u64, @ptrCast(@alignCast(params.?[i].?))).*,
                else => @as(*const u32, @ptrCast(@alignCast(params.?[i].?))).*,
            };
        } else if (id == route_off_id) {
            for (0..6) |i| args[i] = switch (i) {
                0, 1, 2 => @as(*const u32, @ptrCast(@alignCast(params.?[i].?))).*,
                else => @as(*const u64, @ptrCast(@alignCast(params.?[i].?))).*,
            };
        } else if (id == route_rank_id or id == route_scat_id) {
            for (0..5) |i| args[i] = switch (i) {
                1, 2 => @as(*const u32, @ptrCast(@alignCast(params.?[i].?))).*,
                else => @as(*const u64, @ptrCast(@alignCast(params.?[i].?))).*,
            };
        } else {
            for (0..14) |i| args[i] = switch (i) {
                0, 3, 4, 7, 8, 9, 10 => @as(*const u64, @ptrCast(@alignCast(params.?[i].?))).*,
                else => @as(*const u32, @ptrCast(@alignCast(params.?[i].?))).*,
            };
        }
        calls[n] = .{ .id = id, .grid = gx, .block = bx, .args = args };
        n += 1;
        return 0;
    }

    fn initRouter(d: *const cuda.Driver) cuda.grouped.Router {
        var r: cuda.grouped.Router = undefined;
        r.plan_small = .{ .d = d, .handle = @ptrFromInt(route_small_id) };
        r.plan_wm = .{ .d = d, .handle = @ptrFromInt(route_wm_id) };
        r.plan_rank = .{ .d = d, .handle = @ptrFromInt(route_rank_id) };
        r.plan_offsets = .{ .d = d, .handle = @ptrFromInt(route_off_id) };
        r.plan_scatter = .{ .d = d, .handle = @ptrFromInt(route_scat_id) };
        return r;
    }

    fn initFp8(d: *const cuda.Driver) cuda.experts.Fp8Experts {
        var fp8: cuda.experts.Fp8Experts = undefined;
        for (&fp8.fns, 0..) |*set, i| {
            for (set, 0..) |*f, j| f.* = .{ .d = d, .handle = @ptrFromInt(10 + i * 3 + j) };
        }
        fp8.resident = @splat(@splat(std.math.maxInt(usize)));
        return fp8;
    }
};

test "Flash Next FP8 switch: 64-row decode vs prompt launch, tile, grid, and ABI parity" {
    const t = std.testing;
    var driver: cuda.Driver = undefined;
    driver.api.cuLaunchKernel = Rec.launch;
    const stream: cuda.Stream = .{ .d = &driver, .handle = null };
    const plan: cuda.grouped.Plan = .{ .items = 60, .counts = 70, .members = 80, .rank = 90, .hist = 100 };

    // Flash Next shape (512 experts, 11 slots): n=63 selects decode tile 16; n=64 selects prompt tile 64.
    var kf: KernelsFn = undefined;
    kf.forms = .{};
    kf.router = Rec.initRouter(&driver);
    kf.fp8 = Rec.initFp8(&driver);
    const layer_fn: cuda.experts.Layer = .{ .format = .fp8g, .up = 20, .down = 30, .up_scale = 40, .down_scale = 50, .width = 640, .dims = 2560, .experts = 512, .limit = 3 };

    Rec.n = 0;
    try moe_fn.fp8(&kf, stream, 10, 110, layer_fn, plan, 63 * 11, 63, 120, 130, 11, 1);
    try t.expectEqual(@as(usize, 3), Rec.n);
    try t.expectEqual(@as(usize, route_wm_id), Rec.calls[0].id);
    try t.expectEqual(@as(u32, 16), Rec.calls[0].args[3]);
    try t.expectEqual(@as(usize, 10), Rec.calls[1].id);
    try t.expectEqual(@as(usize, 11), Rec.calls[2].id);
    const dec_up = Rec.calls[1].args;
    const dec_down = Rec.calls[2].args;

    Rec.n = 0;
    try moe_fn.fp8(&kf, stream, 10, 110, layer_fn, plan, 64 * 11, 64, 120, 130, 11, 1);
    try t.expectEqual(@as(usize, 3), Rec.n);
    try t.expectEqual(@as(usize, route_wm_id), Rec.calls[0].id);
    try t.expectEqual(@as(u32, 64), Rec.calls[0].args[3]);
    try t.expectEqual(@as(usize, 13), Rec.calls[1].id);
    try t.expectEqual(@as(usize, 14), Rec.calls[2].id);
    try t.expectEqualSlices(u64, &dec_up, &Rec.calls[1].args);
    try t.expectEqualSlices(u64, &dec_down, &Rec.calls[2].args);
    const items64 = cuda.grouped.maxItems(64 * 11, 513, 64);
    try t.expectEqual(@as(u32, @intCast(items64 * (20 / 2))), Rec.calls[1].grid);
    try t.expectEqual(@as(u32, @intCast(items64 * (80 / 4))), Rec.calls[2].grid);

    // Non-fp8g layer is refused before any kernel launch.
    var bad_layer = layer_fn;
    bad_layer.format = .nvfp4;
    Rec.n = 0;
    try t.expectError(error.UnsupportedQuantization, moe_fn.fp8(&kf, stream, 10, 110, bad_layer, plan, 64 * 11, 64, 120, 130, 11, 1));
    try t.expectEqual(@as(usize, 0), Rec.n);

    // Qwen4 MoE shape (256 experts, 9 slots): fact_rows=128 keeps FP8 prompt tile at 64, maxInt disables prompt.
    var kq: KernelsQ4 = undefined;
    kq.forms = .{ .fact_rows = 128 };
    kq.router = Rec.initRouter(&driver);
    kq.fp8 = Rec.initFp8(&driver);
    const layer_q4: cuda.experts.Layer = .{ .format = .fp8g, .up = 20, .down = 30, .up_scale = 40, .down_scale = 50, .width = 512, .dims = 2048, .experts = 256, .limit = 0 };

    Rec.n = 0;
    try moe_q4.fp8(&kq, stream, 10, 110, layer_q4, plan, 64 * 9, 64, 120, 130, 9, 1);
    try t.expectEqual(@as(u32, 64), Rec.calls[0].args[3]);
    try t.expectEqual(@as(usize, 13), Rec.calls[1].id);
    try t.expectEqual(@as(usize, 14), Rec.calls[2].id);

    kq.forms.fact_rows = std.math.maxInt(usize);
    Rec.n = 0;
    try moe_q4.fp8(&kq, stream, 10, 110, layer_q4, plan, 128 * 9, 128, 120, 130, 9, 2);
    try t.expectEqual(@as(usize, 5), Rec.n);
    try t.expectEqual(@as(usize, route_off_id), Rec.calls[1].id);
    try t.expectEqual(@as(u32, 16), Rec.calls[1].args[2]);
    try t.expectEqual(@as(usize, 10), Rec.calls[3].id);
    try t.expectEqual(@as(usize, 11), Rec.calls[4].id);
}

fn bf16Bits(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @intCast((u +% (0x7FFF + lsb)) >> 16);
}

fn bf16Val(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn e4m3ToBf16Val(code: u8) f32 {
    const sign: f32 = if ((code & 0x80) != 0) -1.0 else 1.0;
    const exp: i32 = @intCast((code >> 3) & 0xF);
    const mant: f32 = @floatFromInt(code & 0x7);
    const mag: f32 = if (exp == 0) std.math.ldexp(mant, -9) else std.math.ldexp(8.0 + mant, exp - 10);
    return bf16Val(bf16Bits(sign * mag));
}

fn swigluRef(g: f32, u: f32, limit: f32) f32 {
    var gv = bf16Val(bf16Bits(g));
    var uv = bf16Val(bf16Bits(u));
    if (limit > 0) {
        gv = @min(gv, limit);
        uv = @min(@max(uv, -limit), limit);
    }
    const sig = bf16Val(bf16Bits(gv / (1.0 + @exp(-gv))));
    return sig * uv;
}

const Item = struct { expert: usize, first: usize, count: usize };

fn buildItems(a: std.mem.Allocator, picks: []const usize, experts: usize, tile: usize) !struct { items: []Item, members: []usize } {
    var items: std.ArrayList(Item) = .empty;
    errdefer items.deinit(a);
    var members: std.ArrayList(usize) = .empty;
    errdefer members.deinit(a);
    for (0..experts) |e| {
        const start = members.items.len;
        for (picks, 0..) |p, idx| if (p == e) try members.append(a, idx);
        const total = members.items.len - start;
        var off: usize = 0;
        while (off < total) : (off += tile) {
            try items.append(a, .{ .expert = e, .first = start + off, .count = @min(tile, total - off) });
        }
    }
    return .{ .items = try items.toOwnedSlice(a), .members = try members.toOwnedSlice(a) };
}

fn runFp8HostModel(
    x: []const u16,
    x_stride: usize,
    slots: usize,
    w_gate: []const u8,
    w_up: []const u8,
    s_gate: []const f32,
    s_up: []const f32,
    w_down: []const u8,
    s_down: []const f32,
    items: []const Item,
    members: []const usize,
    width: usize,
    dims: usize,
    skip: usize,
    limit: f32,
    prompt_mode: bool,
    plant_prescale_fault: bool,
    act_out: []u16,
    y_out: []f32,
) void {
    const kg_up = dims / 32;
    const sg_up = kg_up / 4;
    const kg_dn = width / 32;
    const sg_dn = kg_dn / 4;
    const chunk_rows: usize = if (prompt_mode) 64 else 16;

    // Gate + Up SwiGLU pass mirroring fp8_expert_kernel (16) and fp8_expert_prompt_kernel (64).
    for (items) |it| {
        if (it.expert == skip) continue;
        var r0: usize = 0;
        while (r0 < it.count) : (r0 += chunk_rows) {
            const take = @min(chunk_rows, it.count - r0);
            for (0..take) |rr| {
                const pr = members[it.first + r0 + rr];
                const xr = if (slots != 0) pr / slots else pr;
                for (0..width) |col| {
                    var acc_g: f32 = 0;
                    var acc_u: f32 = 0;
                    var part_g: f32 = 0;
                    var part_u: f32 = 0;
                    const w_off = (it.expert * width + col) * dims;
                    const s_off = (it.expert * (width / 128) + (col / 128)) * sg_up;
                    for (0..kg_up) |g| {
                        if (g % 4 == 0) {
                            part_g = 0;
                            part_u = 0;
                        }
                        const sc_g = s_gate[s_off + g / 4];
                        const sc_u = s_up[s_off + g / 4];
                        for (0..32) |t| {
                            const k = g * 32 + t;
                            const xv = bf16Val(x[xr * x_stride + k]);
                            const wg = e4m3ToBf16Val(w_gate[w_off + k]);
                            const wu = e4m3ToBf16Val(w_up[w_off + k]);
                            if (plant_prescale_fault and prompt_mode) {
                                acc_g = @mulAdd(f32, xv, wg * sc_g, acc_g);
                                acc_u = @mulAdd(f32, xv, wu * sc_u, acc_u);
                            } else {
                                part_g += xv * wg;
                                part_u += xv * wu;
                            }
                        }
                        if (!plant_prescale_fault or !prompt_mode) {
                            if (g % 4 == 3) {
                                acc_g = @mulAdd(f32, part_g, sc_g, acc_g);
                                acc_u = @mulAdd(f32, part_u, sc_u, acc_u);
                            }
                        }
                    }
                    act_out[pr * width + col] = bf16Bits(swigluRef(acc_g, acc_u, limit));
                }
            }
        }
    }

    // Down projection (f32 output) across identical tile partitioning.
    for (items) |it| {
        if (it.expert == skip) continue;
        var r0: usize = 0;
        while (r0 < it.count) : (r0 += chunk_rows) {
            const take = @min(chunk_rows, it.count - r0);
            for (0..take) |rr| {
                const pr = members[it.first + r0 + rr];
                for (0..dims) |col| {
                    var acc: f32 = 0;
                    var part: f32 = 0;
                    const w_off = (it.expert * dims + col) * width;
                    const s_off = (it.expert * (dims / 128) + (col / 128)) * sg_dn;
                    for (0..kg_dn) |g| {
                        if (g % 4 == 0) part = 0;
                        const sc = s_down[s_off + g / 4];
                        for (0..32) |t| {
                            const k = g * 32 + t;
                            const av = bf16Val(act_out[pr * width + k]);
                            const wd = e4m3ToBf16Val(w_down[w_off + k]);
                            if (plant_prescale_fault and prompt_mode) {
                                acc = @mulAdd(f32, av, wd * sc, acc);
                            } else {
                                part += av * wd;
                            }
                        }
                        if (!plant_prescale_fault or !prompt_mode) {
                            if (g % 4 == 3) acc = @mulAdd(f32, part, sc, acc);
                        }
                    }
                    y_out[pr * dims + col] = acc;
                }
            }
        }
    }
}

test "Flash Next FP8 switch: decode 16-pair vs prompt 64-pair host emulation matches bit-for-bit across boundary" {
    const a = std.testing.allocator;
    const dims: usize = 256;
    const width: usize = 128;
    const experts: usize = 3;
    const skip: usize = 2;
    const slots: usize = 2;

    var prng = std.Random.DefaultPrng.init(688403);
    const rnd = prng.random();

    const w_gate = try a.alloc(u8, experts * width * dims);
    defer a.free(w_gate);
    const w_up = try a.alloc(u8, experts * width * dims);
    defer a.free(w_up);
    const w_down = try a.alloc(u8, experts * dims * width);
    defer a.free(w_down);
    for ([_][]u8{ w_gate, w_up, w_down }) |buf| {
        for (buf) |*b| {
            var code = rnd.int(u8);
            if ((code & 0x7F) == 0x7F) code &= 0xFE;
            b.* = code;
        }
    }

    const s_gate = try a.alloc(f32, experts * (width / 128) * (dims / 128));
    defer a.free(s_gate);
    const s_up = try a.alloc(f32, experts * (width / 128) * (dims / 128));
    defer a.free(s_up);
    const s_down = try a.alloc(f32, experts * (dims / 128) * (width / 128));
    defer a.free(s_down);
    for ([_][]f32{ s_gate, s_up, s_down }) |buf| {
        for (buf) |*s| s.* = 0.05 + rnd.float(f32) * 0.45;
    }

    // Exercise below, on, and above the 64-row switch boundary (including partial 16/64 trailing chunks).
    for ([_]usize{ 1, 15, 16, 17, 63, 64, 65 }) |rows| {
        const pairs = rows * slots;
        const x = try a.alloc(u16, rows * dims);
        defer a.free(x);
        for (x) |*v| v.* = bf16Bits((rnd.float(f32) - 0.5) * 3.0);

        const picks = try a.alloc(usize, pairs);
        defer a.free(picks);
        for (picks, 0..) |*p, idx| p.* = if (idx % slots == slots - 1) skip else idx % skip;

        const plan16 = try buildItems(a, picks, experts, 16);
        defer a.free(plan16.items);
        defer a.free(plan16.members);
        const plan64 = try buildItems(a, picks, experts, 64);
        defer a.free(plan64.items);
        defer a.free(plan64.members);

        const act16 = try a.alloc(u16, pairs * width);
        defer a.free(act16);
        const act64 = try a.alloc(u16, pairs * width);
        defer a.free(act64);
        const y16 = try a.alloc(f32, pairs * dims);
        defer a.free(y16);
        const y64 = try a.alloc(f32, pairs * dims);
        defer a.free(y64);
        @memset(act16, 0);
        @memset(act64, 0);
        @memset(y16, 0);
        @memset(y64, 0);

        runFp8HostModel(x, dims, slots, w_gate, w_up, s_gate, s_up, w_down, s_down, plan16.items, plan16.members, width, dims, skip, 7.0, false, false, act16, y16);
        runFp8HostModel(x, dims, slots, w_gate, w_up, s_gate, s_up, w_down, s_down, plan64.items, plan64.members, width, dims, skip, 7.0, true, false, act64, y64);

        try std.testing.expectEqualSlices(u16, act16, act64);
        for (y16, y64) |va, vb| try std.testing.expectEqual(@as(u32, @bitCast(va)), @as(u32, @bitCast(vb)));

        // Planted control at the 64-row boundary: changing prompt scale order must diverge.
        if (rows == 64) {
            const act_bad = try a.alloc(u16, pairs * width);
            defer a.free(act_bad);
            const y_bad = try a.alloc(f32, pairs * dims);
            defer a.free(y_bad);
            @memset(act_bad, 0);
            @memset(y_bad, 0);
            runFp8HostModel(x, dims, slots, w_gate, w_up, s_gate, s_up, w_down, s_down, plan64.items, plan64.members, width, dims, skip, 7.0, true, true, act_bad, y_bad);
            var diffs: usize = 0;
            for (y16, y_bad) |va, vb| if (@as(u32, @bitCast(va)) != @as(u32, @bitCast(vb))) {
                diffs += 1;
            };
            try std.testing.expect(diffs > 0);
        }
    }
}

test "Flash Next FP8 switch: fp8_experts.cu's shared parts confirm the scale block and fmaf order" {
    try std.testing.expectEqual(@as(usize, 64), cuda.experts.promptTile(.fp8g));
    const a = std.testing.allocator;
    const unit = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/kernels/cuda/fp8_experts.cu", a, .limited(64 * 1024));
    defer a.free(unit);
    try std.testing.expect(std.mem.indexOf(u8, unit, "#include \"fp8_experts_parts.cuh\"") != null);
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/kernels/cuda/fp8_experts_parts.cuh", a, .limited(64 * 1024));
    defer a.free(src);
    try std.testing.expect(std.mem.indexOf(u8, src, "static_assert(RW * RT * 16 == 64, \"a prompt item holds 64 pairs\");") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "acc[0] = fmaf(part[0], sa, acc[0]);") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "acc[3] = fmaf(part[3], sb, acc[3]);") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "block_fma(acc[m][0][j], part[m][j], sa, sb);") != null);
    try std.testing.expect(std.mem.indexOf(u8, src, "block_fma(acc[m][r][j], part[m][r][j], sa, sb);") != null);
}
