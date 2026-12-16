//! Live Metal: every form of the indexed NVFP4 experts against main's weight-only projection, bit for bit.
const std = @import("std");
const mtl = @import("metal");
const experts = @import("../../src/families/qwen4/metal_nvfp4_experts.zig");
const Kernels = experts.Kernels(mtl);

/// weight_only.h's TfWeightOnly.
const WoParams = extern struct { rows: i32, n: i32, k: i32, format: i32, group: i32, scale_kind: i32, reserved0: i32 = 0, reserved1: i32 = 0, global_scale: f32 };

const Case = struct { n: usize, k: usize, repeat: usize, map: bool, pool: usize, ids: usize, rows: []const usize, nonfinite: bool = false };
const cases = [_]Case{
    // Qwen4-35B-A3B's routed gate/up (n 512, k 2048) and down (n 2048, k 512), eight experts a token.
    .{ .n = 512, .k = 2048, .repeat = 8, .map = false, .pool = 16, .ids = 16, .rows = &.{ 1, 2, 4, 16 } },
    .{ .n = 512, .k = 2048, .repeat = 8, .map = true, .pool = 24, .ids = 256, .rows = &.{ 1, 2, 4, 16 } },
    .{ .n = 2048, .k = 512, .repeat = 1, .map = true, .pool = 24, .ids = 256, .rows = &.{ 8, 16, 32, 128 } },
    // Ragged columns at every tile edge of the 4- and 16-column forms.
    .{ .n = 37, .k = 128, .repeat = 1, .map = true, .pool = 5, .ids = 9, .rows = &.{ 1, 3, 11, 64 } },
    .{ .n = 18, .k = 64, .repeat = 2, .map = true, .pool = 3, .ids = 4, .rows = &.{ 2, 9 } },
    // NaN scales, an infinite input and an fp8 NaN code: the forms must keep main's NaN bits too.
    .{ .n = 64, .k = 256, .repeat = 1, .map = true, .pool = 4, .ids = 6, .rows = &.{ 4, 12 }, .nonfinite = true },
};

fn bf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn loadWeightOnly(a: std.mem.Allocator, device: mtl.Device) !mtl.Pipeline {
    const src = try std.mem.replaceOwned(u8, a, @embedFile("../../kernels/metal/core/weight_only.metal"), "// TF_WEIGHT_ONLY_HEADER", @embedFile("../../kernels/metal/core/weight_only.h"));
    defer a.free(src);
    const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
    defer lib.deinit();
    return mtl.Pipeline.init(device, lib, "tf_weight_only_projection", false);
}

const Rig = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    wo: mtl.Pipeline,

    fn buffer(r: Rig, bytes: usize) !mtl.Buffer {
        return r.device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared);
    }

    /// Outputs of `which` that differ from per-slot weight-only launches on the same pool, over every case.
    fn mismatches(r: Rig, k: *const Kernels, which: ?experts.Form, seed: u64) !usize {
        return (try r.compare(k, which, seed)).differing;
    }

    const Counts = struct { differing: usize = 0, outputs: usize = 0, nonzero: usize = 0, nan: usize = 0 };

    /// The same, with how many of main's outputs are nonzero and NaN, so a pass is never over empty outputs.
    fn compare(r: Rig, k: *const Kernels, which: ?experts.Form, seed: u64) !Counts {
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        var counts: Counts = .{};
        for (cases) |tc| {
            const w_bytes = tc.n * tc.k / 2;
            const s_bytes = tc.n * tc.k / 16;
            // A mapped pool's slots sit at a padded stride, as the expert cache lays them out.
            const w_stride = if (tc.map) w_bytes + 256 else w_bytes;
            const s_stride = if (tc.map) s_bytes + 128 else s_bytes;
            const w = try r.buffer(tc.pool * w_stride);
            defer w.deinit();
            const s = try r.buffer(tc.pool * s_stride);
            defer s.deinit();
            const gs = try r.buffer(tc.pool * 4);
            defer gs.deinit();
            const map = try r.buffer(tc.ids * 4);
            defer map.deinit();
            const dummy = try r.buffer(16);
            defer dummy.deinit();
            rng.bytes(w.slice(u8, tc.pool * w_stride));
            for (s.slice(u8, tc.pool * s_stride)) |*v| v.* = (@as(u8, rng.int(u1)) << 7) | ((2 + rng.uintLessThan(u8, 8)) << 3) | rng.int(u3);
            for (gs.slice(f32, tc.pool)) |*g| g.* = 0.25 + rng.float(f32) * 0.75;
            if (tc.nonfinite) {
                s.slice(u8, tc.pool * s_stride)[3] = 0x7f;
                s.slice(u8, tc.pool * s_stride)[s_stride + 5] = 0xff;
            }
            const slot_map = map.slice(u32, tc.ids);
            @memset(slot_map, experts.unmapped_slot);
            var mapped: [32]u32 = undefined;
            for (0..tc.pool) |p| {
                const eid: u32 = if (tc.map) @intCast((p * 11 + 3) % tc.ids) else @intCast(p);
                slot_map[eid] = @intCast(p);
                mapped[p] = eid;
            }
            // An unmapped expert, whose slots read zero in every form.
            const missing: ?u32 = if (tc.map) for (0..tc.ids) |e| {
                if (slot_map[e] == experts.unmapped_slot) break @intCast(e);
            } else null else null;
            for (tc.rows) |rows| {
                const slots = rows * tc.repeat;
                const x = try r.buffer(rows * tc.k * 2);
                defer x.deinit();
                for (x.slice(u16, rows * tc.k)) |*v| v.* = bf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
                if (tc.nonfinite) x.slice(u16, rows * tc.k)[tc.k + 7] = 0x7f80;
                const ids = try r.buffer(slots * 4);
                defer ids.deinit();
                for (ids.slice(u32, slots), 0..) |*id, i| id.* = if (missing != null and i % 7 == 6) missing.? else mapped[rng.uintLessThan(usize, tc.pool)];
                const got = try r.buffer(slots * tc.n * 2);
                defer got.deinit();
                const want = try r.buffer(slots * tc.n * 2);
                defer want.deinit();
                @memset(got.slice(u8, slots * tc.n * 2), 0xa5);
                @memset(want.slice(u8, slots * tc.n * 2), 0x5a);
                const args: experts.Args = .{ .slots = @intCast(slots), .n = @intCast(tc.n), .k = @intCast(tc.k), .group = 64, .repeat = @intCast(tc.repeat), .use_map = @intFromBool(tc.map), .use_gs_buf = 1, .w_stride_bytes = w_stride, .s_stride_bytes = s_stride };
                const cmd = r.queue.commandBuffer();
                const e = cmd.compute(.serial);
                if (which) |form| {
                    try k.encodeForm(e, form, .{ .buffer = x }, .{ .buffer = w }, .{ .buffer = s }, .{ .buffer = gs }, .{ .buffer = ids }, .{ .buffer = map }, .{ .buffer = got }, args);
                } else try k.encode(e, .{ .buffer = x }, .{ .buffer = w }, .{ .buffer = s }, .{ .buffer = gs }, .{ .buffer = ids }, .{ .buffer = map }, .{ .buffer = got }, args);
                const zero: i32 = 0;
                for (ids.slice(u32, slots), 0..) |eid, i| {
                    const p = if (tc.map) slot_map[eid] else eid;
                    if (p == experts.unmapped_slot) {
                        @memset(want.slice(u16, slots * tc.n)[i * tc.n ..][0..tc.n], 0);
                        continue;
                    }
                    const wp: WoParams = .{ .rows = 1, .n = @intCast(tc.n), .k = @intCast(tc.k), .format = 4, .group = 64, .scale_kind = 0, .global_scale = gs.slice(f32, tc.pool)[p] };
                    e.setPipeline(r.wo);
                    e.setBuffer(x, (i / tc.repeat) * tc.k * 2, 0);
                    e.setBuffer(w, @as(usize, p) * w_stride, 1);
                    e.setBuffer(s, @as(usize, p) * s_stride, 2);
                    e.setBuffer(dummy, 0, 3);
                    e.setBuffer(want, i * tc.n * 2, 4);
                    e.setBytes(std.mem.asBytes(&wp), 5);
                    e.setBytes(std.mem.asBytes(&zero), 6);
                    e.dispatchGroups(mtl.Size.of((tc.n + 7) / 8, 1, 1), mtl.Size.of(128, 1, 1));
                }
                e.end();
                cmd.commit();
                cmd.wait();
                if (cmd.status() != .completed) return error.MetalCommandFailed;
                for (got.slice(u16, slots * tc.n), want.slice(u16, slots * tc.n)) |g, v| {
                    counts.differing += @intFromBool(g != v);
                    counts.outputs += 1;
                    counts.nonzero += @intFromBool(v & 0x7fff != 0);
                    counts.nan += @intFromBool(v & 0x7fff > 0x7f80);
                }
            }
        }
        return counts;
    }
};

fn open(a: std.mem.Allocator) !struct { rig: Rig, kernels: Kernels } {
    // No Metal device (a VM, a headless host): skip rather than fail.
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = try device.queue();
    return .{ .rig = .{ .device = device, .queue = queue, .wo = try loadWeightOnly(a, device) }, .kernels = try Kernels.load(a, device) };
}

fn close(o: anytype) void {
    o.kernels.deinit();
    o.rig.wo.deinit();
    o.rig.queue.deinit();
    o.rig.device.deinit();
}

const seeds = [_]u64{ 0x9e37_79b9_7f4a_7c15, 0x0123_4567_89ab_cdef, 7 };

test "Qwen4 NVFP4 experts: every form equals the weight-only projection bit for bit" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var o = try open(std.testing.allocator);
    defer close(&o);
    for (seeds) |seed| for ([_]?experts.Form{ .reference, .fast, .grouped, null }) |form| {
        const counts = try o.rig.compare(&o.kernels, form, seed);
        std.debug.print("seed {x} form {?t}: {d} outputs, {d} nonzero, {d} NaN, {d} differ\n", .{ seed, form, counts.outputs, counts.nonzero, counts.nan, counts.differing });
        try std.testing.expectEqual(@as(usize, 0), counts.differing);
        try std.testing.expect(counts.nonzero > counts.outputs / 2 and counts.nan > 0);
    };
}

/// Planted faults, each in the production source text: the comparison above must see every one.
const Plant = struct { form: experts.Form, before: []const u8, after: []const u8, count: usize };
const plants = [_]Plant{
    // The reference form drops its last K group.
    .{ .form = .reference, .before = "for (int first = 0; first < p.k; first += p.group) {", .after = "for (int first = 0; first + p.group < p.k; first += p.group) {", .count = 1 },
    // The fast form sums its lanes in the opposite tree order.
    .{ .form = .fast, .before = "        for (ushort off = 16; off > 0; off >>= 1) {\n", .after = "        for (ushort off = 1; off < 32; off <<= 1) {\n", .count = 1 },
    // The fast form rounds a lane's second product before adding it.
    .{ .form = .fast, .before = "p0 = fma(a1, (tf_fp4_code(ew0, k1) * tf_fast_fp8(es0[s1])) * gs, p0);", .after = "p0 = fma(a1, (tf_fp4_code(ew0, k1) * tf_fast_fp8(es0[s1])) * gs, 0.0f) + p0;", .count = 1 },
    // The grouped form never stores a task's fourth slot.
    .{ .form = .grouped, .before = "if (cnt > 3u) TF_GRP_STORE(3, t0_3, t1_3, t2_3, t3_3);", .after = "", .count = 1 },
};

test "Qwen4 NVFP4 experts: planted faults in each form are caught" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const a = std.testing.allocator;
    var o = try open(a);
    defer close(&o);
    const template = @embedFile("../../kernels/metal/qwen4/moe_nvfp4.metal");
    for (plants) |plant| {
        try std.testing.expectEqual(plant.count, std.mem.count(u8, template, plant.before));
        const edited = try std.mem.replaceOwned(u8, a, template, plant.before, plant.after);
        defer a.free(edited);
        const text = try experts.sourceOf(a, edited);
        defer a.free(text);
        var planted = try Kernels.loadText(o.rig.device, text);
        defer planted.deinit();
        const missed = try o.rig.mismatches(&planted, plant.form, seeds[0]);
        std.debug.print("planted {t}: {d} outputs differ\n", .{ plant.form, missed });
        try std.testing.expect(missed > 0);
    }
}

test "Qwen4 NVFP4 experts: the fast forms refuse shapes they cannot take" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    var o = try open(std.testing.allocator);
    defer close(&o);
    const b = try o.rig.buffer(16);
    defer b.deinit();
    const v: Kernels.Buf = .{ .buffer = b };
    const cmd = o.rig.queue.commandBuffer();
    const e = cmd.compute(.serial);
    defer {
        e.end();
        cmd.commit();
        cmd.wait();
    }
    var args: experts.Args = .{ .slots = 1, .n = 4, .k = 80, .group = 64, .repeat = 1, .use_map = 0, .use_gs_buf = 0, .w_stride_bytes = 160, .s_stride_bytes = 20 };
    for ([_]experts.Form{ .fast, .grouped }) |form| try std.testing.expectError(error.InvalidQwen4MoeArgs, o.kernels.encodeForm(e, form, v, v, v, v, v, v, v, args));
    args.k = 72;
    try std.testing.expectError(error.InvalidQwen4MoeArgs, o.kernels.encodeForm(e, .reference, v, v, v, v, v, v, v, args));
    args.k = 128;
    args.slots = experts.max_group_slots + 1;
    try std.testing.expectError(error.InvalidQwen4MoeArgs, o.kernels.encodeForm(e, .grouped, v, v, v, v, v, v, v, args));
}
