//! Kolibri 1.1 keeps an indexed layer's K and V as NVFP4 (T2 L331-333); sliding layers and Kolibri-1 keep bf16.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const lt = @import("kolibri_layer_tests.zig");
const Gpu = check.Gpu;

const fr = core.nvfp4_round;

/// Groups of 16 with an e4m3 scale in the normal range (amax >= 6 * 2^-6): there the round trip is idempotent.
const Count = struct { groups: usize = 0, fixed: usize = 0 };

fn f32Of(x: u16) f32 {
    return @bitCast(@as(u32, x) << 16);
}

fn count(rows: []const u16) Count {
    var c: Count = .{};
    var at: usize = 0;
    while (at + 16 <= rows.len) : (at += 16) {
        var g: [16]f32 = undefined;
        var amax: f32 = 0;
        for (&g, rows[at..][0..16]) |*y, x| {
            y.* = f32Of(x);
            amax = @max(amax, @abs(y.*));
        }
        if (!(amax >= 6.0 / 64.0) or std.math.isInf(amax)) continue;
        const before = g;
        fr.roundGroup(&g);
        c.groups += 1;
        if (std.mem.eql(f32, &g, &before)) c.fixed += 1;
    }
    return c;
}

/// Layer `i`'s K and V cache rows 0..n of `slot` (a full layer's linear cache, [slots, context, HK, D]).
fn cacheRows(r: *lt.Rig, i: usize, slot: usize, n: usize) ![2][]u16 {
    const width = r.w.config.kv_heads * r.w.config.head_dim;
    const k = try r.gpu.gpa.alloc(u16, n * width);
    errdefer r.gpu.gpa.free(k);
    const v = try r.gpu.gpa.alloc(u16, n * width);
    errdefer r.gpu.gpa.free(v);
    const at = slot * r.m.context * width * 2;
    try cuda.memory.download(r.gpu.d, r.m.k[i] + at, std.mem.sliceAsBytes(k));
    try cuda.memory.download(r.gpu.d, r.m.v[i] + at, std.mem.sliceAsBytes(v));
    return .{ k, v };
}

/// 1,100 prompt rows and a decode row: layer 4's K, V are NVFP4 on Kolibri 1.1 only; layer 0 (sliding) bf16 on both.
pub fn cache(gpu: Gpu, model: []const u8, ids_file: []const u8) !void {
    const ids = try lt.readIds(gpu, ids_file);
    defer gpu.gpa.free(ids);
    var rig: lt.Rig = undefined;
    try rig.init(gpu, model, 5, 2048, 2, @import("kolibri1").forward.prompt_rows);
    defer rig.deinit();
    const n = 1100;
    gpu.gpa.free(try rig.prompt(1, ids[0..n]));
    gpu.gpa.free(try rig.decode(1, n, ids[n]));
    try rig.s.synchronize();
    const v11 = rig.w.config.v11;
    var bad: usize = 0;
    const rows = try cacheRows(&rig, 4, 1, n + 1);
    defer for (rows) |x| gpu.gpa.free(x);
    for (rows, [_][]const u8{ "K", "V" }) |x, name| {
        const c = count(x);
        const all = c.groups > 0 and c.fixed == c.groups;
        std.debug.print("RESULT kolibri11 fp4 layer 4 {s}: {d} of {d} groups NVFP4 fixed points ({s})\n", .{ name, c.fixed, c.groups, if (v11) "Kolibri 1.1" else "Kolibri-1" });
        if (c.groups < 1000 or all != v11 or (!v11 and c.fixed * 10 > c.groups)) bad += 1;
    }
    const ring = rig.m.ring;
    const width = rig.w.config.kv_heads * rig.w.config.head_dim;
    const sl = try gpu.gpa.alloc(u16, ring * width);
    defer gpu.gpa.free(sl);
    try cuda.memory.download(gpu.d, rig.m.k[0] + ring * width * 2, std.mem.sliceAsBytes(sl));
    const c0 = count(sl);
    std.debug.print("RESULT kolibri11 fp4 layer 0 K (sliding): {d} of {d} groups NVFP4 fixed points\n", .{ c0.fixed, c0.groups });
    if (c0.groups < 1000 or c0.fixed * 10 > c0.groups) bad += 1;
    try check.expect(bad == 0, "kolibri11 fp4: {d} caches not as the reference keeps them", .{bad});
    check.pass("kolibri11 fp4: layer 4's K and V are {s}, layer 0's bf16, prompt and decode rows", .{if (v11) "NVFP4 (Kolibri 1.1)" else "bf16 (Kolibri-1)"});
}
