//! MLA decode attention in 16-key stages against float64, and each row of a window equal to its one-row launch.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const check = @import("check.zig");
const chunks_k = @import("contract_mla_chunks.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const kw = 576;
const lw = 512;

/// lg 6 keeps 512-key chunks below 65,536 keys; lg 0 widens a row's chunks from 1,024 keys, so the shapes reach both.
const forms = [_]struct { lg: c_int, fault: chunks_k.Fault }{
    .{ .lg = cuda.mla.wide_lg, .fault = .none },
    .{ .lg = 0, .fault = .none },
    .{ .lg = 0, .fault = .next_head },
    .{ .lg = 1, .fault = .merge_lg },
};

/// Each row of a window against its own one-row launch at its position, byte for byte.
fn rowsEqual(x: *chunks_k.Chunks, shape: c.Shape, seed: u64) !bool {
    if (!try x.prepare(shape, .nonfinite, seed)) return false;
    try x.run();
    const a = x.rig.gpu.gpa;
    const heads = x.heads;
    const row = heads * lw * 2;
    const want = try a.dupe(u8, try x.rig.bytes(x.out, shape.rows * row));
    defer a.free(want);
    const one = try x.rig.scratch(row);
    const h: i64 = @intCast(heads);
    for (0..shape.rows) |r| {
        const p: i32 = @intCast(x.at + r);
        const pos = try x.rig.input(std.mem.asBytes(&p));
        const q = x.in[0] + r * heads * kw * 2;
        var k: cuda.Args = .{};
        inline for (.{ q, x.in[1], pos, x.parts[0], x.parts[1], x.parts[2], @as(i64, 1), h, chunks_k.att_scale, x.lg.? }) |v| k.add(v);
        const grid: cuda.launch.Dim3 = .{ .x = 1, .y = @intCast((heads + 15) / 16), .z = @intCast(x.nch) };
        try cuda.launch.launch(x.f, .{ .grid = grid, .block = .{ .x = 256 }, .shared = cuda.mla.occSmem() }, x.rig.s, &k);
        var m: cuda.Args = .{};
        inline for (.{ x.parts[0], x.parts[1], x.parts[2], one, @as(i64, 1), h, pos, x.lg.? }) |v| m.add(v);
        try cuda.launch.launch(x.merge, .{ .grid = .{ .x = 1, .y = @intCast(heads), .z = lw / 128 }, .block = .{ .x = 32 } }, x.rig.s, &m);
        if (!std.mem.eql(u8, try x.rig.bytes(one, row), want[r * row ..][0..row])) return false;
    }
    return true;
}

/// `tf-cuda-test mla-k16w`: these registrations' gates 1-4, the two controls, and two windows row by row.
pub fn run(gpu: check.Gpu) !void {
    const a = gpu.gpa;
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.mla);
    defer mod.unload();
    const f = try mod.function("tf_mla_chunks_k16w");
    const merge = try mod.function("tf_mla_merge_k16w");
    try f.allowDynamicShared(cuda.mla.occSmem());
    try f.setAttribute(.preferred_shared_memory_carveout, 100);
    const xs = try a.alloc(chunks_k.Chunks, forms.len); // the gates hold pointers to them
    defer a.free(xs);
    var list: std.ArrayList(g.Kernel) = .empty;
    defer list.deinit(a);
    for (xs, forms) |*x, form| x.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = f, .merge = merge, .fault = form.fault, .lg = form.lg };
    defer for (xs) |*x| x.deinit();
    for (xs) |*x| try list.append(a, x.kernel());
    var t: g.Tally = .{};
    try g.runAll(a, list.items, 0x6d6c, &t);
    // a window that straddles 1,024 keys at lg 6 and at lg 0, where its rows take chunks of 512 and of 1,024 keys
    const windows = [_]c.Shape{ .{ .rows = 8, .n = 32 * lw, .k = 2 * 512 }, .{ .rows = 8, .n = 16 * lw, .k = 2 * 512 } };
    var same: usize = 0;
    for (windows, 0..) |w, i| {
        const ok = try rowsEqual(&xs[i], w, 0x6d6c + i);
        same += @intFromBool(ok);
        if (ok) check.pass("mla-k16w: {d} rows at lg {d}: each row equals its one-row launch", .{ w.rows, forms[i].lg }) else check.expect(false, "mla-k16w: {d} rows at lg {d} differ from their one-row launches", .{ w.rows, forms[i].lg }) catch {};
    }
    std.debug.print("SUMMARY mla k16w {d} kernels: {d} pass gates 1-4, {d} fail; {d} controls: {d} red as planted, {d} missed; {d} of {d} windows equal their one-row launches\n", .{ t.kernels, t.passed, t.failed, t.controls, t.caught, t.missed, same, windows.len });
    if (t.problems() > 0 or same != windows.len) return error.TestFailed;
}
