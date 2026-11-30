//! Kolibri 1.1 indexed attention on the checkpoint vs float64: a K and V owner and the last layer reading it.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const kolibri1 = @import("kolibri1");
const check = @import("check.zig");
const lt = @import("kolibri_layer_tests.zig");
const ref = @import("kolibri_ref.zig");
const Gpu = check.Gpu;

const fwd = kolibri1.forward;
const audit = kolibri1.audit;

/// Each checked layer's bf16 input rows and attention output, taken from the forward as it runs.
const Grab = struct {
    gpu: Gpu,
    rig: *lt.Rig,
    inner: ?audit.Tap, // a plant's own tap, run first
    layers: [2]usize,
    x: [2][]u16,
    att: [2][]u16,

    fn at(ctx: *anyopaque, mp: *anyopaque, layer: usize, n: usize, p: audit.Point) anyerror!void {
        const g: *Grab = @ptrCast(@alignCast(ctx));
        if (g.inner) |t| try t.at(t.ctx, mp, layer, n, p);
        const m: *fwd.Model = @ptrCast(@alignCast(mp));
        for (g.layers, 0..) |l, j| if (l == layer) {
            try g.rig.s.synchronize();
            switch (p) {
                .input => try cuda.memory.download(g.gpu.d, m.s.x, std.mem.sliceAsBytes(g.x[j])),
                .attn => try cuda.memory.download(g.gpu.d, m.s.att, std.mem.sliceAsBytes(g.att[j])),
                .out => {},
            }
        };
    }
};

/// The checkpoint's own config, parsed apart from the loaded model (a planted owner cannot move the reference's).
fn pinned(gpu: Gpu, model: []const u8) !kolibri1.Config {
    const path = try std.fmt.allocPrint(gpu.gpa, "{s}/config.json", .{model});
    defer gpu.gpa.free(path);
    const text = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, gpu.gpa, .limited(1 << 20));
    defer gpu.gpa.free(text);
    var why: kolibri1.config.Why = .{};
    return kolibri1.config.parse(gpu.gpa, text, &why);
}

/// `kolibri11-attn-ref MODEL IDS N`: the last cache reader and its owner, every 16th row, vs float64 on its inputs.
pub fn run(gpu: Gpu, model: []const u8, ids_file: []const u8, n_text: []const u8) !void {
    const ids = try lt.readIds(gpu, ids_file);
    defer gpu.gpa.free(ids);
    const n = try std.fmt.parseInt(usize, n_text, 10);
    const c = try pinned(gpu, model);
    // every key: no selection
    if (!c.v11 or n > ids.len or n > kolibri1.sparse.capacity(c)) return error.NotKolibri11Prompt;
    var reader: usize = c.layers;
    while (reader > 0 and c.kv_from[reader - 1] == null) reader -= 1;
    if (reader == 0) return error.NoReader;
    reader -= 1;
    const owner: usize = c.kv_from[reader].?;
    var rig: lt.Rig = undefined;
    try rig.init(gpu, model, null, (n + 16 + 1023) / 1024 * 1024, 1, n);
    defer rig.deinit();
    const d = c.hidden;
    const hd = c.heads * c.head_dim;
    var g: Grab = .{ .gpu = gpu, .rig = &rig, .inner = rig.m.tap, .layers = .{ owner, reader }, .x = undefined, .att = undefined };
    for (0..2) |j| {
        g.x[j] = try gpu.gpa.alloc(u16, n * d);
        g.att[j] = try gpu.gpa.alloc(u16, n * hd);
    }
    defer for (0..2) |j| {
        gpu.gpa.free(g.x[j]);
        gpu.gpa.free(g.att[j]);
    };
    rig.m.tap = .{ .ctx = &g, .at = Grab.at };
    const last = [_]usize{n - 1};
    try rig.m.forward(rig.ops(), &.{.{ .slot = 0, .p0 = 0, .tokens = ids[0..n] }}, true, &last, rig.logits.ptr);
    try rig.s.synchronize();
    var rows: std.ArrayList(usize) = .empty;
    defer rows.deinit(gpu.gpa);
    for (0..n) |r| if (r % 16 == 15 or r + 1 == n) try rows.append(gpu.gpa, r);
    var ck = try core.checkpoint.Checkpoint.openModel(gpu.gpa, gpu.io, model);
    defer ck.close();
    var map = try kolibri1.names.map(gpu.gpa, &ck, c);
    defer map.deinit();
    var bad: usize = 0;
    for (g.layers, 0..) |layer, j| {
        var arena: std.heap.ArenaAllocator = .init(gpu.gpa);
        defer arena.deinit();
        const want = try ref.indexedAttention(arena.allocator(), &map, c, owner, layer, g.x[0], g.x[j], n, rows.items);
        var err: f64 = 0;
        var mag: f64 = 0;
        for (rows.items, 0..) |r, ri| for (0..hd) |e| {
            const w = want[ri * hd + e];
            const got: f64 = @as(f32, @bitCast(@as(u32, g.att[j][r * hd + e]) << 16));
            err += (got - w) * (got - w);
            mag += w * w;
        };
        const rel = @sqrt(err / mag);
        // clean bf16 rows sit near 0.3 % (rare NVFP4 code flips); a wrong owner or a skipped q_norm lands far past 10 %
        if (!(rel <= 0.02)) bad += 1;
        std.debug.print("RESULT kolibri11 attn-ref layer {d} (keys of layer {d}): relative L2 {d:.5} over {d} rows of {d}\n", .{ layer, owner, rel, rows.items.len, n });
    }
    try check.expect(bad == 0, "kolibri11 attn-ref: {d} of 2 layers past 2 % of float64", .{bad});
    check.pass("kolibri11 attn-ref: layers {d} and {d} within 2 % of float64 at {d} rows", .{ owner, reader, rows.items.len });
}
