//! Live Metal: routed NVFP4 experts through a bounded pool, bit for bit each expert's own weight-only projections.
const std = @import("std");
const M = @import("metal");
const core = @import("core");
const F = @import("qwen4").family;
const G = F.metal_gpu.Gpu(M);
const Tensor = F.arena.Arena(G.Storage).Tensor;
const Item = F.reader_fixture.Item;
const t = std.testing;
test {
    _ = @import("qwen4_metal_nvfp4_pool_engine_test.zig");
}

const layers = 2;
const experts = 256;
const top = 8;
const hidden = 256;
const inter = 64;
const codes = hidden * inter / 2;
const scales = hidden * inter / 16;
const expert_bytes = 3 * (codes + scales);
/// weight_only.h's TfWeightOnly.
const WoParams = extern struct { rows: i32 = 1, n: i32, k: i32, format: i32 = 4, group: i32 = 64, scale_kind: i32 = 0, reserved0: i32 = 0, reserved1: i32 = 0, global_scale: f32 };

fn bf16(v: f32) u16 {
    return core.quant.convert.bf16(v);
}
fn wide(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

const Rig = struct {
    mem: std.mem.Allocator,
    tmp: t.TmpDir,
    device: M.Device,
    queue: M.Queue,
    commands: M.CommandSession,
    b: G.Storage,
    c: F.Config,
    p: F.Problem = .{},
    wo: M.Pipeline,
    /// The checkpoint's own tensors, laid out by expert then projection and never seen by the pool.
    w: M.Buffer,
    s: M.Buffer,
    globals: []f32,

    fn open(r: *Rig, mem: std.mem.Allocator) !void {
        const device = M.Device.init() catch return error.SkipZigTest;
        const queue = try device.queue();
        r.* = .{ .mem = mem, .tmp = t.tmpDir(.{}), .device = device, .queue = queue, .commands = .init(t.allocator, queue), .b = undefined, .c = undefined, .wo = undefined, .w = undefined, .s = undefined, .globals = try mem.alloc(f32, layers * experts * 3) };
        r.b = .{ .device = device, .queue = queue, .commands = &r.commands };
        r.c = try F.config.parse(t.allocator, F.device_fixture.config, &r.p);
        r.c.experts = experts;
        r.c.top_k = top;
        r.c.intermediate = inter;
        const text = try std.mem.replaceOwned(u8, mem, @embedFile("kernels/metal/core/weight_only.metal"), "// TF_WEIGHT_ONLY_HEADER", @embedFile("kernels/metal/core/weight_only.h"));
        const lib = try M.Library.fromSource(device, text, M.CompileOptions.mlx());
        defer lib.deinit();
        r.wo = try M.Pipeline.init(device, lib, "tf_weight_only_projection", false);
        r.w = try r.buffer(r.globals.len * codes);
        r.s = try r.buffer(r.globals.len * scales);
        var prng = std.Random.DefaultPrng.init(6714);
        const rng = prng.random();
        rng.bytes(r.w.slice(u8, r.globals.len * codes));
        for (r.s.slice(u8, r.globals.len * scales)) |*v| v.* = (@as(u8, rng.int(u1)) << 7) | ((2 + rng.uintLessThan(u8, 8)) << 3) | rng.int(u3);
        var items: std.ArrayList(Item) = .empty;
        for (r.globals) |*g| g.* = 0.25 + 0.75 * rng.float(f32);
        // An expert's three codes lie end to end, then its three scales, as the checkpoint stores them.
        for (0..layers * experts) |key| for ([_][]const u8{ "weight", "weight_scale", "weight_scale_2" }, [_][]const u8{ "U8", "F8_E4M3", "F32" }, 0..) |suffix, dtype, c| for (F.expert_catalog.projections, 0..) |projection, which| {
            const i = key * 3 + which;
            const n: usize = if (which == 2) hidden else inter;
            var shape: @FieldType(Item, "shape") = .{ .rank = if (c == 2) 0 else 2 };
            if (c < 2) shape.dims[0..2].* = .{ n, hidden * inter / n / (if (c == 0) @as(usize, 2) else 16) };
            try items.append(mem, .{ .name = try std.fmt.allocPrint(mem, "model.layers.{d}.mlp.experts.{d}.{s}.{s}", .{ key / experts, key % experts, projection, suffix }), .shape = shape, .dtype = dtype, .bytes = switch (c) {
                0 => r.w.slice(u8, r.globals.len * codes)[i * codes ..][0..codes],
                1 => r.s.slice(u8, r.globals.len * scales)[i * scales ..][0..scales],
                else => std.mem.asBytes(&r.globals[i]),
            } });
        };
        try r.tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = try F.reader_fixture.image(mem, items.items, null) });
    }
    fn close(r: *Rig) void {
        for ([_]M.Buffer{ r.w, r.s }) |b| b.deinit();
        r.wo.deinit();
        r.c.deinit();
        r.commands.deinit() catch {};
        r.b.deinit();
        r.queue.deinit();
        r.device.deinit();
        r.tmp.cleanup();
    }
    fn buffer(r: *Rig, n: usize) !M.Buffer {
        return r.device.buffer(n, M.ResourceOptions.shared);
    }
    fn take(r: *Rig, rows: usize, width: usize, kind: F.arena.Kind) !Tensor {
        const n = rows * width * kind.bytes();
        return .{ .buffer = try r.buffer(n), .offset = 0, .rows = rows, .width = width, .kind = kind, .allocation_bytes = n };
    }
    fn gpu(r: *Rig, reader: *F.reader.Reader, rows: usize, limit: u64) !G {
        var g = try G.load(t.allocator, &r.b, &r.c, &r.p, .hf);
        errdefer g.deinitDrained();
        try g.loadExpertPool(t.allocator, reader, rows, limit, &r.p);
        return g;
    }
    fn openReader(r: *Rig) !F.reader.Reader {
        return .{ .a = t.allocator, .checkpoint = try .openModelLazy(t.allocator, t.io, try r.tmp.dir.realPathFileAlloc(t.io, ".", r.mem)), .header = .empty, .namespace = .causal, .stats = undefined };
    }

    fn project(r: *Rig, g: *G, which: usize, layer: usize, picks: []const i32, x: Tensor, out: Tensor) !void {
        const n: usize = if (which == 2) hidden else inter;
        const k: usize = hidden * inter / n;
        const e = try g.encoder();
        const zero: i32 = 0;
        for (picks, 0..) |id, slot| {
            const at = (layer * experts + @as(usize, @intCast(id))) * 3 + which;
            const params: WoParams = .{ .n = @intCast(n), .k = @intCast(k), .global_scale = r.globals[at] };
            e.setPipeline(r.wo);
            e.setBuffer(x.buffer, (if (which == 2) slot else slot / top) * k * 2, 0);
            e.setBuffer(r.w, at * codes, 1);
            e.setBuffer(r.s, at * scales, 2);
            e.setBuffer(r.s, 0, 3);
            e.setBuffer(out.buffer, slot * n * 2, 4);
            e.setBytes(std.mem.asBytes(&params), 5);
            e.setBytes(std.mem.asBytes(&zero), 6);
            e.dispatchGroups(M.Size.of((n + 7) / 8, 1, 1), M.Size.of(128, 1, 1));
        }
        e.barrier();
    }

    /// Values that differ from the experts run one by one and mixed on the host, over passes of `widths` rows.
    fn compare(r: *Rig, g: *G, widths: []const usize) !usize {
        var prng = std.Random.DefaultPrng.init(35);
        const rng = prng.random();
        var differing: usize = 0;
        for (widths, 0..) |rows, pass| {
            const pool = M.objc.Pool.push();
            defer pool.pop();
            errdefer g.discard();
            const layer = pass % layers;
            const slots = rows * top;
            const x = try r.take(rows, hidden, .bf16);
            const logits = try r.take(rows, experts, .bf16);
            const shared_gate = try r.take(rows, 1, .bf16);
            const shared = try r.take(rows, hidden, .bf16);
            const picks = try r.take(rows, top, .i32);
            const weights = try r.take(rows, top, .bf16);
            const acts = try r.take(rows, top * inter, .bf16);
            const out = try r.take(rows, top * hidden, .bf16);
            const y = try r.take(rows, hidden, .bf16);
            const gate = try r.take(slots, inter, .bf16);
            const up = try r.take(slots, inter, .bf16);
            const act = try r.take(slots, inter, .bf16);
            const want = try r.take(slots, hidden, .bf16);
            defer for ([_]Tensor{ x, logits, shared_gate, shared, picks, weights, acts, out, y, gate, up, act, want }) |v| v.buffer.deinit();
            for ([_]Tensor{ x, shared }) |v| for (v.buffer.slice(u16, rows * hidden)) |*to| {
                to.* = bf16(rng.float(f32) - 0.5);
            };
            @memset(shared_gate.buffer.slice(u16, rows), 0);
            const ids = try r.mem.alloc(i32, slots);
            for (0..rows) |row| {
                var order: [experts]u8 = undefined;
                for (&order, 0..) |*o, i| o.* = @intCast(i);
                rng.shuffle(u8, &order);
                for (order, 0..) |id, rank| logits.buffer.slice(u16, rows * experts)[row * experts + id] = bf16((128 - @as(f32, @floatFromInt(rank))) / 16);
                for (ids[row * top ..][0..top], order[0..top]) |*id, o| id.* = o;
            }
            try g.begin();
            try g.expertsForward(layer, x, logits, shared_gate, shared, picks, weights, acts, out, y);
            try g.submit();
            try r.b.drain();
            try t.expectEqualSlices(i32, ids, picks.buffer.slice(i32, slots));
            try g.begin();
            try r.project(g, 0, layer, ids, x, gate);
            try r.project(g, 1, layer, ids, x, up);
            try g.swiglu(gate, up, act);
            try r.project(g, 2, layer, ids, act, want);
            try g.submit();
            try r.b.drain();
            const each = want.buffer.slice(u16, slots * hidden);
            var nonzero: usize = 0;
            for (each, out.buffer.slice(u16, slots * hidden)) |a, b| {
                differing += @intFromBool(a != b);
                nonzero += @intFromBool(a & 0x7fff != 0);
            }
            try t.expect(nonzero > each.len / 2);
            for (y.buffer.slice(u16, rows * hidden), shared.buffer.slice(u16, rows * hidden), 0..) |got, s, i| {
                var sum: f32 = 0;
                for (0..top) |j| sum += wide(bf16(wide(each[(i / hidden * top + j) * hidden + i % hidden]) * wide(weights.buffer.slice(u16, slots)[i / hidden * top + j])));
                differing += @intFromBool(got != bf16(wide(bf16(sum)) + wide(bf16(wide(s) * 0.5))));
            }
        }
        return differing;
    }
};

test "Qwen4 NVFP4 pool: every output of a bounded and of a full pool equals the experts run one by one" {
    const autorelease = M.objc.Pool.push();
    defer autorelease.pop();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var r: Rig = undefined;
    try r.open(arena.allocator());
    defer r.close();
    const narrow = [_]usize{ 1, 2, 11, 16, 15, 3, 16, 16, 1, 1, 1, 7 };
    const broad = [_]usize{ 128, 1, 32, 64, 65, 100 };
    for ([_]struct { rows: usize, slots: usize, widths: []const usize }{
        .{ .rows = 16, .slots = 128, .widths = &narrow },
        .{ .rows = 16, .slots = 300, .widths = &narrow },
        .{ .rows = 128, .slots = 256, .widths = &broad },
        .{ .rows = 128, .slots = layers * experts, .widths = &(narrow ++ broad) },
    }) |case| {
        var reader = try r.openReader();
        defer reader.checkpoint.close();
        var g = try r.gpu(&reader, case.rows, case.slots * expert_bytes);
        defer g.deinitDrained();
        try t.expectEqual(0, try r.compare(&g, case.widths));
        const clock = &g.nvfp4_pool.?.pool.arena.clock;
        try t.expectEqual(case.slots < layers * experts, clock.evictions > 0);
        // Red control: every up_proj scale halved, as a slot keeping another expert's scale would read.
        for (g.nvfp4_pool.?.pool.scales) |*of| of[1] *= 0.5;
        try t.expect(try r.compare(&g, case.widths) > 0);
    }
}

test "Qwen4 NVFP4 pool: a limit below one pass, and a pass past the plan, are refused by name" {
    const autorelease = M.objc.Pool.push();
    defer autorelease.pop();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var r: Rig = undefined;
    try r.open(arena.allocator());
    defer r.close();
    var reader = try r.openReader();
    defer reader.checkpoint.close();
    try t.expectError(error.ExpertPoolTooSmall, r.gpu(&reader, 16, 128 * expert_bytes - 1));
    try t.expectEqualStrings("expert_cache_bytes: below the experts one pass can route to", r.p.name());
    var g = try r.gpu(&reader, 1, 8 * expert_bytes);
    defer g.deinitDrained();
    try t.expectError(error.Qwen4RouterShape, r.compare(&g, &.{2}));
}
