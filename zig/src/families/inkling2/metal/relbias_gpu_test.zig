//! Metal byte-equality checks for on-the-fly and table-backed relative-bias attention.
const std = @import("std");
const mtl = @import("metal");
const ap = @import("attention_plan.zig");
const rb = @import("relbias_plan.zig");
const attention = @import("attention.zig");
const gpa = std.testing.allocator;
const t = std.testing;

fn toBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    return @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
}

fn alloc(device: mtl.Device, owned: *std.ArrayList(mtl.Buffer), bytes: usize) !mtl.Buffer {
    const b = try device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared);
    try owned.append(gpa, b);
    return b;
}

fn fillBf16(b: mtl.Buffer, seed: u32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (b.slice(u16, b.length() / 2)) |*v| v.* = toBf16(rng.float(f32) * 2 - 1);
}

/// Returns whether final BF16 attention outputs are byte-identical.
fn compare(device: mtl.Device, k: *const attention.Kernels, queue: mtl.Queue, context: usize, rows: usize, planted: bool) !bool {
    var owned: std.ArrayList(mtl.Buffer) = .empty;
    defer {
        for (owned.items) |b| b.deinit();
        owned.deinit(gpa);
    }
    const heads = rb.heads;
    const ring = std.mem.alignForward(usize, context, ap.tile_keys);
    const layer = ap.Layer.global(@intCast(ring));
    const stride = ap.slotsFor(layer, context);
    const r = ap.Rows{ .rows = @intCast(rows), .heads = rb.heads, .kv_heads = rb.kv_heads, .last_pos = @intCast(context - 1), .streams = 1 };
    const slots = rows * rb.heads * stride * ap.subs;
    const q = try alloc(device, &owned, rows * heads * ap.head_dim * 2);
    const kc = try alloc(device, &owned, rb.kv_heads * ring * ap.head_dim * 2);
    const vc = try alloc(device, &owned, rb.kv_heads * ring * ap.head_dim * 2);
    const rel = try alloc(device, &owned, rows * heads * ap.d_rel * 2);
    const proj = try alloc(device, &owned, ap.d_rel * rb.extent * 2);
    const pos = try alloc(device, &owned, rows * 4);
    const seg_of = try alloc(device, &owned, rows * 4);
    const segs = try alloc(device, &owned, @sizeOf(ap.Seg));
    const part_o = try alloc(device, &owned, rows * heads * stride * ap.head_dim * 4);
    const part_ml = try alloc(device, &owned, rows * heads * stride * 8);
    const sink = try alloc(device, &owned, rows * heads * 2);
    const gate = try alloc(device, &owned, rows * heads * ap.head_dim * 2);
    const old_out = try alloc(device, &owned, rows * heads * ap.head_dim * 2);
    const new_out = try alloc(device, &owned, rows * heads * ap.head_dim * 2);
    const tab = try alloc(device, &owned, rb.scratchBytes(rows));
    fillBf16(q, 11);
    fillBf16(kc, 12);
    fillBf16(vc, 13);
    fillBf16(rel, 14);
    fillBf16(proj, 15);
    fillBf16(sink, 16);
    fillBf16(gate, 17);
    for (pos.slice(i32, rows), 0..) |*v, i| v.* = @intCast(context - rows + i);
    @memset(seg_of.slice(i32, rows), 0);
    segs.slice(ap.Seg, 1)[0] = .{ .row0 = 0, .n = @intCast(rows), .p0 = @intCast(context - rows), .off = 0 };
    const meta = attention.RowMeta{ .pos = .{ .buf = pos }, .seg_of = .{ .buf = seg_of }, .segs = .{ .buf = segs } };
    const ref = struct {
        fn one(b: mtl.Buffer) attention.Ref {
            return .{ .buf = b };
        }
    }.one;
    const kv = attention.Cache{ .k = ref(kc), .v = ref(vc) };
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const old_cb = queue.commandBuffer();
    const old_e = old_cb.compute(.serial);
    try attention.attend(k, old_e, r, layer, @intCast(stride), slots, meta, ref(q), kv, ref(rel), ref(proj), ref(part_o), ref(part_ml), ref(sink), ref(gate), ref(old_out));
    old_e.end();
    old_cb.commit();
    old_cb.wait();
    if (old_cb.failure()) |msg| {
        std.log.err("relative-bias old attention: {s}", .{msg});
        return error.GpuFailed;
    }
    const project_cb = queue.commandBuffer();
    const project_e = project_cb.compute(.serial);
    try attention.projectRelTable(k, project_e, r, ref(pos), ref(rel), ref(proj), ref(tab));
    project_e.end();
    project_cb.commit();
    project_cb.wait();
    if (project_cb.failure()) |msg| {
        std.log.err("relative-bias table: {s}", .{msg});
        return error.GpuFailed;
    }
    if (planted) tab.slice(u16, rb.scratchBytes(rows) / 2)[rb.offset(0, 0, 0)] = toBf16(32.0);
    const new_cb = queue.commandBuffer();
    const new_e = new_cb.compute(.serial);
    try attention.attendCached(k, new_e, r, layer, @intCast(stride), slots, meta, ref(q), kv, ref(rel), ref(proj), ref(part_o), ref(part_ml), ref(sink), ref(gate), ref(new_out), ref(tab));
    new_e.end();
    new_cb.commit();
    new_cb.wait();
    if (new_cb.failure()) |msg| {
        std.log.err("relative-bias cached attention: {s}", .{msg});
        return error.GpuFailed;
    }
    return std.mem.eql(u8, old_out.slice(u8, old_out.length()), new_out.slice(u8, new_out.length()));
}

test "relative-bias table matches short and long scalar and GQA BF16 output bytes" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var pipes = try attention.Kernels.init(gpa, device);
    defer pipes.deinit();
    for ([_]usize{ 257, 32768 }) |context| {
        for ([_]usize{ 1, 2 }) |rows| {
            try t.expect(try compare(device, &pipes, queue, context, rows, false));
        }
    }
    try t.expect(!try compare(device, &pipes, queue, 257, 1, true));
}

const RecordedLaunch = struct {
    pipe: mtl.Pipeline,
    buffers: u16 = 0,
    arg_slot: usize = 0,
    arg_bytes: usize = 0,
    grid: mtl.Size = undefined,
};

const Recorder = struct {
    launches: [3]RecordedLaunch = undefined,
    count: usize = 0,
    current: RecordedLaunch = undefined,

    pub fn setPipeline(r: *Recorder, pipe: mtl.Pipeline) void {
        r.current = .{ .pipe = pipe };
    }
    pub fn setBuffer(r: *Recorder, _: mtl.Buffer, _: usize, slot: usize) void {
        r.current.buffers |= @as(u16, 1) << @intCast(slot);
    }
    pub fn setValue(r: *Recorder, value: anytype, slot: usize) void {
        r.current.arg_slot = slot;
        r.current.arg_bytes = @sizeOf(@TypeOf(value));
    }
    pub fn dispatchGroups(r: *Recorder, grid: mtl.Size, _: mtl.Size) void {
        r.current.grid = grid;
        r.launches[r.count] = r.current;
        r.count += 1;
    }
    pub fn barrier(_: *Recorder) void {}
};

fn dummyPipeline(tag: usize) mtl.Pipeline {
    return .{ .id = @ptrFromInt(tag * 0x1000) };
}

fn dummyRef() attention.Ref {
    return .{ .buf = .{ .id = @ptrFromInt(0x9000) } };
}

fn recordGeometry(k: *const attention.Kernels, rows: usize, context: usize, min_context: u32, decode: bool, heads: u32, kv_heads: u32) !Recorder {
    var rec: Recorder = .{};
    const layer = ap.Layer.global(@intCast(context));
    const r = ap.Rows{ .rows = @intCast(rows), .heads = heads, .kv_heads = kv_heads, .last_pos = @intCast(context - 1), .streams = 1 };
    const ref = dummyRef();
    const meta = attention.RowMeta{ .pos = ref, .seg_of = ref, .segs = ref };
    try attention.attendReusable(k, &rec, r, layer, ap.slotsFor(layer, context), 0, meta, ref, .{ .k = ref, .v = ref }, ref, ref, ref, ref, ref, ref, ref, min_context, 1, false, decode, ref);
    return rec;
}

fn record(k: *const attention.Kernels, rows: usize, context: usize, min_context: u32, decode: bool) !Recorder {
    return recordGeometry(k, rows, context, min_context, decode, rb.heads, rb.kv_heads);
}

test "relative-bias production dispatcher records table scalar GQA merge and opt-out" {
    var k: attention.Kernels = undefined;
    k.rel_table = dummyPipeline(1);
    k.decode_cached = dummyPipeline(2);
    k.decode_gqa_cached = dummyPipeline(3);
    k.decode = dummyPipeline(4);
    k.decode_gqa = dummyPipeline(5);
    k.merge = dummyPipeline(6);
    k.prompt = dummyPipeline(7);
    k.prompt_decode = dummyPipeline(8);
    const scalar = try record(&k, 1, 32768, 32768, true);
    try t.expectEqual(@as(usize, 3), scalar.count);
    try t.expectEqual(k.rel_table.id, scalar.launches[0].pipe.id);
    try t.expectEqual(@as(u16, 15), scalar.launches[0].buffers);
    try t.expectEqual(@as(usize, 4), scalar.launches[0].arg_slot);
    try t.expectEqual(@as(usize, 8), scalar.launches[0].arg_bytes);
    try t.expectEqual([3]usize{ 8, 32, 1 }, .{ scalar.launches[0].grid.width, scalar.launches[0].grid.height, scalar.launches[0].grid.depth });
    try t.expectEqual(k.decode_cached.id, scalar.launches[1].pipe.id);
    try t.expectEqual(@as(u16, 2047), scalar.launches[1].buffers);
    try t.expectEqual(@as(usize, 11), scalar.launches[1].arg_slot);
    try t.expectEqual(@as(usize, 32), scalar.launches[1].arg_bytes);
    try t.expectEqual([3]usize{ 24, 2, 1 }, .{ scalar.launches[1].grid.width, scalar.launches[1].grid.height, scalar.launches[1].grid.depth });
    try t.expectEqual(k.merge.id, scalar.launches[2].pipe.id);
    try t.expectEqual(@as(usize, 6), scalar.launches[2].arg_slot);
    try t.expectEqual(@as(usize, 24), scalar.launches[2].arg_bytes);
    const gqa = try record(&k, 2, 32768, 32768, true);
    try t.expectEqual(@as(usize, 3), gqa.count);
    try t.expectEqual(k.decode_gqa_cached.id, gqa.launches[1].pipe.id);
    try t.expectEqual([3]usize{ 16, 2, 1 }, .{ gqa.launches[1].grid.width, gqa.launches[1].grid.height, gqa.launches[1].grid.depth });
    const old = try record(&k, 1, 32768, 0, true);
    try t.expectEqual(@as(usize, 2), old.count);
    try t.expectEqual(k.prompt_decode.id, old.launches[0].pipe.id);
    try t.expectEqual(@as(u16, 255), old.launches[0].buffers);
    try t.expectEqual(@as(usize, 8), old.launches[0].arg_slot);
    try t.expectEqual(@as(usize, 28), old.launches[0].arg_bytes);
    const prompt = try record(&k, 1, 32768, 1, false);
    try t.expectEqual(@as(usize, 2), prompt.count);
    try t.expectEqual(k.prompt_decode.id, prompt.launches[0].pipe.id);
}

test "non-Mini decode records uncached prompt and merge without table projection" {
    var k: attention.Kernels = undefined;
    k.rel_table = dummyPipeline(1);
    k.decode_cached = dummyPipeline(2);
    k.prompt = dummyPipeline(7);
    k.prompt_decode = dummyPipeline(8);
    k.merge = dummyPipeline(6);
    const other = try recordGeometry(&k, 1, 245761, rb.default_min_context, true, 48, 8);
    try t.expectEqual(@as(usize, 2), other.count);
    try t.expectEqual(k.prompt.id, other.launches[0].pipe.id);
    try t.expectEqual(@as(u16, 255), other.launches[0].buffers);
    try t.expectEqual(@as(usize, 8), other.launches[0].arg_slot);
    try t.expectEqual(@as(usize, 28), other.launches[0].arg_bytes);
    try t.expectEqual([3]usize{ 1, 8, 16 }, .{ other.launches[0].grid.width, other.launches[0].grid.height, other.launches[0].grid.depth });
    try t.expectEqual(k.merge.id, other.launches[1].pipe.id);
}

test "resumed multi-row prefill keeps zero slots and the uncached prompt path" {
    var k: attention.Kernels = undefined;
    k.rel_table = dummyPipeline(1);
    k.decode_cached = dummyPipeline(2);
    k.decode_gqa_cached = dummyPipeline(3);
    k.merge = dummyPipeline(6);
    k.prompt = dummyPipeline(7);
    k.prompt_decode = dummyPipeline(8);
    const resumed = try record(&k, 32, 245792, 32768, false);
    try t.expectEqual(@as(usize, 2), resumed.count);
    try t.expectEqual(k.prompt.id, resumed.launches[0].pipe.id);
    try t.expectEqual(@as(u16, 255), resumed.launches[0].buffers);
    try t.expectEqual(@as(usize, 8), resumed.launches[0].arg_slot);
    try t.expectEqual(@as(usize, 28), resumed.launches[0].arg_bytes);
    try t.expectEqual(k.merge.id, resumed.launches[1].pipe.id);
}
