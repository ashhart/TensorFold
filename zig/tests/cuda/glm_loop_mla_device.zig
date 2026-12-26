//! tf-cuda-test glm-loop-mla: the looped MLA kernels on the device against the lane model, batch, chunk, controls.
const std = @import("std");
const cuda = @import("cuda");
const glm = @import("glm_cuda");
const check = @import("check.zig");
const cases = @import("glm_loop_mla_cases.zig");
const mla = glm.loop_mla;
const Kernels = glm.loop_kernels.Kernels;

const scale: f32 = 1.0 / 16.0;

/// One launch's device buffers, uploaded from a case's inputs.
const Device = struct {
    list: [9]cuda.DeviceBuffer = undefined,
    n: usize = 0,

    fn put(d: *Device, gpu: check.Gpu, bytes: []const u8) !u64 {
        d.list[d.n] = try cuda.DeviceBuffer.fromHost(gpu.d, if (bytes.len == 0) &.{0} else bytes);
        d.n += 1;
        return d.list[d.n - 1].ptr;
    }

    fn deinit(d: *Device) void {
        for (d.list[0..d.n]) |*b| b.free();
    }
};

/// The device's output of one launch of `in` (`which` attend), downloaded.
fn run(gpu: check.Gpu, k: *const Kernels, s: cuda.Stream, in: mla.Inputs, sh: mla.Shape, which: glm.loop_kernels.Attend) ![]f32 {
    var dev: Device = .{};
    defer dev.deinit();
    const b: glm.loop_kernels.Buffers = .{
        .q_lat = try dev.put(gpu, std.mem.sliceAsBytes(in.q_lat)),
        .q_rope = try dev.put(gpu, std.mem.sliceAsBytes(in.q_rope)),
        .rows = try dev.put(gpu, std.mem.sliceAsBytes(in.rows)),
        .keys = try dev.put(gpu, std.mem.sliceAsBytes(in.keys)),
        .nkeys = try dev.put(gpu, std.mem.sliceAsBytes(in.nkeys)),
        .full = try dev.put(gpu, std.mem.sliceAsBytes(in.full)),
        .ring = try dev.put(gpu, std.mem.sliceAsBytes(in.ring)),
        .partial = blk: {
            const p = try gpu.gpa.alloc(u8, sh.partialFloats() * 4);
            defer gpu.gpa.free(p);
            @memset(p, 0xff);
            break :blk try dev.put(gpu, p);
        },
        .out = blk: {
            const o = try gpu.gpa.alloc(u8, sh.outFloats() * 4);
            defer gpu.gpa.free(o);
            @memset(o, 0xff);
            break :blk try dev.put(gpu, o);
        },
    };
    try k.attendMerge(s, sh, b, which);
    try s.synchronize();
    const out = try gpu.gpa.alloc(f32, sh.outFloats());
    errdefer gpu.gpa.free(out);
    try dev.list[8].download(0, std.mem.sliceAsBytes(out));
    return out;
}

fn batchCase(gpa: std.mem.Allocator, dual: bool) !cases.Case {
    const shape: mla.Shape = .{ .rows = 6, .heads = 64, .max_ctx = 2304, .ring_cap = 128 + 6, .window = 128, .topk = 2048, .dual = dual, .scale = scale };
    const rows = [_]mla.Row{ .{ .slot = 0, .pos = 0 }, .{ .slot = 1, .pos = 40 }, .{ .slot = 0, .pos = 300 }, .{ .slot = 1, .pos = 2200 }, .{ .slot = 0, .pos = 129 }, .{ .slot = 1, .pos = 1500 } };
    const want = [_]u32{ 1, 41, 129, 2048, 0, 777 };
    return cases.make(gpa, 0x64657669 + @as(u64, @intFromBool(dual)), shape, 2, &rows, &want);
}

/// The ring after a later pass stores `rows` new key rows, as ring_put leaves it on the device.
fn stored(gpu: check.Gpu, k: *const Kernels, s: cuda.Stream, ring: []const u16, src: []const u16, rows: []const mla.Row, window: u32, cap: u32) ![]u16 {
    var dev: Device = .{};
    defer dev.deinit();
    const r = try dev.put(gpu, std.mem.sliceAsBytes(ring));
    try k.ringPut(s, try dev.put(gpu, std.mem.sliceAsBytes(src)), try dev.put(gpu, std.mem.sliceAsBytes(rows)), r, @intCast(rows.len), window, cap);
    try s.synchronize();
    const out = try gpu.gpa.dupe(u16, ring);
    errdefer gpu.gpa.free(out);
    try dev.list[0].download(0, std.mem.sliceAsBytes(out));
    return out;
}

pub fn runAll(gpu: check.Gpu) !void {
    var k = try Kernels.load(gpu.d);
    defer k.unload();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    const a = gpu.gpa;
    for ([_]bool{ false, true }) |dual| {
        var c = try batchCase(a, dual);
        defer c.deinit();
        const got = try run(gpu, &k, s, c.inputs(), c.shape, .serve);
        defer a.free(got);
        const want = try a.alloc(f32, c.shape.outFloats());
        defer a.free(want);
        try mla.attend(a, c.inputs(), c.shape, want, .none);
        try check.sameBytes(if (dual) "glm-loop-mla later pass vs lane model" else "glm-loop-mla cycle 0 vs lane model", cases.bytes(got), cases.bytes(want));
        const per = @as(usize, c.shape.heads) * mla.lat;
        for (0..c.shape.rows) |r| {
            const in, const sh = c.alone(@intCast(r));
            const one = try run(gpu, &k, s, in, sh, .serve);
            defer a.free(one);
            try check.sameBytes("glm-loop-mla row alone (M=1) vs its batch row", cases.bytes(one), cases.bytes(got[r * per ..][0..per]));
        }
        for ([_]struct { glm.loop_kernels.Attend, mla.Fault }{ .{ .control_order, .reversed_keys }, .{ .control_pbf16, .p_bf16 } }) |ctl| {
            const bad = try run(gpu, &k, s, c.inputs(), c.shape, ctl[0]);
            defer a.free(bad);
            try check.expect(!std.mem.eql(u8, cases.bytes(bad), cases.bytes(got)), "glm-loop-mla control {s} matched the served bytes", .{@tagName(ctl[0])});
            try mla.attend(a, c.inputs(), c.shape, want, ctl[1]);
            try check.sameBytes("glm-loop-mla control vs its model fault", cases.bytes(bad), cases.bytes(want));
        }
    }
    check.pass("glm-loop-mla: lane-model bytes on cycle 0 and later passes, rows alone equal the batch, controls caught", .{});
    const shape: mla.Shape = .{ .rows = 16, .heads = 64, .max_ctx = 1024, .ring_cap = 128 + 16, .window = 128, .topk = 512, .dual = true, .scale = scale };
    var ch = try cases.chunk(a, 0x646368, shape, 200, 100);
    defer ch.deinit();
    const ring = ch.case.ring[0 .. @as(usize, shape.ring_cap) * mla.width];
    const prompt_ring = try stored(gpu, &k, s, ring, ch.new_rows, ch.case.rows, shape.window, shape.ring_cap);
    defer a.free(prompt_ring);
    var in = ch.case.inputs();
    in.ring = prompt_ring;
    const prompt = try run(gpu, &k, s, in, shape, .serve);
    defer a.free(prompt);
    var decode_ring = try a.dupe(u16, ring);
    defer a.free(decode_ring);
    const per = @as(usize, shape.heads) * mla.lat;
    for (0..shape.rows) |r| {
        const next = try stored(gpu, &k, s, decode_ring, ch.new_rows[r * mla.width ..][0..mla.width], ch.case.rows[r..][0..1], shape.window, shape.ring_cap);
        a.free(decode_ring);
        decode_ring = next;
        var one, const sh = ch.case.alone(@intCast(r));
        one.ring = decode_ring;
        const out = try run(gpu, &k, s, one, sh, .serve);
        defer a.free(out);
        try check.sameBytes("glm-loop-mla chunk row vs the row decoded alone", cases.bytes(prompt[r * per ..][0..per]), cases.bytes(out));
    }
    check.pass("glm-loop-mla: a later pass's 16-row chunk equals its rows decoded one by one across the ring's wrap", .{});
}
