//! One-row global attention keeps its ABI and key walk while assigning one threadgroup per query head.
const std = @import("std");
const mtl = @import("metal");
const attention = @import("attention.zig");
const p = @import("attention_plan.zig");
const t = std.testing;

fn buffer(i: usize) mtl.Buffer {
    return .{ .id = @ptrFromInt(4096 * (i + 1)) };
}
fn ref(i: usize) attention.Ref {
    return .{ .buf = buffer(i), .off = 64 + i * 32 };
}
fn kernels() attention.Kernels {
    var k: attention.Kernels = undefined;
    inline for (.{ "prep", "prep_tree", "prep_batched", "decode", "decode_tree", "decode_gqa", "decode_gqa_batched", "rel_table", "decode_cached", "decode_gqa_cached", "sliding_prompt", "merge", "prompt", "prompt_tree_prefix", "prompt_tree_tail" }, 0..) |name, i| {
        @field(k, name) = .{ .id = @ptrFromInt(65536 + 4096 * i) };
    }
    if (@hasField(attention.Kernels, "prompt_decode")) k.prompt_decode = .{ .id = @ptrFromInt(131072) };
    k.units = false;
    return k;
}
const Call = struct {
    pipe: mtl.Pipeline = undefined,
    refs: [16]attention.Ref = undefined,
    bound: u16 = 0,
    args: [64]u8 = @splat(0),
    arg_slot: usize = 0,
    arg_bytes: usize = 0,
    grid: mtl.Size = mtl.Size.of(0, 0, 0),
    threads: mtl.Size = mtl.Size.of(0, 0, 0),
};
const Recorder = struct {
    current: Call = .{},
    calls: [2]Call = undefined,
    count: usize = 0,
    barriers: usize = 0,
    pub fn setPipeline(r: *Recorder, pipe: mtl.Pipeline) void {
        r.current.pipe = pipe;
    }
    pub fn setBuffer(r: *Recorder, buf: mtl.Buffer, off: usize, slot: usize) void {
        r.current.refs[slot] = .{ .buf = buf, .off = off };
        r.current.bound |= @as(u16, 1) << @intCast(slot);
    }
    pub fn setValue(r: *Recorder, value: anytype, slot: usize) void {
        const bytes = std.mem.asBytes(&value);
        @memcpy(r.current.args[0..bytes.len], bytes);
        r.current.arg_slot = slot;
        r.current.arg_bytes = bytes.len;
    }
    pub fn dispatchGroups(r: *Recorder, grid: mtl.Size, threads: mtl.Size) void {
        r.current.grid = grid;
        r.current.threads = threads;
        r.calls[r.count] = r.current;
        r.count += 1;
        r.current = .{};
    }
    pub fn barrier(r: *Recorder) void {
        r.barriers += 1;
    }
};

test "decode heads recording keeps main partial ABI and launches 24 query heads" {
    const k = kernels();
    for ([_]usize{ 2048, 8192, 16384, 16385 }) |keys| {
        const layer = p.Layer.global(@intCast(keys));
        const stride = p.slotsFor(layer, keys);
        var rec = Recorder{};
        const meta = attention.RowMeta{ .pos = ref(0), .seg_of = ref(1), .segs = ref(2), .prompt_segs = ref(3) };
        try attention.attend(&k, &rec, .{ .rows = 1, .last_pos = @intCast(keys - 1) }, layer, stride, 0, meta, ref(4), .{ .k = ref(5), .v = ref(6) }, ref(7), ref(8), ref(9), ref(10), ref(11), ref(12), ref(13));
        try t.expectEqual(@as(usize, 2), rec.count);
        try t.expectEqual(@as(usize, 1), rec.barriers);
        const walk = rec.calls[0];
        try t.expectEqual(mtl.Size.of(1, 24, stride), walk.grid);
        try t.expectEqual(mtl.Size.of(256, 1, 1), walk.threads);
        if (@hasField(attention.Kernels, "prompt_decode")) try t.expectEqual(k.prompt_decode.id, walk.pipe.id);
        const args = p.PromptArgs{ .heads = 24, .kv_heads = 8, .ring = layer.ring, .chunk = 16384, .c0 = 0, .chunks = stride, .scale = 1.0 / @sqrt(@as(f32, 128)) };
        try t.expectEqual(@as(usize, 8), walk.arg_slot);
        try t.expectEqualSlices(u8, std.mem.asBytes(&args), walk.args[0..walk.arg_bytes]);
        const refs = [_]attention.Ref{ ref(4), ref(5), ref(6), ref(7), ref(8), ref(3), ref(9), ref(10) };
        for (refs, 0..) |want, i| {
            try t.expectEqual(want.buf.id, walk.refs[i].buf.id);
            try t.expectEqual(want.off, walk.refs[i].off);
        }
        const merge = rec.calls[1];
        try t.expectEqual(k.merge.id, merge.pipe.id);
        try t.expectEqual(mtl.Size.of(24, 1, 1), merge.grid);
        const ma = p.MergeArgs{ .heads = 24, .window = 0, .chunk = 16384, .c0 = 0, .chunks = stride, .subs = 1 };
        try t.expectEqualSlices(u8, std.mem.asBytes(&ma), merge.args[0..merge.arg_bytes]);
    }
}

const fixture = @import("../../../../tests/contract/inkling2_decode_fixture.zig");
const raw = @embedFile("../../../../kernels/metal/inkling2/prompt_attention.metal");

test "decode heads source keeps every floating instruction and fragment row" {
    const canonical = try fixture.canonical(t.allocator, raw);
    defer t.allocator.free(canonical);
    try t.expectEqualStrings(fixture.body(fixture.baseline), canonical);
    const marker = "// 128 (row, head) pairs";
    try t.expectEqualStrings(fixture.baseline[0..std.mem.indexOf(u8, fixture.baseline, marker).?], raw[0..std.mem.indexOf(u8, raw, marker).?]);
    const tree = "\nstruct InkPromptTreeArgs";
    try t.expectEqualStrings(fixture.baseline[std.mem.indexOf(u8, fixture.baseline, tree).?..], raw[std.mem.indexOf(u8, raw, tree).?..]);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(fixture.baseline, &digest, .{});
    try t.expectEqualStrings(fixture.baseline_sha256, &std.fmt.bytesToHex(digest, .lower));
    for (0..24) |qh| {
        const kv = qh / 3;
        const pair = qh % 3;
        try t.expectEqual(qh, kv * 3 + pair);
        try t.expect(pair < 3 and pair < 16);
    }
    for ([_]usize{ 2048, 8192, 16384 }) |keys| {
        var visits: usize = 0;
        var kt: usize = 0;
        while (kt < keys) : (kt += 64) {
            try t.expectEqual(visits * 64, kt);
            try t.expectEqual(kt / 1024, (kt / 64) / 16);
            visits += 1;
        }
        try t.expectEqual(keys / 64, visits);
    }
}

test "decode heads tile-order control changes the actual shared walk" {
    const bad = try fixture.reorder(t.allocator, raw);
    defer t.allocator.free(bad);
    const canonical = try fixture.canonical(t.allocator, bad);
    defer t.allocator.free(canonical);
    try t.expect(!std.mem.eql(u8, fixture.body(fixture.baseline), canonical));
    try t.expectEqual(@as(usize, 1), std.mem.count(u8, bad, "const uint delta = step - b_lo;"));
}

test "decode heads assembled source receipt" {
    const src = @import("inkling2_metal");
    for ([_][]const u8{ src.prompt_attention, src.prompt_attention_pre_m5 }, [_][]const u8{ "prompt_attention", "prompt_attention_pre_m5" }) |text, name| {
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(text, &digest, .{});
        std.debug.print("RECEIPT {s} {d} {s}\n", .{ name, text.len, std.fmt.bytesToHex(digest, .lower) });
    }
}

test "decode heads current scalar split differs when the online peak rises" {
    const bf16 = @import("bf16_round");
    const weight: f32 = @exp2(@as(f32, -1.5) * @as(f32, 1.4426950408889634));
    const rounded = bf16.round32(weight);
    const prompt = bf16.round32((rounded / ((rounded + 1) + 1)) * 0.5);
    const scalar = bf16.round32((weight / ((weight + 1) + 1)) * 0.5);
    try t.expectEqual(@as(f32, 0.050048828125), prompt);
    try t.expectEqual(@as(f32, 0.05029296875), scalar);
    try t.expect(prompt != scalar);
}

const cg = @import("core").contract.gates;
const cs = @import("core").contract.spec;
const GateRig = struct {
    data: [8]u8 = @splat(0),
    pub fn outputBytes(r: *GateRig) ![]const u8 {
        return &r.data;
    }
    pub fn inputBytes(_: *GateRig) ![]const u8 {
        return &.{};
    }
    pub fn intact(_: *GateRig) !bool {
        return true;
    }
    pub fn overlap(_: *GateRig) bool {
        return false;
    }
};
const GateProbe = struct {
    rig: GateRig = .{},
    broken: bool,
    requested: usize = 0,
    actual: usize = 0,
    const values = [4]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64), 1 };
    pub fn prepare(p_: *GateProbe, shape: cs.Shape, fill: cg.Fill, _: u64) !bool {
        p_.requested = shape.rows;
        if (p_.broken and shape.rows != 1) return false;
        p_.actual = fixture.gateRows(shape.rows, fill == .nonfinite) orelse return false;
        return true;
    }
    pub fn run(p_: *GateProbe) !void {
        for (values, 0..) |v, i| std.mem.writeInt(u16, p_.rig.data[i * 2 ..][0..2], cs.toBf16(@floatCast(v)), .little);
    }
    pub fn count(_: *GateProbe) usize {
        return values.len;
    }
    pub fn reference(_: *GateProbe, want: []f64, mag: []f64) !void {
        @memcpy(want, &values);
        @memset(mag, 0);
    }
    fn depth(_: cs.Shape) usize {
        return 0;
    }
    const vt = cg.hooks(GateProbe);
};

test "decode heads real nonfinite gate exercises one row rather than refusing its five-row hint" {
    const old_quiet = cg.quiet;
    cg.quiet = true;
    defer cg.quiet = old_quiet;
    var probe = GateProbe{ .broken = true };
    const spec = cs.Spec{ .name = "one-row fixture", .accum = .none, .depth = GateProbe.depth, .out = .bf16, .served = &.{.{ .rows = 1, .n = 24 * 128, .k = 2048 }} };
    const kernel = cg.Kernel{ .spec = spec, .ctx = &probe, .vt = &GateProbe.vt };
    try t.expectEqual(cg.Verdict.fail, try cg.nonfinite(t.allocator, kernel, 1));
    try t.expectEqual(@as(usize, 5), probe.requested);
    probe.broken = false;
    try t.expectEqual(cg.Verdict.pass, try cg.nonfinite(t.allocator, kernel, 1));
    try t.expectEqual(@as(usize, 1), probe.actual);
    try t.expectEqual(@as(?usize, null), fixture.gateRows(5, false));
}
