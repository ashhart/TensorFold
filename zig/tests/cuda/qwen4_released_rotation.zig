//! Released Qwen4 exactness and commit timing on the serving engine, one model owner at a time.
const std = @import("std");
const C = @import("cuda");
const F = @import("qwen4").family;
const L = @import("lanes");
const G = F.cuda_gpu.Gpu(C);
const E = F.engine.Engine(G);
const B = G.Storage;
const D = F.cuda_draw.Drawer(C, L, B);
const Loader = @import("qwen4_tests.zig").Loader;
const Snap = @import("qwen4").family.snapshot.Snapshot(B);
const Hash = std.crypto.hash.sha2.Sha256;
const check = @import("check.zig");
const Expected = struct {
    seed: usize,
    rep: usize,
    accept: usize,
    verify: []const u8,
    picks: []const u8,
    state: []const u8,
    next: []const u8,
    next_picks: []const u8,
};

// Distinct sequences from the Color and Geography output IDs in docs/receipts/qwen4-b70-tfq/ultra-vulkan-greedy.json.
const inputs = [2][16]u32{
    .{ 3605, 25, 561, 1829, 2438, 369, 3428, 5634, 440, 3619, 20608, 1680, 430, 2854, 11, 18654 },
    .{ 15979, 20915, 471, 7526, 17415, 303, 279, 1814, 11, 17661, 883, 799, 28223, 314, 8964, 579 },
};

fn read(_: *B, buffer: B.Buffer, out: []u8) !void {
    try buffer.download(0, out);
}
const Gate = F.device_gate.Gate(G, D, L, read);

fn hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    Hash.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn hashView(a: std.mem.Allocator, b: *B, h: *Hash, v: E.State.View, n: usize) !void {
    if (n == 0) return;
    if (n > v.len) return error.Qwen4DeviceStateRange;
    const words = try a.alloc(u8, n);
    defer a.free(words);
    try b.read(v.buffer, v.offset, words);
    h.update(words);
}

fn stateHash(a: std.mem.Allocator, s: *E.State) ![64]u8 {
    var h = Hash.init(.{});
    h.update(std.mem.sliceAsBytes(s.history()));
    for (s.layout.layers[0..s.layout.count]) |layer| {
        try hashView(a, s.backend, &h, try s.current(layer.conv), layer.conv.bytes);
        if (layer.recurrent.bytes != 0) {
            const recurrent = if (s.hasFrameRotation()) try s.recurrentCurrent(layer.recurrent) else try s.current(layer.recurrent);
            try hashView(a, s.backend, &h, recurrent, layer.recurrent.bytes);
        }
        try hashView(a, s.backend, &h, try s.current(layer.ple), layer.ple.bytes);
        if (layer.key.bytes == 0) continue;
        const kv = s.pos * s.c.kv_heads * s.c.head_dim * @sizeOf(u16);
        const index = s.pos * s.c.index_dim * @sizeOf(u16);
        const pooled = s.pos / s.c.index_ratio * s.c.index_dim * @sizeOf(u16);
        for ([_]struct { offset: usize, bytes: usize }{
            .{ .offset = layer.key.offset, .bytes = kv },
            .{ .offset = layer.value.offset, .bytes = kv },
            .{ .offset = layer.index.offset, .bytes = index },
            .{ .offset = layer.pooled.offset, .bytes = pooled },
        }) |range| try hashView(a, s.backend, &h, try s.kv(.{ .offset = range.offset, .bytes = range.bytes }), range.bytes);
    }
    return std.fmt.bytesToHex(h.finalResult(), .lower);
}

fn caseRun(gpu: check.Gpu, gate: *Gate, slot: *E.Slot, snap: *Snap, seed: usize, rep: usize, accepted: usize, expected: ?Expected) !void {
    const ids = &inputs[1 - seed];
    try snap.restore(&slot.state, @splat(0x56));
    var mem: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer mem.deinit();
    gate.a = mem.allocator();
    const verify = try gate.one(slot, ids);
    const verify_hash = hex(std.mem.sliceAsBytes(verify.logits));
    const picks_hash = hex(std.mem.sliceAsBytes(verify.picks));
    if (expected) |want| {
        if (want.seed != seed or want.rep != rep or want.accept != accepted) return error.Qwen4ReleasedCaseOrder;
        if (!std.mem.eql(u8, want.verify, &verify_hash) or !std.mem.eql(u8, want.picks, &picks_hash)) {
            std.debug.print("FAIL released verification seed={d} rep={d} accepted={d} verify={s} picks={s}\n", .{ seed, rep, accepted, &verify_hash, &picks_hash });
            return error.Qwen4ReleasedVerificationMismatch;
        }
    }
    var start = try C.Event.init(gpu.d, true);
    defer start.deinit();
    var end = try C.Event.init(gpu.d, true);
    defer end.deinit();
    try start.record(slot.state.backend.stream);
    try gate.e.keep(slot, accepted);
    try end.record(slot.state.backend.stream);
    try end.synchronize();
    const commit_ms = try C.Event.elapsedMs(start, end);
    const state = try stateHash(gpu.gpa, &slot.state);
    if (expected) |want| if (!std.mem.eql(u8, want.state, &state)) {
        std.debug.print("FAIL released committed state seed={d} rep={d} accepted={d} state={s}\n", .{ seed, rep, accepted, &state });
        return error.Qwen4ReleasedStateMismatch;
    };
    const subsequent = try gate.one(slot, ids[accepted % ids.len ..][0..1]);
    const next_hash = hex(std.mem.sliceAsBytes(subsequent.logits));
    const next_picks = hex(std.mem.sliceAsBytes(subsequent.picks));
    if (expected) |want| if (!std.mem.eql(u8, want.next, &next_hash) or !std.mem.eql(u8, want.next_picks, &next_picks)) {
        std.debug.print("FAIL released subsequent decode seed={d} rep={d} accepted={d} next={s} picks={s}\n", .{ seed, rep, accepted, &next_hash, &next_picks });
        return error.Qwen4ReleasedDecodeMismatch;
    };
    try gate.e.keep(slot, 1);
    const mode = if (slot.state.hasFrameRotation()) "split" else "resident";
    std.debug.print("RELEASE_CASE mode={s} seed={d} rep={d} accept={d} verify={s} picks={s} state={s} next={s} next_picks={s} commit_ms={d}\n", .{
        mode,       seed,        rep,       accepted, &verify_hash, &picks_hash, &state,
        &next_hash, &next_picks, commit_ms,
    });
}

pub fn run(gpu: check.Gpu, model: []const u8, split: bool, reference: ?[]const u8) !void {
    if (split != (reference != null)) return error.Qwen4ReleasedReferenceRequired;
    var receipts: std.heap.ArenaAllocator = .init(gpu.gpa);
    defer receipts.deinit();
    const want: []const Expected = if (reference) |path| blk: {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(gpu.io, path, receipts.allocator(), .limited(1 << 20));
        const doc = try std.json.parseFromSlice([]Expected, receipts.allocator(), bytes, .{});
        if (doc.value.len != 104) return error.Qwen4ReleasedCaseCount;
        break :blk doc.value;
    } else &.{};
    var case_index: usize = 0;
    var stream = try C.Stream.init(gpu.d, true);
    defer stream.deinit();
    var storage: B = .{ .driver = gpu.d, .context = gpu.ctx, .stream = stream };
    var p: F.Problem = .{};
    const room = (try gpu.ctx.memInfo()).free;
    // The separate drawer, capture buffer and committed-state snapshot need an additional bounded allocation.
    const e = E.open(gpu.gpa, gpu.io, model, &storage, .{
        .capacity = 1024,
        .window = 16,
        .streams = 1,
        .budget = room -| (256 << 20),
        .frame_rotation = if (split) .enabled else .disabled,
        .frame_rotation_metrics = true,
    }, &p, Loader{}) catch |err| {
        std.debug.print("RELEASE_OPEN_REFUSED mode={s} field={s} error={t}\n", .{ if (split) "split" else "resident", p.name(), err });
        return err;
    };
    defer e.close() catch {};
    var drawer = try D.load(&storage, e.c.vocab, 16, 1, C.kernels.sample, C.kernels.torch_argmax);
    defer drawer.close() catch {};
    const buffer = try storage.allocate(16 * e.c.vocab * @sizeOf(u16));
    defer {
        storage.drain() catch unreachable;
        storage.release(buffer);
    }
    var gate: Gate = .{ .a = gpu.gpa, .e = e, .d = &drawer, .buffer = buffer };
    const slot = try e.lease();
    defer e.release(slot) catch {};
    for (inputs, 0..) |seed_ids, seed| {
        try slot.state.reset();
        try e.forward(&.{.{ .state = &slot.state, .tokens = &seed_ids, .commit_mode = .full_or_zero }}, E.NoDraw{}, &p);
        try e.keep(slot, seed_ids.len);
        var snap = try Snap.open(gpu.gpa, &slot.state, @splat(0x56), (try gpu.ctx.memInfo()).free);
        defer snap.close() catch {};
        try snap.capture(&slot.state, @splat(0x56));
        // Exercise partial allocations once before scored repeats; the persistent projection owner is warmed.
        try caseRun(gpu, &gate, slot, &snap, seed, 0, 8, if (split) want[case_index] else null);
        case_index += 1;
        for (1..4) |rep| {
            for (0..17) |i| {
                const accepted = if (rep % 2 == 0) 16 - i else i;
                try caseRun(gpu, &gate, slot, &snap, seed, rep, accepted, if (split) want[case_index] else null);
                case_index += 1;
            }
        }
    }
    if (case_index != 104) return error.Qwen4ReleasedCaseCount;
    std.debug.print("PASS Qwen4 released gate mode={s}: 102 scored cases, 17 acceptance counts, two seed sequences\n", .{if (split) "split" else "resident"});
}
