//! The forward against the oracle byte for byte, padded and not; cached decode against full reruns; refusals.
const std = @import("std");
const cfg = @import("config.zig");
const layout = @import("layout.zig");
const weights = @import("weights.zig");
const encoder = @import("encoder.zig");
const decoder = @import("decoder.zig");
const alignment = @import("alignment.zig");
const oracle = @import("oracle.zig");
const fixture = @import("fixture.zig");
const t = std.testing;

const Model = struct {
    arena: std.heap.ArenaAllocator,
    c: cfg.Config,
    w: weights.Weights,

    fn init(json: []const u8, seed: u64) !*Model {
        const m = try t.allocator.create(Model);
        m.arena = .init(t.allocator);
        errdefer {
            m.arena.deinit();
            t.allocator.destroy(m);
        }
        const a = m.arena.allocator();
        m.c = try fixture.parse(json);
        const image = try fixture.image(a, m.c, seed, .{ .counters = true });
        const store = try a.create(weights.Store);
        store.* = .{};
        var p: layout.Problem = .{};
        weights.load(a, m.c, image, store, &p) catch |e| {
            std.debug.print("fixture refused: {s}\n", .{p.text()});
            return e;
        };
        m.w = try weights.bind(a, m.c, store);
        return m;
    }

    fn deinit(m: *Model) void {
        m.arena.deinit();
        t.allocator.destroy(m);
    }
};

fn expectBytes(want: []const f32, got: []const f32) !void {
    try t.expectEqual(want.len, got.len);
    for (want, got, 0..) |x, y, i| if (@as(u32, @bitCast(x)) != @as(u32, @bitCast(y))) {
        std.debug.print("element {d}: want {e} (0x{x}), got {e} (0x{x})\n", .{ i, x, @as(u32, @bitCast(x)), y, @as(u32, @bitCast(y)) });
        return error.BytesDiffer;
    };
}

/// Every element a bf16 value (the low 16 bits of its fp32 clear): the forward stores nothing finer.
fn expectBf16(xs: []const f32) !void {
    for (xs) |x| try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(x)) & 0xffff);
}

fn parity(json: []const u8, seed: u64, frames: usize, valid: usize, ids: []const u32) !void {
    const a = t.allocator;
    const m = try Model.init(json, seed);
    defer m.deinit();
    const c = m.c;
    const mel = try fixture.mel(a, frames, c.encoder.mels, seed + 1);
    defer a.free(mel);
    const tap = c.alignment.boundary_layer;
    const enc = try encoder.encode(a, c, &m.w, mel, frames, valid, &.{tap});
    defer enc.deinit(a);
    const ref = try oracle.encoder(a, c, &m.w, mel, frames, valid, tap);
    defer for (ref) |r| a.free(r);
    try expectBytes(ref[0], enc.hidden);
    try expectBytes(ref[1], enc.taps[0].?);
    try expectBf16(enc.hidden);
    try t.expectEqual(c.encoder.frames(valid), enc.valid);
    const want = try oracle.logits(a, c, &m.w, enc.hidden, enc.frames, enc.valid, ids);
    defer a.free(want);
    var st = try decoder.State.init(a, c, &m.w, enc.hidden, enc.frames, enc.valid);
    defer st.deinit(a);
    const got = try a.alloc(f32, ids.len * c.decoder.vocab);
    defer a.free(got);
    // the prompt in one pass, then one token at a time, as generation feeds them
    const split = @min(ids.len, 3);
    try st.forward(a, ids[0..split], got[0 .. split * c.decoder.vocab]);
    for (split..ids.len) |i| try st.forward(a, ids[i .. i + 1], got[i * c.decoder.vocab ..][0..c.decoder.vocab]);
    try expectBytes(want, got);
    try expectBf16(got);
}

test "the tiny release-shaped model equals the oracle byte for byte, unpadded" {
    try parity(fixture.tiny, 11, 37, 37, &.{ 13, 5, 9, 0, 39, 22, 7 });
}

test "the tiny model equals the oracle with padded mel frames masked out" {
    try parity(fixture.tiny, 12, 45, 29, &.{ 13, 1, 2, 3, 4 });
}

test "every flag flipped (biases, untied head, explicit head_dim, GQA 3:1) equals the oracle" {
    try parity(fixture.flipped, 13, 23, 23, &.{ 5, 32, 0, 17, 17, 4 });
    try parity(fixture.flipped, 14, 30, 11, &.{ 5, 6 });
}

test "a padded batch row equals the same audio unpadded: rows, logits and the decoder's keys" {
    const a = t.allocator;
    const m = try Model.init(fixture.tiny, 21);
    defer m.deinit();
    const c = m.c;
    const valid = 26;
    const full = try fixture.mel(a, 40, c.encoder.mels, 22);
    defer a.free(full);
    const padded = try encoder.encode(a, c, &m.w, full, 40, valid, &.{});
    defer padded.deinit(a);
    const alone = try encoder.encode(a, c, &m.w, full[0 .. valid * c.encoder.mels], valid, valid, &.{});
    defer alone.deinit(a);
    try t.expectEqual(alone.frames, padded.valid);
    try expectBytes(alone.hidden, padded.hidden[0 .. alone.frames * c.encoder.hidden]);
    const ids = [_]u32{ 13, 8, 30 };
    var lp: [3 * 40]f32 = undefined;
    var la: [3 * 40]f32 = undefined;
    var sp = try decoder.State.init(a, c, &m.w, padded.hidden, padded.frames, padded.valid);
    defer sp.deinit(a);
    try sp.forward(a, &ids, &lp);
    var sa = try decoder.State.init(a, c, &m.w, alone.hidden, alone.frames, alone.valid);
    defer sa.deinit(a);
    try sa.forward(a, &ids, &la);
    try expectBytes(&la, &lp);
}

test "greedy decoding from the cache equals rerunning the whole prefix each step" {
    const a = t.allocator;
    const m = try Model.init(fixture.tiny, 31);
    defer m.deinit();
    const c = m.c;
    const v = c.decoder.vocab;
    const mel = try fixture.mel(a, 33, c.encoder.mels, 32);
    defer a.free(mel);
    const enc = try encoder.encode(a, c, &m.w, mel, 33, 33, &.{});
    defer enc.deinit(a);
    var st = try decoder.State.init(a, c, &m.w, enc.hidden, enc.frames, enc.valid);
    defer st.deinit(a);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(a);
    try ids.appendSlice(a, &.{ c.tokens.decoder_start, 4 });
    const row = try a.alloc(f32, 2 * v);
    defer a.free(row);
    try st.forward(a, ids.items, row);
    var next = decoder.argmax(row[v..]);
    for (0..6) |_| {
        try ids.append(a, next);
        const fresh = try oracle.logits(a, c, &m.w, enc.hidden, enc.frames, enc.valid, ids.items);
        defer a.free(fresh);
        try st.forward(a, ids.items[ids.items.len - 1 ..], row[0..v]);
        try expectBytes(fresh[(ids.items.len - 1) * v ..], row[0..v]);
        next = decoder.argmax(row[0..v]);
    }
    var b: [40]u16 = undefined;
    decoder.bits(row[0..v], &b);
    for (row[0..v], b) |x, h| try t.expectEqual(@as(u32, @bitCast(x)), @as(u32, h) << 16);
}

test "the forward refuses what the reference would not run" {
    const a = t.allocator;
    const m = try Model.init(fixture.tiny, 41);
    defer m.deinit();
    const c = m.c;
    const mel = try fixture.mel(a, 20, c.encoder.mels, 42);
    defer a.free(mel);
    try t.expectError(error.NoAudio, encoder.encode(a, c, &m.w, mel, 20, 0, &.{}));
    try t.expectError(error.NoAudio, encoder.encode(a, c, &m.w, mel, 20, 21, &.{}));
    try t.expectError(error.BadMelShape, encoder.encode(a, c, &m.w, mel[1..], 20, 20, &.{}));
    try t.expectError(error.TooManyTaps, encoder.encode(a, c, &m.w, mel, 20, 20, &.{ 0, 1, 1 }));
    const enc = try encoder.encode(a, c, &m.w, mel, 20, 20, &.{});
    defer enc.deinit(a);
    var st = try decoder.State.init(a, c, &m.w, enc.hidden, enc.frames, enc.valid);
    defer st.deinit(a);
    var row: [40]f32 = undefined;
    try t.expectError(error.TokenPastVocab, st.forward(a, &.{40}, &row));
    try t.expectError(error.BadLogitsShape, st.forward(a, &.{ 1, 2 }, &row));
    st.pos = c.decoder.max_pos;
    try t.expectError(error.PastMaxPositions, st.forward(a, &.{1}, &row));
    try t.expectError(error.BadEncoderShape, decoder.State.init(a, c, &m.w, enc.hidden[1..], enc.frames, enc.valid));
}

test "alignment heads: CTC logits are the fp32 conv of the tap; padded frames get zero boundary logits" {
    const a = t.allocator;
    const m = try Model.init(fixture.tiny, 51);
    defer m.deinit();
    const c = m.c;
    const al = c.alignment;
    const valid = 27;
    const frames = 35;
    const mel = try fixture.mel(a, frames, c.encoder.mels, 52);
    defer a.free(mel);
    // the processor pads with zeros: padded frames of the features are 0
    @memset(mel[valid * c.encoder.mels ..], 0);
    const enc = try encoder.encode(a, c, &m.w, mel, frames, valid, &.{ al.timestamp_layer, al.boundary_layer });
    defer enc.deinit(a);
    const ctc = try alignment.timestampLogits(a, c, &m.w, enc.taps[0].?, enc.frames);
    defer a.free(ctc);
    try t.expectEqual(enc.frames * al.vocab, ctc.len);
    var acc: f64 = m.w.alignment.ctc.b.?[3];
    for (0..c.encoder.hidden) |k| acc += @as(f64, enc.taps[0].?[2 * c.encoder.hidden + k]) * @as(f64, m.w.alignment.ctc.w[3 * c.encoder.hidden + k]);
    try t.expectEqual(@as(f32, @floatCast(acc)), ctc[2 * al.vocab + 3]);
    const padded = try alignment.boundaryLogits(a, c, &m.w, enc.taps[1].?, enc.frames, mel, frames, valid);
    defer a.free(padded);
    const want = try oracle.boundary(a, c, &m.w, enc.taps[1].?, enc.frames, mel, frames, valid);
    defer a.free(want);
    try expectBytes(want, padded);
    for (padded[valid * 2 ..]) |x| try t.expectEqual(@as(f32, 0), @abs(x));
    // the same audio unpadded, its mask all ones: equal logits on every real frame
    const alone = try encoder.encode(a, c, &m.w, mel[0 .. valid * c.encoder.mels], valid, valid, &.{al.boundary_layer});
    defer alone.deinit(a);
    const own = try alignment.boundaryLogits(a, c, &m.w, alone.taps[0].?, alone.frames, mel[0 .. valid * c.encoder.mels], valid, valid);
    defer a.free(own);
    try expectBytes(own, padded[0 .. valid * 2]);
    // without a mask the GroupNorm is torch's fused one; finite and of the same shape
    const unmasked = try alignment.boundaryLogits(a, c, &m.w, alone.taps[0].?, alone.frames, mel[0 .. valid * c.encoder.mels], valid, null);
    defer a.free(unmasked);
    for (unmasked, own) |x, y| {
        try t.expect(std.math.isFinite(x));
        try t.expectApproxEqAbs(y, x, 1e-3 * (1 + @abs(y)));
    }
}

test "the word boundary head equals the oracle for the flipped fixture, mask all ones, frames past the encoder's" {
    const a = t.allocator;
    const m = try Model.init(fixture.flipped, 61);
    defer m.deinit();
    const c = m.c;
    // 6 encoder frames x 4 subframes cover 24 of the 23 mel frames: the spread is cut to the features' length
    const frames = 23;
    const mel = try fixture.mel(a, frames, c.encoder.mels, 62);
    defer a.free(mel);
    const enc = try encoder.encode(a, c, &m.w, mel, frames, frames, &.{c.alignment.boundary_layer});
    defer enc.deinit(a);
    try t.expectEqual(@as(usize, 6), enc.frames);
    const got = try alignment.boundaryLogits(a, c, &m.w, enc.taps[0].?, enc.frames, mel, frames, frames);
    defer a.free(got);
    const want = try oracle.boundary(a, c, &m.w, enc.taps[0].?, enc.frames, mel, frames, frames);
    defer a.free(want);
    try expectBytes(want, got);
}

test "greedy argmax keeps the first of tied maxima, as torch.argmax does" {
    try t.expectEqual(@as(u32, 1), decoder.argmax(&.{ -1, 2, 0.5, 2, 2 }));
    try t.expectEqual(@as(u32, 0), decoder.argmax(&.{ 3, 3 }));
    try t.expectEqual(@as(u32, 2), decoder.argmax(&.{ -5, -4, -0.5 }));
}

fn failingRun(a: std.mem.Allocator, m: *const Model, mel: []const f32) !void {
    const c = m.c;
    const enc = try encoder.encode(a, c, &m.w, mel, 18, 14, &.{ 0, 1 });
    defer enc.deinit(a);
    var st = try decoder.State.init(a, c, &m.w, enc.hidden, enc.frames, enc.valid);
    defer st.deinit(a);
    var row: [80]f32 = undefined;
    try st.forward(a, &.{ c.tokens.decoder_start, 4 }, &row);
    try st.forward(a, &.{5}, row[0..40]);
    a.free(try alignment.timestampLogits(a, c, &m.w, enc.taps[0].?, enc.frames));
    a.free(try alignment.boundaryLogits(a, c, &m.w, enc.taps[1].?, enc.frames, mel, 18, 14));
}

test "every allocation failure in the encoder, the decoder, its steps and the alignment heads frees what it took" {
    const m = try Model.init(fixture.tiny, 71);
    defer m.deinit();
    const mel = try fixture.mel(t.allocator, 18, m.c.encoder.mels, 72);
    defer t.allocator.free(mel);
    try t.checkAllAllocationFailures(t.allocator, failingRun, .{ m, mel });
}

test "a step that runs out of memory leaves the cache at its position, and the retried step equals the oracle" {
    const a = t.allocator;
    const m = try Model.init(fixture.tiny, 81);
    defer m.deinit();
    const c = m.c;
    const v = c.decoder.vocab;
    const mel = try fixture.mel(a, 26, c.encoder.mels, 82);
    defer a.free(mel);
    const enc = try encoder.encode(a, c, &m.w, mel, 26, 26, &.{});
    defer enc.deinit(a);
    var st = try decoder.State.init(a, c, &m.w, enc.hidden, enc.frames, enc.valid);
    defer st.deinit(a);
    const ids = [_]u32{ c.tokens.decoder_start, 4, 9 };
    var row: [2 * 40]f32 = undefined;
    try st.forward(a, ids[0..2], &row);
    var failed: usize = 0;
    for (0..64) |fail_index| {
        var failing = t.FailingAllocator.init(a, .{ .fail_index = fail_index });
        if (st.forward(failing.allocator(), ids[2..], row[0..v])) |_| break else |err| {
            try t.expectEqual(error.OutOfMemory, err);
            failed += 1;
            try t.expectEqual(@as(usize, 2), st.pos);
            for (st.self_k, st.self_v) |k, kv| {
                try t.expectEqual(2 * c.decoder.kvWidth(), k.items.len);
                try t.expectEqual(2 * c.decoder.kvWidth(), kv.items.len);
            }
        }
    } else return error.NeverSucceeded;
    try t.expect(failed > 2);
    const want = try oracle.logits(a, c, &m.w, enc.hidden, enc.frames, enc.valid, &ids);
    defer a.free(want);
    try expectBytes(want[2 * v ..], row[0..v]);
}
