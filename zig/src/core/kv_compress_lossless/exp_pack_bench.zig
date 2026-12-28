//! Time kv_compress_lossless page and exp_pack codecs and emit exact SHA-256 fingerprints.
const std = @import("std");
const kv = @import("root.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

const Fixture = enum { bf16_64k, fp16_64k, fp16_bf16p_64k, bf16_pos_64k, bf16_4k_odd };
const Op = enum { decode_page, encode_page, exp_decode, exp_encode, exp_plan };

const Rng = struct {
    state: u64,

    fn next(self: *Rng) u64 {
        var s = self.state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        self.state = s;
        return s;
    }

    fn uniform01(self: *Rng) f64 {
        return @as(f64, @floatFromInt(self.next() >> 11)) * (1.0 / 9007199254740992.0);
    }

    fn gaussian(self: *Rng) f64 {
        var sum: f64 = 0.0;
        for (0..12) |_| sum += self.uniform01();
        return sum - 6.0;
    }
};

fn fillGaussian(raw: []u8, dtype: kv.KvDtype, sigma: f64, seed: u64, mant_mask: u16, all_pos: bool) void {
    var rng: Rng = .{ .state = seed };
    for (0..raw.len / 2) |i| {
        var v = rng.gaussian() * sigma;
        if (all_pos and v < 0.0) v = -v;
        const f: f32 = @floatCast(v);
        var w: u16 = if (dtype == .bf16) @truncate(@as(u32, @bitCast(f)) >> 16) else @bitCast(@as(f16, @floatCast(f)));
        w &= mant_mask;
        std.mem.writeInt(u16, raw[2 * i ..][0..2], w, .little);
    }
}

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 4) return error.ExpectedFixtureOpAndIterations;
    const fixture = std.meta.stringToEnum(Fixture, args[1]) orelse return error.UnknownFixture;
    const op = std.meta.stringToEnum(Op, args[2]) orelse return error.UnknownOp;
    const iterations = try std.fmt.parseInt(usize, args[3], 10);

    var raw_storage: [kv.max_page_bytes]u8 = undefined;
    var enc_page: [kv.HEADER_BYTES + kv.max_page_bytes]u8 = undefined;
    var dec_page: [kv.max_page_bytes]u8 = undefined;
    var payload_buf: [kv.max_page_bytes]u8 = undefined;

    const raw_len: usize = if (fixture == .bf16_4k_odd) 4098 else kv.max_page_bytes;
    const raw = raw_storage[0..raw_len];
    const dtype: kv.KvDtype = switch (fixture) {
        .bf16_64k, .bf16_pos_64k, .bf16_4k_odd => .bf16,
        .fp16_64k, .fp16_bf16p_64k => .fp16,
    };
    switch (fixture) {
        .bf16_64k => fillGaussian(raw, .bf16, 1.0, 0x1001, 0xffff, false),
        .fp16_64k => fillGaussian(raw, .fp16, 1.0, 0x2001, 0xffff, false),
        .fp16_bf16p_64k => fillGaussian(raw, .fp16, 1.0, 0x2002, 0xfff8, false),
        .bf16_pos_64k => fillGaussian(raw, .bf16, 1.0, 0x1002, 0xffff, true),
        .bf16_4k_odd => fillGaussian(raw, .bf16, 1.0, 0x3001, 0xffff, false),
    }

    const tag: u64 = 0x51a9c3e701234567;
    const rcpt = try kv.encodePage(raw, dtype, tag, &enc_page);
    const frame = enc_page[0..rcpt.encoded_bytes];
    const plan0 = kv.exp_pack.plan(raw, dtype);
    const payload = payload_buf[0..plan0.payload_len];
    if (!kv.exp_pack.encode(raw, dtype, &plan0, .{ .output = payload })) return error.EncodeFailed;

    var enc_hash: [32]u8 = undefined;
    Sha256.hash(frame, &enc_hash, .{});
    const decoded_slice = dec_page[0..raw_len];
    _ = try kv.decodePage(frame, dtype, tag, decoded_slice);
    if (!std.mem.eql(u8, raw, decoded_slice)) return error.DecodeMismatch;
    var dec_hash: [32]u8 = undefined;
    Sha256.hash(decoded_slice, &dec_hash, .{});

    // Warm up the selected operation before measuring.
    for (0..8) |_| {
        switch (op) {
            .decode_page => _ = try kv.decodePage(frame, dtype, tag, decoded_slice),
            .encode_page => _ = try kv.encodePage(raw, dtype, tag, &enc_page),
            .exp_decode => try kv.exp_pack.decode(payload, dtype, decoded_slice),
            .exp_encode => if (!kv.exp_pack.encode(raw, dtype, &plan0, .{ .output = payload })) return error.EncodeFailed,
            .exp_plan => std.mem.doNotOptimizeAway(kv.exp_pack.plan(raw, dtype).payload_len),
        }
    }

    var sink: usize = 0;
    const start = std.Io.Clock.awake.now(init.io);
    for (0..iterations) |_| {
        std.mem.doNotOptimizeAway(raw.ptr);
        std.mem.doNotOptimizeAway(frame.ptr);
        switch (op) {
            .decode_page => {
                const r = try kv.decodePage(frame, dtype, tag, decoded_slice);
                sink +%= r.raw_bytes +% decoded_slice[0];
            },
            .encode_page => {
                const r = try kv.encodePage(raw, dtype, tag, &enc_page);
                sink +%= r.encoded_bytes +% enc_page[kv.HEADER_BYTES];
            },
            .exp_decode => {
                try kv.exp_pack.decode(payload, dtype, decoded_slice);
                sink +%= decoded_slice[0] +% decoded_slice[raw_len - 1];
            },
            .exp_encode => {
                if (!kv.exp_pack.encode(raw, dtype, &plan0, .{ .output = payload })) return error.EncodeFailed;
                sink +%= payload[0] +% payload[payload.len - 1];
            },
            .exp_plan => {
                const p = kv.exp_pack.plan(raw, dtype);
                sink +%= p.payload_len;
            },
        }
    }
    const elapsed = start.durationTo(std.Io.Clock.awake.now(init.io));
    std.mem.doNotOptimizeAway(sink);
    const enc_hex = std.fmt.bytesToHex(&enc_hash, .lower);
    const dec_hex = std.fmt.bytesToHex(&dec_hash, .lower);
    std.debug.print("{d} {d} {d} {s} {s}\n", .{ elapsed.nanoseconds, raw_len, rcpt.encoded_bytes, &enc_hex, &dec_hex });
}
