const std = @import("std");
const frame = @import("frame.zig");
const exp_pack = @import("exp_pack.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const Error = frame.Error || exp_pack.Error || error{
    SizeOverflow,
    OverlappingBuffers,
    DtypeMismatch,
    MetadataMismatch,
    LengthMismatch,
    InvalidRun,
    ChecksumMismatch,
};

pub const EncodeReceipt = struct {
    mode: frame.CodecMode,
    raw_bytes: usize,
    encoded_bytes: usize,
    raw_sha256: [32]u8,
};

pub const DecodeReceipt = EncodeReceipt;

pub fn maxEncodedSize(raw_len: usize) Error!usize {
    return std.math.add(usize, frame.HEADER_BYTES, raw_len) catch error.SizeOverflow;
}

// Raw elements are little-endian 16-bit bit patterns; writable and readable buffers must be disjoint.
pub fn encodePage(raw: []const u8, dtype: frame.KvDtype, metadata_tag: u64, out: []u8) Error!EncodeReceipt {
    try frame.validateRawLength(raw.len);
    const bound = try maxEncodedSize(raw.len);
    if (out.len < bound) return error.OutputTooSmall;
    if (overlaps(raw, out)) return error.OverlappingBuffers;
    var digest: [32]u8 = undefined;
    Sha256.hash(raw, &digest, .{});
    var rle_counter: PlaneWriter = .{ .target = .{ .count_only = raw.len } };
    const rle_ok = rle_counter.plane(raw, 1) and rle_counter.plane(raw, 0) and rle_counter.at < raw.len;
    const exp_plan = exp_pack.plan(raw, dtype);
    var mode: frame.CodecMode = .raw_passthrough;
    var payload_len: usize = raw.len;
    if (rle_ok and rle_counter.at < payload_len) {
        mode = .byte_plane_rle;
        payload_len = rle_counter.at;
    }
    if (exp_plan.payload_len < payload_len) {
        mode = .exp_plane_pack;
        payload_len = exp_plan.payload_len;
    }
    const dst = out[frame.HEADER_BYTES .. frame.HEADER_BYTES + payload_len];
    switch (mode) {
        .raw_passthrough => @memcpy(dst, raw),
        .byte_plane_rle => {
            var writer: PlaneWriter = .{ .target = .{ .output = dst } };
            const ok = writer.plane(raw, 1) and writer.plane(raw, 0) and writer.at == payload_len;
            std.debug.assert(ok);
        },
        .exp_plane_pack => {
            const ok = exp_pack.encode(raw, dtype, &exp_plan, .{ .output = dst });
            std.debug.assert(ok);
        },
    }
    const header: frame.Header = .{
        .mode = mode,
        .dtype = dtype,
        .raw_byte_len = @intCast(raw.len),
        .payload_byte_len = @intCast(payload_len),
        .raw_sha256 = digest,
        .metadata_tag = metadata_tag,
    };
    try header.write(out);
    return .{ .mode = mode, .raw_bytes = raw.len, .encoded_bytes = frame.HEADER_BYTES + payload_len, .raw_sha256 = digest };
}

// Every decoding error clears the whole output, except alias rejection, which leaves both buffers untouched.
pub fn decodePage(encoded: []const u8, expected_dtype: frame.KvDtype, expected_metadata_tag: u64, out: []u8) Error!DecodeReceipt {
    if (overlaps(encoded, out)) return error.OverlappingBuffers;
    errdefer @memset(out, 0);
    const header = try frame.Header.read(encoded);
    if (header.dtype != expected_dtype) return error.DtypeMismatch;
    if (header.metadata_tag != expected_metadata_tag) return error.MetadataMismatch;
    if (encoded.len != try maxEncodedSize(header.payload_byte_len)) return error.LengthMismatch;
    if (out.len < header.raw_byte_len) return error.OutputTooSmall;
    const page = out[0..header.raw_byte_len];
    const payload = encoded[frame.HEADER_BYTES..];
    switch (header.mode) {
        .raw_passthrough => @memcpy(page, payload),
        .byte_plane_rle => {
            var at: usize = 0;
            try decodePlane(payload, &at, page, 1);
            try decodePlane(payload, &at, page, 0);
            if (at != payload.len) return error.TrailingPayload;
        },
        .exp_plane_pack => try exp_pack.decode(payload, header.dtype, page),
    }
    var digest: [32]u8 = undefined;
    Sha256.hash(page, &digest, .{});
    if (!std.mem.eql(u8, &digest, &header.raw_sha256)) return error.ChecksumMismatch;
    switch (header.mode) {
        .raw_passthrough => {},
        .byte_plane_rle => {
            var verifier: PlaneWriter = .{ .target = .{ .expected = payload } };
            if (!verifier.plane(page, 1) or !verifier.plane(page, 0) or verifier.at != payload.len)
                return error.NonCanonicalPayload;
        },
        .exp_plane_pack => {
            const p = exp_pack.plan(page, header.dtype);
            if (p.payload_len != payload.len or !exp_pack.encode(page, header.dtype, &p, .{ .expected = payload }))
                return error.NonCanonicalPayload;
        },
    }
    return .{ .mode = header.mode, .raw_bytes = page.len, .encoded_bytes = encoded.len, .raw_sha256 = digest };
}

pub fn overlaps(a: []const u8, b: []const u8) bool {
    if (a.len == 0 or b.len == 0) return false;
    const x = @intFromPtr(a.ptr);
    const y = @intFromPtr(b.ptr);
    return if (x <= y) y - x < a.len else x - y < b.len;
}

const PlaneWriter = struct {
    target: union(enum) { output: []u8, expected: []const u8, count_only: usize },
    at: usize = 0,

    fn put(self: *PlaneWriter, byte: u8) bool {
        switch (self.target) {
            .output => |out| {
                if (self.at == out.len) return false;
                out[self.at] = byte;
            },
            .expected => |expected| {
                if (self.at == expected.len or expected[self.at] != byte) return false;
            },
            .count_only => |limit| {
                if (self.at == limit) return false;
            },
        }
        self.at += 1;
        return true;
    }

    fn plane(self: *PlaneWriter, raw: []const u8, offset: usize) bool {
        const count = raw.len / 2;
        var i: usize = 0;
        while (i < count) {
            const run = runLength(raw, offset, i);
            if (run >= 3) {
                if (!self.put(@intCast(257 - run)) or !self.put(raw[2 * i + offset])) return false;
                i += run;
            } else {
                const start = i;
                i += 1;
                while (i - start < 128 and i < count and runLength(raw, offset, i) < 3) : (i += 1) {}
                if (!self.put(@intCast(i - start - 1))) return false;
                for (start..i) |j| if (!self.put(raw[2 * j + offset])) return false;
            }
        }
        return true;
    }
};

fn runLength(raw: []const u8, offset: usize, start: usize) usize {
    var count: usize = 1;
    while (count < 128 and start + count < raw.len / 2 and
        raw[2 * (start + count) + offset] == raw[2 * start + offset]) : (count += 1)
    {}
    return count;
}

// PackBits: 0..127 means 1..128 literals, 129..255 means 128..2 repeats; 128 is forbidden.
fn decodePlane(payload: []const u8, at: *usize, page: []u8, offset: usize) Error!void {
    const count = page.len / 2;
    var written: usize = 0;
    while (written < count) {
        if (at.* == payload.len) return error.TruncatedPayload;
        const token = payload[at.*];
        at.* += 1;
        if (token == 128) return error.InvalidRun;
        const n: usize = if (token < 128) @as(usize, token) + 1 else 257 - @as(usize, token);
        if (n > count - written) return error.InvalidRun;
        const needed = if (token < 128) n else 1;
        if (needed > payload.len - at.*) return error.TruncatedPayload;
        for (0..n) |i| page[2 * (written + i) + offset] = payload[at.* + if (token < 128) i else 0];
        at.* += needed;
        written += n;
    }
}
