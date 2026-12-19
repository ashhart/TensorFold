//! Lossless exact-BF16 draft head shortlist built from tekken.json (zero quantization; target always runs full.
const std = @import("std");
const mtl = @import("metal");
const store = @import("store.zig");
const kernels = @import("kernels.zig");
const pack = @import("weights_pack.zig");

pub const shortlist_vocab: u32 = 65536; // 8,192 all-language base + 40,960 pure-ASCII BPE tokens (~94-100% coverage)
const base_multilingual: u32 = 1256;

pub const Result = struct {
    head: kernels.DenseWeight,
    lut_buf: ?mtl.Buffer = null,
    lut_len: u32 = 0,
    temp_buf: ?mtl.Buffer = null,
};

/// Accept ASCII + Latin-1/Ext + Punctuation/Arrows/Math UTF-8 (curly quotes, contractions, em-dash, math).
fn isDraftShortlistB64(b64: []const u8) bool {
    var dec: [256]u8 = undefined;
    const n = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return false;
    if (n == 0 or n > dec.len) return false;
    std.base64.standard.Decoder.decode(dec[0..n], b64) catch return false;
    var i: usize = 0;
    while (i < n) {
        const b0 = dec[i];
        if (b0 < 0x80) {
            i += 1;
            continue;
        }
        const len = std.unicode.utf8ByteSequenceLength(b0) catch return false;
        if (i + len > n) return false;
        const cp = std.unicode.utf8Decode(dec[i .. i + len]) catch return false;
        const ok = (cp >= 0x00A0 and cp <= 0x024F) or (cp >= 0x2000 and cp <= 0x22FF);
        if (!ok) return false;
        i += len;
    }
    return true;
}

fn parseHybridShortlist(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, vocab: u32, target: u32) !?[]u32 {
    const path = try std.fs.path.join(gpa, &.{ dir, "tekken.json" });
    defer gpa.free(path);
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 * 1024 * 1024)) catch return null;
    defer gpa.free(data);

    var num_special: u32 = 1000;
    if (std.mem.indexOf(u8, data, "\"default_num_special_tokens\"")) |pos| {
        var i = pos + 28;
        while (i < data.len and (data[i] == ':' or data[i] == ' ' or data[i] == '\t')) : (i += 1) {}
        var val: u32 = 0;
        var any = false;
        while (i < data.len and data[i] >= '0' and data[i] <= '9') : (i += 1) {
            val = val * 10 + (data[i] - '0');
            any = true;
        }
        if (any and val < vocab) num_special = val;
    }

    const vpos = std.mem.indexOf(u8, data, "\"vocab\"") orelse return null;
    const ids = try gpa.alloc(u32, target);
    errdefer gpa.free(ids);
    const keep_base: u32 = @min(base_multilingual, @min(target, vocab));
    for (0..keep_base) |i| ids[i] = @intCast(i);
    var count: u32 = keep_base;

    var cur: usize = vpos;
    var rank: u32 = 0;
    const needle = "\"token_bytes\"";
    while (count < target) {
        const hit = std.mem.indexOfPos(u8, data, cur, needle) orelse break;
        const q1 = std.mem.indexOfScalarPos(u8, data, hit + needle.len, '"') orelse break;
        const q2 = std.mem.indexOfScalarPos(u8, data, q1 + 1, '"') orelse break;
        const tid = num_special + rank;
        rank += 1;
        cur = q2 + 1;
        if (tid >= vocab) break;
        if (tid < keep_base) continue;
        if (isDraftShortlistB64(data[q1 + 1 .. q2])) {
            ids[count] = tid;
            count += 1;
        }
    }
    if (count < target) {
        gpa.free(ids);
        return null;
    }
    return ids;
}

/// Build an exact raw-BF16 draft head subset (zero quantization) into Private+Untracked GPU memory.
pub fn build(
    gpa: std.mem.Allocator,
    device: mtl.Device,
    io: ?std.Io,
    dir: []const u8,
    lm_head_src: store.Tensor,
    lm_head_priv: kernels.DenseWeight,
    packer: *pack.Packer,
    temporary: bool,
) !Result {
    const vocab = lm_head_src.shape[0];
    const H = lm_head_src.shape[1];
    const target: u32 = @min(shortlist_vocab, vocab);
    const ids_opt = if (io != null and dir.len > 0)
        try parseHybridShortlist(gpa, io.?, dir, vocab, target)
    else
        null;
    const ids = ids_opt orelse return .{ .head = lm_head_priv.sliceRows(0, @min(32768, vocab)) };
    defer gpa.free(ids);

    const row_bytes: usize = @as(usize, H) * 2;
    const priv_opts = mtl.ResourceOptions.private | mtl.ResourceOptions.untracked;
    const dst_buf = if (temporary)
        try device.buffer(@as(usize, target) * row_bytes, priv_opts)
    else
        try packer.owned.allocBuf(device, @as(usize, target) * row_bytes);
    errdefer if (temporary) dst_buf.deinit();

    var i: usize = 0;
    while (i < ids.len) {
        const start_row = ids[i];
        var run: usize = 1;
        while (i + run < ids.len and ids[i + run] == start_row + run) : (run += 1) {}
        try packer.blits.append(packer.gpa, .{
            .src = lm_head_src.ref.at(@as(usize, start_row) * row_bytes),
            .dst = .{ .buf = dst_buf, .off = i * row_bytes },
            .bytes = run * row_bytes,
        });
        i += run;
    }

    const lut_opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const lut_buf = try device.buffer(@as(usize, target) * 4, lut_opts);
    @memcpy(lut_buf.slice(u32, target), ids);
    return .{
        .head = .{ .w = .{ .buf = dst_buf }, .N = target, .K = H },
        .lut_buf = lut_buf,
        .lut_len = target,
        .temp_buf = if (temporary) dst_buf else null,
    };
}
