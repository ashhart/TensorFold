// Build exact 64K UTF-8 draft shortlist LUT from Tekken v15 tekken.json (specials + bytes + ASCII/Latin/Punct/Math).
const std = @import("std");

pub const ascii_32k_len: u32 = 65536;

// Accept ASCII + Latin-1/Ext + Punctuation/Arrows/Math UTF-8 (curly quotes, contractions, em-dash, ellipsis, math).
fn isDraftShortlistB64(b64: []const u8) bool {
    var dec: [256]u8 = undefined;
    const len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return false;
    if (len == 0 or len > dec.len) return false;
    std.base64.standard.Decoder.decode(dec[0..len], b64) catch return false;
    var i: usize = 0;
    while (i < len) {
        const b0 = dec[i];
        if (b0 < 0x80) {
            i += 1;
            continue;
        }
        const seq = std.unicode.utf8ByteSequenceLength(b0) catch return false;
        if (i + seq > len) return false;
        const cp = std.unicode.utf8Decode(dec[i .. i + seq]) catch return false;
        const ok = (cp >= 0x00A0 and cp <= 0x024F) or (cp >= 0x2000 and cp <= 0x22FF);
        if (!ok) return false;
        i += seq;
    }
    return true;
}

// Returns exactly 65,536 exact Tekken token IDs: [0..999] specials + [1000..1255] raw bytes + UTF-8 BPE ranks.
pub fn buildAscii32k(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, vocab_size: u32) ![]u32 {
    const out = try gpa.alloc(u32, ascii_32k_len);
    errdefer gpa.free(out);
    var n: usize = 0;

    // 1. All 1,000 special tokens + 256 raw byte tokens (IDs 0..1255).
    const base_end: u32 = @min(1256, vocab_size);
    for (0..base_end) |id| {
        if (n < ascii_32k_len) {
            out[n] = @intCast(id);
            n += 1;
        }
    }

    const path = try std.fs.path.join(gpa, &.{ model_dir, "tekken.json" });
    defer gpa.free(path);
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(64 << 20)) catch {
        // Fallback to rank-ordered prefix if tekken.json is unavailable.
        var id: u32 = base_end;
        while (n < ascii_32k_len and id < vocab_size) : (id += 1) {
            out[n] = id;
            n += 1;
        }
        return out;
    };
    defer gpa.free(raw);

    // Fast streaming scan of `"vocab": [` entries (`"rank": N`, `"token_bytes": "..."`) without DOM overhead.
    const vocab_pos = std.mem.indexOf(u8, raw, "\"vocab\"") orelse return fillFallback(out, n, base_end, vocab_size);
    var pos = vocab_pos;
    var used = try gpa.alloc(bool, vocab_size);
    defer gpa.free(used);
    @memset(used, false);
    for (out[0..n]) |id| used[id] = true;

    var num_special: u32 = 1000;
    if (std.mem.indexOf(u8, raw, "\"default_num_special_tokens\"")) |sp_pos| {
        var i = sp_pos + 28;
        while (i < raw.len and (raw[i] == ':' or raw[i] == ' ' or raw[i] == '\t')) : (i += 1) {}
        var val: u32 = 0;
        var any = false;
        while (i < raw.len and raw[i] >= '0' and raw[i] <= '9') : (i += 1) {
            val = val * 10 + (raw[i] - '0');
            any = true;
        }
        if (any and val < vocab_size) num_special = val;
    }
    while (n < ascii_32k_len) {
        const r_rel = std.mem.indexOfPos(u8, raw, pos, "\"rank\":") orelse break;
        var p = r_rel + 7;
        while (p < raw.len and (raw[p] == ' ' or raw[p] == '\t')) : (p += 1) {}
        var rank: u32 = 0;
        var has_digit = false;
        while (p < raw.len and raw[p] >= '0' and raw[p] <= '9') : (p += 1) {
            rank = rank * 10 + (raw[p] - '0');
            has_digit = true;
        }
        if (!has_digit) break;
        const b_rel = std.mem.indexOfPos(u8, raw, p, "\"token_bytes\":") orelse break;
        var q = b_rel + 14;
        while (q < raw.len and raw[q] != '"') : (q += 1) {}
        if (q >= raw.len) break;
        q += 1;
        const b_start = q;
        while (q < raw.len and raw[q] != '"') : (q += 1) {}
        if (q >= raw.len) break;
        const b64 = raw[b_start..q];
        pos = q + 1;

        const tok_id = num_special + rank;
        if (tok_id >= vocab_size or used[tok_id]) continue;
        if (isDraftShortlistB64(b64)) {
            out[n] = tok_id;
            used[tok_id] = true;
            n += 1;
        }
    }

    // Fill any remaining slots in BPE rank order.
    var id: u32 = base_end;
    while (n < ascii_32k_len and id < vocab_size) : (id += 1) {
        if (!used[id]) {
            out[n] = id;
            used[id] = true;
            n += 1;
        }
    }
    return out;
}

fn fillFallback(out: []u32, start_n: usize, base_end: u32, vocab_size: u32) []u32 {
    var n = start_n;
    var id = base_end;
    while (n < out.len and id < vocab_size) : (id += 1) {
        out[n] = id;
        n += 1;
    }
    return out;
}
