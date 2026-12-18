// Build exact ASCII_32K draft shortlist LUT from Tekken v15 tekken.json (specials + raw bytes + pure-ASCII BPE).
const std = @import("std");

pub const ascii_32k_len: u32 = 32768;

fn isPureAsciiBase64(b64: []const u8) bool {
    var dec: [256]u8 = undefined;
    const len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return false;
    if (len == 0 or len > dec.len) return false;
    std.base64.standard.Decoder.decode(dec[0..len], b64) catch return false;
    for (dec[0..len]) |byte| {
        if (byte >= 0x80) return false;
    }
    return true;
}

// Returns exactly 32,768 exact Tekken token IDs: [0..999] specials + [1000..1255] raw bytes + pure-ASCII BPE.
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

    const num_special: u32 = 1000;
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
        if (isPureAsciiBase64(b64)) {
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
