//! Lazy unified-diff shadow suffix index for SuffixLookup, matching context (' ') and deleted ('-') lines.
const std = @import("std");
const Allocator = std.mem.Allocator;
const proposer = @import("proposer.zig");
const Key = [proposer.max_ngram]u32;

const max_prompt_tokens: usize = 16384;
const sentinel: u32 = std.math.maxInt(u32);

pub const Match = struct {
    len: i64 = 0,
    end: usize = 0,
};

const CueState = struct {
    tail: [4]u8 = undefined,
    tail_len: u8 = 0,
    saw_hdr_minus: bool = false,
    saw_hdr_plus: bool = false,
    saw_line_minus: bool = false,
    saw_line_plus: bool = false,

    fn feed(st: *CueState, bytes: []const u8) bool {
        if (bytes.len == 0) return false;
        var scratch: [256 + 4]u8 = undefined;
        var off: usize = 0;
        while (off < bytes.len) {
            const take = @min(bytes.len - off, 256);
            const prefix: usize = st.tail_len;
            if (prefix > 0) @memcpy(scratch[0..prefix], st.tail[0..prefix]);
            @memcpy(scratch[prefix..][0..take], bytes[off..][0..take]);
            const win = scratch[0 .. prefix + take];
            if (std.mem.indexOf(u8, win, "@@") != null) return true;
            if (std.mem.indexOf(u8, win, "--- ") != null or std.mem.indexOf(u8, win, "---\xc4\xa0") != null) st.saw_hdr_minus = true;
            if (std.mem.indexOf(u8, win, "+++ ") != null or std.mem.indexOf(u8, win, "+++\xc4\xa0") != null) st.saw_hdr_plus = true;
            if (std.mem.indexOf(u8, win, "\n-") != null or std.mem.indexOf(u8, win, "\xc4\x8a-") != null) st.saw_line_minus = true;
            if (std.mem.indexOf(u8, win, "\n+") != null or std.mem.indexOf(u8, win, "\xc4\x8a+") != null) st.saw_line_plus = true;
            if ((st.saw_hdr_minus and st.saw_hdr_plus) or (st.saw_line_minus and st.saw_line_plus)) return true;
            const keep: usize = @min(win.len, 4);
            @memcpy(st.tail[0..keep], win[win.len - keep ..]);
            st.tail_len = @intCast(keep);
            off += take;
        }
        return false;
    }
};

pub const DiffMirror = struct {
    gpa: Allocator,
    tokens: std.ArrayList(u32) = .empty,
    index: std.AutoHashMapUnmanaged(Key, std.ArrayList(u32)) = .empty,
    recent: std.ArrayList(i64) = .empty,
    silent_for: i64 = 0,
    built: bool = false,
    cue_scanned: usize = 0,
    cue: CueState = .{},

    pub fn init(gpa: Allocator) DiffMirror {
        return .{ .gpa = gpa };
    }

    pub fn deinit(m: *DiffMirror) void {
        var it = m.index.valueIterator();
        while (it.next()) |list| list.deinit(m.gpa);
        m.index.deinit(m.gpa);
        m.tokens.deinit(m.gpa);
        m.recent.deinit(m.gpa);
    }

    pub fn observe(m: *DiffMirror, proposed: i64, accepted: i64, window: usize, silence_rounds: i64) void {
        if (proposed <= 0) return;
        m.recent.append(m.gpa, accepted) catch return;
        if (m.recent.items.len > window) {
            const drop = m.recent.items.len - window;
            std.mem.copyForwards(i64, m.recent.items, m.recent.items[drop..]);
            m.recent.shrinkRetainingCapacity(window);
        }
        if (m.recent.items.len >= window and std.mem.max(i64, m.recent.items) == 0) {
            m.silent_for = silence_rounds;
            m.recent.clearRetainingCapacity();
        }
    }

    /// Incrementally scans generated tokens past `prompt_len` for unified-diff cues, ignoring bare Markdown `---`.
    pub fn checkCue(m: *DiffMirror, codec: proposer.TextCodec, history: []const u32, tail: []const u32, prompt_len: usize) bool {
        if (prompt_len == 0 or history.len + tail.len <= prompt_len) return false;
        const start = @max(prompt_len, m.cue_scanned);
        if (codec.piece) |piece_fn| {
            if (start < history.len) {
                m.cue_scanned = history.len;
                for (history[start..]) |id| {
                    const bytes = piece_fn(codec.ctx, id) orelse continue;
                    if (m.cue.feed(bytes)) return true;
                }
            }
            if (tail.len > 0) {
                const tail_start = prompt_len -| history.len;
                var probe = m.cue;
                for (tail[tail_start..]) |id| {
                    const bytes = piece_fn(codec.ctx, id) orelse continue;
                    if (probe.feed(bytes)) return true;
                }
            }
            return false;
        }
        if (start < history.len) {
            m.cue_scanned = history.len;
            const decoded = codec.decode(codec.ctx, m.gpa, history[start..]) catch return false;
            defer m.gpa.free(decoded);
            if (m.cue.feed(decoded)) return true;
        }
        if (tail.len > 0) {
            const tail_start = prompt_len -| history.len;
            const decoded = codec.decode(codec.ctx, m.gpa, tail[tail_start..]) catch return false;
            defer m.gpa.free(decoded);
            var probe = m.cue;
            if (probe.feed(decoded)) return true;
        }
        return false;
    }

    fn appendPrefixed(m: *DiffMirror, codec: proposer.TextCodec, decoded: []const u8, prefix: u8, ngram: usize) void {
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(m.gpa);
        buf.ensureTotalCapacity(m.gpa, decoded.len + decoded.len / 8 + 4) catch return;
        buf.append(m.gpa, prefix) catch return;
        for (decoded) |ch| {
            buf.append(m.gpa, ch) catch return;
            if (ch == '\n') buf.append(m.gpa, prefix) catch return;
        }
        const ids = codec.encode(codec.ctx, m.gpa, buf.items) catch return;
        defer m.gpa.free(ids);
        if (ids.len < ngram + 1) return;
        if (m.tokens.items.len > 0) m.tokens.append(m.gpa, sentinel) catch return;
        const base = m.tokens.items.len;
        m.tokens.appendSlice(m.gpa, ids) catch return;
        var pos: usize = base + ngram - 1;
        while (pos < m.tokens.items.len) : (pos += 1) {
            var k: Key = @splat(0xFFFF_FFFF);
            @memcpy(k[0..ngram], m.tokens.items[pos + 1 - ngram .. pos + 1]);
            const got = m.index.getOrPut(m.gpa, k) catch return;
            if (!got.found_existing) got.value_ptr.* = .empty;
            got.value_ptr.append(m.gpa, @intCast(pos)) catch return;
        }
    }

    pub fn build(m: *DiffMirror, codec: proposer.TextCodec, prompt_src: []const u32, ngram: usize) void {
        m.built = true;
        if (prompt_src.len < ngram + 1) return;
        const slice = if (prompt_src.len > max_prompt_tokens)
            prompt_src[prompt_src.len - max_prompt_tokens ..]
        else
            prompt_src;
        const decoded = codec.decode(codec.ctx, m.gpa, slice) catch return;
        defer m.gpa.free(decoded);
        m.appendPrefixed(codec, decoded, ' ', ngram);
        m.appendPrefixed(codec, decoded, '-', ngram);
    }

    pub fn match(m: *DiffMirror, history: []const u32, tail: []const u32, ngram: usize, min_match: i64, max_extension: i64) Match {
        if (m.silent_for > 0) {
            m.silent_for -= 1;
            return .{};
        }
        const toks = m.tokens.items;
        const total = history.len + tail.len;
        if (toks.len < ngram + 1 or total < ngram) return .{};
        var k: Key = @splat(0xFFFF_FFFF);
        for (0..ngram) |idx| k[idx] = joined(history, tail, total - ngram + idx);
        const positions = (m.index.get(k) orelse return .{}).items;
        var best_end: usize = 0;
        var best_len: i64 = 0;
        var i = positions.len;
        while (i > 0) {
            i -= 1;
            const end: usize = positions[i] + 1;
            if (end >= toks.len or toks[end] == sentinel) continue;
            var length: i64 = 0;
            while (length < max_extension and length < end and length < total) {
                const tok_id = toks[end - 1 - @as(usize, @intCast(length))];
                if (tok_id == sentinel) break;
                if (tok_id != joined(history, tail, total - 1 - @as(usize, @intCast(length)))) break;
                length += 1;
            }
            if (length > best_len) {
                best_len = length;
                best_end = end;
                if (length >= max_extension) break;
            }
        }
        if (best_len < min_match) return .{};
        return .{ .len = best_len, .end = best_end };
    }

    pub fn emit(m: *const DiffMirror, end: usize, max_draft: usize, out: *std.ArrayList(u32), gpa: Allocator) !usize {
        const toks = m.tokens.items;
        const avail = @min(toks.len - end, max_draft);
        var count: usize = 0;
        while (count < avail and toks[end + count] != sentinel) : (count += 1) {}
        if (count > 0) try out.appendSlice(gpa, toks[end..][0..count]);
        return count;
    }

    fn joined(history: []const u32, tail: []const u32, i: usize) u32 {
        return if (i < history.len) history[i] else tail[i - history.len];
    }
};
