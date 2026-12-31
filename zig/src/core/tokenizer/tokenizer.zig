//! TensorFold tokenizer for HF tokenizer.json files: encode equals tokenizers' encode(text, add_special_tokens=False).
const std = @import("std");
pub const kimi_tiktoken = @import("tiktoken.zig");
pub const tekken = @import("tekken.zig");
pub const unicode = @import("unicode.zig");
const steps = @import("steps.zig");
const mask_spans = @import("mask_spans.zig");
const regex = @import("regex.zig");
const models = @import("model.zig");
pub const qwen2_slow = @import("qwen2_slow.zig");
pub const fast_bpe = @import("fast_bpe.zig");
pub const fast_bpe_parallel = @import("fast_bpe_parallel.zig");
const fast_split = @import("fast_split.zig");
const trie_mod = @import("trie.zig");
pub const unigram = @import("unigram.zig");
pub const precompiled = @import("precompiled.zig");
pub const spiece_proto = @import("spiece_proto.zig");
pub const umt5 = @import("umt5_clean.zig");
pub const spiece = @import("spiece_load.zig");
const Allocator = std.mem.Allocator;
pub const Memo = @import("memo.zig").Memo;
pub const split_barrier = @import("split_barrier.zig");
pub const byte_join = @import("byte_join.zig");
pub const eos = @import("checkpoint_eos"); // a shared module: std-only families read it too
pub const identity = @import("identity.zig").identity; // what ids mean as loaded: what Recall keys its record by

pub const Kind = models.Kind;
pub const Error = models.Error || std.json.ParseError(std.json.Scanner) || spiece.Error || error{ UnsupportedAddedToken, BadRequestSpans, UnsafeNormalizedAddedTokenMask, UnsafeAddedTokenMask, TokenizerNestingTooDeep };
pub const Span = [2]usize;
pub const MaskWork = trie_mod.MaskWork;
const Trie = trie_mod.Trie;
const Pre = struct { text: []const u8, zero: usize }; // a gap already normalized, and its first-piece offset
const scratch_stack_bytes = 4096; // small calls keep their scratch on the stack before spilling to the allocator

pub const AddedToken = struct {
    id: u32,
    content: []const u8,
    special: bool = false,
    lstrip: bool = false,
    rstrip: bool = false,
    normalized: bool = false,
};

/// Dense id-to-token table; entries put after loading stay owned by the caller.
pub const IdTable = struct {
    allocator: Allocator,
    tokens: std.ArrayList(?[]const u8) = .empty,

    pub fn put(t: *IdTable, id: u32, token: []const u8) Allocator.Error!void {
        if (id > models.max_id) return error.OutOfMemory; // loaders refuse such a file first; `id + 1` must never wrap
        if (id >= t.tokens.items.len) try t.tokens.appendNTimes(t.allocator, null, id + 1 - t.tokens.items.len);
        t.tokens.items[id] = token;
    }

    pub fn get(t: *const IdTable, id: u32) ?[]const u8 {
        return if (id < t.tokens.items.len) t.tokens.items[id] else null;
    }

    pub fn deinit(t: *IdTable) void {
        t.tokens.deinit(t.allocator);
    }
};

/// Lossy UTF-8 replacement keeps unchanged byte offsets and marks replacements that consume request bytes.
fn validMasked(a: Allocator, text: []const u8, spans: []const Span) Allocator.Error!struct { text: []const u8, spans: []const Span } {
    if (std.unicode.utf8ValidateSlice(text)) return .{ .text = text, .spans = spans };
    var out: std.ArrayList(u8) = .empty;
    var mapped: std.ArrayList(Span) = .empty;
    var at: usize = 0;
    var cursor: usize = 0;
    while (at < text.len) {
        const step = unicode.scan(text, at);
        const offset = out.items.len;
        if (step.cp == null) try out.appendSlice(a, "\u{fffd}") else try out.appendSlice(a, text[at..][0..step.len]);
        while (cursor < spans.len and spans[cursor][1] <= at) cursor += 1;
        var j = cursor;
        while (j < spans.len and spans[j][0] < at + step.len) : (j += 1) {
            const p = spans[j];
            const from = if (step.cp == null) offset else offset + @max(at, p[0]) - at;
            const to = if (step.cp == null) out.items.len else offset + @min(at + step.len, p[1]) - at;
            if (mapped.items.len > 0 and mapped.items[mapped.items.len - 1][1] >= from) {
                mapped.items[mapped.items.len - 1][1] = @max(mapped.items[mapped.items.len - 1][1], to);
            } else try mapped.append(a, .{ from, to });
        }
        at += step.len;
    }
    return .{ .text = out.items, .spans = mapped.items };
}

const Segment = fast_bpe.Segment;

pub const Tokenizer = struct {
    /// Owns the loaded tables and backs each call's scratch, so concurrent calls need it thread-safe.
    allocator: Allocator,
    arena: ?*std.heap.ArenaAllocator = null,
    /// Token to id for the model vocabulary and every added token.
    vocab: std.StringHashMap(u32),
    id_to_token: IdTable,
    unk_id: ?u32 = null,
    added: []const AddedToken = &.{},
    added_ids: []const u64 = &.{}, // loaded once; one bit per vocabulary id
    flagged_specials: []const AddedToken = &.{},
    model: models.Model,
    normalizer: ?steps.Normalizer = null,
    pre_tokenizer: ?steps.PreTokenizer = null,
    decoder: ?steps.Decoder = null,
    raw: Trie = .{},
    normalized: Trie = .{},
    normalized_masked: Trie = .{},
    specials: std.StringHashMapUnmanaged(void) = .empty,
    memo: ?*Memo = null, // long segments' ids kept between encodes (null: each encode tokenizes everything)
    fast: ?fast_bpe.FastPath = null,
    byte_pieces: ?byte_join.Pieces = null,
    pub fn deinit(t: *Tokenizer) void {
        t.vocab.deinit();
        t.id_to_token.deinit();
        if (t.memo) |m| m.destroy();
        if (t.arena) |arena| {
            arena.deinit();
            t.allocator.destroy(arena);
        }
        t.* = undefined;
    }

    /// New Split regex, empty memo; call before the tokenizer is shared: an encode in flight keeps the old memo.
    pub fn overrideSplit(t: *Tokenizer, pattern: []const u8) !void {
        const pre = if (t.pre_tokenizer) |*p| p else return error.NoSplitRegex;
        const split = firstSplit(pre) orelse return error.NoSplitRegex;
        split.pattern = .{ .regex = try regex.Regex.compile(t.arena.?.allocator(), pattern) };
        split.fast_split = fast_split.detect(pattern);
        t.fast = fast_bpe.detect(&t.model, &t.vocab, t.normalizer, t.pre_tokenizer);
        if (t.memo) |m| {
            const gpa = m.gpa;
            const cap = m.cap;
            m.destroy();
            t.memo = Memo.create(gpa, cap) catch null; // without a memo every encode tokenizes, which is only slower
        }
    }

    /// Id of a token written out whole, such as a chat template's special token.
    pub fn specialTokenId(t: *const Tokenizer, text: []const u8) ?u32 {
        return t.vocab.get(text);
    }

    /// Added-token membership does not require the special flag.
    pub fn isAdded(t: *const Tokenizer, id: u32) bool {
        for (t.added) |token| if (token.id == id) return true;
        return false;
    }

    /// Token ids for `text`, without post-processor tokens; invalid UTF-8 reads as U+FFFD. Caller frees with `a`.
    pub fn encode(t: *const Tokenizer, a: Allocator, text: []const u8) Error![]u32 {
        var stack: [scratch_stack_bytes]u8 = undefined;
        var fallback = std.heap.BufferFirstAllocator.init(&stack, t.allocator);
        var arena = std.heap.ArenaAllocator.init(fallback.allocator());
        defer arena.deinit();
        var ctx = steps.Context{ .a = arena.allocator(), .matcher = .{ .a = arena.allocator() } };
        var valid = text;
        if (!std.unicode.utf8ValidateSlice(text)) {
            var fixed: std.ArrayList(u8) = .empty;
            try unicode.appendLossy(&fixed, ctx.a, text);
            valid = fixed.items;
        }
        var ids: std.ArrayList(u32) = .empty;
        const segs = try t.splitAdded(&ctx, &t.raw, valid);
        if (t.fast) |*fp| if (t.normalized.ends.items.len == 0 and t.memo == null) {
            try fast_bpe_parallel.encodeSegments(fp, &t.model, &t.vocab, t.allocator, ctx.a, valid, segs, &ids);
            return a.dupe(u32, ids.items);
        };
        for (segs) |seg| {
            if (seg.id) |id| try ids.append(ctx.a, id) else if (seg.end > seg.start) try t.encodeSegment(&ctx, valid[seg.start..seg.end], seg.start == 0, &ids, null);
        }
        return a.dupe(u32, ids.items);
    }

    /// Request spans cannot participate in an added spelling, including across adjacent strings.
    pub fn encodeMasked(t: *const Tokenizer, a: Allocator, text: []const u8, spans: []const Span) Error![]u32 {
        return t.encodeMaskedCounted(a, text, spans, null);
    }

    /// The optional work receipt counts span visits, trie transitions and masked gaps, independent of timing.
    pub fn encodeMaskedCounted(t: *const Tokenizer, a: Allocator, text: []const u8, spans: []const Span, work: ?*MaskWork) Error![]u32 {
        if (spans.len == 0) return t.encode(a, text);
        var previous: usize = 0;
        for (spans) |p| {
            if (work) |w| w.spans += 1;
            if (p[0] < previous or p[0] >= p[1] or p[1] > text.len) return error.BadRequestSpans;
            previous = p[1];
        }
        var stack: [scratch_stack_bytes]u8 = undefined;
        var fallback = std.heap.BufferFirstAllocator.init(&stack, t.allocator);
        var arena = std.heap.ArenaAllocator.init(fallback.allocator());
        defer arena.deinit();
        var ctx = steps.Context{ .a = arena.allocator(), .matcher = .{ .a = arena.allocator() } };
        const valid = try validMasked(ctx.a, text, spans);
        var ids: std.ArrayList(u32) = .empty;
        var cursor: usize = 0;
        for (try t.splitAddedMasked(&ctx, &t.raw, valid.text, valid.spans, work)) |seg| {
            if (seg.id) |id| {
                try ids.append(ctx.a, id);
                continue;
            }
            if (seg.start == seg.end) continue;
            while (cursor < valid.spans.len and valid.spans[cursor][1] <= seg.start) {
                cursor += 1;
                if (work) |w| w.spans += 1;
            }
            const request = cursor < valid.spans.len and valid.spans[cursor][0] < seg.end;
            const gap = valid.text[seg.start..seg.end];
            var pre: Pre = .{ .text = gap, .zero = if (seg.start == 0) unicode.decodeAt(gap, 0).len else 0 };
            const check = request and t.normalized_masked.ends.items.len > 0;
            if (check and t.normalizer != null) pre.text = try t.normalizer.?.apply(&ctx, gap, &pre.zero);
            if (!check or t.normalized_masked.next(pre.text, 0) == null) {
                const from = ids.items.len;
                try t.encodeSegment(&ctx, gap, seg.start == 0, &ids, if (check) pre else null);
                if (request) try t.refuseAdded(ids.items[from..]);
            } else {
                if (work) |w| w.masked += 1;
                // A cached gap with this text may have been encoded using a different mask.
                var clipped: std.ArrayList(Span) = .empty;
                var j = cursor;
                while (j < valid.spans.len and valid.spans[j][0] < seg.end) : (j += 1) {
                    const p = valid.spans[j];
                    try clipped.append(ctx.a, .{ @max(seg.start, p[0]) - seg.start, @min(seg.end, p[1]) - seg.start });
                    if (work) |w| w.spans += 1;
                }
                try t.encodeTextMasked(&ctx, gap, seg.start == 0, &ids, true, clipped.items, pre);
            }
        }
        return a.dupe(u32, ids.items);
    }

    fn refuseAdded(t: *const Tokenizer, ids: []const u32) error{UnsafeAddedTokenMask}!void {
        for (ids) |id| {
            const word = id / 64;
            if (word < t.added_ids.len and t.added_ids[word] & (@as(u64, 1) << @as(u6, @intCast(id % 64))) != 0)
                return error.UnsafeAddedTokenMask;
        }
    }

    /// Encode through the memo for a segment of `min_bytes` or more: its kept ids, else encoded and kept.
    fn encodeSegment(t: *const Tokenizer, ctx: *steps.Context, text: []const u8, first: bool, ids: *std.ArrayList(u32), pre: ?Pre) Error!void {
        const m = t.memo orelse return t.encodeTextMasked(ctx, text, first, ids, true, &.{}, pre);
        if (text.len < @import("memo.zig").min_bytes) return t.encodeTextMasked(ctx, text, first, ids, true, &.{}, pre);
        if (try m.append(text, first, ctx.a, ids)) return;
        const from = ids.items.len;
        try t.encodeTextMasked(ctx, text, first, ids, true, &.{}, pre);
        m.put(text, first, ids.items[from..]);
    }

    /// `encode` with no added token matched: text that spells one (a quoted marker) is ordinary text.
    pub fn encodePlain(t: *const Tokenizer, a: Allocator, text: []const u8) Error![]u32 {
        var stack: [scratch_stack_bytes]u8 = undefined;
        var fallback = std.heap.BufferFirstAllocator.init(&stack, t.allocator);
        var arena = std.heap.ArenaAllocator.init(fallback.allocator());
        defer arena.deinit();
        var ctx = steps.Context{ .a = arena.allocator(), .matcher = .{ .a = arena.allocator() } };
        var valid = text;
        if (!std.unicode.utf8ValidateSlice(text)) {
            var fixed: std.ArrayList(u8) = .empty;
            try unicode.appendLossy(&fixed, ctx.a, text);
            valid = fixed.items;
        }
        var ids: std.ArrayList(u32) = .empty;
        if (valid.len > 0) try t.encodeTextWith(&ctx, valid, true, &ids, false);
        return a.dupe(u32, ids.items);
    }

    fn encodeTextWith(t: *const Tokenizer, ctx: *steps.Context, text: []const u8, first: bool, ids: *std.ArrayList(u32), added: bool) Error!void {
        return t.encodeTextMasked(ctx, text, first, ids, added, &.{}, null);
    }

    fn encodeTextMasked(t: *const Tokenizer, ctx: *steps.Context, text: []const u8, first: bool, ids: *std.ArrayList(u32), added: bool, spans: []const Span, pre: ?Pre) Error!void {
        if (t.fast) |*fp| if (!added or t.normalized.ends.items.len == 0) {
            const from = ids.items.len;
            try fast_bpe_parallel.encode(fp, &t.model, &t.vocab, t.allocator, ctx.a, text, ids);
            if (spans.len > 0) try t.refuseAdded(ids.items[from..]);
            return;
        };
        var zero: usize = if (pre) |p| p.zero else if (first) unicode.decodeAt(text, 0).len else 0;
        var mapped_spans = spans;
        const can_map = if (t.normalizer) |*n| mask_spans.mapsSpans(n) else true;
        const norm_ptr: ?*const steps.Normalizer = if (t.normalizer) |*n| n else null;
        const normalized = try mask_spans.normalize(norm_ptr, ctx, text, first, added, &zero, &mapped_spans) orelse
            if (pre) |p| p.text else if (norm_ptr) |n| try n.apply(ctx, text, &zero) else text;
        const whole = [_]Segment{.{ .start = 0, .end = normalized.len, .id = null }};
        // A normalized match in a mixed gap requires exact byte offsets; otherwise refuse it.
        if (added and spans.len > 0 and !can_map and t.normalized.next(normalized, 0) != null)
            return error.UnsafeNormalizedAddedTokenMask;
        const segs: []const Segment = if (!added)
            &whole
        else if (spans.len == 0)
            try t.splitAdded(ctx, &t.normalized, normalized)
        else if (can_map)
            try t.splitAddedMasked(ctx, &t.normalized, normalized, mapped_spans, null)
        else
            &whole;
        for (segs) |seg| {
            if (seg.id) |id| {
                try ids.append(ctx.a, id);
                continue;
            }
            if (seg.end == seg.start) continue;
            var pieces: std.ArrayList(steps.Piece) = .empty;
            try pieces.append(ctx.a, .{ .text = normalized[seg.start..seg.end], .first = seg.start < zero });
            if (t.pre_tokenizer) |*p| try p.apply(ctx, &pieces);
            for (pieces.items) |piece| {
                const from = ids.items.len;
                try t.model.tokenize(ctx, &t.vocab, piece.text, ids);
                if (spans.len > 0) try t.refuseAdded(ids.items[from..]);
            }
        }
    }

    /// Added-token split with tokenizers' lstrip and rstrip rules.
    fn splitAdded(t: *const Tokenizer, ctx: *steps.Context, trie: *const Trie, s: []const u8) Error![]const Segment {
        var out: std.ArrayList(Segment) = .empty;
        var done: usize = 0;
        var at: usize = 0;
        while (trie.next(s, at)) |hit| {
            at = hit.end;
            done = try t.pushAdded(ctx.a, s, &out, hit, done);
        }
        if (done < s.len) try out.append(ctx.a, .{ .start = done, .end = s.len, .id = null });
        return out.items;
    }

    fn splitAddedMasked(t: *const Tokenizer, ctx: *steps.Context, trie: *const Trie, s: []const u8, spans: []const Span, work: ?*MaskWork) Error![]const Segment {
        var hits: std.ArrayList(Trie.Match) = .empty;
        var run_start: usize = 0;
        for (0..spans.len + 1) |i| {
            if (work) |w| w.spans += 1;
            const end = if (i < spans.len) spans[i][0] else s.len;
            var at: usize = 0;
            while (trie.nextCounted(s[run_start..end], at, work)) |hit| {
                try hits.append(ctx.a, .{ .start = run_start + hit.start, .end = run_start + hit.end, .token = hit.token });
                at = hit.end;
            }
            if (i < spans.len) run_start = spans[i][1];
        }
        var out: std.ArrayList(Segment) = .empty;
        var done: usize = 0;
        for (hits.items) |hit| done = try t.pushAdded(ctx.a, s, &out, hit, done);
        if (done < s.len) try out.append(ctx.a, .{ .start = done, .end = s.len, .id = null });
        return out.items;
    }

    fn pushAdded(t: *const Tokenizer, a: Allocator, s: []const u8, out: *std.ArrayList(Segment), hit: Trie.Match, done: usize) Error!usize {
        const token = t.added[hit.token];
        var start = hit.start;
        var stop = hit.end;
        if (token.lstrip) {
            var k = start;
            while (k > done) {
                var c = k - 1;
                while (c > done and s[c] & 0xC0 == 0x80) c -= 1;
                if (!unicode.isSpace(unicode.decodeAt(s, c).cp)) break;
                k = c;
            }
            start = k;
        }
        if (token.rstrip) while (stop < s.len) {
            const d = unicode.decodeAt(s, stop);
            if (!unicode.isSpace(d.cp)) break;
            stop += d.len;
        };
        if (start > done) try out.append(a, .{ .start = done, .end = start, .id = null });
        try out.append(a, .{ .start = start, .end = stop, .id = token.id });
        return stop;
    }

    /// Text for `ids` through the decoder chain; unknown ids are skipped. Caller frees with `a`.
    pub fn decode(t: *const Tokenizer, a: Allocator, ids: []const u32, skip_special_tokens: bool) Error![]u8 {
        var stack: [scratch_stack_bytes]u8 = undefined;
        var fallback = std.heap.BufferFirstAllocator.init(&stack, t.allocator);
        var arena = std.heap.ArenaAllocator.init(fallback.allocator());
        defer arena.deinit();
        var ctx = steps.Context{ .a = arena.allocator(), .matcher = .{ .a = arena.allocator() } };
        var tokens = try std.ArrayList([]const u8).initCapacity(ctx.a, ids.len);
        for (ids) |id| {
            const token = t.id_to_token.get(id) orelse continue;
            if (skip_special_tokens and t.specials.contains(token)) continue;
            tokens.appendAssumeCapacity(token);
        }
        if (t.decoder) |*d| return d.decode(a, &ctx, tokens.items);
        return std.mem.join(a, " ", tokens.items);
    }

    /// Exact, possibly incomplete UTF-8 bytes; null for context-dependent decoders. Caller frees with `a`.
    pub fn tokenBytes(t: *const Tokenizer, a: Allocator, id: u32) Error!?[]u8 {
        const d = if (t.decoder) |*decoder| decoder else return null;
        if (!d.tokenLocal()) return null;
        const piece = t.id_to_token.get(id) orelse return try a.dupe(u8, "");
        if (t.specials.contains(piece)) return try a.dupe(u8, piece);
        var stack: [scratch_stack_bytes]u8 = undefined;
        var fallback = std.heap.BufferFirstAllocator.init(&stack, t.allocator);
        var arena = std.heap.ArenaAllocator.init(fallback.allocator());
        defer arena.deinit();
        var ctx = steps.Context{ .a = arena.allocator(), .matcher = .{ .a = arena.allocator() }, .raw_bytes = true };
        return try d.decode(a, &ctx, &.{piece});
    }
};

/// Loads `path/tokenizer.json`, `path/spiece.model`, a .json or .model file; a Qwen2 slow export is converted.
pub fn loadTokenizer(io: std.Io, a: Allocator, path: []const u8) !Tokenizer {
    if (std.mem.endsWith(u8, path, ".model")) return loadSpiece(io, a, path);
    const file = if (std.mem.endsWith(u8, path, ".json")) try a.dupe(u8, path) else try std.fmt.allocPrint(a, "{s}/tokenizer.json", .{path});
    defer a.free(file);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, file, a, .limited(128 << 20)) catch |e| {
        if (e != error.FileNotFound or std.mem.endsWith(u8, path, ".json")) return e;
        const model = try std.fmt.allocPrint(a, "{s}/spiece.model", .{path});
        defer a.free(model);
        if (loadSpiece(io, a, model)) |t| return t else |f| if (f != error.FileNotFound) return f;
        const converted = qwen2_slow.converted(io, a, path) catch |f| return if (f == error.FileNotFound) e else f;
        defer a.free(converted);
        return parse(a, converted);
    };
    defer a.free(bytes);
    return parse(a, bytes);
}

fn loadSpiece(io: std.Io, a: Allocator, path: []const u8) !Tokenizer {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(128 << 20));
    defer a.free(bytes);
    return parseSpiece(a, bytes);
}

/// Builds a tokenizer from a SentencePiece ModelProto: Unigram pieces, the Precompiled normalizer and Metaspace decode.
pub fn parseSpiece(a: Allocator, bytes: []const u8) Error!Tokenizer {
    const arena = try a.create(std.heap.ArenaAllocator);
    arena.* = .init(a);
    const parts = spiece.parse(a, arena.allocator(), bytes) catch |e| {
        arena.deinit();
        a.destroy(arena);
        return e;
    };
    return .{ .allocator = a, .arena = arena, .vocab = parts.vocab, .id_to_token = .{ .allocator = a, .tokens = parts.tokens }, .model = parts.model, .unk_id = parts.unk_id, .normalizer = parts.normalizer, .pre_tokenizer = parts.pre_tokenizer, .decoder = parts.decoder, .specials = parts.specials };
}

pub fn parse(a: Allocator, json: []const u8) Error!Tokenizer {
    const depth = @import("json_depth.zig");
    if (depth.deeperThan(json, depth.max_depth)) return error.TokenizerNestingTooDeep;
    const arena = try a.create(std.heap.ArenaAllocator);
    arena.* = .init(a);
    var t = Tokenizer{ .allocator = a, .arena = arena, .vocab = .init(a), .id_to_token = .{ .allocator = a }, .model = .empty(.bpe) };
    errdefer t.deinit();
    const keep = arena.allocator();
    var scratch_arena = std.heap.ArenaAllocator.init(a);
    defer scratch_arena.deinit();
    const scratch = scratch_arena.allocator();
    var scanner = std.json.Scanner.initCompleteInput(scratch, json);
    const options = std.json.ParseOptions{ .max_value_len = json.len, .allocate = .alloc_always };
    var added: std.json.Value = .null;
    var have_model = false;
    if (try scanner.next() != .object_begin) return error.InvalidTokenizer;
    while (true) {
        const key = switch (try scanner.nextAlloc(scratch, .alloc_if_needed)) {
            .object_end => break,
            .string => |s| s,
            .allocated_string => |s| s,
            else => return error.InvalidTokenizer,
        };
        if (std.mem.eql(u8, key, "model")) {
            t.model = try models.load(keep, scratch, &scanner, &t.vocab, &t.id_to_token);
            have_model = true;
        } else if (std.mem.eql(u8, key, "added_tokens")) {
            added = try std.json.innerParse(std.json.Value, scratch, &scanner, options);
        } else if (std.mem.eql(u8, key, "normalizer")) {
            const v = try std.json.innerParse(std.json.Value, keep, &scanner, options);
            if (v != .null) t.normalizer = try steps.Normalizer.parse(keep, v);
        } else if (std.mem.eql(u8, key, "pre_tokenizer")) {
            const v = try std.json.innerParse(std.json.Value, keep, &scanner, options);
            if (v != .null) t.pre_tokenizer = try steps.PreTokenizer.parse(keep, v);
        } else if (std.mem.eql(u8, key, "decoder")) {
            const v = try std.json.innerParse(std.json.Value, keep, &scanner, options);
            if (v != .null) t.decoder = try steps.Decoder.parse(keep, v);
        } else try scanner.skipValue();
    }
    if (!have_model) return error.InvalidTokenizer;
    // Metaspace's "first" scheme needs original offsets, tracked here through Prepend, Replace and Strip only.
    if (t.pre_tokenizer) |*p| if (p.firstScheme() == .nested or (p.firstScheme() == .leading and t.normalizer != null and t.normalizer.?.hasForms()))
        return error.UnsupportedPreTokenizer;
    try addTokens(&t, keep, scratch, added);
    t.unk_id = if (t.model.unk_token) |u| t.model.id(&t.vocab, u) else null;
    t.fast = fast_bpe.detect(&t.model, &t.vocab, t.normalizer, t.pre_tokenizer);
    t.byte_pieces = try byte_join.build(&t, keep);
    return t;
}
/// Registers added tokens the way tokenizers' AddedVocabulary does: vocabulary ids first, then new ids past the model.
fn addTokens(t: *Tokenizer, keep: Allocator, scratch: Allocator, list: std.json.Value) Error!void {
    if (list == .null) return;
    if (list != .array) return error.InvalidTokenizer;
    const items = list.array.items;
    var ids = std.StringHashMap(u32).init(scratch);
    var max: ?u32 = null;
    for (items) |item| {
        const content = steps.string(item, "content") orelse return error.InvalidTokenizer;
        // tokenizers' single_word uses Unicode \w (Alphabetic, from PropList), which these tables do not carry.
        if (steps.flag(item, "single_word", false)) return error.UnsupportedAddedToken;
        if (content.len == 0) continue;
        if (steps.flag(item, "special", false)) try t.specials.put(keep, try keep.dupe(u8, content), {});
        if (ids.contains(content)) continue;
        const id = t.model.id(&t.vocab, content) orelse if (max) |m| (if (m >= t.model.size or t.model.size == 0) (if (m < std.math.maxInt(u32) - 1) m + 1 else return error.InvalidTokenizer) else t.model.size) else t.model.size;
        if (id > models.max_id) return error.InvalidTokenizer;
        max = @max(max orelse id, id);
        try ids.put(content, id);
    }
    var tokens: std.ArrayList(AddedToken) = .empty;
    var seen = std.StringHashMap(void).init(scratch);
    // tokenizers lists special tokens before the others; a content's first special entry sets its flags.
    for ([_]bool{ true, false }) |special_pass| for (items) |item| {
        const content = steps.string(item, "content").?;
        const special = steps.flag(item, "special", false);
        if (content.len == 0 or special != special_pass or seen.contains(content)) continue;
        if (!special and t.specials.contains(content)) continue;
        try seen.put(content, {});
        try tokens.append(keep, .{
            .id = ids.get(content).?,
            .content = try keep.dupe(u8, content),
            .special = special,
            .lstrip = steps.flag(item, "lstrip", false),
            .rstrip = steps.flag(item, "rstrip", false),
            .normalized = steps.flag(item, "normalized", !special),
        });
    };
    t.added = tokens.items;
    var specials: usize = 0;
    while (specials < tokens.items.len and tokens.items[specials].special) specials += 1;
    t.flagged_specials = tokens.items[0..specials];
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    var ctx = steps.Context{ .a = arena.allocator(), .matcher = .{ .a = arena.allocator() } };
    for (tokens.items, 0..) |token, index| {
        const only = t.model.id(&t.vocab, token.content) == null;
        if (only) {
            try t.vocab.put(token.content, token.id);
            try t.model.added_only.put(keep, token.content, {});
        }
        var zero: usize = 0;
        const text = if (token.normalized and t.normalizer != null) try keep.dupe(u8, try t.normalizer.?.apply(&ctx, token.content, &zero)) else token.content;
        // Normalization changes the matching key; the decoder retains the added token's original spelling.
        try t.id_to_token.put(token.id, token.content);
        try (if (token.normalized) &t.normalized else &t.raw).insert(keep, text, @intCast(index));
        if (token.normalized and (token.special or only)) try t.normalized_masked.insert(keep, text, @intCast(index));
    }
    if (tokens.items.len > 0) {
        const size = t.id_to_token.tokens.items.len;
        const bits = try keep.alloc(u64, size / 64 + @intFromBool(size % 64 != 0));
        @memset(bits, 0);
        for (tokens.items) |token| if (token.special or t.model.added_only.contains(token.content)) {
            bits[token.id / 64] |= @as(u64, 1) << @as(u6, @intCast(token.id % 64));
        };
        t.added_ids = bits;
    }
}

/// A vocabulary id of 2^32 - 2, set without its 64 GiB dense entry, then added tokens: new ids 2^32 - 1, then 2^32.
fn addPastLastId(added: []const u8) !void {
    var t = try parse(std.testing.allocator, "{\"model\":{\"type\":\"WordLevel\",\"unk_token\":\"a\",\"vocab\":{\"a\":0}}}");
    defer t.deinit();
    t.vocab.getPtr("a").?.* = std.math.maxInt(u32) - 1;
    var scratch = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer scratch.deinit();
    const list = try std.json.parseFromSliceLeaky(std.json.Value, scratch.allocator(), added, .{});
    try std.testing.expectError(error.InvalidTokenizer, addTokens(&t, t.arena.?.allocator(), scratch.allocator(), list));
}

// In a child: if addTokens' u32 `m + 1` is unchecked, a safe build panics and only this test fails
test "an added token whose new id would be 2^32 - 1 or more is refused, not wrapped" {
    const isolate = @import("sys").isolate;
    const lists = [_][]const u8{ "[{\"content\":\"a\"},{\"content\":\"b\"},{\"content\":\"c\"}]", "[{\"content\":\"a\"},{\"content\":\"b\",\"special\":true}]" };
    var outcomes: [lists.len]isolate.Outcome = undefined;
    for (lists, &outcomes) |added, *outcome| outcome.* = try isolate.run(addPastLastId, .{added});
    try std.testing.expectEqualSlices(isolate.Outcome, &.{ .passed, .passed }, &outcomes);
}

test {
    _ = tekken;
    _ = @import("tokenizer_test.zig");
    _ = @import("json_depth.zig");
    _ = @import("masked_test.zig");
    _ = @import("unicode_nfkc_test.zig");
    _ = @import("fast_bpe_test.zig");
    _ = @import("unigram_test.zig");
    _ = @import("precompiled_test.zig");
    _ = @import("spiece_proto_test.zig");
    _ = @import("unigram_load_test.zig");
    _ = @import("umt5_clean_test.zig");
    _ = split_barrier;
}

/// The first Split whose pattern is a regex, in a pre-tokenizer or its sequence.
fn firstSplit(p: *steps.PreTokenizer) ?*@FieldType(steps.PreTokenizer, "split") {
    switch (p.*) {
        .split => |*s| return if (s.pattern == .regex) s else null,
        .sequence => |list| for (@constCast(list)) |*q| if (firstSplit(q)) |s| return s,
        else => {},
    }
    return null;
}
