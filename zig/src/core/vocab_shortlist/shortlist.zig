const std = @import("std");

pub const NOT_IN_SHORTLIST: u32 = std.math.maxInt(u32);
pub const MAX_SUPPORTED_VOCAB: u32 = 1 << 26;

pub const ScriptClass = enum(u8) {
    special = 0,
    single_byte = 1,
    code_punct = 2,
    latin = 3,
    cjk = 4,
    cyrillic = 5,
    arabic = 6,
    hangul = 7,
    kana = 8,
    other = 9,
};

pub const SCRIPT_CLASS_COUNT: usize = 10;

const CONTENT_SCRIPTS = [_]ScriptClass{
    .code_punct,
    .latin,
    .cjk,
    .cyrillic,
    .arabic,
    .hangul,
    .kana,
};

pub const ScriptQuotas = struct {
    code_punct: u32 = 0,
    latin: u32 = 0,
    cjk: u32 = 0,
    cyrillic: u32 = 0,
    arabic: u32 = 0,
    hangul: u32 = 0,
    kana: u32 = 0,

    pub fn forClass(self: ScriptQuotas, class: ScriptClass) u32 {
        return switch (class) {
            .code_punct => self.code_punct,
            .latin => self.latin,
            .cjk => self.cjk,
            .cyrillic => self.cyrillic,
            .arabic => self.arabic,
            .hangul => self.hangul,
            .kana => self.kana,
            else => 0,
        };
    }

    pub fn total(self: ScriptQuotas) u64 {
        return @as(u64, self.code_punct) +
            @as(u64, self.latin) +
            @as(u64, self.cjk) +
            @as(u64, self.cyrillic) +
            @as(u64, self.arabic) +
            @as(u64, self.hangul) +
            @as(u64, self.kana);
    }

    pub fn balanced(reserve_budget: u32) ScriptQuotas {
        const share = reserve_budget / @as(u32, @intCast(CONTENT_SCRIPTS.len));
        return .{
            .code_punct = share,
            .latin = share,
            .cjk = share,
            .cyrillic = share,
            .arabic = share,
            .hangul = share,
            .kana = share,
        };
    }
};

pub const ScriptCounts = struct {
    counts: [SCRIPT_CLASS_COUNT]u32 = @splat(0),

    pub fn get(self: ScriptCounts, class: ScriptClass) u32 {
        return self.counts[@backingInt(class)];
    }

    pub fn inc(self: *ScriptCounts, class: ScriptClass) void {
        self.counts[@backingInt(class)] += 1;
    }

    pub fn sum(self: ScriptCounts) u64 {
        var acc: u64 = 0;
        for (self.counts) |c| acc += c;
        return acc;
    }
};

pub const TokenEntry = struct {
    id: u32,
    piece: []const u8,
    is_special: bool = false,
    frequency: u64 = 0,
};

pub const ShortlistConfig = struct {
    vocab_size: u32,
    max_tokens: u32,
    script_quotas: ScriptQuotas = .{},
    auto_multilingual_floor: bool = true,
    require_all_specials: bool = true,
    require_all_single_byte: bool = false,
};

pub const ShortlistError = error{
    InvalidVocabSize,
    InvalidCapacity,
    CapacityExceedsVocab,
    CapacityTooSmall,
    QuotaExceedsCapacity,
    EmptyVocabulary,
    TooManyEntries,
    TokenIdOutOfBounds,
    DuplicateTokenId,
    VocabOverflow,
    OutOfMemory,
};

pub const StaticShortlist = struct {
    vocab_size: u32,
    token_ids: []u32,
    membership_bits: []u64,
    id_to_rank: []u32,
    script_counts: ScriptCounts,

    pub fn deinit(self: *StaticShortlist, allocator: std.mem.Allocator) void {
        allocator.free(self.token_ids);
        allocator.free(self.membership_bits);
        allocator.free(self.id_to_rank);
        self.* = undefined;
    }

    pub fn len(self: StaticShortlist) usize {
        return self.token_ids.len;
    }

    pub fn contains(self: StaticShortlist, token_id: u32) bool {
        if (token_id >= self.vocab_size) return false;
        const word = @as(usize, token_id >> 6);
        const shift: u6 = @intCast(token_id & 63);
        return ((self.membership_bits[word] >> shift) & 1) != 0;
    }

    pub fn rankOf(self: StaticShortlist, token_id: u32) ?u32 {
        if (token_id >= self.vocab_size) return null;
        const rank = self.id_to_rank[@as(usize, token_id)];
        if (rank == NOT_IN_SHORTLIST) return null;
        return rank;
    }

    pub fn tokenAt(self: StaticShortlist, rank: u32) ?u32 {
        const idx = @as(usize, rank);
        if (idx >= self.token_ids.len) return null;
        return self.token_ids[idx];
    }

    pub fn validateInvariants(self: StaticShortlist) bool {
        if (self.vocab_size == 0 or self.vocab_size > MAX_SUPPORTED_VOCAB) return false;
        if (self.id_to_rank.len != @as(usize, self.vocab_size)) return false;
        if (self.membership_bits.len != wordCount(self.vocab_size)) return false;
        if (self.token_ids.len > @as(usize, self.vocab_size)) return false;
        if (self.script_counts.sum() != self.token_ids.len) return false;

        var prev: u32 = 0;
        for (self.token_ids, 0..) |id, i| {
            if (id >= self.vocab_size) return false;
            if (i > 0 and id <= prev) return false;
            if (!self.contains(id)) return false;
            const rank = self.rankOf(id) orelse return false;
            if (@as(usize, rank) != i) return false;
            prev = id;
        }

        var bit_total: usize = 0;
        var rank_total: usize = 0;
        for (0..@as(usize, self.vocab_size)) |u| {
            const id: u32 = @intCast(u);
            const in_bits = self.contains(id);
            const maybe_rank = self.rankOf(id);
            if (in_bits != (maybe_rank != null)) return false;
            if (in_bits) bit_total += 1;
            if (maybe_rank) |r| {
                if (@as(usize, r) >= self.token_ids.len) return false;
                if (self.token_ids[@as(usize, r)] != id) return false;
                rank_total += 1;
            }
        }
        return bit_total == self.token_ids.len and rank_total == self.token_ids.len;
    }
};

fn wordCount(vocab_size: u32) usize {
    return (@as(usize, vocab_size) + 63) / 64;
}

fn bitIsSet(bits: []const u64, id: u32) bool {
    const word = @as(usize, id >> 6);
    const shift: u6 = @intCast(id & 63);
    return ((bits[word] >> shift) & 1) != 0;
}

fn setBit(bits: []u64, id: u32) void {
    const word = @as(usize, id >> 6);
    const shift: u6 = @intCast(id & 63);
    bits[word] |= (@as(u64, 1) << shift);
}

fn isNeutralSeparator(cp: u21) bool {
    return cp == ' ' or cp == '\t' or cp == '\n' or cp == '\r' or cp == 0x2581 or cp == 0x0120;
}

fn isCodePunct(cp: u21) bool {
    if (cp >= '0' and cp <= '9') return true;
    return switch (cp) {
        '!',
        '"',
        '#',
        '$',
        '%',
        '&',
        '\'',
        '(',
        ')',
        '*',
        '+',
        ',',
        '-',
        '.',
        '/',
        ':',
        ';',
        '<',
        '=',
        '>',
        '?',
        '@',
        '[',
        '\\',
        ']',
        '^',
        '_',
        '`',
        '{',
        '|',
        '}',
        '~',
        => true,
        else => false,
    };
}

fn classifyCodepoint(cp: u21) ?ScriptClass {
    if (isNeutralSeparator(cp)) return null;
    if ((cp >= 0x3040 and cp <= 0x30FF) or (cp >= 0x31F0 and cp <= 0x31FF) or
        (cp >= 0xFF65 and cp <= 0xFF9F))
    {
        return .kana;
    }
    if ((cp >= 0xAC00 and cp <= 0xD7AF) or (cp >= 0x1100 and cp <= 0x11FF) or
        (cp >= 0x3130 and cp <= 0x318F))
    {
        return .hangul;
    }
    if ((cp >= 0x4E00 and cp <= 0x9FFF) or (cp >= 0x3400 and cp <= 0x4DBF) or
        (cp >= 0x3000 and cp <= 0x303F) or (cp >= 0xF900 and cp <= 0xFAFF) or
        (cp >= 0xFF00 and cp <= 0xFF64) or (cp >= 0x20000 and cp <= 0x2CEAF))
    {
        return .cjk;
    }
    if ((cp >= 0x0400 and cp <= 0x052F) or (cp >= 0x2DE0 and cp <= 0x2DFF) or
        (cp >= 0xA640 and cp <= 0xA69F))
    {
        return .cyrillic;
    }
    if ((cp >= 0x0600 and cp <= 0x06FF) or (cp >= 0x0750 and cp <= 0x077F) or
        (cp >= 0x08A0 and cp <= 0x08FF) or (cp >= 0xFB50 and cp <= 0xFDFF) or
        (cp >= 0xFE70 and cp <= 0xFEFF))
    {
        return .arabic;
    }
    if ((cp >= 'A' and cp <= 'Z') or (cp >= 'a' and cp <= 'z') or
        (cp >= 0x00C0 and cp <= 0x024F) or (cp >= 0x1E00 and cp <= 0x1EFF))
    {
        return .latin;
    }
    if (isCodePunct(cp)) return .code_punct;
    return .other;
}

pub fn classifyPiece(piece: []const u8, is_special: bool) ScriptClass {
    if (is_special) return .special;
    if (piece.len == 1) return .single_byte;
    if (piece.len == 0) return .other;

    var votes: [SCRIPT_CLASS_COUNT]u32 = @splat(0);
    var neutral_count: u32 = 0;
    var i: usize = 0;
    while (i < piece.len) {
        const seq_len = std.unicode.utf8ByteSequenceLength(piece[i]) catch {
            votes[@backingInt(ScriptClass.other)] += 1;
            i += 1;
            continue;
        };
        if (i + seq_len > piece.len) {
            votes[@backingInt(ScriptClass.other)] += 1;
            break;
        }
        const cp = std.unicode.utf8Decode(piece[i .. i + seq_len]) catch {
            votes[@backingInt(ScriptClass.other)] += 1;
            i += 1;
            continue;
        };
        i += seq_len;
        if (classifyCodepoint(cp)) |class| {
            votes[@backingInt(class)] += 1;
        } else {
            neutral_count += 1;
        }
    }

    var best: ScriptClass = .other;
    var best_votes: u32 = 0;
    for (CONTENT_SCRIPTS) |class| {
        const v = votes[@backingInt(class)];
        if (v > best_votes) {
            best_votes = v;
            best = class;
        }
    }
    if (best_votes > 0) return best;
    if (votes[@backingInt(ScriptClass.other)] > 0) return .other;
    if (neutral_count > 0) return .code_punct;
    return .other;
}

const RankedToken = struct {
    id: u32,
    piece_len: u32,
    frequency: u64,
    class: ScriptClass,
};

fn rankLessThan(_: void, a: RankedToken, b: RankedToken) bool {
    if (a.frequency != b.frequency) return a.frequency > b.frequency;
    const a_empty = a.piece_len == 0;
    const b_empty = b.piece_len == 0;
    if (a_empty != b_empty) return !a_empty;
    if (a.piece_len != b.piece_len) return a.piece_len < b.piece_len;
    return a.id < b.id;
}

pub fn buildStaticShortlist(
    allocator: std.mem.Allocator,
    entries: []const TokenEntry,
    config: ShortlistConfig,
) ShortlistError!StaticShortlist {
    if (config.vocab_size == 0) return error.InvalidVocabSize;
    if (config.vocab_size > MAX_SUPPORTED_VOCAB) return error.VocabOverflow;
    if (config.max_tokens == 0) return error.InvalidCapacity;
    if (config.max_tokens > config.vocab_size) return error.CapacityExceedsVocab;
    if (entries.len == 0) return error.EmptyVocabulary;
    if (entries.len > @as(usize, config.vocab_size)) return error.TooManyEntries;
    if (config.script_quotas.total() > @as(u64, config.max_tokens)) {
        return error.QuotaExceedsCapacity;
    }

    const words = wordCount(config.vocab_size);
    const seen_bits = try allocator.alloc(u64, words);
    defer allocator.free(seen_bits);
    @memset(seen_bits, 0);

    const ranked = try allocator.alloc(RankedToken, entries.len);
    defer allocator.free(ranked);

    var avail_counts = ScriptCounts{};
    for (entries, 0..) |entry, idx| {
        if (entry.id >= config.vocab_size) return error.TokenIdOutOfBounds;
        if (bitIsSet(seen_bits, entry.id)) return error.DuplicateTokenId;
        setBit(seen_bits, entry.id);

        const class = classifyPiece(entry.piece, entry.is_special);
        avail_counts.inc(class);
        const clamped_len: u32 = @intCast(@min(entry.piece.len, std.math.maxInt(u32)));
        ranked[idx] = .{
            .id = entry.id,
            .piece_len = clamped_len,
            .frequency = entry.frequency,
            .class = class,
        };
    }

    const special_avail = avail_counts.get(.special);
    if (config.require_all_specials and special_avail > config.max_tokens) {
        return error.CapacityTooSmall;
    }
    const single_avail = avail_counts.get(.single_byte);
    const pinned_specials = @min(special_avail, config.max_tokens);
    if (config.require_all_single_byte and
        @as(u64, pinned_specials) + @as(u64, single_avail) > @as(u64, config.max_tokens))
    {
        return error.CapacityTooSmall;
    }

    std.mem.sort(RankedToken, ranked, {}, rankLessThan);

    const target_len: usize = @min(@as(usize, config.max_tokens), entries.len);
    const token_ids = try allocator.alloc(u32, target_len);
    errdefer allocator.free(token_ids);

    const membership_bits = try allocator.alloc(u64, words);
    errdefer allocator.free(membership_bits);
    @memset(membership_bits, 0);

    const id_to_rank = try allocator.alloc(u32, @as(usize, config.vocab_size));
    errdefer allocator.free(id_to_rank);
    @memset(id_to_rank, NOT_IN_SHORTLIST);

    var selected: usize = 0;
    var selected_counts = ScriptCounts{};

    for (ranked) |tok| {
        if (selected == target_len) break;
        if (tok.class != .special) continue;
        setBit(membership_bits, tok.id);
        token_ids[selected] = tok.id;
        selected_counts.inc(tok.class);
        selected += 1;
    }

    for (ranked) |tok| {
        if (selected == target_len) break;
        if (tok.class != .single_byte) continue;
        if (bitIsSet(membership_bits, tok.id)) continue;
        setBit(membership_bits, tok.id);
        token_ids[selected] = tok.id;
        selected_counts.inc(tok.class);
        selected += 1;
    }

    const remaining_after_pins = target_len - selected;
    const explicit_quotas = config.script_quotas.total() > 0;
    var present_scripts: usize = 0;
    for (CONTENT_SCRIPTS) |class| {
        if (avail_counts.get(class) > 0) present_scripts += 1;
    }

    if (remaining_after_pins > 0 and present_scripts > 0) {
        const auto_share: usize = if (!explicit_quotas and config.auto_multilingual_floor) blk: {
            const half = remaining_after_pins / (2 * present_scripts);
            break :blk if (half > 0) half else if (remaining_after_pins >= present_scripts) 1 else 0;
        } else 0;

        for (CONTENT_SCRIPTS) |class| {
            if (selected == target_len) break;
            const quota: usize = if (explicit_quotas)
                @as(usize, config.script_quotas.forClass(class))
            else
                auto_share;
            if (quota == 0) continue;

            var taken: usize = 0;
            for (ranked) |tok| {
                if (selected == target_len or taken == quota) break;
                if (tok.class != class) continue;
                if (bitIsSet(membership_bits, tok.id)) continue;
                setBit(membership_bits, tok.id);
                token_ids[selected] = tok.id;
                selected_counts.inc(tok.class);
                selected += 1;
                taken += 1;
            }
        }
    }

    for (ranked) |tok| {
        if (selected == target_len) break;
        if (bitIsSet(membership_bits, tok.id)) continue;
        setBit(membership_bits, tok.id);
        token_ids[selected] = tok.id;
        selected_counts.inc(tok.class);
        selected += 1;
    }

    std.debug.assert(selected == target_len);
    std.mem.sort(u32, token_ids, {}, std.sort.asc(u32));
    for (token_ids, 0..) |id, rank| {
        id_to_rank[@as(usize, id)] = @intCast(rank);
    }

    return .{
        .vocab_size = config.vocab_size,
        .token_ids = token_ids,
        .membership_bits = membership_bits,
        .id_to_rank = id_to_rank,
        .script_counts = selected_counts,
    };
}
