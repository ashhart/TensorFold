//! Operations moved from tokenizer.zig; bodies are unchanged.
const owner = @import("tokenizer.zig");
const std = @import("std");
const gguf = @import("gguf.zig");
const SpecialToken = owner.SpecialToken;
const packPair = owner.packPair;
const isExplicitInkling2Special = owner.isExplicitInkling2Special;
const Tokenizer = owner.Tokenizer;

fn isWs(ch: u8) bool {
    return ch == ' ' or ch == '\t' or ch == '\n' or ch == '\r';
}

fn trimJinjaTag(inner: []const u8) []const u8 {
    var s = std.mem.trim(u8, inner, " \t\r\n");
    if (s.len > 0 and s[0] == '-') s = std.mem.trimStart(u8, s[1..], " \t\r\n");
    if (s.len > 0 and s[s.len - 1] == '-') s = std.mem.trimEnd(u8, s[0 .. s.len - 1], " \t\r\n");
    return s;
}

fn isAssistantStartLiteral(expr: []const u8) bool {
    if (expr.len < 2) return false;
    const q = expr[0];
    if ((q != '\'' and q != '"') or expr[expr.len - 1] != q) return false;
    const body = expr[1 .. expr.len - 1];
    return std.mem.eql(u8, body, "<|im_start|>assistant\\n") or
        std.mem.eql(u8, body, "<|im_start|>assistant\n");
}

fn isIfAddGenPrompt(tag: []const u8) bool {
    if (!std.mem.startsWith(u8, tag, "if")) return false;
    if (tag.len == 2 or !isWs(tag[2])) return false;
    return std.mem.eql(u8, std.mem.trim(u8, tag[2..], " \t\r\n"), "add_generation_prompt");
}

/// True only for a verified Qwen non-thinking template with one `<|im_start|>assistant\n` generation block.
pub fn isVerifiedQwenNonThinkingTemplate(tmpl: []const u8) bool {
    var i: usize = 0;
    var found_block = false;
    while (i < tmpl.len) {
        if (i + 1 < tmpl.len and tmpl[i] == '{' and tmpl[i + 1] == '#') {
            const end = std.mem.indexOfPos(u8, tmpl, i + 2, "#}") orelse return false;
            i = end + 2;
            continue;
        }
        if (i + 1 < tmpl.len and tmpl[i] == '{' and tmpl[i + 1] == '%') {
            const end = std.mem.indexOfPos(u8, tmpl, i + 2, "%}") orelse return false;
            const tag = trimJinjaTag(tmpl[i + 2 .. end]);
            i = end + 2;
            if (!isIfAddGenPrompt(tag)) {
                if (std.mem.indexOf(u8, tag, "add_generation_prompt") != null) return false;
                continue;
            }
            if (found_block) return false;
            found_block = true;
            var emitted = false;
            var closed = false;
            while (i < tmpl.len) {
                if (i + 1 < tmpl.len and tmpl[i] == '{' and tmpl[i + 1] == '#') {
                    const cend = std.mem.indexOfPos(u8, tmpl, i + 2, "#}") orelse return false;
                    i = cend + 2;
                    continue;
                }
                if (i + 1 < tmpl.len and tmpl[i] == '{' and tmpl[i + 1] == '{') {
                    const eend = std.mem.indexOfPos(u8, tmpl, i + 2, "}}") orelse return false;
                    const expr = trimJinjaTag(tmpl[i + 2 .. eend]);
                    if (emitted or !isAssistantStartLiteral(expr)) return false;
                    emitted = true;
                    i = eend + 2;
                    continue;
                }
                if (i + 1 < tmpl.len and tmpl[i] == '{' and tmpl[i + 1] == '%') {
                    const tend = std.mem.indexOfPos(u8, tmpl, i + 2, "%}") orelse return false;
                    const inner = trimJinjaTag(tmpl[i + 2 .. tend]);
                    if (!std.mem.eql(u8, inner, "endif")) return false;
                    closed = true;
                    i = tend + 2;
                    break;
                }
                if (isWs(tmpl[i])) {
                    i += 1;
                    continue;
                }
                if (!emitted and std.mem.startsWith(u8, tmpl[i..], "<|im_start|>assistant\n")) {
                    emitted = true;
                    i += "<|im_start|>assistant\n".len;
                    continue;
                }
                return false;
            }
            if (!closed or !emitted) return false;
            while (i < tmpl.len) {
                if (i + 1 < tmpl.len and tmpl[i] == '{' and tmpl[i + 1] == '#') {
                    const cend = std.mem.indexOfPos(u8, tmpl, i + 2, "#}") orelse return false;
                    i = cend + 2;
                    continue;
                }
                if (!isWs(tmpl[i])) return false;
                i += 1;
            }
            return true;
        }
        if (i + 1 < tmpl.len and tmpl[i] == '{' and tmpl[i + 1] == '{') {
            const end = std.mem.indexOfPos(u8, tmpl, i + 2, "}}") orelse return false;
            if (std.mem.indexOf(u8, tmpl[i + 2 .. end], "add_generation_prompt") != null) return false;
            i = end + 2;
            continue;
        }
        i += 1;
    }
    return false;
}

pub const Methods = struct {
    pub fn loadFromGguf(a: std.mem.Allocator, gf: *gguf.GgufFile) !Tokenizer {
        var td = try gf.readTokenizer(a);
        defer td.deinit(a);

        const vocab_size = td.tokens.len;
        var is_spm = std.mem.eql(u8, td.model_type, "llama") or std.mem.eql(u8, td.model_type, "spm");
        if (!is_spm and td.merges.len == 0) {
            var has_sp_space = false;
            var has_bl_space = false;
            for (td.tokens) |piece| {
                if (!has_sp_space and std.mem.indexOf(u8, piece, "\xE2\x96\x81") != null) has_sp_space = true;
                if (!has_bl_space and std.mem.indexOf(u8, piece, "\xC4\xA0") != null) has_bl_space = true;
                if (has_sp_space and has_bl_space) break;
            }
            if (has_sp_space and !has_bl_space) is_spm = true;
        }

        var tok = Tokenizer{
            .a = a,
            .vocab_size = vocab_size,
            .max_digit_run = 1,
            .is_metaspace = is_spm,
            .bos_id = td.bos_id,
            .eos_id = td.eos_id,
            .id_to_bytes = try a.alloc([]u8, vocab_size),
        };
        for (tok.id_to_bytes) |*slot| slot.* = &.{};
        errdefer tok.deinit();

        tok.initByteTables();
        const vocab_cap = std.math.cast(u32, vocab_size) orelse return error.InvalidMetadata;
        try tok.piece_to_id.ensureTotalCapacity(a, vocab_cap);

        var has_inkling2 = false;
        for (td.tokens, 0..) |piece, idx| {
            const id: u32 = @intCast(idx);
            const tt: i32 = if (idx < td.token_types.len) td.token_types[idx] else 1;
            const is_special = (tt == 3 or tt == 4 or isExplicitInkling2Special(piece)) and piece.len > 0;

            if (!tok.piece_to_id.contains(piece)) {
                const piece_copy = try a.dupe(u8, piece);
                errdefer a.free(piece_copy);
                try tok.piece_to_id.put(a, piece_copy, id);
            }

            tok.id_to_bytes[idx] = if (is_special)
                try a.dupe(u8, piece)
            else if (is_spm)
                try tok.decodeMetaspace(piece)
            else
                try tok.decodeByteLevel(piece);

            if (is_special) {
                const content = try a.dupe(u8, piece);
                errdefer a.free(content);
                try tok.specials.append(a, .{ .content = content, .id = id });
            }

            if (std.mem.eql(u8, piece, "<|start_header_id|>")) tok.chat_style = .llama3;
            if (std.mem.eql(u8, piece, "<start_of_turn>")) tok.chat_style = .gemma;
            if (std.mem.eql(u8, piece, "<|turn>")) tok.chat_style = .gemma4;
            if (std.mem.eql(u8, piece, "[INST]")) tok.chat_style = .mistral;
            if (std.mem.eql(u8, piece, "<\xEF\xBD\x9CUser\xEF\xBD\x9C>")) tok.chat_style = .deepseek;
            if (std.mem.eql(u8, piece, "<|user|>")) tok.chat_style = .glm;
            if (std.mem.eql(u8, piece, "<|startoftext|>") and tok.chat_style == .qwen) tok.chat_style = .lfm2;
            if (std.mem.eql(u8, piece, "<|message_user|>")) has_inkling2 = true;
            if (std.mem.eql(u8, piece, "<think>") or std.mem.eql(u8, piece, "<|content_thinking|>")) tok.has_think_token = true;
        }

        if (has_inkling2) tok.chat_style = .inkling2;
        if (tok.chat_style == .qwen and tok.has_think_token) {
            if (gf.getString("tokenizer.chat_template")) |tmpl| {
                if (isVerifiedQwenNonThinkingTemplate(tmpl)) tok.has_think_token = false;
            }
        }

        tok.add_prefix_space = if (td.add_space_prefix) |asp|
            asp
        else
            !(tok.chat_style == .gemma or tok.chat_style == .gemma4);

        std.mem.sort(SpecialToken, tok.specials.items, {}, struct {
            fn lessThan(_: void, lhs: SpecialToken, rhs: SpecialToken) bool {
                return lhs.content.len > rhs.content.len;
            }
        }.lessThan);

        const arch = gf.getString("general.architecture") orelse "";
        if (tok.chat_style == .inkling2 or
            tok.chat_style == .llama3 or
            std.mem.indexOf(u8, td.pre, "o200k") != null or
            std.mem.indexOf(u8, td.pre, "gpt2") != null or
            std.mem.indexOf(u8, td.pre, "llama3") != null or
            std.mem.indexOf(u8, td.pre, "inkling") != null or
            std.mem.indexOf(u8, arch, "inkling") != null)
        {
            tok.max_digit_run = 3;
        }

        if (is_spm) {
            for (0..256) |b| {
                var hx: [6]u8 = undefined;
                const tag = std.fmt.bufPrint(&hx, "<0x{X:0>2}>", .{b}) catch unreachable;
                if (tok.piece_to_id.get(tag)) |id| {
                    tok.byte_token_id[b] = id;
                } else {
                    const one = [1]u8{@intCast(b)};
                    if (tok.piece_to_id.get(&one)) |id| tok.byte_token_id[b] = id;
                }
            }
        } else {
            for (0..256) |b| {
                const s = tok.byte_to_u8[b][0..tok.byte_to_len[b]];
                if (tok.piece_to_id.get(s)) |id| {
                    tok.byte_token_id[b] = id;
                }
            }
        }

        if (is_spm and td.merges.len == 0 and td.scores.len == vocab_size and vocab_size > 0) {
            tok.scores = try a.dupe(f32, td.scores);
        }

        if (td.merges.len > 0) {
            const merges_cap = std.math.cast(u32, td.merges.len) orelse return error.InvalidMetadata;
            try tok.merges.ensureTotalCapacity(a, merges_cap);
            for (td.merges, 0..) |line, rank| {
                const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
                const left_s = line[0..sp];
                const right_s = line[sp + 1 ..];
                const lid = tok.piece_to_id.get(left_s) orelse continue;
                const rid = tok.piece_to_id.get(right_s) orelse continue;
                const key = packPair(lid, rid);
                if (!tok.merges.contains(key)) {
                    try tok.merges.put(a, key, @intCast(rank));
                }
            }
        }

        return tok;
    }
};
