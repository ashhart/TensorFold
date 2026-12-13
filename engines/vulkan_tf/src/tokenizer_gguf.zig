//! Operations moved from tokenizer.zig; bodies are unchanged.
const owner = @import("tokenizer.zig");
const std = @import("std");
const gguf = @import("gguf.zig");
const SpecialToken = owner.SpecialToken;
const packPair = owner.packPair;
const isExplicitInkling2Special = owner.isExplicitInkling2Special;
const Tokenizer = owner.Tokenizer;

/// Returns true when a Qwen GGUF chat_template enables or emits `<think>` in the generation prompt.
pub fn templateUsesThinking(tmpl: []const u8) bool {
    if (std.mem.indexOf(u8, tmpl, "enable_thinking") != null) return true;
    const gen_tail = if (std.mem.indexOf(u8, tmpl, "add_generation_prompt")) |idx| tmpl[idx..] else tmpl;
    return std.mem.indexOf(u8, gen_tail, "<think>") != null;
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
        try tok.piece_to_id.ensureTotalCapacity(a, @intCast(vocab_size));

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
                if (!templateUsesThinking(tmpl)) tok.has_think_token = false;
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
            try tok.merges.ensureTotalCapacity(a, @intCast(td.merges.len));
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
