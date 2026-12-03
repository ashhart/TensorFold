// Native Zig ByteLevel and Metaspace BPE tokenizer for HuggingFace tokenizer.json.
const std = @import("std");
const os = @import("os.zig");
const gguf = @import("gguf.zig");

pub const SpecialToken = struct {
    content: []const u8,
    id: u32,
};

pub const ChatStyle = enum { qwen, llama3, mistral, gemma, gemma4, deepseek, glm, lfm2, inkling2 };

fn packPair(left_id: u32, right_id: u32) u64 {
    return (@as(u64, left_id) << 32) | @as(u64, right_id);
}

fn isExplicitInkling2Special(piece: []const u8) bool {
    return std.mem.eql(u8, piece, "<|message_system|>") or
        std.mem.eql(u8, piece, "<|message_user|>") or
        std.mem.eql(u8, piece, "<|message_model|>") or
        std.mem.eql(u8, piece, "<|message_tool|>") or
        std.mem.eql(u8, piece, "<|content_text|>") or
        std.mem.eql(u8, piece, "<|content_thinking|>") or
        std.mem.eql(u8, piece, "<|content_xml|>") or
        std.mem.eql(u8, piece, "<|content_invoke_tool_json|>") or
        std.mem.eql(u8, piece, "<|content_invoke_tool_text|>") or
        std.mem.eql(u8, piece, "<|content_tool_error|>") or
        std.mem.eql(u8, piece, "<|content_image|>") or
        std.mem.eql(u8, piece, "<|end_message|>") or
        std.mem.eql(u8, piece, "<|content_model_end_sampling|>");
}

pub const Tokenizer = struct {
    a: std.mem.Allocator,
    vocab_size: usize,
    max_digit_run: u8 = 1,
    is_metaspace: bool = false,
    add_prefix_space: bool = true,
    chat_style: ChatStyle = .qwen,
    has_think_token: bool = false,
    bos_id: ?u32 = null,
    eos_id: ?u32 = null,
    id_to_bytes: [][]u8,
    scores: []f32 = &.{},
    piece_to_id: std.StringHashMapUnmanaged(u32) = .empty,
    merges: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    specials: std.ArrayList(SpecialToken) = .empty,
    byte_to_u8: [256][2]u8 = undefined,
    byte_to_len: [256]u8 = undefined,
    byte_token_id: [256]u32 = @splat(0),
    cp_to_byte: [512]u8 = @splat(0),
    cp_valid: [512]bool = @splat(false),

    pub fn load(a: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
        const path = try std.fs.path.join(a, &.{ model_dir, "tokenizer.json" });
        defer a.free(path);
        const raw = try os.mapFile(a, path);
        defer os.unmapFile(raw);

        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidTokenizer;
        const root = parsed.value.object;
        const model = jsonObj(root.get("model")) orelse return error.InvalidTokenizer;
        const vocab_obj = jsonObj(model.get("vocab")) orelse return error.InvalidTokenizer;

        var max_id: usize = vocab_obj.count();
        if (root.get("added_tokens")) |at| {
            if (at == .array) {
                for (at.array.items) |item| {
                    const iobj = jsonObj(item) orelse return error.InvalidTokenizer;
                    const id = jsonUint(iobj.get("id"), usize) orelse return error.InvalidTokenizer;
                    const next = std.math.add(usize, id, 1) catch return error.InvalidTokenizer;
                    if (next > max_id) max_id = next;
                }
            }
        }

        const has_meta_marker = std.mem.indexOf(u8, raw, "\"Metaspace\"") != null;
        const has_sp_space = std.mem.indexOf(u8, raw, "\xE2\x96\x81") != null;
        const has_byte_level = std.mem.indexOf(u8, raw, "\"ByteLevel\"") != null;

        var tok = Tokenizer{
            .a = a,
            .vocab_size = max_id,
            .max_digit_run = if (std.mem.indexOf(u8, raw, "\\p{N}{1,3}") != null) 3 else 1,
            .is_metaspace = has_meta_marker or (has_sp_space and !has_byte_level),
            .id_to_bytes = try a.alloc([]u8, max_id),
        };
        for (tok.id_to_bytes) |*slot| slot.* = &.{};
        errdefer tok.deinit();

        tok.initByteTables();
        try tok.piece_to_id.ensureTotalCapacity(a, @intCast(max_id));

        // Load vocab entries and precompute raw UTF-8 decoding table
        var vit = vocab_obj.iterator();
        while (vit.next()) |entry| {
            const piece = entry.key_ptr.*;
            const id: u32 = jsonUint(entry.value_ptr.*, u32) orelse return error.InvalidTokenizer;
            const piece_copy = try a.dupe(u8, piece);
            try tok.piece_to_id.put(a, piece_copy, id);
            if (id < max_id) {
                tok.id_to_bytes[id] = if (tok.is_metaspace)
                    try tok.decodeMetaspace(piece)
                else
                    try tok.decodeByteLevel(piece);
            }
        }

        // Map single bytes to vocab IDs for ByteLevel or SentencePiece byte fallback
        if (tok.is_metaspace) {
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

        // Load added special tokens and auto-detect chat template style
        if (root.get("added_tokens")) |at| {
            if (at == .array) {
                for (at.array.items) |item| {
                    const iobj = jsonObj(item) orelse return error.InvalidTokenizer;
                    const id: u32 = jsonUint(iobj.get("id"), u32) orelse return error.InvalidTokenizer;
                    const content = try a.dupe(u8, jsonStr(iobj.get("content")) orelse return error.InvalidTokenizer);
                    try tok.specials.append(a, .{ .content = content, .id = id });
                    if (std.mem.eql(u8, content, "<|start_header_id|>")) tok.chat_style = .llama3;
                    if (std.mem.eql(u8, content, "<start_of_turn>")) tok.chat_style = .gemma;
                    if (std.mem.eql(u8, content, "<|turn>")) tok.chat_style = .gemma4;
                    if (std.mem.eql(u8, content, "[INST]")) tok.chat_style = .mistral;
                    if (std.mem.eql(u8, content, "<\xEF\xBD\x9CUser\xEF\xBD\x9C>")) tok.chat_style = .deepseek;
                    if (std.mem.eql(u8, content, "<|user|>")) tok.chat_style = .glm;
                    if (std.mem.eql(u8, content, "<|startoftext|>") and tok.chat_style == .qwen) tok.chat_style = .lfm2;
                    if (std.mem.eql(u8, content, "<|message_user|>")) tok.chat_style = .inkling2;
                    if (std.mem.eql(u8, content, "<think>") or std.mem.eql(u8, content, "<|content_thinking|>")) tok.has_think_token = true;
                    if (std.mem.eql(u8, content, "<|begin_of_text|>") or std.mem.eql(u8, content, "<s>") or std.mem.eql(u8, content, "<bos>") or std.mem.eql(u8, content, "<|startoftext|>") or std.mem.eql(u8, content, "<\xEF\xBD\x9Cbegin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>")) {
                        tok.bos_id = id;
                    }
                    if (id < max_id) {
                        if (tok.id_to_bytes[id].len > 0) a.free(tok.id_to_bytes[id]);
                        tok.id_to_bytes[id] = try a.dupe(u8, content);
                    }
                }
                std.mem.sort(SpecialToken, tok.specials.items, {}, struct {
                    fn lessThan(_: void, lhs: SpecialToken, rhs: SpecialToken) bool {
                        return lhs.content.len > rhs.content.len;
                    }
                }.lessThan);
            }
        }

        // Load BPE merge ranks
        if (model.get("merges")) |mv| {
            if (mv == .array) {
                const merges_arr = mv.array.items;
                try tok.merges.ensureTotalCapacity(a, @intCast(merges_arr.len));
                for (merges_arr, 0..) |item, rank| {
                    var left_s: []const u8 = undefined;
                    var right_s: []const u8 = undefined;
                    switch (item) {
                        .array => |pair| {
                            if (pair.items.len < 2) continue;
                            if (pair.items[0] != .string or pair.items[1] != .string) continue;
                            left_s = pair.items[0].string;
                            right_s = pair.items[1].string;
                        },
                        .string => |line| {
                            const sp = std.mem.indexOfScalar(u8, line, ' ') orelse continue;
                            left_s = line[0..sp];
                            right_s = line[sp + 1 ..];
                        },
                        else => continue,
                    }
                    const lid = tok.piece_to_id.get(left_s) orelse continue;
                    const rid = tok.piece_to_id.get(right_s) orelse continue;
                    const key = packPair(lid, rid);
                    try tok.merges.put(a, key, @intCast(rank));
                }
            }
        }

        return tok;
    }

    pub fn loadAuto(a: std.mem.Allocator, path: []const u8) !Tokenizer {
        if (gguf.isGgufPath(path)) {
            var gf = try gguf.GgufFile.open(a, path);
            defer gf.close();
            return loadFromGguf(a, &gf);
        }
        return load(a, path);
    }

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

    pub fn deinit(self: *Tokenizer) void {
        var it = self.piece_to_id.keyIterator();
        while (it.next()) |k| self.a.free(k.*);
        self.piece_to_id.deinit(self.a);
        self.merges.deinit(self.a);
        for (self.specials.items) |s| self.a.free(s.content);
        self.specials.deinit(self.a);
        for (self.id_to_bytes) |b| if (b.len > 0) self.a.free(b);
        self.a.free(self.id_to_bytes);
        if (self.scores.len > 0) self.a.free(self.scores);
    }

    fn initByteTables(self: *Tokenizer) void {
        var direct: [256]bool = @splat(false);
        for (33..127) |b| direct[b] = true;
        for (161..173) |b| direct[b] = true;
        for (174..256) |b| direct[b] = true;

        var extra: u21 = 256;
        for (0..256) |b| {
            const cp: u21 = if (direct[b]) @intCast(b) else blk: {
                const c = extra;
                extra += 1;
                break :blk c;
            };
            self.cp_to_byte[cp] = @intCast(b);
            self.cp_valid[cp] = true;
            var tmp: [4]u8 = undefined;
            const n = std.unicode.utf8Encode(cp, &tmp) catch unreachable;
            self.byte_to_len[b] = @intCast(n);
            self.byte_to_u8[b][0] = tmp[0];
            self.byte_to_u8[b][1] = if (n > 1) tmp[1] else 0;
        }
    }

    fn decodeByteLevel(self: *const Tokenizer, piece: []const u8) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.a);
        var i: usize = 0;
        while (i < piece.len) {
            const seq_len = std.unicode.utf8ByteSequenceLength(piece[i]) catch {
                try out.append(self.a, piece[i]);
                i += 1;
                continue;
            };
            if (i + seq_len > piece.len) break;
            const cp = std.unicode.utf8Decode(piece[i .. i + seq_len]) catch {
                try out.append(self.a, piece[i]);
                i += 1;
                continue;
            };
            if (cp < 512 and self.cp_valid[cp]) {
                try out.append(self.a, self.cp_to_byte[cp]);
            } else {
                try out.appendSlice(self.a, piece[i .. i + seq_len]);
            }
            i += seq_len;
        }
        return out.toOwnedSlice(self.a);
    }

    fn decodeMetaspace(self: *const Tokenizer, piece: []const u8) ![]u8 {
        if (piece.len == 6 and std.mem.startsWith(u8, piece, "<0x") and piece[5] == '>') {
            if (std.fmt.parseInt(u8, piece[3..5], 16)) |bv| {
                const out = try self.a.alloc(u8, 1);
                out[0] = bv;
                return out;
            } else |_| {}
        }
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.a);
        var i: usize = 0;
        while (i < piece.len) {
            if (i + 3 <= piece.len and piece[i] == 0xE2 and piece[i + 1] == 0x96 and piece[i + 2] == 0x81) {
                try out.append(self.a, ' ');
                i += 3;
            } else {
                try out.append(self.a, piece[i]);
                i += 1;
            }
        }
        return out.toOwnedSlice(self.a);
    }

    pub fn decodeToken(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.id_to_bytes.len) return "";
        return self.id_to_bytes[id];
    }

    pub fn decode(self: *const Tokenizer, a: std.mem.Allocator, ids: []const u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (ids) |id| {
            try out.appendSlice(a, self.decodeToken(id));
        }
        return out.toOwnedSlice(a);
    }

    pub fn turnEndToken(self: *const Tokenizer) []const u8 {
        return switch (self.chat_style) {
            .llama3 => "<|eot_id|>",
            .gemma => "<end_of_turn>",
            .gemma4 => "<turn|>",
            .mistral => "[/INST]",
            .deepseek => "<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
            .glm => "<|user|>",
            .qwen, .lfm2 => "<|im_end|>",
            .inkling2 => "<|content_model_end_sampling|>",
        };
    }

    pub fn formatChat(self: *const Tokenizer, a: std.mem.Allocator, user_prompt: []const u8, enable_thinking: bool) ![]u8 {
        const one = [1]ChatMessage{.{ .role = "user", .content = user_prompt }};
        return self.formatChatStyleMessages(a, &one, true, enable_thinking);
    }

    pub fn formatChatPrompt(a: std.mem.Allocator, user_prompt: []const u8, enable_thinking: bool) ![]u8 {
        if (enable_thinking) {
            return std.fmt.allocPrint(a, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n", .{user_prompt});
        }
        return std.fmt.allocPrint(a, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .{user_prompt});
    }

    pub const ChatMessage = struct {
        role: []const u8,
        content: []const u8,
    };

    pub fn formatChatStyleMessages(
        self: *const Tokenizer,
        a: std.mem.Allocator,
        msgs: []const ChatMessage,
        add_gen_prompt: bool,
        enable_thinking: bool,
    ) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);

        switch (self.chat_style) {
            .llama3 => {
                try out.appendSlice(a, "<|begin_of_text|>");
                for (msgs) |msg| {
                    try out.appendSlice(a, "<|start_header_id|>");
                    try out.appendSlice(a, msg.role);
                    try out.appendSlice(a, "<|end_header_id|>\n\n");
                    try out.appendSlice(a, msg.content);
                    try out.appendSlice(a, "<|eot_id|>");
                }
                if (add_gen_prompt) {
                    try out.appendSlice(a, "<|start_header_id|>assistant<|end_header_id|>\n\n");
                }
            },
            .mistral => {
                try out.appendSlice(a, "<s>");
                var sys_prefix: []const u8 = "";
                var sys_used = false;
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        sys_prefix = msg.content;
                    } else if (std.mem.eql(u8, msg.role, "user")) {
                        try out.appendSlice(a, "[INST] ");
                        if (sys_prefix.len > 0 and !sys_used) {
                            try out.appendSlice(a, sys_prefix);
                            try out.appendSlice(a, "\n\n");
                            sys_used = true;
                        }
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, " [/INST]");
                    } else {
                        try out.appendSlice(a, " ");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "</s>");
                    }
                }
            },
            .gemma => {
                try out.appendSlice(a, "<bos>");
                var sys_prefix: []const u8 = "";
                var sys_used = false;
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        sys_prefix = msg.content;
                        continue;
                    }
                    const role_s = if (std.mem.eql(u8, msg.role, "assistant")) "model" else msg.role;
                    try out.appendSlice(a, "<start_of_turn>");
                    try out.appendSlice(a, role_s);
                    try out.append(a, '\n');
                    if (sys_prefix.len > 0 and !sys_used and std.mem.eql(u8, role_s, "user")) {
                        try out.appendSlice(a, sys_prefix);
                        try out.appendSlice(a, "\n\n");
                        sys_used = true;
                    }
                    try out.appendSlice(a, msg.content);
                    try out.appendSlice(a, "<end_of_turn>\n");
                }
                if (add_gen_prompt) try out.appendSlice(a, "<start_of_turn>model\n");
            },
            .gemma4 => {
                try out.appendSlice(a, "<bos>");
                for (msgs) |msg| {
                    const role_s = if (std.mem.eql(u8, msg.role, "assistant")) "model" else msg.role;
                    try out.appendSlice(a, "<|turn>");
                    try out.appendSlice(a, role_s);
                    try out.append(a, '\n');
                    try out.appendSlice(a, msg.content);
                    try out.appendSlice(a, "<turn|>\n");
                }
                if (add_gen_prompt) try out.appendSlice(a, "<|turn>model\n");
            },
            .deepseek => {
                try out.appendSlice(a, "<\xEF\xBD\x9Cbegin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>");
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "\n\n");
                    } else if (std.mem.eql(u8, msg.role, "user")) {
                        try out.appendSlice(a, "<\xEF\xBD\x9CUser\xEF\xBD\x9C>");
                        try out.appendSlice(a, msg.content);
                    } else {
                        try out.appendSlice(a, "<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>");
                    }
                }
                if (add_gen_prompt) {
                    try out.appendSlice(a, "<\xEF\xBD\x9CAssistant\xEF\xBD\x9C>");
                    if (self.has_think_token) {
                        if (enable_thinking) {
                            try out.appendSlice(a, "<think>\n");
                        } else {
                            try out.appendSlice(a, "<think>\n\n</think>\n\n");
                        }
                    }
                }
            },
            .glm => {
                try out.appendSlice(a, "[gMASK]<sop>");
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        try out.appendSlice(a, "<|system|>\n");
                    } else if (std.mem.eql(u8, msg.role, "assistant")) {
                        try out.appendSlice(a, "<|assistant|>\n");
                    } else {
                        try out.appendSlice(a, "<|user|>\n");
                    }
                    try out.appendSlice(a, msg.content);
                }
                if (add_gen_prompt) try out.appendSlice(a, "<|assistant|>\n");
            },
            .lfm2 => {
                try out.appendSlice(a, "<|startoftext|>");
                for (msgs) |msg| {
                    try out.appendSlice(a, "<|im_start|>");
                    try out.appendSlice(a, msg.role);
                    try out.append(a, '\n');
                    try out.appendSlice(a, msg.content);
                    try out.appendSlice(a, "<|im_end|>\n");
                }
                if (add_gen_prompt) try out.appendSlice(a, "<|im_start|>assistant\n");
            },
            .inkling2 => {
                const effort = if (enable_thinking) "0.9" else "none";
                var has_sys = false;
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        has_sys = true;
                        break;
                    }
                }
                if (!has_sys) {
                    try out.appendSlice(a, "<|message_system|><|content_text|>Thinking effort level: ");
                    try out.appendSlice(a, effort);
                    try out.appendSlice(a, "<|end_message|>");
                }
                for (msgs) |msg| {
                    if (std.mem.eql(u8, msg.role, "system")) {
                        try out.appendSlice(a, "<|message_system|><|content_text|>");
                        try out.appendSlice(a, msg.content);
                        if (std.mem.indexOf(u8, msg.content, "Thinking effort level:") == null) {
                            if (msg.content.len > 0) try out.append(a, '\n');
                            try out.appendSlice(a, "Thinking effort level: ");
                            try out.appendSlice(a, effort);
                        }
                        try out.appendSlice(a, "<|end_message|>");
                    } else if (std.mem.eql(u8, msg.role, "assistant") or std.mem.eql(u8, msg.role, "model")) {
                        try out.appendSlice(a, "<|message_model|><|content_text|>");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "<|end_message|>");
                    } else if (std.mem.eql(u8, msg.role, "tool")) {
                        try out.appendSlice(a, "<|message_tool|><|content_text|>");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "<|end_message|>");
                    } else {
                        try out.appendSlice(a, "<|message_user|><|content_text|>");
                        try out.appendSlice(a, msg.content);
                        try out.appendSlice(a, "<|end_message|>");
                    }
                }
            },
            .qwen => {
                for (msgs) |msg| {
                    try out.appendSlice(a, "<|im_start|>");
                    try out.appendSlice(a, msg.role);
                    try out.append(a, '\n');
                    try out.appendSlice(a, msg.content);
                    try out.appendSlice(a, "<|im_end|>\n");
                }
                if (add_gen_prompt) {
                    if (self.has_think_token) {
                        if (enable_thinking) {
                            try out.appendSlice(a, "<|im_start|>assistant\n<think>\n");
                        } else {
                            try out.appendSlice(a, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
                        }
                    } else {
                        try out.appendSlice(a, "<|im_start|>assistant\n");
                    }
                }
            },
        }
        return out.toOwnedSlice(a);
    }

    pub fn formatChatMessages(a: std.mem.Allocator, msgs: []const ChatMessage, add_gen_prompt: bool, enable_thinking: bool) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(a);
        for (msgs) |msg| {
            try out.appendSlice(a, "<|im_start|>");
            try out.appendSlice(a, msg.role);
            try out.append(a, '\n');
            try out.appendSlice(a, msg.content);
            try out.appendSlice(a, "<|im_end|>\n");
        }
        if (add_gen_prompt) {
            if (enable_thinking) {
                try out.appendSlice(a, "<|im_start|>assistant\n<think>\n");
            } else {
                try out.appendSlice(a, "<|im_start|>assistant\n<think>\n\n</think>\n\n");
            }
        }
        return out.toOwnedSlice(a);
    }

    pub fn encode(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(a);

        var pos: usize = 0;
        var plain_start: usize = 0;
        while (pos < text.len) {
            var matched: ?SpecialToken = null;
            if (text[pos] == '<' or text[pos] == '[') {
                for (self.specials.items) |sp| {
                    if (std.mem.startsWith(u8, text[pos..], sp.content)) {
                        matched = sp;
                        break;
                    }
                }
            }
            if (matched) |sp| {
                if (pos > plain_start) {
                    try self.encodePlain(a, text[plain_start..pos], &ids);
                }
                try ids.append(a, sp.id);
                pos += sp.content.len;
                plain_start = pos;
            } else {
                pos += 1;
            }
        }
        if (plain_start < text.len) {
            try self.encodePlain(a, text[plain_start..], &ids);
        }
        return ids.toOwnedSlice(a);
    }

    fn encodePlain(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        if (self.is_metaspace) {
            try self.encodeMetaspaceBpe(a, text, out);
            return;
        }
        var i: usize = 0;
        while (i < text.len) {
            const end = nextPreToken(text, i, self.max_digit_run);
            try self.encodeChunkBpe(a, text[i..end], out);
            i = end;
        }
    }

    fn encodeMetaspaceBpe(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        if (text.len == 0) return;
        const meta = "\xE2\x96\x81";
        var buf: std.ArrayList(u8) = .empty;
        defer buf.deinit(a);
        if (self.add_prefix_space and text[0] != ' ') try buf.appendSlice(a, meta);
        for (text) |c| {
            if (c == ' ') {
                try buf.appendSlice(a, meta);
            } else {
                try buf.append(a, c);
            }
        }
        const Sym = struct { id: u32, start: usize, len: usize };
        var syms: std.ArrayList(Sym) = .empty;
        defer syms.deinit(a);
        var i: usize = 0;
        while (i < buf.items.len) {
            const clen = std.unicode.utf8ByteSequenceLength(buf.items[i]) catch 1;
            const slen = @min(clen, buf.items.len - i);
            const slice = buf.items[i .. i + slen];
            if (self.piece_to_id.get(slice)) |id| {
                try syms.append(a, .{ .id = id, .start = i, .len = slen });
            } else {
                for (0..slen) |bi| {
                    try syms.append(a, .{ .id = self.byte_token_id[buf.items[i + bi]], .start = i + bi, .len = 1 });
                }
            }
            i += slen;
        }
        const use_scores = self.merges.count() == 0 and self.scores.len > 0 and self.scores.len == self.vocab_size;
        while (syms.items.len >= 2) {
            if (use_scores) {
                var best_score: f32 = -std.math.inf(f32);
                var best_idx: usize = std.math.maxInt(usize);
                var best_id: u32 = 0;
                for (0..syms.items.len - 1) |k| {
                    const m_start = syms.items[k].start;
                    const m_len = syms.items[k].len + syms.items[k + 1].len;
                    if (self.piece_to_id.get(buf.items[m_start .. m_start + m_len])) |mid| {
                        if (mid < self.scores.len) {
                            const sc = self.scores[mid];
                            if (best_idx == std.math.maxInt(usize) or sc > best_score) {
                                best_score = sc;
                                best_idx = k;
                                best_id = mid;
                            }
                        }
                    }
                }
                if (best_idx == std.math.maxInt(usize)) break;
                const merged_start = syms.items[best_idx].start;
                const merged_len = syms.items[best_idx].len + syms.items[best_idx + 1].len;
                syms.items[best_idx] = .{ .id = best_id, .start = merged_start, .len = merged_len };
                _ = syms.orderedRemove(best_idx + 1);
            } else {
                var best_rank: u32 = std.math.maxInt(u32);
                var best_idx: usize = std.math.maxInt(usize);
                for (0..syms.items.len - 1) |k| {
                    const key = packPair(syms.items[k].id, syms.items[k + 1].id);
                    if (self.merges.get(key)) |rank| {
                        if (rank < best_rank) {
                            best_rank = rank;
                            best_idx = k;
                        }
                    }
                }
                if (best_idx == std.math.maxInt(usize)) break;
                const merged_start = syms.items[best_idx].start;
                const merged_len = syms.items[best_idx].len + syms.items[best_idx + 1].len;
                const merged_id = self.piece_to_id.get(buf.items[merged_start .. merged_start + merged_len]) orelse break;
                syms.items[best_idx] = .{ .id = merged_id, .start = merged_start, .len = merged_len };
                _ = syms.orderedRemove(best_idx + 1);
            }
        }
        for (syms.items) |s| try out.append(a, s.id);
    }

    fn encodeChunkBpe(self: *const Tokenizer, a: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        if (chunk.len == 0) return;

        // Check if entire ByteLevel chunk is already in vocab
        var bl_buf: std.ArrayList(u8) = .empty;
        defer bl_buf.deinit(a);
        try bl_buf.ensureTotalCapacity(a, chunk.len * 2);
        for (chunk) |b| {
            try bl_buf.appendSlice(a, self.byte_to_u8[b][0..self.byte_to_len[b]]);
        }
        if (self.piece_to_id.get(bl_buf.items)) |whole_id| {
            try out.append(a, whole_id);
            return;
        }

        const Sym = struct { id: u32, start: usize, len: usize };
        var syms: std.ArrayList(Sym) = .empty;
        defer syms.deinit(a);
        try syms.ensureTotalCapacity(a, chunk.len);

        var off: usize = 0;
        for (chunk) |b| {
            const l = self.byte_to_len[b];
            try syms.append(a, .{ .id = self.byte_token_id[b], .start = off, .len = l });
            off += l;
        }

        while (syms.items.len >= 2) {
            var best_rank: u32 = std.math.maxInt(u32);
            var best_idx: usize = std.math.maxInt(usize);

            for (0..syms.items.len - 1) |k| {
                const key = packPair(syms.items[k].id, syms.items[k + 1].id);
                if (self.merges.get(key)) |rank| {
                    if (rank < best_rank) {
                        best_rank = rank;
                        best_idx = k;
                    }
                }
            }
            if (best_idx == std.math.maxInt(usize)) break;

            const merged_start = syms.items[best_idx].start;
            const merged_len = syms.items[best_idx].len + syms.items[best_idx + 1].len;
            const merged_str = bl_buf.items[merged_start .. merged_start + merged_len];
            const merged_id = self.piece_to_id.get(merged_str) orelse break;

            syms.items[best_idx] = .{ .id = merged_id, .start = merged_start, .len = merged_len };
            _ = syms.orderedRemove(best_idx + 1);
        }

        for (syms.items) |s| try out.append(a, s.id);
    }
};

fn isAsciiLetter(c: u8) bool {
    return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z');
}

fn isLetterByte(c: u8) bool {
    return isAsciiLetter(c) or c >= 0x80;
}

fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn isWs(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == 0x0B or c == 0x0C;
}

fn isNewline(c: u8) bool {
    return c == '\r' or c == '\n';
}

// Pre-tokenizer splitter supporting Qwen (max_digit_run=1) and Llama 3 (max_digit_run=3)
fn nextPreToken(s: []const u8, start: usize, max_digit_run: u8) usize {
    const rem = s[start..];
    if (rem.len == 0) return start;

    // English contractions
    if (rem[0] == '\'' and rem.len >= 2) {
        const c1 = std.ascii.toLower(rem[1]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return start + 2;
        if (rem.len >= 3) {
            const c2 = std.ascii.toLower(rem[2]);
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) return start + 3;
        }
    }

    // Word tokens with optional single non-newline non-digit prefix
    if (isLetterByte(rem[0])) {
        var i: usize = 1;
        while (i < rem.len and isLetterByte(rem[i])) : (i += 1) {}
        return start + i;
    }
    if (!isNewline(rem[0]) and !isDigit(rem[0]) and rem.len >= 2 and isLetterByte(rem[1])) {
        var i: usize = 2;
        while (i < rem.len and isLetterByte(rem[i])) : (i += 1) {}
        return start + i;
    }

    // Digit run
    if (isDigit(rem[0])) {
        var i: usize = 1;
        while (i < rem.len and i < max_digit_run and isDigit(rem[i])) : (i += 1) {}
        return start + i;
    }

    // Punctuation run with optional leading space and trailing newlines
    if ((!isWs(rem[0]) and !isLetterByte(rem[0]) and !isDigit(rem[0])) or
        (rem[0] == ' ' and rem.len >= 2 and !isWs(rem[1]) and !isLetterByte(rem[1]) and !isDigit(rem[1])))
    {
        var i: usize = if (rem[0] == ' ') 2 else 1;
        while (i < rem.len and !isWs(rem[i]) and !isLetterByte(rem[i]) and !isDigit(rem[i])) : (i += 1) {}
        while (i < rem.len and isNewline(rem[i])) : (i += 1) {}
        return start + i;
    }

    // Whitespace runs keeping final space before next non-whitespace token
    var ws_end: usize = 0;
    var last_nl: usize = 0;
    while (ws_end < rem.len and isWs(rem[ws_end])) : (ws_end += 1) {
        if (isNewline(rem[ws_end])) last_nl = ws_end + 1;
    }
    if (last_nl > 0) return start + last_nl;
    if (ws_end > 1 and ws_end < rem.len) return start + ws_end - 1;
    return start + @max(ws_end, 1);
}

fn testAppendInt(a: std.mem.Allocator, buf: *std.ArrayList(u8), comptime T: type, val: T) !void {
    var raw: [@sizeOf(T)]u8 = undefined;
    std.mem.writeInt(T, &raw, val, .little);
    try buf.appendSlice(a, &raw);
}

fn testAppendGgufStr(a: std.mem.Allocator, buf: *std.ArrayList(u8), s: []const u8) !void {
    try testAppendInt(a, buf, u64, s.len);
    try buf.appendSlice(a, s);
}

test "inkling2 chat formatting and turn end token" {
    const a = std.testing.allocator;
    var tok = Tokenizer{
        .a = a,
        .vocab_size = 0,
        .chat_style = .inkling2,
        .id_to_bytes = try a.alloc([]u8, 0),
    };
    defer tok.deinit();

    try std.testing.expectEqualStrings("<|content_model_end_sampling|>", tok.turnEndToken());

    const think_prompt = try tok.formatChat(a, "What is 2+2?", true);
    defer a.free(think_prompt);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>What is 2+2?<|end_message|>",
        think_prompt,
    );

    const no_think_prompt = try tok.formatChat(a, "What is 2+2?", false);
    defer a.free(no_think_prompt);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Thinking effort level: none<|end_message|><|message_user|><|content_text|>What is 2+2?<|end_message|>",
        no_think_prompt,
    );

    const msgs = [_]Tokenizer.ChatMessage{
        .{ .role = "system", .content = "Be concise." },
        .{ .role = "user", .content = "Hi" },
        .{ .role = "assistant", .content = "Hello!" },
        .{ .role = "user", .content = "Next" },
    };
    const multi = try tok.formatChatStyleMessages(a, &msgs, true, true);
    defer a.free(multi);
    try std.testing.expectEqualStrings(
        "<|message_system|><|content_text|>Be concise.\nThinking effort level: 0.9<|end_message|><|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_text|>Hello!<|end_message|><|message_user|><|content_text|>Next<|end_message|>",
        multi,
    );
}

test "tokenizer loadFromGguf with inkling2 specials, bpe merges, and 3-digit splits" {
    const a = std.testing.allocator;

    // Build ByteLevel single-byte vocab plus merged pieces and Inkling2 control tokens.
    var helper = Tokenizer{
        .a = a,
        .vocab_size = 0,
        .id_to_bytes = try a.alloc([]u8, 0),
    };
    defer helper.deinit();
    helper.initByteTables();

    var tokens: std.ArrayList([]const u8) = .empty;
    defer tokens.deinit(a);
    var ttypes: std.ArrayList(i32) = .empty;
    defer ttypes.deinit(a);

    for (0..256) |b| {
        try tokens.append(a, helper.byte_to_u8[b][0..helper.byte_to_len[b]]);
        try ttypes.append(a, 1);
    }

    const extra_tokens = [_][]const u8{
        "he",
        "ll",
        "llo",
        "hello",
        "\xC4\xA0w",
        "\xC4\xA0wo",
        "\xC4\xA0wor",
        "\xC4\xA0worl",
        "\xC4\xA0world",
        "12",
        "123",
        "45",
        "<|message_system|>",
        "<|message_user|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|content_thinking|>",
        "<|custom_ctrl|>",
    };
    const extra_types = [_]i32{
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        3, 1, 3, 4, 3, 3, 4,
    };
    for (extra_tokens, extra_types) |s, tt| {
        try tokens.append(a, s);
        try ttypes.append(a, tt);
    }

    const merges = [_][]const u8{
        "h e",
        "l l",
        "ll o",
        "he llo",
        "\xC4\xA0 w",
        "\xC4\xA0w o",
        "\xC4\xA0wo r",
        "\xC4\xA0wor l",
        "\xC4\xA0worl d",
        "1 2",
        "12 3",
        "4 5",
    };

    const id_hello: u32 = 259;
    const id_world: u32 = 264;
    const id_123: u32 = 266;
    const id_45: u32 = 267;
    const id_msg_sys: u32 = 268;
    const id_msg_usr: u32 = 269;
    const id_cnt_txt: u32 = 270;
    const id_end_msg: u32 = 271;
    const id_eos: u32 = 272;
    const id_custom: u32 = 274;

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    try buf.appendSlice(a, "GGUF");
    try testAppendInt(a, &buf, u32, 3);
    try testAppendInt(a, &buf, u64, 0);
    try testAppendInt(a, &buf, u64, 6);

    try testAppendGgufStr(a, &buf, "general.architecture");
    try testAppendInt(a, &buf, u32, 8);
    try testAppendGgufStr(a, &buf, "inkling2_loop");

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.pre");
    try testAppendInt(a, &buf, u32, 8);
    try testAppendGgufStr(a, &buf, "o200k");

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.eos_token_id");
    try testAppendInt(a, &buf, u32, 4);
    try testAppendInt(a, &buf, u32, id_eos);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.tokens");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 8);
    try testAppendInt(a, &buf, u64, tokens.items.len);
    for (tokens.items) |t| try testAppendGgufStr(a, &buf, t);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.token_type");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 5);
    try testAppendInt(a, &buf, u64, ttypes.items.len);
    for (ttypes.items) |tt| try testAppendInt(a, &buf, i32, tt);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.merges");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 8);
    try testAppendInt(a, &buf, u64, merges.len);
    for (merges) |m| try testAppendGgufStr(a, &buf, m);

    while (buf.items.len % 32 != 0) try buf.append(a, 0);

    const cache_dir = try os.getCacheDir(a);
    defer a.free(cache_dir);
    os.ensureDir(a, cache_dir);
    const tmp_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_tokenizer_gguf_test.gguf" });
    defer a.free(tmp_path);
    try os.writeFile(a, tmp_path, buf.items);
    defer {
        const z = a.dupeSentinel(u8, tmp_path, 0) catch null;
        if (z) |zp| {
            defer a.free(zp);
            if (@import("builtin").os.tag != .windows) _ = std.c.unlink(zp.ptr);
        }
    }

    var gf = try gguf.GgufFile.open(a, tmp_path);
    defer gf.close();

    var tok = try Tokenizer.loadFromGguf(a, &gf);
    defer tok.deinit();

    try std.testing.expectEqual(ChatStyle.inkling2, tok.chat_style);
    try std.testing.expectEqual(@as(u8, 3), tok.max_digit_run);
    try std.testing.expect(!tok.is_metaspace);
    try std.testing.expect(tok.has_think_token);
    try std.testing.expectEqual(@as(?u32, id_eos), tok.eos_id);

    const ids_bpe = try tok.encode(a, "hello world 12345<|custom_ctrl|>");
    defer a.free(ids_bpe);
    try std.testing.expectEqualSlices(u32, &.{ id_hello, id_world, ' ', id_123, id_45, id_custom }, ids_bpe);

    const dec_bpe = try tok.decode(a, ids_bpe);
    defer a.free(dec_bpe);
    try std.testing.expectEqualStrings("hello world 12345<|custom_ctrl|>", dec_bpe);

    const chat_txt = try tok.formatChat(a, "hello world", false);
    defer a.free(chat_txt);
    const chat_ids = try tok.encode(a, chat_txt);
    defer a.free(chat_ids);
    try std.testing.expectEqual(id_msg_sys, chat_ids[0]);
    try std.testing.expectEqual(id_cnt_txt, chat_ids[1]);
    try std.testing.expectEqual(id_end_msg, chat_ids[chat_ids.len - 1]);
    try std.testing.expect(std.mem.indexOfScalar(u32, chat_ids, id_msg_usr) != null);

    const chat_dec = try tok.decode(a, chat_ids);
    defer a.free(chat_dec);
    try std.testing.expectEqualStrings(chat_txt, chat_dec);
}

test "tokenizer SentencePiece Metaspace GGUF with scores, byte fallback, and loadAuto" {
    const a = std.testing.allocator;

    var tokens: std.ArrayList([]const u8) = .empty;
    defer tokens.deinit(a);
    var ttypes: std.ArrayList(i32) = .empty;
    defer ttypes.deinit(a);
    var scores: std.ArrayList(f32) = .empty;
    defer scores.deinit(a);

    const base_tokens = [_]struct { s: []const u8, tt: i32, sc: f32 }{
        .{ .s = "<unk>", .tt = 2, .sc = 0.0 },
        .{ .s = "<s>", .tt = 3, .sc = 0.0 },
        .{ .s = "</s>", .tt = 3, .sc = 0.0 },
        .{ .s = "[INST]", .tt = 4, .sc = 0.0 },
        .{ .s = "[/INST]", .tt = 4, .sc = 0.0 },
        .{ .s = "\xE2\x96\x81", .tt = 1, .sc = -10.0 },
        .{ .s = "h", .tt = 1, .sc = -10.0 },
        .{ .s = "e", .tt = 1, .sc = -10.0 },
        .{ .s = "l", .tt = 1, .sc = -10.0 },
        .{ .s = "o", .tt = 1, .sc = -10.0 },
        .{ .s = "a", .tt = 1, .sc = -10.0 },
        .{ .s = "b", .tt = 1, .sc = -10.0 },
        .{ .s = "c", .tt = 1, .sc = -10.0 },
        .{ .s = "he", .tt = 1, .sc = -3.0 },
        .{ .s = "ll", .tt = 1, .sc = -2.0 },
        .{ .s = "llo", .tt = 1, .sc = -1.0 },
        .{ .s = "\xE2\x96\x81he", .tt = 1, .sc = -1.5 },
        .{ .s = "\xE2\x96\x81hello", .tt = 1, .sc = -0.5 },
        .{ .s = "\xE2\x96\x81a", .tt = 1, .sc = -2.0 },
        .{ .s = "ab", .tt = 1, .sc = -2.0 },
        .{ .s = "bc", .tt = 1, .sc = -2.0 },
        .{ .s = "\xE2\x96\x81ab", .tt = 1, .sc = -1.0 },
        .{ .s = "<0x0A>", .tt = 6, .sc = 0.0 },
        .{ .s = "<0xC3>", .tt = 6, .sc = 0.0 },
        .{ .s = "<0xA9>", .tt = 6, .sc = 0.0 },
    };
    for (base_tokens) |bt| {
        try tokens.append(a, bt.s);
        try ttypes.append(a, bt.tt);
        try scores.append(a, bt.sc);
    }

    const id_bos: u32 = 1;
    const id_eos: u32 = 2;
    const id_inst: u32 = 3;
    const id_hello: u32 = 17;
    const id_sp_ab: u32 = 21;
    const id_c: u32 = 12;
    const id_nl: u32 = 22;
    const id_c3: u32 = 23;
    const id_a9: u32 = 24;

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);

    try buf.appendSlice(a, "GGUF");
    try testAppendInt(a, &buf, u32, 3);
    try testAppendInt(a, &buf, u64, 0);
    try testAppendInt(a, &buf, u64, 7);

    try testAppendGgufStr(a, &buf, "general.architecture");
    try testAppendInt(a, &buf, u32, 8);
    try testAppendGgufStr(a, &buf, "mistral");

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.model");
    try testAppendInt(a, &buf, u32, 8);
    try testAppendGgufStr(a, &buf, "llama");

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.bos_token_id");
    try testAppendInt(a, &buf, u32, 4);
    try testAppendInt(a, &buf, u32, id_bos);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.eos_token_id");
    try testAppendInt(a, &buf, u32, 4);
    try testAppendInt(a, &buf, u32, id_eos);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.tokens");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 8);
    try testAppendInt(a, &buf, u64, tokens.items.len);
    for (tokens.items) |t| try testAppendGgufStr(a, &buf, t);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.token_type");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 5);
    try testAppendInt(a, &buf, u64, ttypes.items.len);
    for (ttypes.items) |tt| try testAppendInt(a, &buf, i32, tt);

    try testAppendGgufStr(a, &buf, "tokenizer.ggml.scores");
    try testAppendInt(a, &buf, u32, 9);
    try testAppendInt(a, &buf, u32, 6);
    try testAppendInt(a, &buf, u64, scores.items.len);
    for (scores.items) |sc| try testAppendInt(a, &buf, u32, @bitCast(sc));

    while (buf.items.len % 32 != 0) try buf.append(a, 0);

    const cache_dir = try os.getCacheDir(a);
    defer a.free(cache_dir);
    os.ensureDir(a, cache_dir);
    const spm_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_tokenizer_spm_test.gguf" });
    defer a.free(spm_path);
    try os.writeFile(a, spm_path, buf.items);
    defer {
        const z = a.dupeSentinel(u8, spm_path, 0) catch null;
        if (z) |zp| {
            defer a.free(zp);
            if (@import("builtin").os.tag != .windows) _ = std.c.unlink(zp.ptr);
        }
    }

    var tok = try Tokenizer.loadAuto(a, spm_path);
    defer tok.deinit();

    try std.testing.expect(tok.is_metaspace);
    try std.testing.expect(tok.add_prefix_space);
    try std.testing.expectEqual(ChatStyle.mistral, tok.chat_style);
    try std.testing.expectEqual(@as(usize, tokens.items.len), tok.scores.len);
    try std.testing.expectEqual(@as(?u32, id_bos), tok.bos_id);
    try std.testing.expectEqual(@as(?u32, id_eos), tok.eos_id);
    try std.testing.expectEqual(id_nl, tok.byte_token_id[0x0A]);
    try std.testing.expectEqual(id_c3, tok.byte_token_id[0xC3]);
    try std.testing.expectEqual(id_a9, tok.byte_token_id[0xA9]);

    // Verify greedy highest-score merge, tie-break smallest k (sp_a ties ab and bc at -2.0 -> sp_ab + c), and byte fallback.
    const ids = try tok.encode(a, "<s>[INST]hello abc\n\xC3\xA9</s>");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ id_bos, id_inst, id_hello, id_sp_ab, id_c, id_nl, id_c3, id_a9, id_eos }, ids);

    const dec = try tok.decode(a, ids);
    defer a.free(dec);
    try std.testing.expectEqualStrings("<s>[INST] hello abc\n\xC3\xA9</s>", dec);

    // Verify heuristic SPM detection (no model_type, no merges, metaspace tokens) and Gemma add_prefix_space == false.
    var gbuf: std.ArrayList(u8) = .empty;
    defer gbuf.deinit(a);
    try gbuf.appendSlice(a, "GGUF");
    try testAppendInt(a, &gbuf, u32, 3);
    try testAppendInt(a, &gbuf, u64, 0);
    try testAppendInt(a, &gbuf, u64, 3);

    try testAppendGgufStr(a, &gbuf, "tokenizer.ggml.tokens");
    try testAppendInt(a, &gbuf, u32, 9);
    try testAppendInt(a, &gbuf, u32, 8);
    try testAppendInt(a, &gbuf, u64, 5);
    try testAppendGgufStr(a, &gbuf, "<bos>");
    try testAppendGgufStr(a, &gbuf, "<start_of_turn>");
    try testAppendGgufStr(a, &gbuf, "\xE2\x96\x81hi");
    try testAppendGgufStr(a, &gbuf, "h");
    try testAppendGgufStr(a, &gbuf, "i");

    try testAppendGgufStr(a, &gbuf, "tokenizer.ggml.token_type");
    try testAppendInt(a, &gbuf, u32, 9);
    try testAppendInt(a, &gbuf, u32, 5);
    try testAppendInt(a, &gbuf, u64, 5);
    try testAppendInt(a, &gbuf, i32, 3);
    try testAppendInt(a, &gbuf, i32, 3);
    try testAppendInt(a, &gbuf, i32, 1);
    try testAppendInt(a, &gbuf, i32, 1);
    try testAppendInt(a, &gbuf, i32, 1);

    try testAppendGgufStr(a, &gbuf, "tokenizer.ggml.scores");
    try testAppendInt(a, &gbuf, u32, 9);
    try testAppendInt(a, &gbuf, u32, 6);
    try testAppendInt(a, &gbuf, u64, 5);
    for ([_]f32{ 0.0, 0.0, -1.0, -5.0, -5.0 }) |sc| try testAppendInt(a, &gbuf, u32, @bitCast(sc));

    while (gbuf.items.len % 32 != 0) try gbuf.append(a, 0);

    const gemma_path = try std.fs.path.join(a, &.{ cache_dir, "vktf_tokenizer_gemma_spm_test.gguf" });
    defer a.free(gemma_path);
    try os.writeFile(a, gemma_path, gbuf.items);
    defer {
        const z = a.dupeSentinel(u8, gemma_path, 0) catch null;
        if (z) |zp| {
            defer a.free(zp);
            if (@import("builtin").os.tag != .windows) _ = std.c.unlink(zp.ptr);
        }
    }

    var gtok = try Tokenizer.loadAuto(a, gemma_path);
    defer gtok.deinit();
    try std.testing.expect(gtok.is_metaspace);
    try std.testing.expectEqual(ChatStyle.gemma, gtok.chat_style);
    try std.testing.expect(!gtok.add_prefix_space);

    const gids = try gtok.encode(a, "hi");
    defer a.free(gids);
    try std.testing.expectEqualSlices(u32, &.{ 3, 4 }, gids);

    // Verify loadAuto dispatches directory path to HuggingFace tokenizer.json loader.
    const hf_dir = try std.fs.path.join(a, &.{ cache_dir, "vktf_tok_hf_auto_test" });
    defer a.free(hf_dir);
    os.ensureDir(a, hf_dir);
    const hf_tok_path = try std.fs.path.join(a, &.{ hf_dir, "tokenizer.json" });
    defer a.free(hf_tok_path);
    defer {
        const z = a.dupeSentinel(u8, hf_tok_path, 0) catch null;
        if (z) |zp| {
            defer a.free(zp);
            if (@import("builtin").os.tag != .windows) _ = std.c.unlink(zp.ptr);
        }
    }
    try os.writeFile(a, hf_tok_path,
        \\{"model":{"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},"added_tokens":[{"id":3,"content":"<|im_end|>"}]}
    );
    var hftok = try Tokenizer.loadAuto(a, hf_dir);
    defer hftok.deinit();
    try std.testing.expect(!hftok.is_metaspace);
    const hf_ids = try hftok.encode(a, "ab<|im_end|>");
    defer a.free(hf_ids);
    try std.testing.expectEqualSlices(u32, &.{ 2, 3 }, hf_ids);
}

fn jsonObj(v: ?std.json.Value) ?std.json.ObjectMap {
    const x = v orelse return null;
    return if (x == .object) x.object else null;
}

fn jsonStr(v: ?std.json.Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

fn jsonUint(v: ?std.json.Value, comptime T: type) ?T {
    const x = v orelse return null;
    return switch (x) {
        .integer => |i| std.math.cast(T, i),
        else => null,
    };
}

test "tokenizer.json malformed shapes refuse instead of panicking" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    const writeTok = struct {
        fn write(d: std.Io.Dir, wio: std.Io, body: []const u8) !void {
            try d.writeFile(wio, .{ .sub_path = "tokenizer.json", .data = body });
        }
    }.write;

    // A well-formed tokenizer.json still loads end to end.
    try writeTok(tmp.dir, io, "{\"model\":{\"vocab\":{\"a\":0,\"b\":1},\"merges\":[[\"a\",\"b\"],[\"a\",5]]},\"added_tokens\":[{\"id\":2,\"content\":\"<s>\",\"special\":true}]}");
    var tok = try Tokenizer.load(a, dir);
    try std.testing.expectEqual(@as(u32, 2), tok.bos_id);
    tok.deinit();

    // Missing "merges" is tolerated.
    try writeTok(tmp.dir, io, "{\"model\":{\"vocab\":{\"a\":0}}}");
    var tok2 = try Tokenizer.load(a, dir);
    tok2.deinit();

    const bad = [_][]const u8{
        // Top level is not an object.
        "[1,2,3]",
        // "model" missing / wrong type.
        "{\"vocab\":{\"a\":0}}",
        "{\"model\":\"x\"}",
        // "vocab" missing / wrong type.
        "{\"model\":{}}",
        "{\"model\":{\"vocab\":\"nope\"}}",
        // Vocab id is not an integer, negative, or wider than u32.
        "{\"model\":{\"vocab\":{\"a\":1.5}}}",
        "{\"model\":{\"vocab\":{\"a\":-3}}}",
        "{\"model\":{\"vocab\":{\"a\":4294967296}}}",
        // added_tokens entries that are not objects or lack fields.
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[\"x\"]}",
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"content\":\"<s>\"}]}",
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"id\":1}]}",
        "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"id\":18446744073709551615,\"content\":\"x\"}]}",
    };
    for (bad) |body| {
        try writeTok(tmp.dir, io, body);
        try std.testing.expectError(error.InvalidTokenizer, Tokenizer.load(a, dir));
    }
}
