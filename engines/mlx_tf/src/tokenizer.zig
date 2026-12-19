//! Clean-room native Zig ByteLevel BPE tokenizer for HuggingFace tokenizer.json (Qwen3.5 / Qwen3.8).
//!
//! Supports direct token-ID decoding (O(1) per token), exact special-token splitting,
//! Qwen pre-tokenization + priority-rank BPE merging, and Qwen3.5/3.8 chat formatting.
pub const std = @import("std");
pub const st = @import("safetensors.zig");
const ws = @import("tokenizer_ws.zig");
const bpe = @import("tokenizer_bpe.zig");
const special_idx = @import("tokenizer_special.zig");

pub const SpecialToken = struct {
    content: []const u8,
    id: u32,
};

pub const ChatStyle = @import("tool_mistral.zig").ChatStyle;

pub const Tokenizer = struct {
    pub const max_vocab_entries: usize = 4_194_304;
    a: std.mem.Allocator,
    vocab_size: usize,
    max_digit_run: u8 = 1,
    is_metaspace: bool = false,
    add_prefix_space: bool = true,
    chat_style: ChatStyle = .qwen,
    has_think_token: bool = false,
    deepseek_system: @import("tokenizer_chat.zig").DeepSeekSystem = .in_place, // from the chat template
    bos_id: ?u32 = null,
    // id -> raw UTF-8 bytes (decoded from ByteLevel or Metaspace)
    id_to_bytes: [][]u8,
    // ByteLevel unicode piece string -> id
    piece_to_id: std.StringHashMapUnmanaged(u32) = .empty,
    // (left_id << 32) | right_id -> merge rank (lower = higher priority)
    merges: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    specials: std.ArrayList(SpecialToken) = .empty,
    special_index: special_idx.SpecialIndex = .{},
    ws_runs: ws.WsRuns = .{},
    // Byte (0..255) -> UTF-8 bytes of its ByteLevel unicode char (1 or 2 bytes)
    byte_to_u8: [256][2]u8 = undefined,
    byte_to_len: [256]u8 = undefined,
    // Single-byte token IDs (byte 0..255 -> vocab id)
    byte_token_id: [256]u32 = @splat(0),
    // Reverse map: unicode codepoint (0..512) -> original byte
    cp_to_byte: [512]u8 = @splat(0),
    cp_valid: [512]bool = @splat(false),

    pub const loadTekkenJson = @import("tokenizer_tekken.zig").loadTekkenJson;
    pub const specialId = @import("tokenizer_tekken.zig").specialId;

    pub fn load(a: std.mem.Allocator, model_dir: []const u8) !Tokenizer {
        const path = try std.fs.path.join(a, &.{ model_dir, "tokenizer.json" });
        defer a.free(path);
        const raw = st.mapFile(a, path) catch |err| return @import("tokenizer_tekken.zig").loadFallback(a, model_dir, err);
        defer st.unmapFile(raw);

        const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer parsed.deinit();

        if (parsed.value != .object) return error.InvalidTokenizer;
        const root = parsed.value.object;
        const model = jsonObj(root.get("model")) orelse return error.InvalidTokenizer;
        const vocab_obj = jsonObj(model.get("vocab")) orelse return error.InvalidTokenizer;

        var max_id: usize = vocab_obj.count();
        var vcheck = vocab_obj.iterator();
        while (vcheck.next()) |entry| {
            const id = jsonUint(entry.value_ptr.*, u32) orelse return error.InvalidTokenizer;
            const next = std.math.add(usize, id, 1) catch return error.InvalidTokenizer;
            if (next > max_id) max_id = next;
        }
        if (root.get("added_tokens")) |at| {
            if (at == .array) {
                for (at.array.items) |item| {
                    const iobj = jsonObj(item) orelse return error.InvalidTokenizer;
                    const id = jsonUint(iobj.get("id"), u32) orelse return error.InvalidTokenizer;
                    const next = std.math.add(usize, id, 1) catch return error.InvalidTokenizer;
                    if (next > max_id) max_id = next;
                }
            }
        }
        if (max_id > max_vocab_entries) return error.InvalidTokenizer;

        var tok = Tokenizer{
            .a = a,
            .vocab_size = max_id,
            .max_digit_run = if (std.mem.indexOf(u8, raw, "\\p{N}{1,3}") != null) 3 else 1,
            .is_metaspace = (std.mem.indexOf(u8, raw, "\"Metaspace\"") != null or std.mem.indexOf(u8, raw, "\xE2\x96\x81") != null and std.mem.indexOf(u8, raw, "\"ByteLevel\"") == null),
            .id_to_bytes = try a.alloc([]u8, max_id),
            .add_prefix_space = ws.hfAddsDummyPrefix(root),
        };
        for (tok.id_to_bytes) |*slot| slot.* = &.{};
        errdefer tok.deinit();

        tok.initByteTables();

        try tok.piece_to_id.ensureTotalCapacity(a, std.math.cast(u32, vocab_obj.count()) orelse return error.InvalidTokenizer);

        // 1. Load vocab
        var vit = vocab_obj.iterator();
        while (vit.next()) |entry| {
            const piece = entry.key_ptr.*;
            const id: u32 = jsonUint(entry.value_ptr.*, u32) orelse return error.InvalidTokenizer;
            if (tok.piece_to_id.getPtr(piece)) |existing| {
                existing.* = id;
            } else {
                const piece_copy = try a.dupe(u8, piece);
                tok.piece_to_id.putNoClobber(a, piece_copy, id) catch |err| {
                    a.free(piece_copy);
                    return err;
                };
            }
            if (id < max_id) {
                const decoded = if (tok.is_metaspace) try tok.decodeMetaspace(piece) else try tok.decodeByteLevel(piece);
                if (tok.id_to_bytes[id].len > 0) a.free(tok.id_to_bytes[id]);
                tok.id_to_bytes[id] = decoded;
            }
        }

        // Map single bytes to their vocab IDs (ByteLevel or SentencePiece <0xXX> byte fallback)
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

        // 2. Load added/special tokens & detect chat style
        if (root.get("added_tokens")) |at| {
            if (at == .array) {
                for (at.array.items) |item| {
                    const iobj = jsonObj(item) orelse return error.InvalidTokenizer;
                    const id: u32 = jsonUint(iobj.get("id"), u32) orelse return error.InvalidTokenizer;
                    const content = jsonStr(iobj.get("content")) orelse return error.InvalidTokenizer;
                    if (content.len > 0) {
                        const owned = try a.dupe(u8, content);
                        tok.specials.append(a, .{ .content = owned, .id = id }) catch |err| {
                            a.free(owned);
                            return err;
                        };
                    }
                    const special = if (iobj.get("special")) |v| (v == .bool and v.bool) else false;
                    const normalized = if (iobj.get("normalized")) |v| (v == .bool and v.bool) else !special;
                    const ws_layout = tok.is_metaspace and !tok.add_prefix_space;
                    if (ws_layout) tok.ws_runs.record(content, id, normalized);
                    if (std.mem.eql(u8, content, "<|start_header_id|>")) tok.chat_style = .llama3;
                    if (std.mem.eql(u8, content, "<start_of_turn>")) tok.chat_style = .gemma;
                    if (std.mem.eql(u8, content, "<|turn>")) tok.chat_style = .gemma4;
                    if (std.mem.eql(u8, content, "[INST]")) tok.chat_style = .mistral;
                    if (std.mem.eql(u8, content, "<\xEF\xBD\x9CUser\xEF\xBD\x9C>")) tok.chat_style = .deepseek;
                    if (std.mem.eql(u8, content, "<|user|>")) tok.chat_style = .glm;
                    if (std.mem.eql(u8, content, "<|startoftext|>") and tok.chat_style == .qwen) tok.chat_style = .lfm2;
                    if (std.mem.eql(u8, content, "<think>")) tok.has_think_token = true;
                    if (std.mem.eql(u8, content, "<|begin_of_text|>") or std.mem.eql(u8, content, "<s>") or std.mem.eql(u8, content, "<bos>") or std.mem.eql(u8, content, "<|startoftext|>") or std.mem.eql(u8, content, "<\xEF\xBD\x9Cbegin\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>")) {
                        tok.bos_id = id;
                    }
                    if (id < max_id) {
                        const decoded = if (ws_layout and !special) try tok.decodeMetaspace(content) else try a.dupe(u8, content);
                        if (tok.id_to_bytes[id].len > 0) a.free(tok.id_to_bytes[id]);
                        tok.id_to_bytes[id] = decoded;
                    }
                }
                // Sort longest special token first for greedy matching
                std.mem.sort(SpecialToken, tok.specials.items, {}, struct {
                    fn lessThan(_: void, lhs: SpecialToken, rhs: SpecialToken) bool {
                        return lhs.content.len > rhs.content.len;
                    }
                }.lessThan);
                tok.special_index = try special_idx.SpecialIndex.build(a, tok.specials.items);
            }
        }

        // 3. Load merges
        if (jsonArr(model.get("merges"))) |merges_arr| {
            try tok.merges.ensureTotalCapacity(a, std.math.cast(u32, merges_arr.len) orelse return error.InvalidTokenizer);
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
                const key: u64 = (@as(u64, lid) << 32) | @as(u64, rid);
                if (rank >= std.math.maxInt(u32)) break;
                const gop = try tok.merges.getOrPut(a, key);
                if (!gop.found_existing) gop.value_ptr.* = @intCast(rank);
            }
        }

        if (tok.chat_style == .deepseek) tok.deepseek_system = @import("tokenizer_chat.zig").deepseekSystemPolicy(a, model_dir);
        return tok;
    }

    pub fn deinit(self: *Tokenizer) void {
        var it = self.piece_to_id.keyIterator();
        while (it.next()) |k| self.a.free(k.*);
        self.piece_to_id.deinit(self.a);
        self.merges.deinit(self.a);
        for (self.specials.items) |s| self.a.free(s.content);
        self.special_index.deinit(self.a);
        self.specials.deinit(self.a);
        for (self.id_to_bytes) |b| if (b.len > 0) self.a.free(b);
        self.a.free(self.id_to_bytes);
    }

    pub fn initByteTables(self: *Tokenizer) void {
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

    fn byteLevelStep(piece: []const u8, i: usize) struct { seq: usize, cp: ?u21 } {
        const seq = std.unicode.utf8ByteSequenceLength(piece[i]) catch return .{ .seq = 1, .cp = null };
        if (i + seq > piece.len) return .{ .seq = 1, .cp = null };
        const cp = std.unicode.utf8Decode(piece[i .. i + seq]) catch return .{ .seq = 1, .cp = null };
        return .{ .seq = seq, .cp = cp };
    }

    pub fn decodeByteLevel(self: *const Tokenizer, piece: []const u8) ![]u8 {
        var total: usize = 0;
        var i: usize = 0;
        while (i < piece.len) {
            const stp = byteLevelStep(piece, i);
            total += if (stp.cp != null and stp.cp.? < 512 and self.cp_valid[stp.cp.?]) 1 else stp.seq;
            i += stp.seq;
        }
        const out = try self.a.alloc(u8, total);
        var w: usize = 0;
        i = 0;
        while (i < piece.len) {
            const stp = byteLevelStep(piece, i);
            if (stp.cp != null and stp.cp.? < 512 and self.cp_valid[stp.cp.?]) {
                out[w] = self.cp_to_byte[stp.cp.?];
                w += 1;
            } else {
                @memcpy(out[w..][0..stp.seq], piece[i .. i + stp.seq]);
                w += stp.seq;
            }
            i += stp.seq;
        }
        return out;
    }

    pub fn decodeMetaspace(self: *const Tokenizer, piece: []const u8) ![]u8 {
        if (piece.len == 6 and std.mem.startsWith(u8, piece, "<0x") and piece[5] == '>') {
            if (std.fmt.parseInt(u8, piece[3..5], 16)) |bv| {
                const out = try self.a.alloc(u8, 1);
                out[0] = bv;
                return out;
            } else |_| {}
        }
        var total: usize = 0;
        var i: usize = 0;
        while (i < piece.len) {
            const is_ms = i + 3 <= piece.len and piece[i] == 0xE2 and piece[i + 1] == 0x96 and piece[i + 2] == 0x81;
            total += 1;
            i += if (is_ms) 3 else 1;
        }
        const out = try self.a.alloc(u8, total);
        var w: usize = 0;
        i = 0;
        while (i < piece.len) {
            if (i + 3 <= piece.len and piece[i] == 0xE2 and piece[i + 1] == 0x96 and piece[i + 2] == 0x81) {
                out[w] = ' ';
                i += 3;
            } else {
                out[w] = piece[i];
                i += 1;
            }
            w += 1;
        }
        return out;
    }

    /// O(1) decode of one token ID to raw UTF-8 bytes.
    pub fn decodeToken(self: *const Tokenizer, id: u32) []const u8 {
        if (id >= self.id_to_bytes.len) return "";
        return self.id_to_bytes[id];
    }

    /// Return the turn-boundary token string for prefix-cache checkpointing.
    pub fn turnEndToken(self: *const Tokenizer) []const u8 {
        return switch (self.chat_style) {
            .llama3 => "<|eot_id|>",
            .gemma => "<end_of_turn>",
            .gemma4 => "<turn|>",
            .mistral, .mistral5 => "[/INST]",
            .deepseek => "<\xEF\xBD\x9Cend\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>",
            .glm => "<|user|>",
            .qwen, .lfm2 => "<|im_end|>",
        };
    }

    /// The turn-end token's id; Qwen's `<|im_end|>` can be an added token that `model.vocab` does not list.
    pub fn turnEndId(self: *const Tokenizer) ?u32 {
        const piece = self.turnEndToken();
        return self.piece_to_id.get(piece) orelse self.special_index.by_content.get(piece);
    }

    /// Auto-detected model-native single-user chat template across all 8 architecture families.
    pub fn formatChat(self: *const Tokenizer, a: std.mem.Allocator, user_prompt: []const u8, enable_thinking: bool) ![]u8 {
        const one = [1]ChatMessage{.{ .role = "user", .content = user_prompt }};
        return self.formatChatStyleMessages(a, &one, true, enable_thinking);
    }

    /// Render a single-user Qwen3.5/3.8 chat prompt (matching mlx_lm's chat_template.jinja).
    pub fn formatChatPrompt(a: std.mem.Allocator, user_prompt: []const u8, enable_thinking: bool) ![]u8 {
        if (enable_thinking) {
            return std.fmt.allocPrint(a, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n", .{user_prompt});
        }
        return std.fmt.allocPrint(a, "<|im_start|>user\n{s}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .{user_prompt});
    }

    pub const ChatMessage = struct {
        role: []const u8,
        content: []const u8,
        tool_call_id: []const u8 = "",
    };

    /// Render a multi-turn chat message list using this model's auto-detected native template
    /// (Qwen2.5/3/3.5/3.8, Llama 3, Mistral/Mixtral, Gemma 2/3, Gemma 4, DeepSeek, GLM-4/5, LFM2).
    pub const formatChatStyleMessages = @import("tokenizer_chat.zig").Methods.formatChatStyleMessages;

    /// Render a multi-turn Qwen3.5/3.8 chat message list (optionally appending the assistant generation prompt).
    pub const formatChatMessages = @import("tokenizer_chat.zig").Methods.formatChatMessages;

    /// Encode UTF-8 text (including special tokens) into token IDs.
    pub fn encode(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8) ![]u32 {
        var ids: std.ArrayList(u32) = .empty;
        errdefer ids.deinit(a);

        var pos: usize = 0;
        var plain_start: usize = 0;
        while (pos < text.len) {
            const matched = if (text[pos] == '<' or text[pos] == '[') self.special_index.match(text[pos..]) else null;
            if (matched) |sp| {
                if (pos > plain_start) {
                    try self.encodePlain(a, text[plain_start..pos], &ids);
                }
                try ids.append(a, sp.id);
                pos += sp.content.len;
                plain_start = pos;
            } else if (self.ws_runs.matchAt(text, pos)) |r| {
                if (pos > plain_start) try self.encodePlain(a, text[plain_start..pos], &ids);
                try ids.append(a, r.id);
                pos += r.len;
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

    pub fn encodePlain(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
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

    pub fn encodeMetaspaceBpe(self: *const Tokenizer, a: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u32)) !void {
        if (text.len == 0) return;
        const meta = "\xE2\x96\x81";
        var spaces: usize = 0;
        for (text) |c| {
            if (c == ' ') spaces += 1;
        }
        const add_prefix = self.add_prefix_space and text[0] != ' ';
        const buf_cap = text.len + spaces * 2 + @as(usize, if (add_prefix) meta.len else 0);
        const small = buf_cap <= 128;
        var stack_buf: [128]u8 = undefined;
        var buf: std.ArrayList(u8) = if (small) std.ArrayList(u8).initBuffer(&stack_buf) else .empty;
        defer if (!small) buf.deinit(a);
        if (!small) try buf.ensureTotalCapacity(a, buf_cap);
        if (add_prefix) buf.appendSliceAssumeCapacity(meta);
        for (text) |c| {
            if (c == ' ') {
                buf.appendSliceAssumeCapacity(meta);
            } else {
                buf.appendAssumeCapacity(c);
            }
        }
        var stack_syms: [128]bpe.Sym = undefined;
        var syms: std.ArrayList(bpe.Sym) = if (small) std.ArrayList(bpe.Sym).initBuffer(&stack_syms) else .empty;
        defer if (!small) syms.deinit(a);
        if (!small) try syms.ensureTotalCapacity(a, buf.items.len);
        var i: usize = 0;
        while (i < buf.items.len) {
            const clen = std.unicode.utf8ByteSequenceLength(buf.items[i]) catch 1;
            const slen = @min(clen, buf.items.len - i);
            const slice = buf.items[i .. i + slen];
            if (self.piece_to_id.get(slice)) |id| {
                syms.appendAssumeCapacity(.{ .id = id, .start = i, .len = slen });
            } else {
                for (0..slen) |bi| {
                    syms.appendAssumeCapacity(.{ .id = self.byte_token_id[buf.items[i + bi]], .start = i + bi, .len = 1 });
                }
            }
            i += slen;
        }
        if (syms.items.len <= bpe.small_threshold) {
            try bpe.mergeSmall(a, buf.items, syms.items, &self.merges, &self.piece_to_id, out);
        } else {
            try bpe.mergeHeap(a, buf.items, syms.items, &self.merges, &self.piece_to_id, out);
        }
    }

    pub fn encodeChunkBpe(self: *const Tokenizer, a: std.mem.Allocator, chunk: []const u8, out: *std.ArrayList(u32)) !void {
        if (chunk.len == 0) return;

        // Stack-encode ByteLevel UTF-8 for chunks <= 128 bytes to avoid per-chunk heap allocations.
        var stack_bl: [256]u8 = undefined;
        var heap_bl: ?[]u8 = null;
        defer if (heap_bl) |hb| a.free(hb);

        const bl_slice: []const u8 = if (chunk.len <= 128) blk: {
            var bl_len: usize = 0;
            for (chunk) |b| {
                const l = self.byte_to_len[b];
                @memcpy(stack_bl[bl_len .. bl_len + l], self.byte_to_u8[b][0..l]);
                bl_len += l;
            }
            break :blk stack_bl[0..bl_len];
        } else blk: {
            const bl_cap = std.math.mul(usize, chunk.len, 2) catch return error.OutOfMemory;
            const buf = try a.alloc(u8, bl_cap);
            heap_bl = buf;
            var bl_len: usize = 0;
            for (chunk) |b| {
                const l = self.byte_to_len[b];
                @memcpy(buf[bl_len .. bl_len + l], self.byte_to_u8[b][0..l]);
                bl_len += l;
            }
            break :blk buf[0..bl_len];
        };

        if (self.piece_to_id.get(bl_slice)) |whole_id| {
            try out.append(a, whole_id);
            return;
        }

        if (chunk.len <= bpe.small_threshold) {
            var stack_syms: [bpe.small_threshold]bpe.Sym = undefined;
            var off: usize = 0;
            for (chunk, 0..) |b, idx| {
                const l = self.byte_to_len[b];
                stack_syms[idx] = .{ .id = self.byte_token_id[b], .start = off, .len = l };
                off += l;
            }
            try bpe.mergeSmall(a, bl_slice, stack_syms[0..chunk.len], &self.merges, &self.piece_to_id, out);
            return;
        }

        const syms = try a.alloc(bpe.Sym, chunk.len);
        defer a.free(syms);
        var off: usize = 0;
        for (chunk, 0..) |b, idx| {
            const l = self.byte_to_len[b];
            syms[idx] = .{ .id = self.byte_token_id[b], .start = off, .len = l };
            off += l;
        }
        try bpe.mergeHeap(a, bl_slice, syms, &self.merges, &self.piece_to_id, out);
    }
};

pub fn isAsciiLetter(c: u8) bool {
    return (c >= 'A' and c <= 'Z') or (c >= 'a' and c <= 'z');
}

pub fn isLetterByte(c: u8) bool {
    return isAsciiLetter(c) or c >= 0x80; // treat UTF-8 multibyte letters as word chars
}

pub fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

pub fn isWs(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == 0x0B or c == 0x0C;
}

pub fn isNewline(c: u8) bool {
    return c == '\r' or c == '\n';
}

/// Pre-tokenizer splitter supporting both Qwen (`\p{N}`, max_digit_run=1) and Llama 3 (`\p{N}{1,3}`, max_digit_run=3).
pub fn nextPreToken(s: []const u8, start: usize, max_digit_run: u8) usize {
    const rem = s[start..];
    if (rem.len == 0) return start;

    // 1. English contractions: 's 't 're 've 'm 'll 'd (case-insensitive)
    if (rem[0] == '\'' and rem.len >= 2) {
        const c1 = std.ascii.toLower(rem[1]);
        if (c1 == 's' or c1 == 't' or c1 == 'm' or c1 == 'd') return start + 2;
        if (rem.len >= 3) {
            const c2 = std.ascii.toLower(rem[2]);
            if ((c1 == 'r' and c2 == 'e') or (c1 == 'v' and c2 == 'e') or (c1 == 'l' and c2 == 'l')) return start + 3;
        }
    }

    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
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

    // 3. Digit run \p{N}{1,max_digit_run}
    if (isDigit(rem[0])) {
        var i: usize = 1;
        while (i < rem.len and i < max_digit_run and isDigit(rem[i])) : (i += 1) {}
        return start + i;
    }

    // 4. Optional single space + non-ws/non-letter/non-digit run + trailing [\r\n]*
    if ((!isWs(rem[0]) and !isLetterByte(rem[0]) and !isDigit(rem[0])) or
        (rem[0] == ' ' and rem.len >= 2 and !isWs(rem[1]) and !isLetterByte(rem[1]) and !isDigit(rem[1])))
    {
        var i: usize = if (rem[0] == ' ') 2 else 1;
        while (i < rem.len and !isWs(rem[i]) and !isLetterByte(rem[i]) and !isDigit(rem[i])) : (i += 1) {}
        while (i < rem.len and isNewline(rem[i])) : (i += 1) {}
        return start + i;
    }

    // 5. Whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+)
    var ws_end: usize = 0;
    var last_nl: usize = 0;
    while (ws_end < rem.len and isWs(rem[ws_end])) : (ws_end += 1) {
        if (isNewline(rem[ws_end])) last_nl = ws_end + 1;
    }
    if (last_nl > 0) return start + last_nl;
    if (ws_end > 1 and ws_end < rem.len) return start + ws_end - 1; // \s+(?!\S) keeps last space for next word
    return start + @max(ws_end, 1);
}

pub const jsonObj = @import("tokenizer_tekken.zig").jsonObj;
pub const jsonStr = @import("tokenizer_tekken.zig").jsonStr;
pub const jsonArr = @import("tokenizer_tekken.zig").jsonArr;
pub const jsonUint = @import("tokenizer_tekken.zig").jsonUint;

test {
    _ = @import("tokenizer_test.zig");
}
