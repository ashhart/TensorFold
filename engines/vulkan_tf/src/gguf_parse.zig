//! GGUF header, metadata, tensor-table, and tokenizer parsing.
const std = @import("std");
const owner = @import("gguf.zig");
const io = @import("gguf_io.zig");
const Error = owner.Error;
const GgmlType = owner.GgmlType;
const GgufValType = owner.GgufValType;
const MetaValue = owner.MetaValue;
const TensorInfo = owner.TensorInfo;
const TokenizerData = owner.TokenizerData;
const ArrayLoc = owner.ArrayLoc;
const GgufFile = owner.GgufFile;
const RawFile = io.RawFile;
const BufferedReader = io.BufferedReader;
const HEADER_BUF_BYTES = owner.HEADER_BUF_BYTES;
const MAX_META_ARRAY_LEN = owner.MAX_META_ARRAY_LEN;
const MAX_META_ARRAY_DEPTH = owner.MAX_META_ARRAY_DEPTH;

/// Smallest tensor-table entry: an empty name's u64 length, then u32 n_dims, u32 type and u64 offset.
pub const min_tensor_entry_bytes: u64 = 8 + 4 + 4 + 8;

pub const Methods = struct {
    pub fn open(a: std.mem.Allocator, path: []const u8) Error!GgufFile {
        var gf = GgufFile{
            .a = a,
            .file = try RawFile.open(a, path),
        };
        errdefer gf.close();

        const buf = try a.alloc(u8, HEADER_BUF_BYTES);
        defer a.free(buf);
        var reader = BufferedReader{ .file = &gf.file, .buf = buf };

        var magic: [4]u8 = undefined;
        try reader.readBytes(&magic);
        if (!std.mem.eql(u8, &magic, "GGUF")) return error.InvalidMagic;

        const version = try reader.readInt(u32);
        if (version != 2 and version != 3) return error.UnsupportedVersion;
        gf.version = version;

        const tensor_count = try reader.readInt(u64);
        const kv_count = try reader.readInt(u64);
        if (kv_count > gf.file.size or tensor_count > gf.file.size) return error.UnexpectedEof;

        const kv_usize: usize = std.math.cast(usize, kv_count) orelse return error.InvalidMetadata;
        for (0..kv_usize) |_| {
            try gf.parseKvEntry(&reader);
        }

        if (gf.getU32("general.alignment")) |al| {
            if (al == 0) return error.InvalidAlignment;
            gf.alignment = al;
        }

        // The table is allocated up front, so a count the remaining bytes cannot hold refuses before allocating.
        if (tensor_count > reader.remainingFile() / min_tensor_entry_bytes) return error.UnexpectedEof;
        const tc_usize: usize = std.math.cast(usize, tensor_count) orelse return error.InvalidMetadata;
        const tc_u32: u32 = std.math.cast(u32, tc_usize) orelse return error.InvalidMetadata;
        var raw_tensors = try a.alloc(TensorInfo, tc_usize);
        var parsed_count: usize = 0;
        errdefer {
            for (raw_tensors[0..parsed_count]) |ti| a.free(ti.name);
            a.free(raw_tensors);
        }

        for (0..tc_usize) |i| {
            const name = try reader.readStringAlloc(a);
            errdefer a.free(name);
            const n_dims = try reader.readInt(u32);
            if (n_dims > 4) return error.InvalidTensorDims;
            var dims: [4]u64 = if (n_dims == 0) .{ 0, 0, 0, 0 } else .{ 1, 1, 1, 1 };
            for (0..n_dims) |d| {
                dims[d] = try reader.readInt(u64);
            }
            const gtype: GgmlType = @fromBackingInt(@intCast(try reader.readInt(u32)));
            const rel_off = try reader.readInt(u64);
            const byte_len = try computeTensorByteLen(n_dims, dims, gtype);
            raw_tensors[i] = .{
                .name = name,
                .n_dims = n_dims,
                .dims = dims,
                .ggml_type = gtype,
                .data_offset = rel_off,
                .byte_len = byte_len,
            };
            parsed_count += 1;
        }

        const hdr_end = reader.currentOffset();
        const rem = hdr_end % gf.alignment;
        const data_base = if (rem == 0) hdr_end else (std.math.add(u64, hdr_end, gf.alignment - rem) catch return error.InvalidAlignment);
        if (data_base > gf.file.size) return error.UnexpectedEof;
        gf.tensor_data_offset = data_base;

        for (raw_tensors) |*ti| {
            const abs_off = std.math.add(u64, data_base, ti.data_offset) catch return error.OutOfBounds;
            const end_off = std.math.add(u64, abs_off, ti.byte_len) catch return error.OutOfBounds;
            if (end_off > gf.file.size) return error.UnexpectedEof;
            ti.data_offset = abs_off;
        }

        try gf.tensors.ensureTotalCapacity(a, tc_u32);
        for (raw_tensors) |ti| {
            if (gf.tensors.getEntry(ti.name)) |entry| {
                var updated = ti;
                updated.name = entry.key_ptr.*;
                entry.value_ptr.* = updated;
                a.free(ti.name);
            } else {
                gf.tensors.putAssumeCapacityNoClobber(ti.name, ti);
            }
        }
        // Ownership of each tensor name moved into gf.tensors; free only the temporary slice.
        parsed_count = 0;
        a.free(raw_tensors);

        return gf;
    }

    pub fn close(self: *GgufFile) void {
        var mit = self.meta.iterator();
        while (mit.next()) |e| {
            self.a.free(e.key_ptr.*);
            e.value_ptr.deinit(self.a);
        }
        self.meta.deinit(self.a);

        var tit = self.tensors.keyIterator();
        while (tit.next()) |k| self.a.free(k.*);
        self.tensors.deinit(self.a);

        self.file.close();
    }

    pub fn fileSize(self: *const GgufFile) u64 {
        return self.file.size;
    }

    pub fn getString(self: *const GgufFile, key: []const u8) ?[]const u8 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .string_val => |s| s,
            else => null,
        };
    }

    pub fn getU32(self: *const GgufFile, key: []const u8) ?u32 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .u64_val => |x| if (x <= std.math.maxInt(u32)) @intCast(x) else null,
            .i64_val => |x| if (x >= 0 and x <= std.math.maxInt(u32)) @intCast(x) else null,
            else => null,
        };
    }

    pub fn getI32(self: *const GgufFile, key: []const u8) ?i32 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .i64_val => |x| if (x >= std.math.minInt(i32) and x <= std.math.maxInt(i32)) @intCast(x) else null,
            .u64_val => |x| if (x <= std.math.maxInt(i32)) @intCast(x) else null,
            else => null,
        };
    }

    pub fn getF32(self: *const GgufFile, key: []const u8) ?f32 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .f32_val => |x| x,
            .f64_val => |x| @floatCast(x),
            .u64_val => |x| @floatFromInt(x),
            .i64_val => |x| @floatFromInt(x),
            else => null,
        };
    }

    pub fn getF64(self: *const GgufFile, key: []const u8) ?f64 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .f64_val => |x| x,
            .f32_val => |x| @floatCast(x),
            .u64_val => |x| @floatFromInt(x),
            .i64_val => |x| @floatFromInt(x),
            else => null,
        };
    }

    pub fn getBool(self: *const GgufFile, key: []const u8) ?bool {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .bool_val => |b| b,
            else => null,
        };
    }

    pub fn getBoolArray(self: *const GgufFile, key: []const u8) ?[]const bool {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .bool_array => |s| s,
            else => null,
        };
    }

    pub fn getU32Array(self: *const GgufFile, key: []const u8) ?[]const u32 {
        const v = self.meta.get(key) orelse return null;
        return switch (v) {
            .u32_array => |s| s,
            else => null,
        };
    }

    pub fn getTensor(self: *const GgufFile, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn readTokenizer(self: *GgufFile, a: std.mem.Allocator) Error!TokenizerData {
        const tok_loc = self.tokens_loc orelse return error.MissingTokenizer;
        if (tok_loc.elem_type != .string) return error.InvalidMetadata;

        const tok_parsed = try self.readStringArraySlab(a, tok_loc);
        errdefer {
            a.free(tok_parsed.arena);
            a.free(tok_parsed.slices);
        }

        const n_tokens = tok_parsed.slices.len;
        const token_types = try a.alloc(i32, n_tokens);
        errdefer a.free(token_types);

        if (self.token_type_loc) |tt_loc| {
            if (tt_loc.count != n_tokens) return error.InvalidMetadata;
            if (tt_loc.elem_type != .int32 and tt_loc.elem_type != .uint32) return error.InvalidMetadata;
            const expected_bytes = std.math.mul(u64, @as(u64, n_tokens), 4) catch return error.InvalidMetadata;
            if (tt_loc.byte_len != expected_bytes) return error.InvalidMetadata;
            const raw_len = std.math.cast(usize, tt_loc.byte_len) orelse return error.OutOfMemory;
            const raw_bytes = try a.alloc(u8, raw_len);
            defer a.free(raw_bytes);
            try self.file.readAt(tt_loc.offset, raw_bytes);
            for (0..n_tokens) |i| {
                token_types[i] = std.mem.readInt(i32, raw_bytes[i * 4 ..][0..4], .little);
            }
        } else {
            @memset(token_types, 1);
        }

        var scores: []f32 = &.{};
        errdefer if (scores.len > 0) a.free(scores);
        if (self.scores_loc) |s_loc| {
            if (s_loc.elem_type == .float32 and s_loc.count == n_tokens and s_loc.byte_len == @as(u64, n_tokens) * 4) {
                if (n_tokens > 0) {
                    scores = try a.alloc(f32, n_tokens);
                    const raw_bytes = try a.alloc(u8, @intCast(s_loc.byte_len));
                    defer a.free(raw_bytes);
                    try self.file.readAt(s_loc.offset, raw_bytes);
                    for (0..n_tokens) |i| {
                        scores[i] = @bitCast(std.mem.readInt(u32, raw_bytes[i * 4 ..][0..4], .little));
                    }
                }
            }
        }

        var merges: [][]u8 = undefined;
        var merge_arena: ?[]u8 = null;
        if (self.merges_loc) |m_loc| {
            if (m_loc.elem_type != .string) return error.InvalidMetadata;
            const m_parsed = try self.readStringArraySlab(a, m_loc);
            merges = m_parsed.slices;
            merge_arena = m_parsed.arena;
        } else {
            merges = try a.alloc([]u8, 0);
        }
        errdefer {
            if (merge_arena) |buf| a.free(buf);
            a.free(merges);
        }

        const pre = try a.dupe(u8, self.getString("tokenizer.ggml.pre") orelse "");
        errdefer a.free(pre);

        const model_type = try a.dupe(u8, self.getString("tokenizer.ggml.model") orelse "");
        errdefer a.free(model_type);

        return .{
            .tokens = tok_parsed.slices,
            .token_types = token_types,
            .scores = scores,
            .merges = merges,
            .eos_id = self.getU32("tokenizer.ggml.eos_token_id") orelse 0,
            .bos_id = self.getU32("tokenizer.ggml.bos_token_id"),
            .pre = pre,
            .model_type = model_type,
            .add_space_prefix = self.getBool("tokenizer.ggml.add_space_prefix"),
            .token_arena = tok_parsed.arena,
            .merge_arena = merge_arena,
        };
    }

    pub fn putMeta(self: *GgufFile, key: []u8, val: MetaValue) Error!void {
        if (self.meta.getPtr(key)) |existing| {
            existing.deinit(self.a);
            existing.* = val;
            self.a.free(key);
            return;
        }
        try self.meta.putNoClobber(self.a, key, val);
    }

    pub fn parseKvEntry(self: *GgufFile, reader: *BufferedReader) Error!void {
        const key = try reader.readStringAlloc(self.a);
        var key_owned = true;
        errdefer if (key_owned) self.a.free(key);

        const vtype: GgufValType = @fromBackingInt(@intCast(try reader.readInt(u32)));
        switch (vtype) {
            .uint8 => {
                const v = try reader.readInt(u8);
                try self.putMeta(key, .{ .u64_val = v });
                key_owned = false;
            },
            .int8 => {
                const v = try reader.readInt(i8);
                try self.putMeta(key, .{ .i64_val = v });
                key_owned = false;
            },
            .uint16 => {
                const v = try reader.readInt(u16);
                try self.putMeta(key, .{ .u64_val = v });
                key_owned = false;
            },
            .int16 => {
                const v = try reader.readInt(i16);
                try self.putMeta(key, .{ .i64_val = v });
                key_owned = false;
            },
            .uint32 => {
                const v = try reader.readInt(u32);
                try self.putMeta(key, .{ .u64_val = v });
                key_owned = false;
            },
            .int32 => {
                const v = try reader.readInt(i32);
                try self.putMeta(key, .{ .i64_val = v });
                key_owned = false;
            },
            .uint64 => {
                const v = try reader.readInt(u64);
                try self.putMeta(key, .{ .u64_val = v });
                key_owned = false;
            },
            .int64 => {
                const v = try reader.readInt(i64);
                try self.putMeta(key, .{ .i64_val = v });
                key_owned = false;
            },
            .float32 => {
                const v = try reader.readF32();
                try self.putMeta(key, .{ .f32_val = v });
                key_owned = false;
            },
            .float64 => {
                const v = try reader.readF64();
                try self.putMeta(key, .{ .f64_val = v });
                key_owned = false;
            },
            .bool_ => {
                const b = try reader.readInt(u8);
                try self.putMeta(key, .{ .bool_val = b != 0 });
                key_owned = false;
            },
            .string => {
                const s = try reader.readStringAlloc(self.a);
                errdefer self.a.free(s);
                try self.putMeta(key, .{ .string_val = s });
                key_owned = false;
            },
            .array => {
                const elem_type: GgufValType = @fromBackingInt(@intCast(try reader.readInt(u32)));
                const count = try reader.readInt(u64);
                const start_off = reader.currentOffset();

                if (std.mem.eql(u8, key, "tokenizer.ggml.tokens")) {
                    try skipArrayBody(reader, elem_type, count);
                    self.tokens_loc = .{
                        .offset = start_off,
                        .byte_len = reader.currentOffset() - start_off,
                        .count = count,
                        .elem_type = elem_type,
                    };
                    self.a.free(key);
                    key_owned = false;
                    return;
                }
                if (std.mem.eql(u8, key, "tokenizer.ggml.token_type")) {
                    try skipArrayBody(reader, elem_type, count);
                    self.token_type_loc = .{
                        .offset = start_off,
                        .byte_len = reader.currentOffset() - start_off,
                        .count = count,
                        .elem_type = elem_type,
                    };
                    self.a.free(key);
                    key_owned = false;
                    return;
                }
                if (std.mem.eql(u8, key, "tokenizer.ggml.scores")) {
                    try skipArrayBody(reader, elem_type, count);
                    self.scores_loc = .{
                        .offset = start_off,
                        .byte_len = reader.currentOffset() - start_off,
                        .count = count,
                        .elem_type = elem_type,
                    };
                    self.a.free(key);
                    key_owned = false;
                    return;
                }
                if (std.mem.eql(u8, key, "tokenizer.ggml.merges")) {
                    try skipArrayBody(reader, elem_type, count);
                    self.merges_loc = .{
                        .offset = start_off,
                        .byte_len = reader.currentOffset() - start_off,
                        .count = count,
                        .elem_type = elem_type,
                    };
                    self.a.free(key);
                    key_owned = false;
                    return;
                }

                if (elem_type == .bool_ and count <= MAX_META_ARRAY_LEN) {
                    if (count > reader.remainingFile()) return error.UnexpectedEof;
                    const n: usize = @intCast(count);
                    const arr = try self.a.alloc(bool, n);
                    errdefer self.a.free(arr);
                    for (0..n) |i| arr[i] = (try reader.readInt(u8)) != 0;
                    try self.putMeta(key, .{ .bool_array = arr });
                    key_owned = false;
                    return;
                }

                if (count <= MAX_META_ARRAY_LEN and isIntArrayType(elem_type)) {
                    const esz = elem_type.fixedByteSize() orelse return error.InvalidMetadata;
                    if (count > reader.remainingFile() / esz) return error.UnexpectedEof;
                    const n: usize = @intCast(count);
                    const arr = try self.a.alloc(u32, n);
                    errdefer self.a.free(arr);
                    for (0..n) |i| {
                        arr[i] = try readIntElemAsU32(reader, elem_type);
                    }
                    try self.putMeta(key, .{ .u32_array = arr });
                    key_owned = false;
                    return;
                }

                try skipArrayBody(reader, elem_type, count);
                self.a.free(key);
                key_owned = false;
            },
            _ => return error.InvalidMetadata,
        }
    }

    pub fn readStringArraySlab(
        self: *GgufFile,
        a: std.mem.Allocator,
        loc: ArrayLoc,
    ) Error!struct { slices: [][]u8, arena: []u8 } {
        const arena_len: usize = std.math.cast(usize, loc.byte_len) orelse return error.OutOfMemory;
        const count: usize = std.math.cast(usize, loc.count) orelse return error.OutOfMemory;
        const arena = try a.alloc(u8, arena_len);
        errdefer a.free(arena);
        try self.file.readAt(loc.offset, arena);

        const slices = try a.alloc([]u8, count);
        errdefer a.free(slices);

        var off: usize = 0;
        for (0..count) |i| {
            if (arena.len - off < 8) return error.UnexpectedEof;
            const slen_u64 = std.mem.readInt(u64, arena[off..][0..8], .little);
            off += 8;
            const slen: usize = std.math.cast(usize, slen_u64) orelse return error.InvalidMetadata;
            if (slen > arena.len - off) return error.UnexpectedEof;
            slices[i] = arena[off .. off + slen];
            off += slen;
        }
        return .{ .slices = slices, .arena = arena };
    }
};

fn isIntArrayType(t: GgufValType) bool {
    return switch (t) {
        .uint8, .int8, .uint16, .int16, .uint32, .int32, .uint64, .int64 => true,
        else => false,
    };
}

fn readIntElemAsU32(reader: *BufferedReader, t: GgufValType) Error!u32 {
    return switch (t) {
        .uint8 => try reader.readInt(u8),
        .int8 => @bitCast(@as(i32, try reader.readInt(i8))),
        .uint16 => try reader.readInt(u16),
        .int16 => @bitCast(@as(i32, try reader.readInt(i16))),
        .uint32 => try reader.readInt(u32),
        .int32 => @bitCast(try reader.readInt(i32)),
        .uint64 => @truncate(try reader.readInt(u64)),
        .int64 => @truncate(@as(u64, @bitCast(try reader.readInt(i64)))),
        else => error.InvalidMetadata,
    };
}

fn skipArrayBody(reader: *BufferedReader, elem_type: GgufValType, count: u64) Error!void {
    return skipArrayBodyDepth(reader, elem_type, count, 0);
}

fn skipArrayBodyDepth(reader: *BufferedReader, elem_type: GgufValType, count: u64, depth: u32) Error!void {
    if (depth >= MAX_META_ARRAY_DEPTH) return error.InvalidMetadata;
    if (elem_type.fixedByteSize()) |esz| {
        const total = std.math.mul(u64, count, esz) catch return error.InvalidMetadata;
        try reader.skip(total);
        return;
    }
    switch (elem_type) {
        .string => {
            if (count > reader.remainingFile() / 8) return error.UnexpectedEof;
            var i: u64 = 0;
            while (i < count) : (i += 1) {
                try reader.skipString();
            }
        },
        .array => {
            if (count > reader.remainingFile() / 12) return error.UnexpectedEof;
            var i: u64 = 0;
            while (i < count) : (i += 1) {
                const sub_type: GgufValType = @fromBackingInt(@intCast(try reader.readInt(u32)));
                const sub_count = try reader.readInt(u64);
                try skipArrayBodyDepth(reader, sub_type, sub_count, depth + 1);
            }
        },
        else => return error.InvalidMetadata,
    }
}

fn computeTensorByteLen(n_dims: u32, dims: [4]u64, gtype: GgmlType) Error!u64 {
    if (n_dims == 0) return 0;
    const blk_elems = gtype.blockElems() orelse return 0;
    const blk_bytes = gtype.blockBytes() orelse return 0;
    const k = dims[0];
    if (k % blk_elems != 0) return error.InvalidTensorSize;
    const row_bytes = std.math.mul(u64, k / blk_elems, blk_bytes) catch return error.InvalidTensorSize;
    var rows: u64 = 1;
    for (1..n_dims) |d| {
        rows = std.math.mul(u64, rows, dims[d]) catch return error.InvalidTensorSize;
    }
    return std.math.mul(u64, rows, row_bytes) catch return error.InvalidTensorSize;
}
