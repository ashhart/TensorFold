//! Clean-room exl3_ngram_trellis sidecar reader: 62-byte rows, aligned O_DIRECT extents, bit-exact decode.

const std = @import("std");
const linux = std.os.linux;
const core = @import("core");
const engram = @import("engram.zig");
const bf16_rows = @import("bf16_rows.zig");

/// Logical block size an O_DIRECT read must align its offset, length and buffer to.
pub const alignment = 4096;
/// One head's width: 96 codebook values, five bits each in 480 stream bits.
pub const width = 96;
/// One row as stored: an f16 scale word, then 30 words carrying the stream.
pub const words_per_row = 31;
/// One row's bytes: 62, never a page multiple, so a row can straddle a 4 KiB boundary.
pub const row_bytes = words_per_row * 2;
/// A header larger than this is refused before allocating memory for it.
pub const max_header_bytes = 16 * 1024 * 1024;

const stream_words = words_per_row - 1;
const symbol_bits = 5;
const format = "exl3_ngram_trellis";
const version = "1";
const target = "fp8_e4m3_row_round_trip";
/// O_DIRECT positioned reads exist on Linux; no other host ever names a Linux syscall.
const enabled = @import("builtin").os.tag == .linux;

/// The reader's failures: the BF16 row reader's set, plus a foreign target and a disagreeing header.
pub const Error = bf16_rows.Error || error{
    UnsupportedTarget, // the sidecar's target is not the fp8 round trip this decoder reproduces
    MetadataMismatch, // the header or a small tensor disagrees with the released layer
    DirectFailed, // F_SETFL refused O_DIRECT after the metadata had already been validated
};

/// A positioned read with a caller context; `Platform.pread` supplies it, fixtures inject a recording one.
pub const Pread = *const fn (ctx: *anyopaque, fd: linux.fd_t, buf: [*]u8, len: usize, off: i64) usize;

/// A file whose header and small tensors are read at their exact offsets and lengths, never as a block.
pub const Reader = struct {
    fd: linux.fd_t,
    size: u64,
    ctx: *anyopaque = undefined,
    read: Pread,
};

/// File geometry a plan builds against; `data_start` (row 0) may be unaligned, extents are not.
pub const Geometry = struct {
    fd: linux.fd_t,
    size: u64,
    data_start: u64,
    count: u64,
    ctx: *anyopaque = undefined,
    read: Pread,

    /// Validate `row` and return its (possibly unaligned) file offset.
    pub fn rowOffset(self: Geometry, row: u32) Error!u64 {
        if (row >= self.count) return error.BadTable;
        const scaled = std.math.mul(u64, row, row_bytes) catch return error.BadTable;
        const begin = std.math.add(u64, self.data_start, scaled) catch return error.BadTable;
        const end = std.math.add(u64, begin, row_bytes) catch return error.BadTable;
        if (end > self.size) return error.ShortRow;
        return begin;
    }
};

/// One merged extent: aligned file `[off, off+len)` into the arena at aligned `at`.
pub const Extent = struct {
    off: u64,
    len: usize,
    at: usize,
    first: usize = 0,
    count: usize = 0,
};

/// A reusable read plan for one batch of windows: build once, execute as often as needed.
pub const Plan = struct {
    /// Selected table row for each output, in token/head order.
    rows: []u32,
    /// Arena byte offset of each output's 62 bytes, in token/head order.
    at: []usize,
    /// Aligned, sorted, merged reads to issue.
    ext: []Extent,
    /// Padded length of the 4 KiB-aligned arena.
    arena_len: usize = 0,

    pub fn deinit(self: *Plan, a: std.mem.Allocator) void {
        a.free(self.rows);
        a.free(self.at);
        a.free(self.ext);
        self.* = undefined;
    }
};

const Pick = struct { off: u64, out: usize };

fn lessPick(_: void, x: Pick, y: Pick) bool {
    return if (x.off != y.off) x.off < y.off else x.out < y.out;
}

/// Hash windows into rows, then build sorted, merged, aligned extents; deterministic.
pub fn buildPlan(a: std.mem.Allocator, g: Geometry, map: engram.TokenMap, hash: engram.Layer, windows: []const [engram.order]u32) Error!Plan {
    const outputs = std.math.mul(usize, windows.len, engram.columns) catch return error.BadTable;
    const rows = try a.alloc(u32, outputs);
    errdefer a.free(rows);
    const at = try a.alloc(usize, outputs);
    errdefer a.free(at);
    var picks: std.ArrayList(Pick) = .empty;
    defer picks.deinit(a);
    try picks.ensureTotalCapacity(a, outputs);

    for (windows, 0..) |window, token| {
        for (hash.hash(map, window), 0..) |row, head| {
            const out = token * engram.columns + head;
            rows[out] = row;
            picks.appendAssumeCapacity(.{ .off = try g.rowOffset(row), .out = out });
        }
    }
    std.mem.sort(Pick, picks.items, {}, lessPick);

    var ext: std.ArrayList(Extent) = .empty;
    errdefer ext.deinit(a);
    var arena: usize = 0;
    for (picks.items) |p| {
        const lo = std.mem.alignBackward(u64, p.off, alignment);
        const hi = std.mem.alignForward(u64, p.off + row_bytes, alignment);
        if (ext.items.len > 0) {
            const last = &ext.items[ext.items.len - 1];
            if (lo <= last.off + last.len) {
                const end = @max(last.off + last.len, hi);
                arena += @intCast(end - (last.off + last.len));
                last.len = @intCast(end - last.off);
                last.count += 1;
                at[p.out] = last.at + @as(usize, @intCast(p.off - last.off));
                continue;
            }
        }
        const len: usize = @intCast(hi - lo);
        // `lo` and `hi` are aligned, so `arena` stays 4 KiB-aligned.
        try ext.append(a, .{ .off = lo, .len = len, .at = arena, .first = p.out, .count = 1 });
        at[p.out] = arena + @as(usize, @intCast(p.off - lo));
        arena += len;
    }
    return .{
        .rows = rows,
        .at = at,
        .ext = try ext.toOwnedSlice(a),
        .arena_len = arena,
    };
}

/// A failed pread's errno arrives as a large usize; only EINTR (4 on Linux) is retried.
const eintr: usize = @bitCast(-@as(isize, 4));

/// One aligned O_DIRECT read: a negative errno is fatal (no fallback), EOF short reads are accepted.
fn readExtent(g: Geometry, buf: []align(alignment) u8, off: u64, len: usize) Error!void {
    const want: usize = @intCast(@min(@as(u64, len), g.size - off));
    var done: usize = 0;
    while (done < want) {
        const at = std.mem.alignBackward(usize, done, alignment);
        const ask = len - at; // len is a multiple of alignment
        const rc = g.read(g.ctx, g.fd, buf.ptr + at, ask, @intCast(off + at));
        if (rc > std.math.maxInt(isize)) { // a negative errno, never a byte count
            if (rc != eintr) return error.ReadFailed;
            continue;
        }
        if (rc == 0) return error.ShortRow;
        const next = at + rc;
        if (next <= done) return error.ShortRow;
        done = next;
    }
}

/// One row's 31 little-endian words: the f16 scale first, then the 30 stream words.
fn rowWords(raw: *const [row_bytes]u8) [words_per_row]u16 {
    var words: [words_per_row]u16 = undefined;
    for (&words, 0..) |*word, k| word.* = std.mem.readInt(u16, raw[2 * k ..][0..2], .little);
    return words;
}

/// The row's 96 five-bit symbols: five little-endian bits at a time from a wrapping 32-bit window.
fn rowSymbols(stream: *const [stream_words]u16) [width]u16 {
    var sym: [width]u16 = undefined;
    for (&sym, 0..) |*s, i| {
        const bit: usize = i * symbol_bits;
        const at = bit / 16;
        const next = (at + 1) % stream_words;
        const window: u32 = @as(u32, stream[at]) | (@as(u32, stream[next]) << 16);
        const shift: u5 = @intCast(bit % 16);
        s.* = @intCast((window >> shift) & 0x1F);
    }
    return sym;
}

/// The 16-bit state: the symbol and the three before it, newest at bit 0, wrapping the row.
fn rowState(sym: *const [width]u16, i: usize) u16 {
    const back = [_]usize{ 0, width - 1, width - 2, width - 3 };
    var state: u32 = 0;
    for (back, 0..) |offset, shift| state |= @as(u32, sym[(i + offset) % width]) << @intCast(shift * symbol_bits);
    return @truncate(state);
}

/// Decode one trellis row: scale and codebook value, then the head's bias, rounded once to BF16.
pub fn decodeRow(raw_row_bytes: *const [row_bytes]u8, head_bias: *const [width]f16, out: *[width]u16) void {
    const words = rowWords(raw_row_bytes);
    const scale: f16 = @bitCast(words[0]);
    const sym = rowSymbols(words[1..]);
    for (out, 0..) |*value, i| {
        const decoded: f16 = core.exl3_format.codebookValue(.mul1, rowState(&sym, i));
        const scaled: f32 = @as(f32, @floatCast(decoded)) * @as(f32, @floatCast(scale)) + @as(f32, @floatCast(head_bias[i]));
        value.* = core.quant.convert.bf16(scaled);
    }
}

/// Execute `plan` into BF16 words `[token][head][width]`, each row decoded with its head's bias.
pub fn execute(a: std.mem.Allocator, g: Geometry, plan: Plan, head_bias: *const [engram.columns][width]f16, output: []u16) Error!void {
    if (output.len != plan.rows.len * width) return error.BadOutput;
    if (plan.rows.len == 0) return;
    const arena = try a.alignedAlloc(u8, .fromByteUnits(alignment), plan.arena_len);
    defer a.free(arena);
    for (plan.ext) |e| {
        const buf: []align(alignment) u8 = @alignCast(arena[e.at..][0..e.len]);
        try readExtent(g, buf, e.off, e.len);
    }
    for (plan.at, 0..) |src, i| {
        const row: *const [row_bytes]u8 = arena[src..][0..row_bytes];
        decodeRow(row, &head_bias[i % engram.columns], output[i * width ..][0..width]);
    }
}

/// Batch read: hash the windows, plan once, then gather and decode their 62-byte rows.
pub fn gatherRows(a: std.mem.Allocator, g: Geometry, map: engram.TokenMap, hash: engram.Layer, head_bias: *const [engram.columns][width]f16, windows: []const [engram.order]u32, output: []u16) Error!void {
    var plan = try buildPlan(a, g, map, hash, windows);
    defer plan.deinit(a);
    try execute(a, g, plan, head_bias, output);
}

/// Production wrapper: geometry plus the released vocabulary map, layer hash and per-head bias.
pub const Table = struct {
    geometry: Geometry,
    map: engram.TokenMap,
    hash: engram.Layer,
    head_bias: [engram.columns][width]f16,

    /// Open one layer's sidecar: validate its metadata buffered, then enable O_DIRECT for row gathers.
    pub fn openDirect(a: std.mem.Allocator, path: [:0]const u8, prefix: []const u8, layer_number: u32, map: engram.TokenMap, hash: engram.Layer, expected_rows: usize) Error!Table {
        var meta = try openMetadata(a, path, prefix, layer_number, map, hash, expected_rows);
        return meta.openReader();
    }

    pub fn gather(self: Table, a: std.mem.Allocator, windows: []const [engram.order]u32, output: []u16) Error!void {
        return gatherRows(a, self.geometry, self.map, self.hash, &self.head_bias, windows, output);
    }

    pub fn elementsPerToken(self: Table) usize {
        _ = self;
        return engram.columns * width;
    }

    pub fn close(self: *Table) void {
        Platform.close(self.geometry.fd);
        self.* = undefined;
    }
};

/// A sidecar whose metadata is validated but whose rows are unread; it still owns an open descriptor.
pub const Metadata = struct {
    fd: linux.fd_t,
    size: u64,
    data_start: u64,
    count: u64,
    head_bias: [engram.columns][width]f16,
    map: engram.TokenMap,
    hash: engram.Layer,

    /// Release the descriptor without enabling row I/O: the CUDA gate's refusal path.
    pub fn close(self: *Metadata) void {
        Platform.close(self.fd);
        self.* = undefined;
    }

    /// Build the CPU row reader: only now is O_DIRECT enabled, on this same descriptor.
    pub fn openReader(self: *Metadata) Error!Table {
        Platform.enableDirect(self.fd) catch |err| {
            Platform.close(self.fd);
            self.* = undefined;
            return err;
        };
        const table: Table = .{
            .geometry = .{
                .fd = self.fd,
                .size = self.size,
                .data_start = self.data_start,
                .count = self.count,
                .ctx = &no_ctx,
                .read = Platform.pread,
            },
            .map = self.map,
            .hash = self.hash,
            .head_bias = self.head_bias,
        };
        self.* = undefined;
        return table;
    }
};

/// One tensor's place in a header: its payload offset (relative to the header's end) and byte count.
pub const Tensor = struct { lo: u64, bytes: u64 };

/// The five tensors a v1 sidecar holds, in the order the released files lay them out.
pub const Layout = struct {
    head_bias: Tensor,
    head_offsets: Tensor,
    head_vocab_sizes: Tensor,
    layer_multipliers: Tensor,
    trellis: Tensor,
};

/// Validate a sidecar header's metadata and five tensor descriptors against the released layer.
pub fn checkHeader(root: std.json.Value, prefix: []const u8, layer_number: u32, expected_rows: usize) Error!Layout {
    if (root != .object) return error.BadTable;
    const header = root.object;
    const meta = header.get("__metadata__") orelse return error.MetadataMismatch;
    try checkMetadata(meta, layer_number, expected_rows);
    // `__metadata__` and exactly the five tensors: any other entry is a header this reader does not own.
    if (header.count() != 6) return error.BadTable;
    var buffer: [256]u8 = undefined;
    const layout: Layout = .{
        .head_bias = try namedTensor(&buffer, header, prefix, ".head_bias", "F16", &.{ engram.columns, width }, false),
        .head_offsets = try namedTensor(&buffer, header, prefix, ".head_offsets", "I64", &.{engram.columns}, false),
        .head_vocab_sizes = try namedTensor(&buffer, header, prefix, ".head_vocab_sizes", "I64", &.{engram.columns}, false),
        .layer_multipliers = try namedTensor(&buffer, header, prefix, ".layer_multipliers", "I64", &.{engram.order}, false),
        .trellis = try namedTensor(&buffer, header, prefix, ".trellis", "I16", &.{ expected_rows, words_per_row }, true),
    };
    // The five payloads must be disjoint: each one owns exactly the bytes its descriptor claims.
    const tensors = [_]Tensor{ layout.head_bias, layout.head_offsets, layout.head_vocab_sizes, layout.layer_multipliers, layout.trellis };
    for (tensors, 0..) |a, i| {
        const a_end = std.math.add(u64, a.lo, a.bytes) catch return error.BadTable;
        for (tensors[i + 1 ..]) |b| {
            const b_end = std.math.add(u64, b.lo, b.bytes) catch return error.BadTable;
            if (a_end > b.lo and b_end > a.lo) return error.BadTable;
        }
    }
    if (layout.trellis.bytes % row_bytes != 0) return error.BadTable;
    if (layout.trellis.bytes / row_bytes != @as(u64, @intCast(expected_rows))) return error.RowCountMismatch;
    return layout;
}

/// The sidecar's declared format; a target this decoder would not reproduce is refused loudly.
pub fn checkMetadata(meta: std.json.Value, layer_number: u32, expected_rows: usize) Error!void {
    if (meta != .object) return error.MetadataMismatch;
    const m = meta.object;
    if (!declares(m, "format", format)) return error.MetadataMismatch;
    if (!declares(m, "version", version)) return error.MetadataMismatch;
    if (!declares(m, "K", "5")) return error.MetadataMismatch;
    if (!declares(m, "codebook", "mul1")) return error.MetadataMismatch;
    if (!declares(m, "row_dim", "96")) return error.MetadataMismatch;
    const declared_target = m.get("target") orelse return error.UnsupportedTarget;
    if (declared_target != .string or !std.mem.eql(u8, declared_target.string, target)) return error.UnsupportedTarget;
    const rows = m.get("rows") orelse return error.MetadataMismatch;
    if (rows != .string) return error.MetadataMismatch;
    if ((std.fmt.parseInt(usize, rows.string, 10) catch return error.MetadataMismatch) != expected_rows) return error.MetadataMismatch;
    const declared_layer = m.get("layer_id") orelse return error.MetadataMismatch;
    if (declared_layer != .string) return error.MetadataMismatch;
    if ((std.fmt.parseInt(u32, declared_layer.string, 10) catch return error.MetadataMismatch) != layer_number) return error.MetadataMismatch;
}

/// The three small row tensors must name exactly the released layer's offsets, primes and multipliers.
pub fn checkSmall(offsets: []const u8, vocab_sizes: []const u8, multipliers: []const u8, hash: engram.Layer) Error!void {
    if (offsets.len != engram.columns * 8 or vocab_sizes.len != engram.columns * 8 or multipliers.len != engram.order * 8) return error.BadTable;
    for (hash.offsets, 0..) |want, i| if (readLe(offsets, i) != want) return error.MetadataMismatch;
    for (hash.primes, 0..) |want, i| if (readLe(vocab_sizes, i) != want) return error.MetadataMismatch;
    for (hash.multipliers, 0..) |want, i| if (readLe(multipliers, i) != want) return error.MetadataMismatch;
}

fn readLe(bytes: []const u8, i: usize) u64 {
    return std.mem.readInt(u64, bytes[8 * i ..][0..8], .little);
}

fn declares(m: std.json.ObjectMap, key: []const u8, want: []const u8) bool {
    const value = m.get(key) orelse return false;
    return value == .string and std.mem.eql(u8, value.string, want);
}

fn namedTensor(buffer: []u8, header: std.json.ObjectMap, prefix: []const u8, suffix: []const u8, dtype: []const u8, shape: []const usize, comptime rows: bool) Error!Tensor {
    const full = std.fmt.bufPrint(buffer, "{s}{s}", .{ prefix, suffix }) catch return error.BadTable;
    return parseTensor(header, full, dtype, shape, rows);
}

/// One tensor's descriptor: dtype, shape and bytes agree; `rows` makes dim 0's disagreement the row count.
fn parseTensor(header: std.json.ObjectMap, name: []const u8, dtype: []const u8, shape: []const usize, comptime rows: bool) Error!Tensor {
    const entry = header.get(name) orelse return error.MissingTensor;
    if (entry != .object) return error.BadTable;
    const dt = entry.object.get("dtype") orelse return error.BadTable;
    if (dt != .string or !std.mem.eql(u8, dt.string, dtype)) return error.BadTable;
    const offsets = entry.object.get("data_offsets") orelse return error.BadTable;
    if (offsets != .array or offsets.array.items.len != 2) return error.BadTable;
    const begin = offsets.array.items[0];
    const last = offsets.array.items[1];
    if (begin != .integer or last != .integer or begin.integer < 0 or last.integer < 0) return error.BadTable;
    const lo: u64 = @intCast(begin.integer);
    const hi: u64 = @intCast(last.integer);
    if (hi <= lo) return error.BadTable;
    const dims = entry.object.get("shape") orelse return error.BadTable;
    if (dims != .array or dims.array.items.len != shape.len) return error.BadTable;
    var count: u64 = 1;
    for (dims.array.items, shape, 0..) |dim, want, at| {
        if (dim != .integer or dim.integer < 0) return error.BadTable;
        const dim_value: u64 = @intCast(dim.integer);
        if (dim_value != @as(u64, @intCast(want)))
            return if (rows and at == 0) error.RowCountMismatch else error.BadTable;
        count = std.math.mul(u64, count, dim_value) catch return error.BadTable;
    }
    const items = std.math.mul(u64, count, dtypeBytes(dtype) orelse return error.BadTable) catch return error.BadTable;
    if (items != hi - lo) return error.BadTable;
    return .{ .lo = lo, .bytes = hi - lo };
}

fn dtypeBytes(dtype: []const u8) ?u64 {
    const table = [_]struct { name: []const u8, bytes: u64 }{
        .{ .name = "F16", .bytes = 2 },
        .{ .name = "I64", .bytes = 8 },
        .{ .name = "I16", .bytes = 2 },
    };
    for (table) |entry| if (std.mem.eql(u8, entry.name, dtype)) return entry.bytes;
    return null;
}

var no_ctx: u8 = 0; // a stable, never-dereferenced context for the system reader

/// An Engram layer's sidecar path beside its checkpoint: `engram.layers.{layer_index}.safetensors`.
pub fn sidecarPath(a: std.mem.Allocator, dir: []const u8, layer_index: usize) ![:0]const u8 {
    return std.fmt.allocPrintSentinel(a, "{s}/engram.layers.{d}.safetensors", .{ dir, layer_index }, 0);
}

/// `Table.openDirect`, for callers that hold the module rather than the type.
pub fn openDirect(a: std.mem.Allocator, path: [:0]const u8, prefix: []const u8, layer_number: u32, map: engram.TokenMap, hash: engram.Layer, expected_rows: usize) Error!Table {
    return Table.openDirect(a, path, prefix, layer_number, map, hash, expected_rows);
}

/// Open a sidecar and validate its metadata; rows stay unread and O_DIRECT stays off.
pub fn openMetadata(a: std.mem.Allocator, path: [:0]const u8, prefix: []const u8, layer_number: u32, map: engram.TokenMap, hash: engram.Layer, expected_rows: usize) Error!Metadata {
    return Platform.openMetadata(a, path, prefix, layer_number, map, hash, expected_rows);
}

/// One exact-position, exact-length read of `buf` from `off`; a metadata read never widens to a block.
fn readExact(r: Reader, buf: []u8, off: u64) Error!void {
    if (off > r.size or buf.len > r.size - off) return error.ShortRow;
    var done: usize = 0;
    while (done < buf.len) {
        const rc = r.read(r.ctx, r.fd, buf.ptr + done, buf.len - done, @intCast(off + done));
        if (rc > std.math.maxInt(isize)) { // a negative errno, never a byte count
            if (rc != eintr) return error.ReadFailed;
            continue;
        }
        if (rc == 0) return error.ShortRow;
        const next = done + rc;
        if (next <= done) return error.ShortRow;
        done = next;
    }
}

/// One small tensor's exact payload at `base + t.lo`, bounded by the file size.
fn readTensor(a: std.mem.Allocator, r: Reader, base: u64, t: Tensor) Error![]u8 {
    if (t.bytes > std.math.maxInt(usize)) return error.BadTable;
    const begin = std.math.add(u64, base, t.lo) catch return error.BadTable;
    const out = try a.alloc(u8, @intCast(t.bytes));
    errdefer a.free(out);
    try readExact(r, out, begin);
    return out;
}

/// Read the header and the four exact small tensors: metadata first, so a foreign target never reaches a payload.
pub fn readMetadata(a: std.mem.Allocator, r: Reader, prefix: []const u8, layer_number: u32, expected_rows: usize, map: engram.TokenMap, hash: engram.Layer) Error!Metadata {
    if (expected_rows == 0 or expected_rows > std.math.maxInt(u32)) return error.BadTable;
    if (r.size < 8 or r.size > 0x7fff_ffff_ffff_ffff) return error.BadTable;
    var len_buf: [8]u8 = undefined;
    try readExact(r, &len_buf, 0);
    const header_len = std.mem.readInt(u64, len_buf[0..8], .little);
    if (header_len == 0 or header_len > max_header_bytes or header_len > r.size - 8) return error.BadTable;
    const header_end = std.math.add(u64, 8, header_len) catch return error.BadTable;
    const header_buf = try a.alloc(u8, @intCast(header_len));
    defer a.free(header_buf);
    try readExact(r, header_buf, 8);
    const parsed = std.json.parseFromSlice(std.json.Value, a, header_buf, .{}) catch return error.BadTable;
    defer parsed.deinit();
    const layout = try checkHeader(parsed.value, prefix, layer_number, expected_rows);
    const bias_raw = try readTensor(a, r, header_end, layout.head_bias);
    defer a.free(bias_raw);
    const offsets_raw = try readTensor(a, r, header_end, layout.head_offsets);
    defer a.free(offsets_raw);
    const vocab_raw = try readTensor(a, r, header_end, layout.head_vocab_sizes);
    defer a.free(vocab_raw);
    const multipliers_raw = try readTensor(a, r, header_end, layout.layer_multipliers);
    defer a.free(multipliers_raw);
    try checkSmall(offsets_raw, vocab_raw, multipliers_raw, hash);
    const data_start = std.math.add(u64, header_end, layout.trellis.lo) catch return error.BadTable;
    const payload_end = std.math.add(u64, data_start, layout.trellis.bytes) catch return error.BadTable;
    if (payload_end > r.size) return error.ShortRow;
    var meta: Metadata = .{ .fd = r.fd, .size = r.size, .data_start = data_start, .count = @intCast(expected_rows), .head_bias = undefined, .map = map, .hash = hash };
    for (&meta.head_bias, 0..) |*head, h| for (head, 0..) |*bias, i| {
        bias.* = @bitCast(std.mem.readInt(u16, bias_raw[2 * (h * width + i) ..][0..2], .little));
    };
    return meta;
}

/// The platform half: Linux owns every syscall, and no other host's build ever analyzes them.
const Platform = if (enabled) Linux else Unsupported;

const Linux = struct {
    fn pread(_: *anyopaque, fd: linux.fd_t, buf: [*]u8, len: usize, off: i64) usize {
        return linux.pread(fd, buf, len, off);
    }

    fn close(fd: linux.fd_t) void {
        _ = linux.close(fd);
    }

    /// Turn on O_DIRECT once metadata is valid; this same descriptor then serves the aligned row extents.
    fn enableDirect(fd: linux.fd_t) Error!void {
        const flags = linux.fcntl(fd, linux.F.GETFL, 0);
        if (linux.errno(flags) != .SUCCESS) return error.DirectFailed;
        const direct: usize = @as(u32, @bitCast(linux.O{ .DIRECT = true }));
        const rc = linux.fcntl(fd, linux.F.SETFL, flags | direct);
        if (linux.errno(rc) != .SUCCESS) return error.DirectFailed;
    }

    /// Buffered read-only open; exact metadata reads run before O_DIRECT is enabled, and never touch a row.
    fn openMetadata(a: std.mem.Allocator, path: [:0]const u8, prefix: []const u8, layer_number: u32, map: engram.TokenMap, hash: engram.Layer, expected_rows: usize) Error!Metadata {
        const rc = linux.openat(linux.AT.FDCWD, path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(rc);
        errdefer close(fd);
        var st: linux.Statx = undefined;
        if (linux.errno(linux.statx(fd, "", linux.AT.EMPTY_PATH, .{ .SIZE = true }, &st)) != .SUCCESS) return error.StatFailed;
        return readMetadata(a, .{ .fd = fd, .size = st.size, .ctx = &no_ctx, .read = pread }, prefix, layer_number, expected_rows, map, hash);
    }
};

const Unsupported = struct {
    fn pread(_: *anyopaque, _: linux.fd_t, _: [*]u8, _: usize, _: i64) usize {
        return @bitCast(-@as(isize, 38)); // ENOSYS: O_DIRECT positioned reads are a Linux capability here
    }

    fn close(_: linux.fd_t) void {}

    fn enableDirect(_: linux.fd_t) Error!void {
        return error.OpenFailed;
    }

    fn openMetadata(_: std.mem.Allocator, _: [:0]const u8, _: []const u8, _: u32, _: engram.TokenMap, _: engram.Layer, _: usize) Error!Metadata {
        return error.OpenFailed;
    }
};
