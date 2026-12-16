//! Layer 2's n-gram table: the hash of each token's row ids, and the mapped table a pass gathers its rows from.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const embed = @import("cuda_embed.zig");
const hc = @import("cuda_hc.zig");
const ple_pool = @import("cuda_ple_pool.zig");
const ple_reader = @import("cuda_ple_reader.zig");
const ple_fp8 = @import("cuda_ple_fp8.zig");
const ple_odirect = @import("ple_odirect.zig");

const golden: u64 = 0x9E3779B97F4A7C15;
const mix1: u64 = 0xBF58476D1CE4E5B9;
const mix2: u64 = 0x94D049BB133111EB;
const prime_step: u64 = 10007;
pub const max_n: usize = 8;
pub const max_heads: usize = 64;
const max_shards: usize = 128;
pub const layer: usize = 1;

const Tensor = core.safetensors.Tensor;

pub const Hash = struct {
    n: usize,
    per: usize,
    heads: usize,
    eos: i64,
    dh: usize,
    shards: usize,
    sizes: [max_heads]i64 = undefined,
    offsets: [max_heads]i64 = undefined,
    mult: [max_n]i64 = undefined,
    starts: [max_shards + 1]i64 = undefined,

    pub fn init(args: struct {
        vocab: u64,
        ngram: usize,
        per: usize,
        base: u64,
        divisor: u64,
        shards: usize,
        seed: u64,
        eos: i64,
        ple_dim: usize,
        ple_index: usize,
    }) !Hash {
        if (args.ngram < 2 or args.ngram > max_n or args.per == 0 or args.shards == 0 or args.shards > max_shards) return error.UnexpectedTensor;
        if (args.base < 2 or args.divisor == 0) return error.UnexpectedTensor;
        const heads = (args.ngram - 1) * args.per;
        if (heads > max_heads or args.ple_dim == 0 or args.ple_dim % heads != 0) return error.UnexpectedTensor;
        var h = Hash{ .n = args.ngram, .per = args.per, .heads = heads, .eos = args.eos, .dh = args.ple_dim / heads, .shards = args.shards };
        var total: i64 = 0;
        for (0..heads) |head| {
            const size: i64 = @intCast(nthPrimeAfter(args.base - 1, args.ple_index * heads + head + 1));
            h.sizes[head] = size;
            h.offsets[head] = total;
            total += size;
        }
        const divisor: i64 = @intCast(args.divisor);
        const shard_n: i64 = @intCast(args.shards);
        const padded = divCeil(total, divisor) * divisor;
        const base: i64 = @divFloor(padded, shard_n);
        const extra: usize = @intCast(@mod(padded, shard_n));
        var acc: i64 = 0;
        for (0..args.shards) |i| {
            h.starts[i] = acc;
            acc += base + @as(i64, @intFromBool(i < extra));
        }
        h.starts[args.shards] = acc;
        const half: u64 = @max(1, (((1 << 63) - 1) / @max(args.vocab, 1)) / 2);
        const seed = args.seed +% prime_step *% @as(u64, @intCast(args.ple_index));
        for (0..args.ngram) |i| {
            const mixed = splitmix64(seed +% golden *% @as(u64, @intCast(i + 1)));
            h.mult[i] = @intCast(2 * (mixed % half) + 1);
        }
        return h;
    }

    pub fn locate(h: Hash, row: i64) !struct { shard: usize, local: usize } {
        if (row < 0 or row >= h.starts[h.shards]) return error.UnexpectedTensor;
        var lo: usize = 0;
        var hi = h.shards;
        while (lo + 1 < hi) {
            const mid = (lo + hi) / 2;
            if (h.starts[mid] <= row) lo = mid else hi = mid;
        }
        return .{ .shard = lo, .local = @intCast(row - h.starts[lo]) };
    }
};

fn splitmix64(value: u64) u64 {
    var v = value +% golden;
    v = (v ^ (v >> 30)) *% mix1;
    v = (v ^ (v >> 27)) *% mix2;
    return v ^ (v >> 31);
}

fn isPrime(value: u64) bool {
    if (value < 2) return false;
    if (value % 2 == 0) return value == 2;
    var d: u64 = 3;
    while (d <= value / d) : (d += 2) if (value % d == 0) return false;
    return true;
}

fn nthPrimeAfter(start: u64, count: usize) u64 {
    var prime = start;
    for (0..count) |_| {
        prime += 1;
        while (!isPrime(prime)) prime += 1;
    }
    return prime;
}

fn divCeil(a: i64, b: i64) i64 {
    return @divFloor(a + b - 1, b);
}

/// Row ids of one new token after `history` (n - 1 ids). A fresh decode window is n - 1 copies of eos.
pub fn lastIds(h: Hash, history: []const i64, token: i64, out: []i64) !void {
    if (history.len != h.n - 1 or out.len != h.heads) return error.UnexpectedTensor;
    var seq: [max_n]i64 = undefined;
    for (history, 0..) |v, i| seq[i] = v;
    seq[history.len] = token;
    const width = h.n;
    var eos_at: [max_n]i64 = undefined;
    for (0..width) |i| eos_at[i] = if (seq[i] == h.eos) @intCast(i) else -1;
    var acc: [max_n]i64 = undefined;
    acc[0] = eos_at[0];
    for (1..width) |i| acc[i] = @max(acc[i - 1], eos_at[i]);
    var before: [max_n]i64 = undefined;
    before[0] = -1;
    for (1..width) |i| before[i] = acc[i - 1];
    var shifted: [max_n]i64 = undefined;
    const pos: i64 = @intCast(width - 1);
    const in_segment = pos - (before[width - 1] + 1);
    for (0..h.n) |shift| {
        const source = pos - @as(i64, @intCast(shift));
        const taken = seq[@intCast(@max(source, 0))];
        const keep = in_segment >= @as(i64, @intCast(shift)) and source >= 0;
        shifted[shift] = if (keep) taken else h.eos;
    }
    var at: usize = 0;
    var ngram: usize = 2;
    while (ngram <= h.n) : (ngram += 1) {
        var mixed = shifted[0] *% h.mult[0];
        for (1..ngram) |p| mixed = mixed ^ (shifted[p] *% h.mult[p]);
        for (0..h.per) |_| {
            out[at] = @mod(mixed, h.sizes[at]) + h.offsets[at];
            at += 1;
        }
    }
}

pub const toBf16 = core.bf16_round.bits;

pub fn sumGroups(row: []const u16, out: []f32) void {
    const groups = row.len / 32;
    for (0..groups) |g| {
        var buf: [32]f32 = undefined;
        for (0..32) |i| buf[i] = @bitCast(@as(u32, row[g * 32 + i]) << 16);
        var n: usize = 32;
        while (n > 1) {
            n /= 2;
            for (0..n) |i| buf[i] = buf[2 * i] + buf[2 * i + 1];
        }
        out[g] = buf[0];
    }
}

/// One mapped shard (core.safetensors.File) with a typed lookup.
pub const Open = struct {
    file: core.safetensors.File,
    io: std.Io,

    pub fn load(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !Open {
        return .{ .file = try core.safetensors.File.open(gpa, io, path), .io = io };
    }

    pub fn close(self: *Open, gpa: std.mem.Allocator) void {
        _ = gpa;
        self.file.close(self.io);
    }

    pub fn tensor(self: *const Open, name: []const u8, dtype: core.safetensors.DType) !Tensor {
        const t = self.file.get(name) orelse return error.MissingTensor;
        if (t.dtype != dtype) return error.UnexpectedTensor;
        return t;
    }
};

pub fn readI64(t: Tensor, out: []i64) !void {
    if (t.dtype != .i64 or t.rank != 1 or t.dim(0) != out.len or t.bytes.len != out.len * 8) return error.UnexpectedTensor;
    for (out, 0..) |*o, i| o.* = std.mem.readInt(i64, t.bytes[8 * i ..][0..8], .little);
}

pub fn weightName(buf: []u8, shard: usize, nested: bool) ![]const u8 {
    return if (nested)
        std.fmt.bufPrint(buf, "language_model.model.layers.{d}.ple.ple_embedding.ngram_embedding.shards.{d}.weight", .{ layer, shard })
    else
        std.fmt.bufPrint(buf, "language_model.model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer, shard });
}

pub fn partName(buf: []u8, shard: usize, nested: bool, part: []const u8) ![]const u8 {
    return partNameFor(buf, shard, nested, part, false);
}

pub fn partNameFor(buf: []u8, shard: usize, nested: bool, part: []const u8, modelopt: bool) ![]const u8 {
    const prefix = if (modelopt) "model.language_model" else "language_model.model";
    return if (nested)
        std.fmt.bufPrint(buf, "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shards.{d}.{s}", .{ prefix, layer, shard, part })
    else
        std.fmt.bufPrint(buf, "{s}.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.{s}", .{ prefix, layer, shard, part });
}

pub fn findOpen(opened: []Open, path: []const u8) ?*Open {
    for (opened) |*o| if (std.mem.eql(u8, o.file.path, path)) return o;
    return null;
}

pub fn copyRow(file: *const Open, shard: usize, nested: bool, local: usize, dh: usize, words: []u8, scales: []u8, biases: []u8) !void {
    var name: [180]u8 = undefined;
    const w = try file.tensor(try partName(&name, shard, nested, "weight"), .u32);
    const s = try file.tensor(try partName(&name, shard, nested, "scales"), .bf16);
    const b = try file.tensor(try partName(&name, shard, nested, "biases"), .bf16);
    const words_w = dh / 8;
    const groups = dh / 32;
    if (w.dim(1) != words_w or s.dim(1) != groups or b.dim(1) != groups or local >= w.dim(0)) return error.UnexpectedTensor;
    const wb = words_w * 4;
    const gb = groups * 2;
    @memcpy(words, w.bytes[local * wb ..][0..wb]);
    @memcpy(scales, s.bytes[local * gb ..][0..gb]);
    @memcpy(biases, b.bytes[local * gb ..][0..gb]);
}

pub fn tableScale(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, wm: std.json.ObjectMap) !f32 {
    return readScale(gpa, io, dir, wm, "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", false);
}

fn readScale(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, wm: std.json.ObjectMap, name: []const u8, required: bool) !f32 {
    const file = wm.get(name) orelse return if (required) error.MissingTensor else 1;
    const path = try std.fs.path.join(gpa, &.{ dir, file.string });
    defer gpa.free(path);
    var opened = try Open.load(gpa, io, path);
    defer opened.close(gpa);
    const t = opened.file.get(name) orelse return error.MissingTensor;
    if (t.numel() != 1) return error.UnexpectedTensor;
    return switch (t.dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little)),
        .f64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, t.bytes[0..8], .little)))),
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[0..2], .little)) << 16),
        else => error.UnexpectedTensor,
    };
}

fn jsonU64(v: std.json.Value) !u64 {
    if (v != .integer or v.integer < 0) return error.UnexpectedTensor;
    return @intCast(v.integer);
}

fn optU64(o: std.json.ObjectMap, name: []const u8, default: u64) !u64 {
    const v = o.get(name) orelse return default;
    if (v == .null) return default;
    return jsonU64(v);
}

const NgramSpec = struct {
    vocab: u64,
    ngram: usize,
    per: usize,
    base: u64,
    divisor: u64,
    shards: usize,
    seed: u64,
    eos: i64,
    ple_dim: usize,
    ple_index: usize,
};

/// `ple_layer_ids` value 2 is decoder layer 1. The eos id is the text config's, which the hash mixes in.
pub fn readSpec(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !NgramSpec {
    const path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
    defer gpa.free(path);
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 24));
    defer gpa.free(bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const text = if (root.get("text_config")) |v| if (v == .object and v.object.count() > 0) v.object else root else root;
    const layers = try jsonU64(text.get("num_hidden_layers") orelse return error.MissingTensor);
    if (layers <= layer) return error.UnexpectedTensor;
    const hidden = try jsonU64(text.get("hidden_size") orelse return error.MissingTensor);
    const ids = text.get("ple_layer_ids") orelse return error.MissingTensor;
    if (ids != .array) return error.UnexpectedTensor;
    var seen: [512]bool = @splat(false);
    var ple_index: usize = 0;
    var found = false;
    for (ids.array.items) |item| {
        const id = try jsonU64(item);
        if (id == 0 or id > layers or id > seen.len) return error.UnexpectedTensor;
        if (id == layer + 1) found = true;
        if (!seen[id - 1] and id - 1 < layer) ple_index += 1;
        seen[id - 1] = true;
    }
    if (!found) return error.UnexpectedTensor;
    const eos: i64 = if (text.get("eos_token_id")) |v| blk: {
        if (v == .null) break :blk 0;
        if (v == .array) {
            if (v.array.items.len == 0) return error.UnexpectedTensor;
            break :blk @intCast(try jsonU64(v.array.items[0]));
        }
        break :blk @intCast(try jsonU64(v));
    } else 0;
    return .{
        .vocab = try jsonU64(text.get("vocab_size") orelse return error.MissingTensor),
        .ngram = @intCast(try optU64(text, "ngram_size", 3)),
        .per = @intCast(try optU64(text, "heads_per_ngram", 8)),
        .base = try optU64(text, "ngram_vocab_size_base", 20_000_000),
        .divisor = try optU64(text, "make_ngram_vocab_size_divisible_by", 128),
        .shards = @intCast(try optU64(text, "split_ngram_parts", 128)),
        .seed = try optU64(text, "seed", 1234),
        .eos = eos,
        .ple_dim = @intCast(try optU64(text, "ple_embed_dim", hidden)),
        .ple_index = ple_index,
    };
}

/// The text config's eos id, which a fresh n-gram window repeats.
pub fn eosOf(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8) !i64 {
    const cfg = try readSpec(gpa, io, model_dir);
    return cfg.eos;
}

/// A table's row format: MLX affine words, NVFP4 codes with E4M3 group scales, FP8 rows, 4-bit Gaussian Lloyd-Max, or EXL3 K=4 mul1 trellis.
pub const Format = enum { mlx, nvfp4, fp8, ple4_lloyd, ple4_exl3_mul1 };

pub const ple4_env = "TF_THOR_PLE4_FILE";
pub const ple4_env_alt = "TF_THOR_PLE_4BIT_PATH";
pub const ple4_magic = "Q4PL4BIT".*;
pub const ple4_version: u32 = 1;

/// Exact 128-byte binary header of `q4_ple_4bit_tp1.bin` (`aldrise-qwen4-spark/src/include/q4_ple_4bit_format.h`).
pub const Q4Ple4BitHdr = extern struct {
    magic: [8]u8,
    version: u32,
    has_row_scales: u32,
    n_rows: u64,
    dim: u32,
    packed_row_bytes: u32,
    lut: [16]f32,
    row_scale_mult: f32,
    flags: u32,
    scales_offset: u64,
    reserved: [2]u64,

    comptime {
        std.debug.assert(@sizeOf(Q4Ple4BitHdr) == 128);
    }

    pub fn parse(bytes: []const u8, file_size: u64) !Q4Ple4BitHdr {
        if (bytes.len < @sizeOf(Q4Ple4BitHdr) or file_size < @sizeOf(Q4Ple4BitHdr)) return error.BadPle4Header;
        var hdr: Q4Ple4BitHdr = undefined;
        @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(Q4Ple4BitHdr)]);
        if (!std.mem.eql(u8, &hdr.magic, &ple4_magic)) return error.BadPle4Header;
        if (hdr.version != ple4_version) return error.BadPle4Header;
        if (hdr.has_row_scales > 1) return error.BadPle4Header;
        if (hdr.n_rows == 0 or hdr.dim == 0 or (hdr.dim & 1) != 0) return error.BadPle4Header;
        if (hdr.packed_row_bytes != hdr.dim / 2) return error.BadPle4Header;
        if ((hdr.flags & 1) != 0) return error.BadPle4Header;
        if (!std.math.isFinite(hdr.row_scale_mult)) return error.BadPle4Header;
        for (hdr.lut) |v| if (!std.math.isFinite(v)) return error.BadPle4Header;
        const codes_bytes = std.math.mul(u64, hdr.n_rows, hdr.packed_row_bytes) catch return error.BadPle4Header;
        const scales_bytes: u64 = if (hdr.has_row_scales != 0) hdr.n_rows else 0;
        const header_plus_codes = std.math.add(u64, @sizeOf(Q4Ple4BitHdr), codes_bytes) catch return error.BadPle4Header;
        const expected_total = std.math.add(u64, header_plus_codes, scales_bytes) catch return error.BadPle4Header;
        if (file_size != expected_total) return error.BadPle4Header;
        if (hdr.has_row_scales != 0) {
            if (hdr.scales_offset != header_plus_codes) return error.BadPle4Header;
        }
        return hdr;
    }

    pub fn codesBytes(self: Q4Ple4BitHdr) usize {
        return @intCast(self.n_rows * self.packed_row_bytes);
    }

    pub fn rowScalesBytes(self: Q4Ple4BitHdr) usize {
        return if (self.has_row_scales != 0) @intCast(self.n_rows) else 0;
    }
};

/// GPU-resident 4-bit Lloyd-Max PLE state + `thor_ple4.fatbin` kernels (100% CUDA-graph capturable).
pub const Ple4Gpu = struct {
    mod: cuda.Module,
    gather_tokens: cuda.Function,
    gather_rows: cuda.Function,
    gather_lanes: cuda.Function,
    codes: cuda.DeviceBuffer,
    row_scales: ?cuda.DeviceBuffer = null,
    lut16: cuda.DeviceBuffer,
    mult: cuda.DeviceBuffer,
    sizes: cuda.DeviceBuffer,
    offsets: cuda.DeviceBuffer,
    total_rows: i64,
    row_scale_mult: f32,
    eos_id: i64,

    const upload_chunk_bytes: usize = 64 * 1024 * 1024;

    fn uploadChunked(d: *const cuda.Driver, bytes: []const u8) !cuda.DeviceBuffer {
        var buf = try cuda.DeviceBuffer.alloc(d, bytes.len);
        errdefer buf.free();
        var off: usize = 0;
        while (off < bytes.len) {
            const take = @min(upload_chunk_bytes, bytes.len - off);
            try buf.upload(off, bytes[off..][0..take]);
            off += take;
        }
        return buf;
    }

    pub fn init(d: *const cuda.Driver, store: *const Ple4Store, hash: Hash) !Ple4Gpu {
        if (hash.n != 3 or hash.heads != 16 or hash.dh != 128) return error.UnexpectedTensor;
        var mod = try cuda.Module.loadExternal(d, "thor_ple4", null);
        errdefer mod.unload();
        const gather_tokens = try mod.function("tf_thor_ple4_gather_tokens");
        const gather_rows = try mod.function("tf_thor_ple4_gather_rows");
        const gather_lanes = try mod.function("tf_thor_ple4_gather_lanes");

        var codes = try uploadChunked(d, store.codesSlice());
        errdefer codes.free();
        var row_scales: ?cuda.DeviceBuffer = if (store.rowScalesSlice()) |rs| try uploadChunked(d, rs) else null;
        errdefer if (row_scales) |*b| b.free();
        var lut16 = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(&store.hdr.lut));
        errdefer lut16.free();
        var mult = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(hash.mult[0..3]));
        errdefer mult.free();
        var sizes = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(hash.sizes[0..16]));
        errdefer sizes.free();
        var offsets = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(hash.offsets[0..16]));
        errdefer offsets.free();

        // Release OS page-cache copy on Linux UMA after GPU upload so total unified RAM stays ~9.69 GiB.
        if (@import("builtin").os.tag == .linux) {
            if (store.map.section != null) {
                _ = std.os.linux.madvise(store.map.memory.ptr, store.map.memory.len, std.os.linux.MADV.DONTNEED);
            }
        }
        return .{
            .mod = mod,
            .gather_tokens = gather_tokens,
            .gather_rows = gather_rows,
            .gather_lanes = gather_lanes,
            .codes = codes,
            .row_scales = row_scales,
            .lut16 = lut16,
            .mult = mult,
            .sizes = sizes,
            .offsets = offsets,
            .total_rows = @intCast(store.hdr.n_rows),
            .row_scale_mult = store.hdr.row_scale_mult,
            .eos_id = hash.eos,
        };
    }

    pub fn deinit(self: *Ple4Gpu) void {
        self.offsets.free();
        self.sizes.free();
        self.mult.free();
        self.lut16.free();
        if (self.row_scales) |*b| b.free();
        self.codes.free();
        self.mod.unload();
        self.* = undefined;
    }

    /// On-stream single-sequence GPU PLE4 gather (100% CUDA-graph capturable, <0.05 ms decode / <2 ms 32K prefill).
    pub fn gatherTokens(
        self: *const Ple4Gpu,
        stream: cuda.Stream,
        d_tok_ids: u64,
        d_prev_toks: u64,
        prev2: i32,
        prev1: i32,
        d_ple_emb: u64,
        d_ple_xs: u64,
        m: usize,
    ) !void {
        if (m == 0) return;
        const rs_ptr: u64 = if (self.row_scales) |b| b.ptr else 0;
        var a: cuda.Args = .{};
        a.add(d_tok_ids);
        a.add(d_prev_toks);
        a.add(prev2);
        a.add(prev1);
        a.add(self.eos_id);
        a.add(self.mult.ptr);
        a.add(self.sizes.ptr);
        a.add(self.offsets.ptr);
        a.add(self.total_rows);
        a.add(self.codes.ptr);
        a.add(rs_ptr);
        a.add(self.lut16.ptr);
        a.add(self.row_scale_mult);
        a.add(d_ple_emb);
        a.add(d_ple_xs);
        a.add(@as(i32, @intCast(m)));
        try cuda.launch.launch(self.gather_tokens, .{ .grid = .{ .x = @intCast(m), .y = 16, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// On-stream GPU PLE4 gather from precomputed device row IDs `[m * 16]`.
    pub fn gatherRows(self: *const Ple4Gpu, stream: cuda.Stream, d_row_ids: u64, d_ple_emb: u64, d_ple_xs: u64, m: usize) !void {
        if (m == 0) return;
        const rs_ptr: u64 = if (self.row_scales) |b| b.ptr else 0;
        var a: cuda.Args = .{};
        a.add(d_row_ids);
        a.add(self.total_rows);
        a.add(self.codes.ptr);
        a.add(rs_ptr);
        a.add(self.lut16.ptr);
        a.add(self.row_scale_mult);
        a.add(d_ple_emb);
        a.add(d_ple_xs);
        a.add(@as(i32, @intCast(m)));
        try cuda.launch.launch(self.gather_rows, .{ .grid = .{ .x = @intCast(m), .y = 16, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    /// On-stream multi-lane GPU PLE4 gather (100% CUDA-graph capturable).
    pub fn gatherLanes(
        self: *const Ple4Gpu,
        stream: cuda.Stream,
        d_tok_ids: u64,
        d_lane_of_row: u64,
        d_row_in_lane: u64,
        d_lane_prev: u64,
        d_ple_emb: u64,
        d_ple_xs: u64,
        m: usize,
    ) !void {
        if (m == 0) return;
        const rs_ptr: u64 = if (self.row_scales) |b| b.ptr else 0;
        var a: cuda.Args = .{};
        a.add(d_tok_ids);
        a.add(d_lane_of_row);
        a.add(d_row_in_lane);
        a.add(d_lane_prev);
        a.add(self.eos_id);
        a.add(self.mult.ptr);
        a.add(self.sizes.ptr);
        a.add(self.offsets.ptr);
        a.add(self.total_rows);
        a.add(self.codes.ptr);
        a.add(rs_ptr);
        a.add(self.lut16.ptr);
        a.add(self.row_scale_mult);
        a.add(d_ple_emb);
        a.add(d_ple_xs);
        a.add(@as(i32, @intCast(m)));
        try cuda.launch.launch(self.gather_lanes, .{ .grid = .{ .x = @intCast(m), .y = 16, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }
};

/// Mapped 4-bit Gaussian Lloyd-Max PLE store (`q4_ple_4bit_tp1.bin`) with fast RAM CPU decode + optional GPU attachment.
pub const Ple4Store = struct {
    io: std.Io,
    file: std.Io.File,
    map: std.Io.File.MemoryMap,
    hdr: Q4Ple4BitHdr,
    lut_bf16: [16]u16,
    fp8_scale_lut: [256]f32,
    gpu: ?Ple4Gpu = null,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8) !*Ple4Store {
        var file = try std.Io.Dir.cwd().openFile(io, path, .{});
        errdefer file.close(io);
        const file_len_u64 = try file.length(io);
        const len = std.math.cast(usize, file_len_u64) orelse return error.BadPle4Header;
        if (len < @sizeOf(Q4Ple4BitHdr)) return error.BadPle4Header;
        var map = try std.Io.File.MemoryMap.create(io, file, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
        errdefer map.destroy(io);
        const hdr = try Q4Ple4BitHdr.parse(map.memory, file_len_u64);
        const self = try gpa.create(Ple4Store);
        var lut_bf16: [16]u16 = undefined;
        for (hdr.lut, 0..) |v, i| lut_bf16[i] = toBf16(v);
        var fp8_scale_lut: [256]f32 = undefined;
        for (0..256) |i| {
            const sc: f32 = @floatCast(core.quant.fp8.e4m3(@intCast(i)));
            fp8_scale_lut[i] = sc * hdr.row_scale_mult;
        }
        if (@import("builtin").os.tag != .windows) {
            std.posix.madvise(map.memory.ptr, map.memory.len, std.posix.MADV.RANDOM) catch {};
        }
        self.* = .{
            .io = io,
            .file = file,
            .map = map,
            .hdr = hdr,
            .lut_bf16 = lut_bf16,
            .fp8_scale_lut = fp8_scale_lut,
        };
        return self;
    }

    pub fn destroy(self: *Ple4Store, gpa: std.mem.Allocator) void {
        if (self.gpu) |*g| g.deinit();
        self.map.destroy(self.io);
        self.file.close(self.io);
        gpa.destroy(self);
    }

    pub fn codesSlice(self: *const Ple4Store) []const u8 {
        return self.map.memory[@sizeOf(Q4Ple4BitHdr)..][0..self.hdr.codesBytes()];
    }

    pub fn rowScalesSlice(self: *const Ple4Store) ?[]const u8 {
        if (self.hdr.has_row_scales == 0) return null;
        const off: usize = @intCast(self.hdr.scales_offset);
        return self.map.memory[off..][0..self.hdr.rowScalesBytes()];
    }

    pub fn decodeRow(self: *const Ple4Store, row: usize, out: []u16) !void {
        const dim: usize = self.hdr.dim;
        const packed_b: usize = self.hdr.packed_row_bytes;
        if (row >= self.hdr.n_rows or out.len != dim) return error.UnexpectedTensor;
        const codes = self.codesSlice()[row * packed_b ..][0..packed_b];
        if (self.hdr.has_row_scales == 0) {
            for (codes, 0..) |b, j| {
                out[2 * j] = self.lut_bf16[b & 0x0F];
                out[2 * j + 1] = self.lut_bf16[b >> 4];
            }
            return;
        }
        const rs_slice = self.rowScalesSlice().?;
        const sc = self.fp8_scale_lut[rs_slice[row]];
        for (codes, 0..) |b, j| {
            out[2 * j] = toBf16(self.hdr.lut[b & 0x0F] * sc);
            out[2 * j + 1] = toBf16(self.hdr.lut[b >> 4] * sc);
        }
    }

    pub fn attachGpu(self: *Ple4Store, d: *const cuda.Driver, hash: Hash) !void {
        if (self.gpu != null) return;
        self.gpu = try Ple4Gpu.init(d, self, hash);
        const total_gib = @as(f64, @floatFromInt(self.hdr.codesBytes() + self.hdr.rowScalesBytes())) / (1024.0 * 1024.0 * 1024.0);
        std.log.info("n-gram table: attached GPU-resident 4-bit PLE ({d} rows x {d}B, {d:.2} GiB, row_scales={d}, mult={d:.6})", .{
            self.hdr.n_rows, self.hdr.packed_row_bytes, total_gib, self.hdr.has_row_scales, self.hdr.row_scale_mult,
        });
    }
};

pub const exl3_row_words: usize = 33;
pub const exl3_row_bytes: usize = exl3_row_words * 2; // 66 B/row (word 0 = FP16 scale, words 1..32 = 128 4-bit nibbles)

/// Decode one EXL3 K=4 mul1 n-gram trellis row (66 B) + FP16 head bias row (256 B) into 128 BF16 values.
/// Exact bit-for-bit match to `ngram_codec.py` and `tf_thor_ple4_exl3_gather_*`.
pub fn decodeExl3Row(row_bytes: []const u8, head_bias_bytes: []const u8, out: []u16) !void {
    if (row_bytes.len != exl3_row_bytes or head_bias_bytes.len != 128 * 2 or out.len != 128)
        return error.UnexpectedTensor;
    const scale_bits = std.mem.readInt(u16, row_bytes[0..2], .little);
    const scale: f32 = @floatCast(@as(f16, @bitCast(scale_bits)));
    var syms: [128]u8 = undefined;
    for (0..32) |w| {
        const word = std.mem.readInt(u16, row_bytes[2 + w * 2 ..][0..2], .little);
        syms[w * 4 + 0] = @intCast((word >> 0) & 0xF);
        syms[w * 4 + 1] = @intCast((word >> 4) & 0xF);
        syms[w * 4 + 2] = @intCast((word >> 8) & 0xF);
        syms[w * 4 + 3] = @intCast((word >> 12) & 0xF);
    }
    for (0..128) |d| {
        const s0: u16 = syms[d];
        const s1: u16 = syms[(d +% 127) & 127];
        const s2: u16 = syms[(d +% 126) & 127];
        const s3: u16 = syms[(d +% 125) & 127];
        const state: u16 = s0 | (s1 << 4) | (s2 << 8) | (s3 << 12);
        const cb: f32 = @floatCast(core.exl3_format.codebookValue(.mul1, state));
        const hb_bits = std.mem.readInt(u16, head_bias_bytes[d * 2 ..][0..2], .little);
        const bias: f32 = @floatCast(@as(f16, @bitCast(hb_bits)));
        out[d] = toBf16(cb * scale + bias);
    }
}

/// GPU-resident EXL3 K=4 mul1 n-gram trellis PLE4 state + `thor_ple4.fatbin` kernels (100% CUDA-graph capturable).
pub const Ple4Exl3Gpu = struct {
    mod: cuda.Module,
    gather_tokens: cuda.Function,
    gather_rows: cuda.Function,
    gather_lanes: cuda.Function,
    trellis: cuda.DeviceBuffer, // [total_rows, 33] u16 (~9.84 GiB contiguous)
    head_bias: cuda.DeviceBuffer, // [16, 128] u16 (FP16)
    mult: cuda.DeviceBuffer,
    sizes: cuda.DeviceBuffer,
    offsets: cuda.DeviceBuffer,
    total_rows: i64,
    eos_id: i64,

    const upload_chunk_bytes: usize = 64 * 1024 * 1024;

    pub fn init(d: *const cuda.Driver, store: *const Ple4Exl3Store, hash: Hash) !Ple4Exl3Gpu {
        if (hash.n != 3 or hash.heads != 16 or hash.dh != 128) return error.UnexpectedTensor;
        var mod = try cuda.Module.loadExternal(d, "thor_ple4", null);
        errdefer mod.unload();
        const gather_tokens = try mod.function("tf_thor_ple4_exl3_gather_tokens");
        const gather_rows = try mod.function("tf_thor_ple4_exl3_gather_rows");
        const gather_lanes = try mod.function("tf_thor_ple4_exl3_gather_lanes");

        const total_bytes = try std.math.mul(usize, @intCast(store.total_rows), exl3_row_bytes);
        var trellis = try cuda.DeviceBuffer.alloc(d, total_bytes);
        errdefer trellis.free();
        var dst_off: usize = 0;
        for (store.shards[0..store.n_shards]) |shard_bytes| {
            var src_off: usize = 0;
            while (src_off < shard_bytes.len) {
                const take = @min(upload_chunk_bytes, shard_bytes.len - src_off);
                try trellis.upload(dst_off, shard_bytes[src_off..][0..take]);
                src_off += take;
                dst_off += take;
            }
        }
        if (dst_off != total_bytes) return error.UnexpectedTensor;

        var head_bias = try cuda.DeviceBuffer.fromHost(d, store.head_bias);
        errdefer head_bias.free();
        var mult = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(hash.mult[0..3]));
        errdefer mult.free();
        var sizes = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(hash.sizes[0..16]));
        errdefer sizes.free();
        var offsets = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(hash.offsets[0..16]));
        errdefer offsets.free();

        // Release OS page-cache copy on Linux UMA after GPU upload so total unified RAM stays ~9.84 GiB.
        if (@import("builtin").os.tag == .linux) {
            if (store.file.file.map.section != null) {
                _ = std.os.linux.madvise(store.file.file.map.memory.ptr, store.file.file.map.memory.len, std.os.linux.MADV.DONTNEED);
            }
        }
        return .{
            .mod = mod,
            .gather_tokens = gather_tokens,
            .gather_rows = gather_rows,
            .gather_lanes = gather_lanes,
            .trellis = trellis,
            .head_bias = head_bias,
            .mult = mult,
            .sizes = sizes,
            .offsets = offsets,
            .total_rows = @intCast(store.total_rows),
            .eos_id = hash.eos,
        };
    }

    pub fn deinit(self: *Ple4Exl3Gpu) void {
        self.offsets.free();
        self.sizes.free();
        self.mult.free();
        self.head_bias.free();
        self.trellis.free();
        self.mod.unload();
        self.* = undefined;
    }

    pub fn gatherTokens(
        self: *const Ple4Exl3Gpu,
        stream: cuda.Stream,
        d_tok_ids: u64,
        d_prev_toks: u64,
        prev2: i32,
        prev1: i32,
        d_ple_emb: u64,
        d_ple_xs: u64,
        m: usize,
    ) !void {
        if (m == 0) return;
        var a: cuda.Args = .{};
        a.add(d_tok_ids);
        a.add(d_prev_toks);
        a.add(prev2);
        a.add(prev1);
        a.add(self.eos_id);
        a.add(self.mult.ptr);
        a.add(self.sizes.ptr);
        a.add(self.offsets.ptr);
        a.add(self.total_rows);
        a.add(self.trellis.ptr);
        a.add(self.head_bias.ptr);
        a.add(d_ple_emb);
        a.add(d_ple_xs);
        a.add(@as(i32, @intCast(m)));
        try cuda.launch.launch(self.gather_tokens, .{ .grid = .{ .x = @intCast(m), .y = 16, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn gatherRows(self: *const Ple4Exl3Gpu, stream: cuda.Stream, d_row_ids: u64, d_ple_emb: u64, d_ple_xs: u64, m: usize) !void {
        if (m == 0) return;
        var a: cuda.Args = .{};
        a.add(d_row_ids);
        a.add(self.total_rows);
        a.add(self.trellis.ptr);
        a.add(self.head_bias.ptr);
        a.add(d_ple_emb);
        a.add(d_ple_xs);
        a.add(@as(i32, @intCast(m)));
        try cuda.launch.launch(self.gather_rows, .{ .grid = .{ .x = @intCast(m), .y = 16, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn gatherLanes(
        self: *const Ple4Exl3Gpu,
        stream: cuda.Stream,
        d_tok_ids: u64,
        d_lane_of_row: u64,
        d_row_in_lane: u64,
        d_lane_prev: u64,
        d_ple_emb: u64,
        d_ple_xs: u64,
        m: usize,
    ) !void {
        if (m == 0) return;
        var a: cuda.Args = .{};
        a.add(d_tok_ids);
        a.add(d_lane_of_row);
        a.add(d_row_in_lane);
        a.add(d_lane_prev);
        a.add(self.eos_id);
        a.add(self.mult.ptr);
        a.add(self.sizes.ptr);
        a.add(self.offsets.ptr);
        a.add(self.total_rows);
        a.add(self.trellis.ptr);
        a.add(self.head_bias.ptr);
        a.add(d_ple_emb);
        a.add(d_ple_xs);
        a.add(@as(i32, @intCast(m)));
        try cuda.launch.launch(self.gather_lanes, .{ .grid = .{ .x = @intCast(m), .y = 16, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }
};

/// Mapped EXL3 `exl3_ngram_trellis` safetensors store (`ngram_embedding.safetensors`) with CPU fallback + GPU attach.
pub const Ple4Exl3Store = struct {
    file: Open,
    shards: [max_shards][]const u8 = undefined,
    n_shards: usize,
    head_bias: []const u8,
    total_rows: u64,
    heads: usize,
    gpu: ?Ple4Exl3Gpu = null,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, path: []const u8, hash: Hash) !*Ple4Exl3Store {
        if (hash.dh != 128 or hash.shards == 0 or hash.shards > max_shards) return error.UnexpectedTensor;
        var file = try Open.load(gpa, io, path);
        errdefer file.close(gpa);
        if (@import("builtin").os.tag != .windows) {
            std.posix.madvise(file.file.map.memory.ptr, file.file.map.memory.len, std.posix.MADV.RANDOM) catch {};
        }
        const prefixes = [_][]const u8{
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding",
        };
        var name_buf: [200]u8 = undefined;
        const base = for (prefixes) |cand| {
            const probe = try std.fmt.bufPrint(&name_buf, "{s}.shard_0.trellis", .{cand});
            if (file.file.get(probe) != null) break cand;
        } else return error.MissingTensor;

        const hb = try file.tensor(try std.fmt.bufPrint(&name_buf, "{s}.head_bias", .{base}), .f16);
        if (hb.rank != 2 or hb.dim(0) != hash.heads or hb.dim(1) != 128 or hb.bytes.len != hash.heads * 128 * 2)
            return error.UnexpectedTensor;

        // Validate optional hash metadata tensors if embedded in ngram_embedding.safetensors.
        if (file.file.get(try std.fmt.bufPrint(&name_buf, "{s}.head_offsets", .{base}))) |t| {
            var got: [max_heads]i64 = undefined;
            try readI64(t, got[0..hash.heads]);
            if (!std.mem.eql(i64, got[0..hash.heads], hash.offsets[0..hash.heads])) return error.UnexpectedTensor;
        }
        if (file.file.get(try std.fmt.bufPrint(&name_buf, "{s}.head_vocab_sizes", .{base}))) |t| {
            var got: [max_heads]i64 = undefined;
            try readI64(t, got[0..hash.heads]);
            if (!std.mem.eql(i64, got[0..hash.heads], hash.sizes[0..hash.heads])) return error.UnexpectedTensor;
        }
        if (file.file.get(try std.fmt.bufPrint(&name_buf, "{s}.layer_multipliers", .{base}))) |t| {
            var got: [max_n]i64 = undefined;
            try readI64(t, got[0..hash.n]);
            if (!std.mem.eql(i64, got[0..hash.n], hash.mult[0..hash.n])) return error.UnexpectedTensor;
        }

        const self = try gpa.create(Ple4Exl3Store);
        errdefer gpa.destroy(self);
        self.* = .{
            .file = file,
            .n_shards = hash.shards,
            .head_bias = hb.bytes,
            .total_rows = @intCast(hash.starts[hash.shards]),
            .heads = hash.heads,
        };
        for (0..hash.shards) |s| {
            const expected_rows: usize = @intCast(hash.starts[s + 1] - hash.starts[s]);
            const st_t = try self.file.tensor(try std.fmt.bufPrint(&name_buf, "{s}.shard_{d}.trellis", .{ base, s }), .i16);
            if (st_t.rank != 2 or st_t.dim(0) != expected_rows or st_t.dim(1) != exl3_row_words or st_t.bytes.len != expected_rows * exl3_row_bytes)
                return error.UnexpectedTensor;
            self.shards[s] = st_t.bytes;
        }
        return self;
    }

    pub fn destroy(self: *Ple4Exl3Store, gpa: std.mem.Allocator) void {
        if (self.gpu) |*g| g.deinit();
        self.file.close(gpa);
        gpa.destroy(self);
    }

    pub fn decodeRow(self: *const Ple4Exl3Store, hash: Hash, head: usize, row: i64, out: []u16) !void {
        if (head >= self.heads) return error.UnexpectedTensor;
        const loc = try hash.locate(row);
        const raw = self.shards[loc.shard][loc.local * exl3_row_bytes ..][0..exl3_row_bytes];
        const hb = self.head_bias[head * 128 * 2 ..][0 .. 128 * 2];
        try decodeExl3Row(raw, hb, out);
    }

    pub fn attachGpu(self: *Ple4Exl3Store, d: *const cuda.Driver, hash: Hash) !void {
        if (self.gpu != null) return;
        self.gpu = try Ple4Exl3Gpu.init(d, self, hash);
        const total_gib = @as(f64, @floatFromInt(self.total_rows * exl3_row_bytes)) / (1024.0 * 1024.0 * 1024.0);
        std.log.info("n-gram table: attached GPU-resident EXL3 K=4 mul1 PLE ({d} rows x {d}B, {d:.2} GiB, {d} shards)", .{
            self.total_rows, exl3_row_bytes, total_gib, self.n_shards,
        });
    }
};

fn exl3NgramPath(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8) ?[]u8 {
    const path = std.fs.path.join(gpa, &.{ model_dir, "ngram_embedding.safetensors" }) catch return null;
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch {
        gpa.free(path);
        return null;
    };
    f.close(io);
    return path;
}

pub fn ple4PathFromEnv() ?[]const u8 {
    for ([_][*:0]const u8{ ple4_env, ple4_env_alt }) |name| {
        if (std.c.getenv(name)) |v| {
            const s = std.mem.span(v);
            if (s.len > 0) return s;
        }
    }
    return null;
}

/// The n-gram table held open for an engine's life: the hash, the scale, and each shard's slices of its mapped file.
pub const Ngram = struct {
    gpa: std.mem.Allocator,
    hash: Hash,
    scale: f32,
    files: std.ArrayList(Open) = .empty,
    w: [max_shards][]const u8 = undefined,
    s: [max_shards][]const u8 = undefined,
    b: [max_shards][]const u8 = undefined,
    bits: [max_shards]u8 = @splat(4),
    format: Format = .mlx,
    tables: [max_shards]core.nvfp4_rows.Table = undefined,
    tables8: [max_shards]ple_fp8.Table = undefined,
    readers: [max_shards]ple_reader.Reader = undefined,
    read_mode: ple_reader.Mode = .mmap,
    direct: ?*ple_odirect.DirectAio = null,
    ple4: ?*Ple4Store = null,
    ple4_exl3: ?*Ple4Exl3Store = null,
    warm_ahead: bool = false,
    pool: ?*ple_pool.Pool = null, // the gather's parked workers (null: every row on the caller's thread)
    warmer: ?std.Thread = null, // warm's read-ahead thread until joined (waitWarm, deinit)

    pub fn init(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8) !Ngram {
        if (ple4PathFromEnv()) |ple4_path| {
            return initWithPle4(gpa, io, model_dir, ple4_path);
        }
        if (exl3NgramPath(gpa, io, model_dir)) |exl3_path| {
            defer gpa.free(exl3_path);
            return initWithExl3Ple4(gpa, io, model_dir, exl3_path);
        }
        const cfg = try readSpec(gpa, io, model_dir);
        var g: Ngram = .{ .gpa = gpa, .hash = try Hash.init(.{
            .vocab = cfg.vocab,
            .ngram = cfg.ngram,
            .per = cfg.per,
            .base = cfg.base,
            .divisor = cfg.divisor,
            .shards = cfg.shards,
            .seed = cfg.seed,
            .eos = cfg.eos,
            .ple_dim = cfg.ple_dim,
            .ple_index = cfg.ple_index,
        }), .scale = 1 };
        errdefer g.deinit();
        const index_path = try std.fs.path.join(gpa, &.{ model_dir, "model.safetensors.index.json" });
        defer gpa.free(index_path);
        const text = try std.Io.Dir.cwd().readFileAlloc(io, index_path, gpa, .limited(1 << 26));
        defer gpa.free(text);
        const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
        defer parsed.deinit();
        const wm = try core.safetensors.index.weightMap(parsed.value);
        const first = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
        const modelopt = wm.contains(first);
        g.format = if (modelopt) try ple_fp8.format(gpa, io, model_dir, wm, first) else .mlx;
        if (modelopt) {
            const k = try @import("sys").environment.read(?u32, "TF_FLASHNEXT_PLE_IO", null);
            g.read_mode = if (k) |i| switch (i) {
                0 => .mmap,
                1 => .pread,
                else => unreachable,
            } else if (@import("builtin").os.tag == .linux) .pread else .mmap;
        }
        g.warm_ahead = try @import("sys").environment.read(bool, "TF_FLASHNEXT_WARM_AHEAD", false);
        g.scale = switch (g.format) {
            .mlx => try tableScale(gpa, io, model_dir, wm),
            .nvfp4 => try readScale(gpa, io, model_dir, wm, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale_2", true),
            .fp8 => try readScale(gpa, io, model_dir, wm, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale", true),
            .ple4_lloyd, .ple4_exl3_mul1 => unreachable,
        };
        const dh = g.hash.dh;
        var key: [180]u8 = undefined;
        for (0..g.hash.shards) |shard| {
            var nested = false;
            const mapped = if (wm.get(try partNameFor(&key, shard, false, "weight", modelopt))) |v|
                v.string
            else blk: {
                nested = true;
                break :blk (wm.get(try partNameFor(&key, shard, true, "weight", modelopt)) orelse return error.MissingTensor).string;
            };
            const path = try std.fs.path.join(gpa, &.{ model_dir, mapped });
            defer gpa.free(path);
            const file = findOpen(g.files.items, path) orelse file: {
                var o = try Open.load(gpa, io, path);
                errdefer o.close(gpa);
                if (@import("builtin").os.tag != .windows) std.posix.madvise(o.file.map.memory.ptr, o.file.map.memory.len, std.posix.MADV.RANDOM) catch {};
                try g.files.append(gpa, o);
                break :file &g.files.items[g.files.items.len - 1];
            };
            const dtype: core.safetensors.DType = switch (g.format) {
                .mlx => .u32,
                .nvfp4 => .u8,
                .fp8 => .f8_e4m3,
                .ple4_lloyd, .ple4_exl3_mul1 => unreachable,
            };
            const w = try file.tensor(try partNameFor(&key, shard, nested, "weight", modelopt), dtype);
            const expected_rows: usize = @intCast(g.hash.starts[shard + 1] - g.hash.starts[shard]);
            if (w.rank != 2 or w.dim(0) != expected_rows) return error.UnexpectedTensor;
            if (modelopt) {
                try ple_fp8.openShard(&g, file, shard, nested, w);
            } else {
                const sc = try file.tensor(try partNameFor(&key, shard, nested, "scales", false), .bf16);
                const bias = try file.tensor(try partNameFor(&key, shard, nested, "biases", false), .bf16);
                const b: u8 = if (w.dim(1) == dh * 3 / 32) 3 else if (w.dim(1) == dh / 8) 4 else if (w.dim(1) == dh / 4) 8 else return error.UnexpectedTensor;
                if (!sc.is(.bf16, &.{ expected_rows, dh / 32 }) or !bias.is(.bf16, &.{ expected_rows, dh / 32 })) return error.UnexpectedTensor;
                g.w[shard] = w.bytes;
                g.s[shard] = sc.bytes;
                g.b[shard] = bias.bytes;
                g.bits[shard] = b;
            }
        }
        g.pool = try ple_pool.Pool.create(gpa, io);
        g.direct = ple_odirect.DirectAio.init(gpa, &g);
        return g;
    }

    /// Initialize Ngram backed by a 4-bit Gaussian Lloyd-Max PLE file (`q4_ple_4bit_tp1.bin`, zero O_DIRECT).
    pub fn initWithPle4(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, ple4_path: []const u8) !Ngram {
        const cfg = try readSpec(gpa, io, model_dir);
        var g: Ngram = .{ .gpa = gpa, .hash = try Hash.init(.{
            .vocab = cfg.vocab,
            .ngram = cfg.ngram,
            .per = cfg.per,
            .base = cfg.base,
            .divisor = cfg.divisor,
            .shards = cfg.shards,
            .seed = cfg.seed,
            .eos = cfg.eos,
            .ple_dim = cfg.ple_dim,
            .ple_index = cfg.ple_index,
        }), .scale = 1, .format = .ple4_lloyd };
        errdefer g.deinit();
        const store = try Ple4Store.open(gpa, io, ple4_path);
        errdefer store.destroy(gpa);
        const expected_rows: u64 = @intCast(g.hash.starts[g.hash.shards]);
        if (store.hdr.n_rows != expected_rows or store.hdr.dim != g.hash.dh) {
            std.log.err("n-gram table: PLE4 shape mismatch (file n_rows={d} dim={d}, model expects n_rows={d} dim={d})", .{
                store.hdr.n_rows, store.hdr.dim, expected_rows, g.hash.dh,
            });
            return error.UnexpectedTensor;
        }
        g.ple4 = store;
        g.pool = try ple_pool.Pool.create(gpa, io);
        const total_gib = @as(f64, @floatFromInt(store.hdr.codesBytes() + store.hdr.rowScalesBytes())) / (1024.0 * 1024.0 * 1024.0);
        std.log.info("n-gram table: 4-bit Lloyd-Max PLE active ({d} rows x {d}B, {d:.2} GiB, row_scales={d}, mult={d:.6}, zero O_DIRECT): {s}", .{
            store.hdr.n_rows, store.hdr.packed_row_bytes, total_gib, store.hdr.has_row_scales, store.hdr.row_scale_mult, ple4_path,
        });
        return g;
    }

    /// Initialize Ngram backed by EXL3 `exl3_ngram_trellis` (`ngram_embedding.safetensors`, K=4 mul1, 66 B/row).
    pub fn initWithExl3Ple4(gpa: std.mem.Allocator, io: std.Io, model_dir: []const u8, ngram_path: []const u8) !Ngram {
        const cfg = try readSpec(gpa, io, model_dir);
        var g: Ngram = .{ .gpa = gpa, .hash = try Hash.init(.{
            .vocab = cfg.vocab,
            .ngram = cfg.ngram,
            .per = cfg.per,
            .base = cfg.base,
            .divisor = cfg.divisor,
            .shards = cfg.shards,
            .seed = cfg.seed,
            .eos = cfg.eos,
            .ple_dim = cfg.ple_dim,
            .ple_index = cfg.ple_index,
        }), .scale = 1, .format = .ple4_exl3_mul1 };
        errdefer g.deinit();
        const store = try Ple4Exl3Store.open(gpa, io, ngram_path, g.hash);
        errdefer store.destroy(gpa);
        g.ple4_exl3 = store;
        g.pool = try ple_pool.Pool.create(gpa, io);
        const total_gib = @as(f64, @floatFromInt(store.total_rows * exl3_row_bytes)) / (1024.0 * 1024.0 * 1024.0);
        std.log.info("n-gram table: EXL3 K=4 mul1 PLE active ({d} rows x {d}B, {d:.2} GiB, {d} shards): {s}", .{
            store.total_rows, exl3_row_bytes, total_gib, store.n_shards, ngram_path,
        });
        return g;
    }

    /// Upload 4-bit PLE table into Thor unified GPU memory and load `thor_ple4.fatbin` for CUDA-graphable gather.
    pub fn attachGpu(g: *Ngram, d: *const cuda.Driver) !bool {
        if (g.ple4) |p| {
            try p.attachGpu(d, g.hash);
            return true;
        }
        if (g.ple4_exl3) |p| {
            try p.attachGpu(d, g.hash);
            return true;
        }
        return false;
    }

    pub fn hasGpuPle4(g: *const Ngram) bool {
        return (g.ple4 != null and g.ple4.?.gpu != null) or (g.ple4_exl3 != null and g.ple4_exl3.?.gpu != null);
    }

    /// Advance a sequence's n-gram history window past `tokens` identically to `rows()`.
    pub fn advanceHistory(history: []i64, tokens: []const u32) void {
        if (history.len == 0 or tokens.len == 0) return;
        for (tokens) |token| {
            for (0..history.len - 1) |i| history[i] = history[i + 1];
            history[history.len - 1] = @intCast(token);
        }
    }

    pub fn gatherGpuTokens(
        g: *const Ngram,
        stream: cuda.Stream,
        d_tok_ids: u64,
        d_prev_toks: u64,
        prev2: i32,
        prev1: i32,
        d_ple_emb: u64,
        d_ple_xs: u64,
        m: usize,
    ) !void {
        if (g.ple4) |p| {
            const gpu = p.gpu orelse return error.Invalid;
            return gpu.gatherTokens(stream, d_tok_ids, d_prev_toks, prev2, prev1, d_ple_emb, d_ple_xs, m);
        }
        if (g.ple4_exl3) |p| {
            const gpu = p.gpu orelse return error.Invalid;
            return gpu.gatherTokens(stream, d_tok_ids, d_prev_toks, prev2, prev1, d_ple_emb, d_ple_xs, m);
        }
        return error.Invalid;
    }

    pub fn gatherGpuRows(g: *const Ngram, stream: cuda.Stream, d_row_ids: u64, d_ple_emb: u64, d_ple_xs: u64, m: usize) !void {
        if (g.ple4) |p| {
            const gpu = p.gpu orelse return error.Invalid;
            return gpu.gatherRows(stream, d_row_ids, d_ple_emb, d_ple_xs, m);
        }
        if (g.ple4_exl3) |p| {
            const gpu = p.gpu orelse return error.Invalid;
            return gpu.gatherRows(stream, d_row_ids, d_ple_emb, d_ple_xs, m);
        }
        return error.Invalid;
    }

    pub fn gatherGpuLanes(
        g: *const Ngram,
        stream: cuda.Stream,
        d_tok_ids: u64,
        d_lane_of_row: u64,
        d_row_in_lane: u64,
        d_lane_prev: u64,
        d_ple_emb: u64,
        d_ple_xs: u64,
        m: usize,
    ) !void {
        if (g.ple4) |p| {
            const gpu = p.gpu orelse return error.Invalid;
            return gpu.gatherLanes(stream, d_tok_ids, d_lane_of_row, d_row_in_lane, d_lane_prev, d_ple_emb, d_ple_xs, m);
        }
        if (g.ple4_exl3) |p| {
            const gpu = p.gpu orelse return error.Invalid;
            return gpu.gatherLanes(stream, d_tok_ids, d_lane_of_row, d_row_in_lane, d_lane_prev, d_ple_emb, d_ple_xs, m);
        }
        return error.Invalid;
    }

    pub fn deinit(g: *Ngram) void {
        g.waitWarm();
        if (g.ple4_exl3) |p| p.destroy(g.gpa);
        if (g.ple4) |p| p.destroy(g.gpa);
        if (g.direct) |d| d.destroy();
        if (g.pool) |p| p.destroy();
        for (g.files.items) |*o| o.close(g.gpa);
        g.files.deinit(g.gpa);
    }

    /// Values a row's embedding holds (heads x head width).
    pub fn width(g: *const Ngram) usize {
        return g.hash.heads * g.hash.dh;
    }

    /// With TF_FLASHNEXT_TABLE_WARM=1, the table read ahead into the page cache after load, so a cold prompt reads RAM.
    pub fn warm(g: *Ngram) void {
        // the startup check refused every malformed value already, so a plain default stands here
        const on = @import("sys").environment.read(bool, "TF_FLASHNEXT_TABLE_WARM", false) catch false;
        if (@import("builtin").os.tag != .linux or !on) return;
        g.warmer = std.Thread.spawn(.{}, warmMain, .{g.*}) catch null;
    }

    /// Returns once warm's read-ahead is queued.
    pub fn waitWarm(g: *Ngram) void {
        if (g.warmer) |t| t.join();
        g.warmer = null;
    }

    fn warmMain(g: Ngram) void {
        var bytes: usize = 0;
        if (g.format == .ple4_lloyd) {
            if (g.ple4) |p| bytes += advise(p.map.memory);
        } else if (g.format == .ple4_exl3_mul1) {
            if (g.ple4_exl3) |p| bytes += advise(p.file.file.map.memory);
        } else {
            for (0..g.hash.shards) |shard| switch (g.format) {
                .nvfp4 => bytes += advise(g.tables[shard].codes) + advise(g.tables[shard].scales),
                .mlx => bytes += advise(g.w[shard]) + advise(g.s[shard]) + advise(g.b[shard]),
                .fp8 => bytes += advise(g.tables8[shard].codes),
                .ple4_lloyd, .ple4_exl3_mul1 => unreachable,
            };
        }
        std.debug.print("n-gram table: {d:.1} GiB read ahead into the page cache\n", .{@as(f64, @floatFromInt(bytes)) / (1 << 30)});
    }

    /// MADV_WILLNEED over the pages of `bytes`, a 128 KiB readahead window a call (the most the kernel reads a call).
    fn advise(bytes: []const u8) usize {
        if (bytes.len == 0) return 0;
        const page = std.heap.pageSize();
        const step = 128 << 10;
        const lo = std.mem.alignBackward(usize, @intFromPtr(bytes.ptr), page);
        const hi = std.mem.alignForward(usize, @intFromPtr(bytes.ptr) + bytes.len, page);
        var at = lo;
        while (at < hi) : (at += step) _ = std.os.linux.madvise(@ptrFromInt(at), @min(step, hi - at), std.os.linux.MADV.WILLNEED);
        return bytes.len;
    }

    /// Rows [lo, hi) of a chunk's token-major row ids `ids`, each dequantized into its head's slice of `out`.
    pub fn fill(g: *const Ngram, ids: []const i64, out: []u16, lo: usize, hi: usize) !void {
        const dh = g.hash.dh;
        if (g.format == .ple4_lloyd) {
            const p4 = g.ple4 orelse return error.UnexpectedTensor;
            const total = g.hash.starts[g.hash.shards];
            for (lo..hi) |i| {
                const rid = ids[i];
                if (rid < 0 or rid >= total) return error.UnexpectedTensor;
                try p4.decodeRow(@intCast(rid), out[i * dh ..][0..dh]);
            }
            return;
        }
        if (g.format == .ple4_exl3_mul1) {
            const pe = g.ple4_exl3 orelse return error.UnexpectedTensor;
            for (lo..hi) |i| {
                const head = i % g.hash.heads;
                try pe.decodeRow(g.hash, head, ids[i], out[i * dh ..][0..dh]);
            }
            return;
        }
        for (lo..hi) |i| {
            const loc = try g.hash.locate(ids[i]);
            const row = out[i * dh ..][0..dh];
            switch (g.format) {
                .mlx => try @import("cuda_tfq3.zig").dequantPleRow(g.bits[loc.shard], g.w[loc.shard], g.s[loc.shard], g.b[loc.shard], dh, loc.local, row),
                .nvfp4, .fp8 => if (g.read_mode == .pread)
                    try g.readers[loc.shard].read(g.gpa, loc.local, row)
                else if (g.format == .fp8)
                    try g.tables8[loc.shard].gather(&.{loc.local}, row)
                else
                    try g.tables[loc.shard].gather(&.{loc.local}, row),
                .ple4_lloyd, .ple4_exl3_mul1 => unreachable,
            }
        }
    }

    /// One call's rows split into `parts` equal ranges, part i filling [i * per, (i + 1) * per).
    pub const Split = struct {
        g: *const Ngram,
        ids: []const i64,
        out: []u16,
        per: usize,

        pub fn part(ctx: *const anyopaque, i: usize) anyerror!void {
            const s: *const Split = @ptrCast(@alignCast(ctx));
            const lo = @min(s.ids.len, i * s.per);
            try s.g.fill(s.ids, s.out, lo, @min(s.ids.len, lo + s.per));
        }
    };

    pub const warmAhead = @import("cuda_ple_ahead.zig").warm;
    pub const warmAsync = @import("cuda_ple_ahead.zig").warmAsync;

    /// `embedding` for each token after `history` (moved past the chunk) into out and xs, read by up to 128 threads.
    pub fn rows(g: *const Ngram, history: []i64, tokens: []const u32, out: []u16, xs: []f32) !void {
        const heads = g.hash.heads;
        const w = g.width();
        if (history.len != g.hash.n - 1 or out.len != tokens.len * w or xs.len != out.len / 32) return error.UnexpectedTensor;
        const items = tokens.len * heads;
        const ids = try g.gpa.alloc(i64, items);
        defer g.gpa.free(ids);
        var hist: [max_n]i64 = undefined;
        @memcpy(hist[0..history.len], history);
        for (tokens, 0..) |token, t| {
            try lastIds(g.hash, hist[0..history.len], @intCast(token), ids[t * heads ..][0..heads]);
            for (0..history.len - 1) |i| hist[i] = hist[i + 1];
            hist[history.len - 1] = token;
        }
        const n_threads = @min(ple_pool.max_parts, items / 4);
        if (g.format != .mlx and items > 1) {
            try @import("cuda_ple_gather.zig").run(g, ids, out);
        } else if (n_threads <= 1 or g.pool == null) {
            try g.fill(ids, out, 0, items);
        } else {
            const split: Split = .{ .g = g, .ids = ids, .out = out, .per = (items + n_threads - 1) / n_threads };
            try g.pool.?.run(n_threads, .{ .ctx = &split, .run = Split.part });
        }
        for (0..tokens.len) |t| {
            const row = out[t * w ..][0..w];
            if (g.format == .mlx and g.scale != 1) {
                for (row) |*v| {
                    const f: f32 = @bitCast(@as(u32, v.*) << 16);
                    v.* = toBf16(f * g.scale);
                }
            }
            sumGroups(row, xs[t * (w / 32) ..][0 .. w / 32]);
        }
        @memcpy(history, hist[0..history.len]);
    }
};

test "a fresh window hashes token 7 into sixteen rows" {
    const h = try Hash.init(.{
        .vocab = 248320,
        .ngram = 3,
        .per = 8,
        .base = 20_000_000,
        .divisor = 128,
        .shards = 128,
        .seed = 1234,
        .eos = 248044,
        .ple_dim = 2560,
        .ple_index = 0,
    });
    try std.testing.expectEqual(@as(i64, 23703573157769), h.mult[0]);
    const history = [_]i64{ 248044, 248044 };
    var ids: [16]i64 = undefined;
    try lastIds(h, &history, 7, &ids);
    const want = [_]i64{ 2927653, 34980843, 54748278, 66612378, 97814964, 109013870, 126560393, 151352333, 167888935, 182235580, 215170017, 237467519, 247510681, 278779700, 296141806, 304994522 };
    try std.testing.expectEqualSlices(i64, &want, &ids);
    const loc = try h.locate(ids[0]);
    try std.testing.expectEqual(@as(usize, 1), loc.shard);
    try std.testing.expectEqual(@as(usize, 427641), loc.local);
}

test "Qwen4-35B PLE hash matches exact checkpoint multipliers, prime sizes, offsets, and 160,003,584 total rows" {
    const h = try Hash.init(.{
        .vocab = 248320,
        .ngram = 3,
        .per = 8,
        .base = 10_000_000,
        .divisor = 512,
        .shards = 128,
        .seed = 1234,
        .eos = 248044,
        .ple_dim = 2048,
        .ple_index = 0,
    });
    try std.testing.expectEqual(@as(usize, 16), h.heads);
    try std.testing.expectEqual(@as(usize, 128), h.dh);
    try std.testing.expectEqual(@as(i64, 160_003_584), h.starts[128]);
    try std.testing.expectEqual(@as(i64, 1_250_028), h.starts[1]);
    try std.testing.expectEqualSlices(i64, &.{ 23703573157769, 20109073645365, 8052911324071 }, h.mult[0..3]);
    try std.testing.expectEqual(@as(i64, 10000019), h.sizes[0]);
    try std.testing.expectEqual(@as(i64, 10000339), h.sizes[15]);
    try std.testing.expectEqual(@as(i64, 0), h.offsets[0]);
    try std.testing.expectEqual(@as(i64, 150002747), h.offsets[15]);
}

test "Q4Ple4BitHdr parses valid headers with/without row scales and rejects corrupt metadata" {
    var hdr: Q4Ple4BitHdr = .{
        .magic = ple4_magic,
        .version = 1,
        .has_row_scales = 1,
        .n_rows = 160_003_584,
        .dim = 128,
        .packed_row_bytes = 64,
        .lut = .{ -1.5, -1.3, -1.1, -0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5 },
        .row_scale_mult = 0.005126953125,
        .flags = 0,
        .scales_offset = 128 + 160_003_584 * 64,
        .reserved = .{ 0, 0 },
    };
    const total = 128 + 160_003_584 * 64 + 160_003_584;
    const parsed = try Q4Ple4BitHdr.parse(std.mem.asBytes(&hdr), total);
    try std.testing.expectEqual(@as(u64, 160_003_584), parsed.n_rows);
    try std.testing.expectEqual(@as(u32, 128), parsed.dim);
    try std.testing.expectEqual(@as(u32, 1), parsed.has_row_scales);
    try std.testing.expectEqual(@as(usize, 160_003_584 * 64), parsed.codesBytes());
    try std.testing.expectEqual(@as(usize, 160_003_584), parsed.rowScalesBytes());

    // Without row scales
    var hdr0 = hdr;
    hdr0.has_row_scales = 0;
    hdr0.row_scale_mult = 1.0;
    hdr0.scales_offset = 0;
    const parsed0 = try Q4Ple4BitHdr.parse(std.mem.asBytes(&hdr0), 128 + 160_003_584 * 64);
    try std.testing.expectEqual(@as(usize, 0), parsed0.rowScalesBytes());

    // Reject bad magic, bad version, bad file size, bad scales_offset, bad flags
    var bad = hdr;
    bad.magic[0] = 'X';
    try std.testing.expectError(error.BadPle4Header, Q4Ple4BitHdr.parse(std.mem.asBytes(&bad), total));
    bad = hdr;
    bad.version = 2;
    try std.testing.expectError(error.BadPle4Header, Q4Ple4BitHdr.parse(std.mem.asBytes(&bad), total));
    try std.testing.expectError(error.BadPle4Header, Q4Ple4BitHdr.parse(std.mem.asBytes(&hdr), total - 1));
    bad = hdr;
    bad.scales_offset += 1;
    try std.testing.expectError(error.BadPle4Header, Q4Ple4BitHdr.parse(std.mem.asBytes(&bad), total));
    bad = hdr;
    bad.flags = 1;
    try std.testing.expectError(error.BadPle4Header, Q4Ple4BitHdr.parse(std.mem.asBytes(&bad), total));
}

test "Ngram.initWithPle4 gathers exact 4-bit Lloyd-Max rows (with and without FP8 row scales) with zero O_DIRECT" {
    const ta = std.testing.allocator;
    const tio = std.testing.io;
    const cfg_json =
        \\{"text_config":{"num_hidden_layers":2,"hidden_size":256,"vocab_size":100,"ple_layer_ids":[2],
        \\ "ngram_size":3,"heads_per_ngram":2,"ngram_vocab_size_base":13,"make_ngram_vocab_size_divisible_by":2,
        \\ "split_ngram_parts":2,"ple_embed_dim":512,"eos_token_id":99}}
    ;
    const h = try Hash.init(.{
        .vocab = 100,
        .ngram = 3,
        .per = 2,
        .base = 13,
        .divisor = 2,
        .shards = 2,
        .seed = 1234,
        .eos = 99,
        .ple_dim = 512,
        .ple_index = 0,
    });
    const n_rows: usize = @intCast(h.starts[2]);
    const dim: usize = h.dh;
    try std.testing.expectEqual(@as(usize, 128), dim);

    for ([_]u32{ 0, 1 }) |has_rs| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(tio, .{ .sub_path = "config.json", .data = cfg_json });

        var lut: [16]f32 = undefined;
        for (0..16) |i| lut[i] = (@as(f32, @floatFromInt(i)) - 7.5) * 0.25;
        const mult: f32 = if (has_rs != 0) 0.5 else 1.0;
        const codes_len = n_rows * 64;
        const rs_len: usize = if (has_rs != 0) n_rows else 0;
        const buf = try ta.alloc(u8, 128 + codes_len + rs_len);
        defer ta.free(buf);

        const hdr: Q4Ple4BitHdr = .{
            .magic = ple4_magic,
            .version = 1,
            .has_row_scales = has_rs,
            .n_rows = n_rows,
            .dim = 128,
            .packed_row_bytes = 64,
            .lut = lut,
            .row_scale_mult = mult,
            .flags = 0,
            .scales_offset = if (has_rs != 0) 128 + codes_len else 0,
            .reserved = .{ 0, 0 },
        };
        @memcpy(buf[0..128], std.mem.asBytes(&hdr));
        for (0..n_rows) |r| {
            for (0..64) |j| {
                const lo: u8 = @intCast((r + 2 * j) & 0x0F);
                const hi: u8 = @intCast((r * 3 + 2 * j + 1) & 0x0F);
                buf[128 + r * 64 + j] = lo | (hi << 4);
            }
            if (has_rs != 0) {
                // Valid finite E4M3 codes: 0x38 (1.0), 0x40 (2.0), 0x30 (0.5), 0x3C (1.5)
                const rs_codes = [_]u8{ 0x38, 0x40, 0x30, 0x3C };
                buf[128 + codes_len + r] = rs_codes[r & 3];
            }
        }
        try tmp.dir.writeFile(tio, .{ .sub_path = "ple4.bin", .data = buf });

        const dir_path = try std.fmt.allocPrint(ta, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer ta.free(dir_path);
        const ple4_path = try std.fmt.allocPrint(ta, "{s}/ple4.bin", .{dir_path});
        defer ta.free(ple4_path);

        var g = try Ngram.initWithPle4(ta, tio, dir_path, ple4_path);
        defer g.deinit();
        try std.testing.expectEqual(Format.ple4_lloyd, g.format);
        try std.testing.expect(g.direct == null);
        try std.testing.expect(g.ple4 != null);

        const tokens = [_]u32{ 7, 12, 99, 3, 5, 17, 7, 12 };
        var out: [tokens.len * 512]u16 = undefined;
        var xs: [tokens.len * (512 / 32)]f32 = undefined;
        var hist = [_]i64{ 99, 99 };
        try g.rows(&hist, &tokens, &out, &xs);

        // Verify bit-exact against scalar oracle
        var ref_hist = [_]i64{ 99, 99 };
        var rids: [4]i64 = undefined;
        for (tokens, 0..) |tok, t| {
            try lastIds(h, &ref_hist, @intCast(tok), &rids);
            ref_hist = .{ ref_hist[1], @intCast(tok) };
            for (rids, 0..) |rid, hd| {
                const r: usize = @intCast(rid);
                const rs_val: f32 = if (has_rs != 0)
                    @as(f32, @floatCast(core.quant.fp8.e4m3(buf[128 + codes_len + r]))) * mult
                else
                    1.0;
                for (0..128) |col| {
                    const byte = buf[128 + r * 64 + (col >> 1)];
                    const q: usize = if ((col & 1) == 0) (byte & 0x0F) else (byte >> 4);
                    const want = toBf16(lut[q] * rs_val);
                    try std.testing.expectEqual(want, out[t * 512 + hd * 128 + col]);
                }
            }
            var ref_xs: [16]f32 = undefined;
            sumGroups(out[t * 512 ..][0..512], &ref_xs);
            try std.testing.expectEqualSlices(f32, &ref_xs, xs[t * 16 ..][0..16]);
        }
        try std.testing.expectEqualSlices(i64, &ref_hist, &hist);
    }
}

test "decodeExl3Row matches ngram_codec.py K=4 mul1 bit-for-bit across all 128 columns" {
    var raw: [exl3_row_bytes]u8 = undefined;
    std.mem.writeInt(u16, raw[0..2], 0x3555, .little);
    for (0..32) |i| {
        const w: u16 = @truncate(i *% 0x9E37 +% 0x1357);
        std.mem.writeInt(u16, raw[2 + i * 2 ..][0..2], w, .little);
    }
    var hb: [128 * 2]u8 = undefined;
    for (0..128) |d| {
        const val_f: f32 = (@as(f32, @floatFromInt(d % 17)) - 8.0) * 0.0625;
        const h_bits: u16 = @bitCast(@as(f16, @floatCast(val_f)));
        std.mem.writeInt(u16, hb[d * 2 ..][0..2], h_bits, .little);
    }
    var got: [128]u16 = undefined;
    try decodeExl3Row(&raw, &hb, &got);
    const want = [128]u16{
        0xbf34, 0xbeb0, 0xbefa, 0xbe31, 0xbf42, 0xbe83, 0x3e10, 0x3e52,
        0x3e76, 0x3e2e, 0x3ede, 0x3e80, 0x3ec6, 0xbc8e, 0x3e73, 0x3f21,
        0x3f4f, 0xbd13, 0xbe4a, 0xbf8d, 0xbf1f, 0xbef7, 0x3aa5, 0xbddc,
        0xbdf0, 0x3dfd, 0x3eae, 0x3e45, 0x3f29, 0x3e82, 0xbd2d, 0x3d14,
        0x3f0d, 0x3cf9, 0xbf1c, 0xbf85, 0xbf29, 0xbcff, 0x3e9b, 0xbe2c,
        0x3ded, 0x3f2d, 0x3efe, 0x3e82, 0x3f1f, 0x3e06, 0xbeb8, 0x3e83,
        0x3f2f, 0x3ead, 0x3f18, 0xbec5, 0xbee6, 0xbd9b, 0x3e27, 0x3dc1,
        0xbe78, 0xbf06, 0x3eb9, 0xbdd1, 0x3e37, 0xbdc6, 0x3df0, 0xbead,
        0x3eee, 0x3f4a, 0x3ea1, 0x3d2a, 0xbe5e, 0xbe12, 0xbf0d, 0xbcc9,
        0xbe93, 0xbd91, 0x3f28, 0x3ee9, 0x3efe, 0x3f22, 0x3e8f, 0x3e85,
        0xbe6f, 0x3ef9, 0xbb92, 0x3e9c, 0x3efa, 0xbf44, 0xbf30, 0xbeae,
        0xbf25, 0xbdf1, 0xbd61, 0xbef3, 0x3d5e, 0xbe2b, 0xbedf, 0xbd65,
        0x3f05, 0x3e13, 0x3eae, 0x3ea5, 0x3ebc, 0x3f12, 0xbec9, 0xbecc,
        0xbed3, 0xbf42, 0xbf45, 0x3cb1, 0xbef7, 0x3eee, 0xbe0b, 0x3eec,
        0x3e5e, 0x3ed4, 0x3f23, 0x3f61, 0x3e16, 0xbe07, 0x3eb6, 0xbe36,
        0xbe8e, 0xbed2, 0xbf69, 0xbeab, 0x3e6b, 0xbf6a, 0xbf5a, 0xbedc,
    };
    try std.testing.expectEqualSlices(u16, &want, &got);
}

test {
    _ = @import("cuda_ple_gather_lanes.zig");
    _ = @import("cuda_ple_nvfp4_test.zig");
    _ = @import("cuda_ple_pool.zig");
    _ = @import("cuda_ple_pool_gather_test.zig");
    _ = @import("cuda_ple_gather.zig");
    _ = ple_reader;
    _ = ple_fp8;
    _ = ple_odirect;
    _ = @import("cuda_ple_ahead.zig");
}
