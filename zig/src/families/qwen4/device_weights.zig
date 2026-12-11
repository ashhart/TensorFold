//! Backend-neutral placement keeps lexical tables mapped and uploads each projection in its stored weight format.
const std = @import("std");
const cfg = @import("config.zig");
const schema = @import("weights.zig");
const Reader = @import("reader.zig").Reader;
const wo = @import("core").weight_only;
const st = @import("core").safetensors;
const quant = @import("core").quant;
const embed = @import("input_embedding.zig");
const exl3 = @import("exl3_checkpoint.zig");
const batch_lookup = @import("batch_lookup.zig");
const rf = @import("resident_file.zig");
const q8 = @import("placed_q8.zig");
const pools = @import("placed_pools.zig");

pub fn centeredNorm(name: []const u8) bool {
    for ([_][]const u8{ ".pre_fc_norm_embedding.weight", ".pre_fc_norm_hidden.weight", ".hc_norm.weight", ".q_norm.weight", ".k_norm.weight", ".q_layernorm.weight", ".k_layernorm.weight", ".norm_key.weight", ".norm_query.weight", ".norm_conv.weight" }) |tail|
        if (std.mem.endsWith(u8, name, tail)) return true;
    return false;
}

/// The shard of a packed table holding row `id`; `first` is shard_0, whose row count every shard shares.
pub fn packedShard(first: st.Tensor, id: usize, len: usize, parts: usize) !usize {
    if (first.rank != 2 or first.shape[0] == 0 or first.shape[1] != len) return error.Qwen4MoeTableShardShape;
    const shard_id = id / first.shape[0];
    if (shard_id >= parts) return error.Qwen4LookupShape;
    return shard_id;
}

/// Row `id`'s byte offset and length in `part`, the shard `packedShard` named for it, from the two shapes alone.
pub fn shardSpan(first: st.Tensor, part: st.Tensor, id: usize, len: usize) !struct { start: usize, width: usize } {
    if (part.rank != 2 or part.shape[0] != first.shape[0] or part.shape[1] != len) return error.Qwen4MoeTableShardShape;
    const width = try std.math.mul(usize, len, part.dtype.size());
    return .{ .start = try std.math.mul(usize, id % first.shape[0], width), .width = width };
}

/// Row `id`'s stored bytes in `part`, the shard `packedShard` named for it.
pub fn shardRow(first: st.Tensor, part: st.Tensor, id: usize, len: usize) ![]const u8 {
    const at = try shardSpan(first, part, id, len);
    if (at.start > part.bytes.len or at.width > part.bytes.len - at.start) return error.Qwen4MoeTableShardShape;
    return part.bytes[at.start..][0..at.width];
}

/// B.upload finishes its host copy before returning. The owner drains all inference work before releasing buffers.
pub fn Placed(comptime B: type) type {
    return struct {
        const Self = @This();
        /// Only a host-visible backend on Darwin (Metal shared storage, F_NOCACHE reads) can stream experts.
        pub const cacheable = @import("builtin").os.tag.isDarwin() and @hasDecl(B, "fill");
        pub const Cache = if (cacheable) @import("expert_cache.zig").Cache(B) else void;
        /// The schema walk names every NVFP4 routed expert to this sink (weights.zig), which pools or caches them.
        pub const routed_matrices = cacheable;
        /// NVFP4 routed experts this placement holds itself (pooled, maybe behind the expert cache).
        pub fn holdsRouted(r: *const Reader) bool {
            return routed_matrices and r.stats.routed == .nvfp4;
        }
        pub const Matrix = struct {
            weight: B.Buffer,
            scales: B.Buffer,
            biases: B.Buffer,
            params: wo.Params,
            exl3_halves: u16 = 0,
            exl3_codebook: exl3.Codebook = .mul1,
        };
        /// One layer's NVFP4 experts for one projection in a single strided pool (expert e at e * stride).
        pub const Pool = struct { weight: B.Buffer, scales: B.Buffer, globals: B.Buffer, n: usize, k: usize, w_stride: usize, s_stride: usize, filled: usize = 0, host_globals: []f32, w_offset: usize = 0, s_offset: usize = 0, q2: bool = false };
        a: std.mem.Allocator,
        storage: std.heap.ArenaAllocator,
        backend: *B,
        reader: *Reader,
        c: *const cfg.Config,
        matrices: std.StringHashMapUnmanaged(Matrix) = .empty,
        pools: std.StringHashMapUnmanaged(Pool) = .empty,
        /// experts + 1 entries: expert e is pool slot e, and the route's sentinel id (= experts) is unmapped.
        slot_map: ?B.Buffer = null,
        slot_map_counted: bool = false,
        /// TF_QWEN4_EXPERT_CACHE_MB: the routed experts are cataloged, not placed.
        cache_budget: ?u64 = null,
        expert_cache: if (cacheable) ?*Cache else ?*anyopaque = null,
        vectors: std.StringHashMapUnmanaged(B.Buffer) = .empty,
        ple_cache: std.StringHashMapUnmanaged(batch_lookup.CachedPle) = .empty,
        embed_cache: std.StringHashMapUnmanaged(batch_lookup.CachedEmbed) = .empty,
        allocations: std.ArrayList(B.Buffer) = .empty,
        dummy: B.Buffer = undefined,
        bytes: u64 = 0,
        dry: bool = true,
        input: embed.Held(B) = .{},
        embedding_bytes: embed.Bytes = .{},
        q8_bytes: u64 = 0,
        q8_matrices: usize = 0,
        q4_matrices: usize = 0,
        /// TF_QWEN4_RESIDENT_Q8_FILE on a backend that can wrap mapped pages.
        q8_file: bool = false,
        q8_store: ?rf.Store = null,
        q8_stale: bool = false,
        /// TF_QWEN4_RESIDENT_Q8_MAP=0: the file is read into placed buffers (counted), not mapped.
        q8_copy: bool = false,
        pub const wraps = @hasDecl(B, "wrap");
        fn cacheBudget() !?u64 {
            if (comptime !cacheable) return null;
            return @import("expert_cache.zig").budget();
        }
        /// The text model, or the multi-token draft head (whose tensors plain decoding never places).
        pub const Part = enum { model, mtp };
        fn walk(self: *Self, part: Part, problem: *cfg.Problem) !void {
            const r = self.reader;
            return switch (part) {
                .model => schema.walkLayout(self.c, r.namespace, r.stats.packed_ple, r.stats.shared_expert, self, problem),
                .mtp => schema.walkMtp(self.c, self, problem),
            };
        }
        pub fn measure(a: std.mem.Allocator, reader: *Reader, c: *const cfg.Config, problem: *cfg.Problem) !u64 {
            return measurePart(a, reader, c, .model, problem);
        }
        pub fn measurePart(a: std.mem.Allocator, reader: *Reader, c: *const cfg.Config, part: Part, problem: *cfg.Problem) !u64 {
            var out: Self = .{ .a = a, .storage = .init(a), .backend = undefined, .reader = reader, .c = c };
            if (part == .model) {
                out.cache_budget = try cacheBudget();
                out.q8_file = wraps and rf.configured();
                out.q8_copy = rf.copies();
            }
            defer out.storage.deinit();
            try out.addBytes(4);
            try out.walk(part, problem);
            if (part == .model) try pools.openCache(&out);
            return out.bytes;
        }
        pub fn open(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, budget: u64, problem: *cfg.Problem) !Self {
            return openFor(a, backend, reader, c, budget, .auto, problem);
        }
        pub fn measureFor(a: std.mem.Allocator, reader: *Reader, c: *const cfg.Config, mode: embed.Residency, problem: *cfg.Problem) !embed.Summary {
            if (comptime !@hasDecl(B, "Mapped")) if (mode == .host) return problem.reject("--embedding-residency host: backend has no mapped-host storage");
            const embedding = try embed.measure(B, reader, c, mode, problem);
            const extra = if (mode == .device and !c.tie_embeddings) embedding.device else 0;
            return .{ .device = try std.math.add(u64, try measure(a, reader, c, problem), extra), .embedding = embedding };
        }
        pub fn openFor(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, budget: u64, mode: embed.Residency, problem: *cfg.Problem) !Self {
            return openPartFor(a, backend, reader, c, .model, budget, mode, problem);
        }
        pub fn openPart(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, part: Part, budget: u64, problem: *cfg.Problem) !Self {
            return openPartFor(a, backend, reader, c, part, budget, .auto, problem);
        }
        fn openPartFor(a: std.mem.Allocator, backend: *B, reader: *Reader, c: *const cfg.Config, part: Part, budget: u64, mode: embed.Residency, problem: *cfg.Problem) !Self {
            var out: Self = .{ .a = a, .storage = .init(a), .backend = backend, .reader = reader, .c = c };
            errdefer out.drop();
            if (part == .model) {
                out.cache_budget = try cacheBudget();
                out.q8_file = wraps and rf.configured();
                out.q8_copy = rf.copies();
                if (out.q8_file) {
                    const dir = std.fs.path.dirname(reader.checkpoint.files.items[0].path) orelse ".";
                    out.q8_store = try rf.Store.open(a, (try rf.path(a, dir, q8.residentBits("") == 4)).?);
                }
                out.embedding_bytes = try embed.measure(B, reader, c, mode, problem);
                if (comptime !@hasDecl(B, "Mapped")) if (mode == .host) return problem.reject("--embedding-residency host: backend has no mapped-host storage");
            }
            // The whole path is counted before the first device allocation, including widened scalar vectors.
            try out.addBytes(4);
            try out.walk(part, problem);
            if (part == .model) try pools.openCache(&out);
            const added = part == .model and mode == .device and !c.tie_embeddings;
            if (added) try out.addBytes((try embed.weight(reader)).bytes.len);
            if (out.bytes > budget) return error.Qwen4WeightsDoNotFit;
            // The dry walk has looked every 8-bit matrix up in the file.
            if (out.q8_stale) try out.q8_store.?.rewrite();
            const expected = out.bytes;
            out.bytes = 0;
            out.dry = false;
            out.pools = .empty;
            out.slot_map_counted = false;
            out.dummy = try out.put(&.{ 0, 0, 0, 0 });
            try out.walk(part, problem);
            if (part == .model) try pools.openCache(&out);
            if (part == .model) {
                var key: [256]u8 = undefined;
                const tied: ?B.Buffer = if (c.tie_embeddings) out.matrices.get(try std.fmt.bufPrint(&key, "{s}embed_tokens", .{reader.namespace.prefix()})).?.weight else null;
                out.input = try embed.Held(B).open(backend, reader, mode, tied, problem);
                if (added) try out.addBytes((try embed.weight(reader)).bytes.len);
            }
            if (out.bytes != expected) return error.Qwen4PlacementChanged;
            var mapped: u64 = 0;
            var wrote = false;
            if (out.q8_store) |*store| {
                wrote = store.writing;
                try store.finish();
                mapped = store.mapped;
            }
            if (out.q8_matrices > 0) std.debug.print("QWEN4_RESIDENT_Q8 matrices={d} four_bit={d} q8_mb={d:.1} placed_mb={d:.1} mapped_mb={d:.1} file={s}\n", .{ out.q8_matrices, out.q4_matrices, @as(f64, @floatFromInt(out.q8_bytes)) / (1 << 20), @as(f64, @floatFromInt(out.bytes)) / (1 << 20), @as(f64, @floatFromInt(mapped)) / (1 << 20), if (!out.q8_file) "off" else if (wrote) "written" else if (out.q8_copy) "copied" else "read" });
            return out;
        }
        fn stack(self: *Self, name: []const u8, want: schema.Want) !void {
            const t = try self.reader.get(name);
            const experts = want.shape.dims[0];
            const rows = want.shape.dims[1];
            const k = want.shape.dims[2];
            const fused = rows == 2 * self.c.intermediate and k == self.c.hidden;
            const parts: usize = if (fused) 2 else 1;
            const n = rows / parts;
            const bytes = n * k * 2;
            if (t.bytes.len != experts * parts * bytes) return error.Qwen4ExpertStackShape;
            const mem = self.storage.allocator();
            for (0..experts) |e| for (0..parts) |j| {
                const slice = t.bytes[(e * parts + j) * bytes ..][0..bytes];
                if (self.dry) {
                    try self.addBytes(bytes);
                    continue;
                }
                const key = if (fused) try std.fmt.allocPrint(mem, "{s}.{d}.{s}", .{ name, e, if (j == 0) "gate" else "up" }) else try std.fmt.allocPrint(mem, "{s}.{d}", .{ name, e });
                const p: wo.Params = .{ .rows = 1, .n = @intCast(n), .k = @intCast(k), .format = .bf16, .group = 64, .scale_kind = .bf16, .global_scale = 1 };
                _ = try wo.validate(p);
                try self.matrices.put(mem, key, .{ .weight = try self.put(slice), .scales = self.dummy, .biases = self.dummy, .params = p });
            };
        }
        pub fn addBytes(self: *Self, len: usize) !void {
            self.bytes = try std.math.add(u64, self.bytes, try B.allocationBytes(len));
        }
        pub fn put(self: *Self, bytes: []const u8) !B.Buffer {
            try self.addBytes(bytes.len);
            const buffer = try self.backend.upload(bytes);
            errdefer self.backend.release(buffer);
            try self.allocations.append(self.a, buffer);
            return buffer;
        }
        pub fn allocate(self: *Self, n: usize) !B.Buffer {
            try self.addBytes(n);
            if (self.dry) return undefined;
            const buffer = try self.backend.allocate(n);
            errdefer self.backend.release(buffer);
            try self.allocations.append(self.a, buffer);
            return buffer;
        }
        /// A tensor's byte length from the header (nothing mapped or read).
        pub fn extent(self: *Self, name: []const u8, tail: []const u8) !usize {
            var buf: [320]u8 = undefined;
            const key = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail });
            const e = self.reader.header.get(key) orelse {
                std.log.err("checkpoint has no tensor {s}", .{key});
                return error.MissingTensor;
            };
            return e.end - e.begin;
        }
        pub fn tensor(self: *Self, name: []const u8, tail: []const u8) !st.Tensor {
            var buf: [320]u8 = undefined;
            return self.reader.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail }));
        }
        /// `tensor` for a table a lookup reads one row of: lazy, its dtype and shape with no byte mapped.
        fn outline(self: *Self, name: []const u8, tail: []const u8) !st.Tensor {
            var buf: [320]u8 = undefined;
            return self.reader.outline(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ name, tail }));
        }
        /// Bytes [from, from + len) of `t`, the table `outline` answered: its mapping's, or (lazy) read into `buf`.
        fn span(self: *Self, name: []const u8, tail: []const u8, t: st.Tensor, from: usize, len: usize, buf: []u8) ![]const u8 {
            if (!self.reader.lazy) {
                if (from > t.bytes.len or len > t.bytes.len - from) return error.Qwen4LookupShape;
                return t.bytes[from..][0..len];
            }
            if (len > buf.len) return error.Qwen4LookupShape;
            var key: [320]u8 = undefined;
            self.reader.checkpoint.readAt(try std.fmt.bufPrint(&key, "{s}.{s}", .{ name, tail }), from, buf[0..len]) catch |err|
                return if (err == error.ShortRead) error.Qwen4LookupShape else err;
            return buf[0..len];
        }
        fn raw(self: *Self, name: []const u8, tail: []const u8) !B.Buffer {
            const t = try self.tensor(name, tail);
            if (self.dry) {
                try self.addBytes(t.bytes.len);
                return undefined;
            }
            return self.put(t.bytes);
        }
        /// A lazily mapped checkpoint keeps no tensor mapped past its placement: every byte taken here is copied.
        pub fn take(self: *Self, name: []const u8, want: schema.Want) !void {
            const mark = self.reader.checkpoint.lazyMark();
            defer if (self.reader.lazy) self.reader.checkpoint.unmapLazy(mark);
            return self.place(name, want);
        }
        fn place(self: *Self, name: []const u8, want: schema.Want) !void {
            if (want.role == .integer_vector or want.role == .fp8_table or want.role == .bf16_table or want.role == .table_scale) return;
            if (want.role == .expert_stack) return self.stack(name, want);
            if (want.role == .embedding and !(self.c.tie_embeddings and std.mem.endsWith(u8, name, "embed_tokens"))) return;
            const mem = self.storage.allocator();
            if (want.exl3_part != .none) return;
            if (want.role != .matrix and want.role != .embedding) {
                const t = try self.reader.get(name);
                const count = t.bytes.len / t.dtype.size();
                const bytes = try std.math.mul(usize, count, 4);
                if (self.dry) return self.addBytes(bytes);
                const widened = try mem.alloc(f32, count);
                for (widened, 0..) |*v, i| v.* = switch (t.dtype) {
                    .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * i ..][0..2], .little)) << 16),
                    .f16 => half(t.bytes, i),
                    .f32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * i ..][0..4], .little)),
                    else => return error.Qwen4VectorStorage,
                };
                // These HF names store gamma, while the shared native kernels read the prepared F32 multiplier.
                if (centeredNorm(name) and self.c.norm_weights == .hf_gamma) for (widened) |*v| {
                    v.* = 1 + v.*;
                };
                const key = try mem.dupe(u8, name);
                try self.vectors.put(mem, key, try self.put(std.mem.sliceAsBytes(widened)));
                return;
            }
            if (comptime @hasDecl(B, "fill")) if (try pools.pooled(self, name, want)) return;
            if (q8.eligible(name, want)) return q8.take(self, name, want);
            const recipe = want.recipe;
            const n = want.shape.dims[0];
            const k = want.shape.dims[1];
            if (want.exl3_checkpoint and exl3.hasMatrix(self.reader.header, name)) {
                const trellis = try self.raw(name, "trellis");
                const suh = try self.raw(name, "suh");
                const svh = try self.raw(name, "svh");
                if (self.dry) return;
                const p: wo.Params = .{ .rows = 1, .n = @intCast(n), .k = @intCast(k), .format = .bf16, .group = 64, .scale_kind = .bf16 };
                var problem: cfg.Problem = .{};
                const spec = try exl3.matrixSpec(self.reader.header, name, n, k, self.c.quant.exl3_codebook, &problem);
                try self.matrices.put(mem, try mem.dupe(u8, name), .{
                    .weight = trellis,
                    .scales = suh,
                    .biases = svh,
                    .params = p,
                    .exl3_halves = spec.halves,
                    .exl3_codebook = spec.codebook,
                });
                return;
            }
            const scale = switch (recipe.format) {
                .bf16 => self.dummy,
                .mlx4, .mlx8 => try self.raw(name, "scales"),
                .fp8 => self.dummy,
                .nvfp4 => try self.raw(name, "weight_scale"),
            };
            const biases = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.raw(name, "biases") else self.dummy;
            const stored_weight = try self.tensor(name, "weight");
            if (self.dry) return self.addBytes(stored_weight.bytes.len);
            const weight = try self.put(stored_weight.bytes);
            const kind: wo.Scale = if (recipe.format == .mlx4 or recipe.format == .mlx8) switch ((try self.tensor(name, "scales")).dtype) {
                .bf16 => .bf16,
                .f16 => .f16,
                .f32 => .f32,
                else => return error.Qwen4ScaleStorage,
            } else .bf16;
            const global: f32 = if (recipe.format == .fp8 or recipe.format == .nvfp4) blk: {
                const t = try self.tensor(name, if (recipe.format == .fp8) "weight_scale" else "weight_scale_2");
                break :blk @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
            } else 1;
            const p: wo.Params = .{
                .rows = 1,
                .n = @intCast(want.shape.dims[0]),
                .k = @intCast(want.shape.dims[1]),
                .format = if (want.exl3_checkpoint and stored_weight.dtype == .f16) .f16 else @fromBackingInt(@intCast(@backingInt(recipe.format))),
                .group = if (recipe.format == .mlx4 or recipe.format == .mlx8) @intCast(recipe.group) else 64,
                .scale_kind = kind,
                .global_scale = global,
            };
            _ = try wo.validate(p);
            try self.matrices.put(mem, try mem.dupe(u8, name), .{ .weight = weight, .scales = scale, .biases = biases, .params = p });
        }
        fn packedTable(self: *Self, name: []const u8) bool {
            return self.c.experts > 0 and std.mem.endsWith(u8, name, ".ngram_embedding");
        }
        /// Row `id` of a packed table: its shard and the row's stored bytes there (lazy: read into `scratch`).
        fn packedRow(self: *Self, name: []const u8, id: usize, len: usize, scratch: []u8) !struct { part: st.Tensor, row: []const u8 } {
            const first = try self.outline(name, "shard_0.weight");
            const shard_id = try packedShard(first, id, len, self.c.ngram_parts);
            var buf: [96]u8 = undefined;
            const tail = try std.fmt.bufPrint(&buf, "shard_{d}.weight", .{shard_id});
            const part = try self.outline(name, tail);
            if (!self.reader.lazy) return .{ .part = part, .row = try shardRow(first, part, id, len) };
            const at = try shardSpan(first, part, id, len);
            const row = self.span(name, tail, part, at.start, at.width, scratch) catch |err|
                return if (err == error.Qwen4LookupShape) error.Qwen4MoeTableShardShape else err;
            return .{ .part = part, .row = row };
        }
        fn lookupExl3Ngram(self: *Self, name: []const u8, id: usize, out: []u16, p: *cfg.Problem) !void {
            if (out.len != exl3.row_dim) return p.reject(name);
            const first = try self.tensor(name, "shard_0.trellis");
            const shard_rows = first.shape[0];
            const shard_id = id / shard_rows;
            if (shard_id >= self.c.ngram_parts) return p.reject(name);
            var buf: [48]u8 = undefined;
            const shard = try self.tensor(name, try std.fmt.bufPrint(&buf, "shard_{d}.trellis", .{shard_id}));
            const biases = try self.tensor(name, "head_bias");
            const offsets = try self.tensor(name, "head_offsets");
            const sizes = try self.tensor(name, "head_vocab_sizes");
            const head = for (0..biases.shape[0]) |i| {
                const offset: usize = @intCast(std.mem.readInt(i64, offsets.bytes[i * 8 ..][0..8], .little));
                const size: usize = @intCast(std.mem.readInt(i64, sizes.bytes[i * 8 ..][0..8], .little));
                if (id >= offset and id - offset < size) break i;
            } else return p.reject(name);
            const stride = exl3.row_dim + 2;
            const row = shard.bytes[(id % shard_rows) * stride ..][0..stride];
            const bias = biases.bytes[head * exl3.row_dim * 2 ..][0 .. exl3.row_dim * 2];
            var decoded: [exl3.row_dim]f16 = undefined;
            try @import("core").exl3_ngram.decode8(row, bias, &decoded);
            for (out, decoded) |*v, h| v.* = quant.convert.bf16(@floatCast(h));
        }
        /// The stored bytes `lookup` reads for row `id` where they are one range (packed shards, BF16, FP8); else null.
        pub fn rowBytes(self: *Self, name: []const u8, id: usize, len: usize, problem: *cfg.Problem) !?[]const u8 {
            // Lazy maps read a row and map none of its table: there is no page to name.
            if (self.reader.lazy) return null;
            if (self.packedTable(name)) {
                if (self.reader.stats.packed_ple == .exl3) return null;
                return (try self.packedRow(name, id, len, &.{})).row;
            }
            const w = try self.tensor(name, "weight");
            if (w.rank != 2 or id >= w.shape[0] or w.shape[1] != len) return null;
            const size: usize = switch ((try self.c.quant.of(name, problem)).format) {
                .bf16 => 2,
                .fp8 => 1,
                else => return null,
            };
            const width = try std.math.mul(usize, len, size);
            const start = try std.math.mul(usize, id, width);
            if (start > w.bytes.len or width > w.bytes.len - start) return null;
            return w.bytes[start..][0..width];
        }
        /// Batched parallel PLE table lookup for prefill (8 threads when rows >= 256, single CachedPle fetch).
        pub fn lookupPleBatch(self: *Self, name: []const u8, ids_all: []const usize, rows: usize, heads: usize, width: usize, out: []u16, problem: *cfg.Problem) !void {
            if (rows == 0) return;
            if (self.packedTable(name) and self.reader.stats.packed_ple != .exl3 and !self.reader.lazy) {
                try self.lookup(name, ids_all[0], out[0..width], problem);
                const cached = self.ple_cache.get(name) orelse return error.Qwen4MoeTableShardShape;
                return batch_lookup.runPleBatch(cached, ids_all, rows, heads, width, out);
            }
            const ple_dim = heads * width;
            for (0..rows) |r| for (0..heads) |j| {
                try self.lookup(name, ids_all[r * heads + j], out[r * ple_dim + j * width ..][0..width], problem);
            };
        }
        /// Batched parallel BF16 token embedding lookup + stream broadcast for prefill.
        pub fn lookupEmbedBatch(self: *Self, name: []const u8, tokens: []const u32, hidden: usize, streams: usize, out: []u16, problem: *cfg.Problem) !void {
            if (tokens.len == 0) return;
            try self.lookup(name, tokens[0], out[0..hidden], problem);
            for (1..streams) |s| @memcpy(out[s * hidden ..][0..hidden], out[0..hidden]);
            if (tokens.len == 1) return;
            if (self.embed_cache.get(name)) |cached| {
                return batch_lookup.runEmbedBatch(cached, tokens, hidden, streams, out);
            }
            for (tokens[1..], 1..) |token, r| {
                const first = out[r * streams * hidden ..][0..hidden];
                try self.lookup(name, token, first, problem);
                for (1..streams) |s| @memcpy(out[(r * streams + s) * hidden ..][0..hidden], first);
            }
        }
        /// The checkpoint's row is a lookup, not a projection: only the selected row is decoded and staged.
        pub fn lookup(self: *Self, name: []const u8, id: usize, out: []u16, problem: *cfg.Problem) !void {
            // A lazy row is read into scratch: at most two bytes a value, on the heap past the stack's share.
            var small: [8192]u8 = undefined;
            const heap = if (self.reader.lazy and out.len * 2 > small.len) try self.a.alloc(u8, out.len * 2) else null;
            defer if (heap) |h| self.a.free(h);
            const scratch: []u8 = heap orelse &small;
            if (self.packedTable(name)) {
                if (self.reader.stats.packed_ple == .exl3) return self.lookupExl3Ngram(name, id, out, problem);
                if (self.reader.lazy) {
                    // A lazy checkpoint keeps no shard mapped for the table cache to name: the one row is read.
                    const at = try self.packedRow(name, id, out.len, scratch);
                    if (self.reader.stats.packed_ple == .bf16) {
                        if (at.part.dtype != .bf16) return error.Qwen4MoeTableShardShape;
                        for (out, 0..) |*v, i| v.* = std.mem.readInt(u16, at.row[i * 2 ..][0..2], .little);
                        return;
                    }
                    if (at.part.dtype != .f8_e4m3) return error.Qwen4MoeTableShardShape;
                    const scale = scalar(try self.tensor(name, "weight_scale"), 0);
                    if (!std.math.isFinite(scale) or scale <= 0) return error.Qwen4ScaleStorage;
                    for (out, at.row) |*v, code|
                        v.* = quant.convert.bf16(@as(f32, @floatCast(quant.fp8.e4m3(code))) * scale);
                    return;
                }
                const cached = self.ple_cache.get(name) orelse blk: {
                    const first = try self.tensor(name, "shard_0.weight");
                    if (first.rank != 2 or first.shape[0] == 0 or first.shape[1] != out.len) return error.Qwen4MoeTableShardShape;
                    const is_bf16 = self.reader.stats.packed_ple == .bf16;
                    const scale: f32 = if (is_bf16) 1 else scalar(try self.tensor(name, "weight_scale"), 0);
                    if (!is_bf16 and (!std.math.isFinite(scale) or scale <= 0)) return error.Qwen4ScaleStorage;
                    const mem = self.storage.allocator();
                    const shards = try mem.alloc([]const u8, self.c.ngram_parts);
                    var buf: [96]u8 = undefined;
                    for (0..self.c.ngram_parts) |s| {
                        const part = try self.tensor(name, try std.fmt.bufPrint(&buf, "shard_{d}.weight", .{s}));
                        if (part.rank != 2 or part.shape[0] != first.shape[0] or part.shape[1] != out.len) return error.Qwen4MoeTableShardShape;
                        if (is_bf16 and part.dtype != .bf16) return error.Qwen4MoeTableShardShape;
                        if (!is_bf16 and part.dtype != .f8_e4m3) return error.Qwen4MoeTableShardShape;
                        shards[s] = part.bytes;
                    }
                    var lut: [256]u16 = @splat(0);
                    if (!is_bf16) for (&lut, 0..) |*dst, code| {
                        dst.* = quant.convert.bf16(@as(f32, @floatCast(quant.fp8.e4m3(@intCast(code)))) * scale);
                    };
                    const entry: batch_lookup.CachedPle = .{ .shards = shards, .rows_per_shard = first.shape[0], .cols = out.len, .is_bf16 = is_bf16, .fp8_lut = lut };
                    try self.ple_cache.put(mem, try mem.dupe(u8, name), entry);
                    break :blk entry;
                };
                if (cached.cols != out.len) return error.Qwen4MoeTableShardShape;
                const shard_id = id / cached.rows_per_shard;
                if (shard_id >= cached.shards.len) return error.Qwen4LookupShape;
                const esz: usize = if (cached.is_bf16) 2 else 1;
                const row_b = out.len * esz;
                const start = (id % cached.rows_per_shard) * row_b;
                const row = cached.shards[shard_id][start..][0..row_b];
                if (cached.is_bf16) {
                    @memcpy(std.mem.sliceAsBytes(out), row);
                    return;
                }
                for (out, row) |*v, code| v.* = cached.fp8_lut[code];
                return;
            }
            if (self.embed_cache.get(name)) |cached| {
                if (cached.cols != out.len) return error.Qwen4LookupShape;
                if (id >= cached.rows) return error.TokenOutOfRange;
                @memcpy(std.mem.sliceAsBytes(out), cached.bytes[id * out.len * 2 ..][0 .. out.len * 2]);
                return;
            }
            const w = try self.outline(name, "weight");
            if (w.rank != 2) return error.Qwen4LookupShape;
            if (id >= w.shape[0]) return error.TokenOutOfRange;
            const recipe = try self.c.quant.of(name, problem);
            const width = out.len;
            const stored_width = switch (recipe.format) {
                .bf16, .fp8 => w.shape[1],
                .mlx4 => try std.math.mul(usize, w.shape[1], 8),
                .mlx8 => try std.math.mul(usize, w.shape[1], 4),
                .nvfp4 => try std.math.mul(usize, w.shape[1], 2),
            };
            if (width != stored_width) return error.Qwen4LookupShape;
            // The row's stored bytes alone: `row[x - base]` is the table's byte x.
            const row_bits: usize = switch (recipe.format) {
                .bf16 => 16,
                .fp8, .mlx8 => 8,
                .mlx4, .nvfp4 => 4,
            };
            const base = id * width * row_bits / 8;
            const row = try self.span(name, "weight", w, base, (width * row_bits + 7) / 8, scratch);
            if (recipe.format == .bf16) {
                if (w.rank != 2 or w.shape[1] != width) return error.Qwen4LookupShape;
                // The cache names the table's mapped bytes, and a lazy checkpoint keeps none mapped.
                if (!self.reader.lazy) {
                    const mem = self.storage.allocator();
                    self.embed_cache.put(mem, try mem.dupe(u8, name), .{ .bytes = w.bytes, .rows = w.shape[0], .cols = width }) catch {};
                }
                @memcpy(std.mem.sliceAsBytes(out), row[0 .. width * 2]);
                return;
            }
            const bits: usize = if (recipe.format == .mlx4) 4 else 8;
            const s = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.tensor(name, "scales") else try self.tensor(name, "weight_scale");
            const b: ?st.Tensor = if (recipe.format == .mlx4 or recipe.format == .mlx8) try self.tensor(name, "biases") else null;
            const global: f32 = if (recipe.format == .fp8 or recipe.format == .nvfp4) blk: {
                const t = try self.tensor(name, if (recipe.format == .fp8) "weight_scale" else "weight_scale_2");
                break :blk @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
            } else 1;
            for (out, 0..) |*value, i| {
                const at = id * width + i;
                const decoded: f32 = switch (recipe.format) {
                    .bf16 => unreachable,
                    .mlx4, .mlx8 => blk: {
                        const code = (row[at * bits / 8 - base] >> @as(u3, @intCast((at * bits) % 8))) & (if (bits == 4) @as(u8, 15) else 255);
                        const g = id * (width / recipe.group) + i / recipe.group;
                        break :blk @mulAdd(f32, @floatFromInt(code), scalar(s, g), scalar(b.?, g));
                    },
                    .fp8 => @as(f32, @floatCast(quant.fp8.e4m3(row[at - base]))) * global,
                    .nvfp4 => blk: {
                        const code: u4 = @truncate(row[at / 2 - base] >> @as(u3, @intCast((at % 2) * 4)));
                        break :blk (@as(f32, @floatCast(quant.nvfp4.e2m1(code))) * @as(f32, @floatCast(quant.fp8.e4m3(s.bytes[id * (width / 16) + i / 16])))) * global;
                    },
                };
                value.* = quant.convert.bf16(decoded);
            }
        }
        /// A failed drain retains every allocation and mapping owner for a retry or explicit engine teardown.
        pub fn close(self: *Self) !void {
            try self.backend.drain();
            self.drop();
        }
        /// Only an owner that has proved completion, or has queued no work, may release the borrowed views.
        pub fn deinitDrained(self: *Self) void {
            self.drop();
        }
        fn drop(self: *Self) void {
            self.input.drop(self.backend);
            if (comptime cacheable) if (self.expert_cache) |cache| cache.close();
            for (self.allocations.items) |buffer| self.backend.release(buffer);
            self.allocations.deinit(self.a);
            if (self.q8_store) |*store| store.close();
            self.storage.deinit();
            self.* = undefined;
        }
    };
}

fn half(bytes: []const u8, i: usize) f32 {
    const h: f16 = @bitCast(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little));
    return @floatCast(h);
}
fn scalar(t: st.Tensor, at: usize) f32 {
    return switch (t.dtype) {
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, t.bytes[2 * at ..][0..2], .little)) << 16),
        .f16 => @as(f16, @bitCast(std.mem.readInt(u16, t.bytes[2 * at ..][0..2], .little))),
        .f32 => @bitCast(std.mem.readInt(u32, t.bytes[4 * at ..][0..4], .little)),
        else => unreachable,
    };
}
