//! Backend-independent `utq.v1` checkpoint tensor plan and checked weight byte budgets.

const std = @import("std");
const fmt = @import("format.zig");
const luts = @import("luts.zig");
const shard = @import("shard.zig");
const paths = @import("paths.zig");
const aux = @import("auxiliary.zig");
const manifest = @import("manifest.zig");

const expert = @import("expert_rates.zig");
pub const pairBit = expert.pairBit;

/// Per-tensor trellis rate and codebook specification.
pub const RateLayout = union(enum) {
    uniform: struct {
        bpw_x2: u8,
        codebook: luts.CodebookId,
    },

    per_expert: expert.Rates,

    /// Returns true iff two rate specifications represent the same `(bpw_x2, codebook)` mapping.
    pub fn eql(a: RateLayout, b: RateLayout) bool {
        return switch (a) {
            .uniform => |ua| switch (b) {
                .uniform => |ub| ua.bpw_x2 == ub.bpw_x2 and ua.codebook == ub.codebook,
                .per_expert => |p| p.pair_mask == @as(u32, 1) << (pairBit(ua.codebook, ua.bpw_x2) orelse return false),
            },
            .per_expert => |pa| switch (b) {
                .uniform => b.eql(a),
                .per_expert => |pb| std.mem.eql(u8, pa.bpw_x2, pb.bpw_x2) and
                    std.mem.eql(luts.CodebookId, pa.codebook, pb.codebook),
            },
        };
    }
};

/// Planned packed trellis tensor with exact shard coordinates, geometry, and alias metadata.
pub const TrellisEntry = struct {
    prefix: []const u8,
    shard_rel: []const u8,
    data_start: u64,
    aligned_16kb: bool,
    kind: fmt.Kind,
    rate: RateLayout,
    is_moe: bool,
    experts: usize,
    n_rt: usize,
    n_cb: usize,
    orig_n: usize,
    orig_k: usize,
    words_off: u64,
    words_bytes: u64,
    scales_off: u64,
    scales_bytes: u64,
    signs_off: u64,
    signs_bytes: u64,
    signs_name: []const u8,
    signs_alias: ?[]const u8,
    signs_per_expert: bool,
    tied_weights: ?bool,

    pub fn nPad(self: TrellisEntry) usize {
        return std.math.mul(usize, self.n_rt, fmt.tile_rows) catch std.math.maxInt(usize);
    }

    pub fn kPad(self: TrellisEntry) usize {
        return std.math.mul(usize, self.n_cb, fmt.tile_cols) catch std.math.maxInt(usize);
    }

    /// Returns `(bpw_x2, codebook)` for `expert_idx` after validating expert bounds.
    pub fn expertPair(self: TrellisEntry, expert_idx: usize) !struct { bpw_x2: u8, codebook: luts.CodebookId } {
        if (expert_idx >= self.experts) return error.InvalidExpertIndex;
        return switch (self.rate) {
            .per_expert => |p| .{ .bpw_x2 = p.bpw_x2[expert_idx], .codebook = p.codebook[expert_idx] },
            .uniform => |u| .{ .bpw_x2 = u.bpw_x2, .codebook = u.codebook },
        };
    }

    /// Returns the packed trellis byte offset for `expert_idx` relative to `words_off`.
    pub fn expertWordsOffset(self: TrellisEntry, expert_idx: usize) !u64 {
        const pair = try self.expertPair(expert_idx);
        if (self.rate == .per_expert) return std.math.mul(u64, self.rate.per_expert.word_offsets[expert_idx], 4);
        const tiles_per_exp = try std.math.mul(u64, self.n_rt, self.n_cb);
        const bytes_per_exp = try std.math.mul(u64, tiles_per_exp, @as(u64, fmt.tileWords(pair.bpw_x2)) * 4);
        return try std.math.mul(u64, expert_idx, bytes_per_exp);
    }

    /// Returns the packed scale byte offset for `expert_idx` relative to `scales_off`.
    pub fn expertScalesOffset(self: TrellisEntry, expert_idx: usize) !u64 {
        if (expert_idx >= self.experts) return error.InvalidExpertIndex;
        const rows_per_exp = try std.math.mul(u64, self.n_rt, fmt.tile_rows);
        return try std.math.mul(u64, try std.math.mul(u64, expert_idx, rows_per_exp), 4);
    }

    /// Returns the packed sign byte offset for `expert_idx` relative to `signs_off`.
    pub fn expertSignsOffset(self: TrellisEntry, expert_idx: usize) !u64 {
        if (expert_idx >= self.experts) return error.InvalidExpertIndex;
        if (!self.signs_per_expert) return 0;
        const k_pad = try std.math.mul(u64, self.n_cb, fmt.tile_cols);
        const words_per_exp = k_pad >> 5;
        return try std.math.mul(u64, try std.math.mul(u64, expert_idx, words_per_exp), 4);
    }

    /// Total owned packed bytes (omits `signs_bytes` when `signs` is aliased to a sibling tensor).
    pub fn uniquePackedBytes(self: TrellisEntry) !u64 {
        var total = try std.math.add(u64, self.words_bytes, self.scales_bytes);
        if (self.signs_alias == null) total = try std.math.add(u64, total, self.signs_bytes);
        if (self.rate == .per_expert) total = try std.math.add(u64, total, try std.math.mul(u64, 2, self.experts));
        return total;
    }

    /// CUDA stores aligned U64 offsets and packed U8 pairs instead of two on-disk U8 tables.
    pub fn deviceBytes(self: TrellisEntry) !u64 {
        if (self.kind == .embedding) return 0;
        const bytes = try self.uniquePackedBytes();
        if (self.rate == .uniform) return bytes;
        return std.math.add(u64, bytes - self.experts * 2, try self.tableBytes());
    }

    pub fn tableBytes(self: TrellisEntry) !u64 {
        const size = try std.math.mul(u64, 9, self.experts);
        return (try std.math.add(u64, size, 15)) & ~@as(u64, 15);
    }
};

/// Planned raw passthrough tensor (e.g. BF16 router, shared gate, norm, or unquantized projection).
pub const PassthroughEntry = struct {
    name: []const u8,
    shard_rel: []const u8,
    data_start: u64,
    dtype: shard.DType,
    rank: u8,
    shape: [shard.max_rank]usize,
    data_off: u64,
    bytes: u64,

    pub fn shapeSlice(self: *const PassthroughEntry) []const usize {
        return self.shape[0..self.rank];
    }
};

/// Overflow-checked byte totals across all weight classes before device allocation.
pub const WeightBudget = struct {
    trellis_bytes: u64 = 0,
    auxiliary_bytes: u64 = 0,
    passthrough_bytes: u64 = 0,
    total_bytes: u64 = 0,
    trellis_count: usize = 0,
    auxiliary_count: usize = 0,
    passthrough_count: usize = 0,
    unaligned_shard_count: usize = 0,
};

/// Backend-independent host plan for a fully verified `utq.v1` checkpoint directory.
pub const CheckpointPlan = struct {
    arena: std.heap.ArenaAllocator,
    summary: manifest.DirSummary,
    shards: []const []const u8,
    trellis: std.StringArrayHashMapUnmanaged(TrellisEntry) = .empty,
    passthrough: std.StringArrayHashMapUnmanaged(PassthroughEntry) = .empty,
    aux_by_canonical: std.StringHashMapUnmanaged([]const u8) = .empty,
    auxiliary: aux.Index,
    budget: WeightBudget = .{},

    pub fn deinit(self: *CheckpointPlan) void {
        self.auxiliary.deinit();
        self.arena.deinit();
        self.* = undefined;
    }

    /// Checked CUDA device bytes for LUT, unique per-shard sign planes, weights, scales, and per-expert tables.
    pub fn deviceTrellisBytes(self: *const CheckpointPlan) !usize {
        var bytes: u64 = luts.canonical_blob.len;
        const vals = self.trellis.values();
        for (vals, 0..) |entry, i| {
            if (entry.kind == .embedding) continue;
            bytes = try std.math.add(u64, bytes, entry.words_bytes);
            bytes = try std.math.add(u64, bytes, entry.scales_bytes);
            const seen_signs = for (vals[0..i]) |prev| {
                if (prev.kind == .embedding) continue;
                if (std.mem.eql(u8, prev.shard_rel, entry.shard_rel) and std.mem.eql(u8, prev.signs_name, entry.signs_name)) break true;
            } else false;
            if (!seen_signs) bytes = try std.math.add(u64, bytes, entry.signs_bytes);
            if (entry.rate == .per_expert) bytes = try std.math.add(u64, bytes, try entry.tableBytes());
        }
        return std.math.cast(usize, bytes) orelse error.Overflow;
    }

    /// Checked Metal device bytes matching `metal/utq/store.zig` alignment and 16-byte `ExpertDesc` tables.
    pub fn metalTrellisBytes(self: *const CheckpointPlan, layers: usize, experts: usize) !usize {
        var bytes: u64 = luts.canonical_blob.len;
        const vals = self.trellis.values();
        for (self.shards) |rel| {
            var count: usize = 0;
            var needs_realign = false;
            for (vals) |entry| {
                if (entry.kind == .embedding or !std.mem.eql(u8, entry.shard_rel, rel)) continue;
                count += 1;
                const rel_w = std.math.sub(u64, entry.words_off, entry.data_start) catch return error.InvalidDataOffsets;
                const rel_s = std.math.sub(u64, entry.scales_off, entry.data_start) catch return error.InvalidDataOffsets;
                const rel_g = std.math.sub(u64, entry.signs_off, entry.data_start) catch return error.InvalidDataOffsets;
                if ((rel_w & 3) != 0 or (rel_s & 3) != 0 or (rel_g & 3) != 0) needs_realign = true;
            }
            if (count == 0) continue;
            if (needs_realign) {
                var cursor: u64 = 0;
                for (vals) |entry| {
                    if (entry.kind == .embedding or !std.mem.eql(u8, entry.shard_rel, rel)) continue;
                    cursor = try alignUp16(try std.math.add(u64, cursor, entry.words_bytes));
                    cursor = try alignUp16(try std.math.add(u64, cursor, entry.scales_bytes));
                    cursor = try alignUp16(try std.math.add(u64, cursor, entry.signs_bytes));
                }
                bytes = try std.math.add(u64, bytes, @max(cursor, 16));
            } else {
                for (vals, 0..) |entry, i| {
                    if (entry.kind == .embedding or !std.mem.eql(u8, entry.shard_rel, rel)) continue;
                    bytes = try std.math.add(u64, bytes, entry.words_bytes);
                    bytes = try std.math.add(u64, bytes, entry.scales_bytes);
                    const seen_signs = for (vals[0..i]) |prev| {
                        if (prev.kind == .embedding) continue;
                        if (std.mem.eql(u8, prev.shard_rel, rel) and std.mem.eql(u8, prev.signs_name, entry.signs_name)) break true;
                    } else false;
                    if (!seen_signs) bytes = try std.math.add(u64, bytes, entry.signs_bytes);
                }
            }
        }
        const desc_bytes: u64 = 16;
        if (layers > 0 and experts > 0) {
            var name_buf: [96]u8 = undefined;
            for (0..layers) |i| {
                const gw = self.getTrellis(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.gate_proj", .{i}));
                const uw = self.getTrellis(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.up_proj", .{i}));
                const dw = self.getTrellis(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.experts.down_proj", .{i}));
                const gu_pe = (if (gw) |e| e.rate == .per_expert else false) or (if (uw) |e| e.rate == .per_expert else false);
                if (gu_pe) bytes = try std.math.add(u64, bytes, try std.math.mul(u64, try std.math.mul(u64, 2, experts), desc_bytes));
                if (if (dw) |e| e.rate == .per_expert else false) {
                    bytes = try std.math.add(u64, bytes, try std.math.mul(u64, experts, desc_bytes));
                }
            }
        } else {
            for (vals) |entry| {
                if (entry.kind == .embedding or entry.rate != .per_expert) continue;
                bytes = try std.math.add(u64, bytes, try std.math.mul(u64, entry.experts, desc_bytes));
            }
        }
        return std.math.cast(usize, bytes) orelse error.Overflow;
    }

    fn alignUp16(v: u64) !u64 {
        return (try std.math.add(u64, v, 15)) & ~@as(u64, 15);
    }

    pub fn getTrellis(self: *const CheckpointPlan, name: []const u8) ?TrellisEntry {
        return self.trellis.get(canonicalPrefix(name));
    }

    pub fn getPassthrough(self: *const CheckpointPlan, name: []const u8) ?PassthroughEntry {
        if (self.passthrough.get(name)) |e| return e;
        return self.passthrough.get(canonicalPrefix(name));
    }

    pub fn getAuxiliary(self: *const CheckpointPlan, name: []const u8) ?aux.Tensor {
        if (self.auxiliary.tensors.get(name)) |e| return e;
        if (self.aux_by_canonical.get(canonicalPrefix(name))) |raw| return self.auxiliary.tensors.get(raw);
        return null;
    }
};

/// Strips HF/VLM wrapper prefixes and trailing `.weight` for uniform backend tensor lookup.
pub fn canonicalPrefix(raw: []const u8) []const u8 {
    var s = raw;
    for ([_][]const u8{ "language_model.model.", "model.language_model.", "language_model.", "model." }) |p| {
        if (std.mem.startsWith(u8, s, p)) {
            s = s[p.len..];
            break;
        }
    }
    if (std.mem.endsWith(u8, s, ".weight")) s = s[0 .. s.len - ".weight".len];
    return s;
}

fn isUtqCompanion(sinfo: *const shard.ShardInfo, name: []const u8) bool {
    for ([_][]const u8{ ".trellis", ".trellis_flat", ".expert_bpw_x2", ".expert_codebook_id", ".scales", ".signs" }) |suf| {
        if (std.mem.endsWith(u8, name, suf)) {
            if (sinfo.trellis_tensors.contains(name[0 .. name.len - suf.len])) return true;
        }
    }
    return false;
}

fn isAuxMember(aux_by_canonical: *const std.StringHashMapUnmanaged([]const u8), aux_idx: *const aux.Index, name: []const u8) bool {
    if (aux_idx.tensors.contains(name)) return true;
    for ([_][]const u8{ ".weight_scale", ".scales" }) |suf| {
        if (std.mem.endsWith(u8, name, suf)) {
            const stem = name[0 .. name.len - suf.len];
            if (aux_idx.tensors.contains(stem) or aux_by_canonical.contains(canonicalPrefix(stem))) return true;
        }
    }
    return false;
}

fn collectManifestExtras(
    a: std.mem.Allocator,
    io: std.Io,
    root_real: []const u8,
    dir: []const u8,
    shard_set: *std.StringArrayHashMapUnmanaged(void),
    tied_map: *std.StringHashMapUnmanaged(bool),
) !void {
    const cfg_real = try paths.resolveContainedRegularFile(a, io, root_real, dir, "utq_config.json");
    const raw = std.Io.Dir.cwd().readFileAlloc(io, cfg_real, a, .limited(64 << 20)) catch return error.MissingConfig;
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch return error.InvalidManifestJson;
    if (parsed != .object) return error.InvalidManifestJson;
    const cfg = parsed.object;

    if (cfg.get("passthrough_shards")) |ps_v| {
        if (ps_v != .array) return error.InvalidManifestJson;
        for (ps_v.array.items) |item| {
            if (item != .string) return error.UnsafeShardPath;
            try paths.validateSafeRelPath(item.string);
            try shard_set.put(a, item.string, {});
        }
    }
    if (cfg.get("shard_sha256")) |smv| {
        if (smv != .object) return error.InvalidManifestJson;
        var sit = smv.object.iterator();
        while (sit.next()) |skv| {
            try paths.validateSafeRelPath(skv.key_ptr.*);
            try shard_set.put(a, skv.key_ptr.*, {});
        }
    }
    if (cfg.get("tensors")) |tv| {
        if (tv == .object) {
            var tit = tv.object.iterator();
            while (tit.next()) |tkv| {
                if (tkv.value_ptr.* != .object) continue;
                if (tkv.value_ptr.object.get("tied_weights")) |twv| {
                    if (twv == .bool) try tied_map.put(a, tkv.key_ptr.*, twv.bool);
                }
            }
        }
    }
}

/// Parses `model.safetensors.index.json` when present, propagating escapes, OOM, and malformed JSON.
pub fn collectIndexedShards(
    a: std.mem.Allocator,
    io: std.Io,
    root_real: []const u8,
    dir: []const u8,
    strict_utq: bool,
    out: *std.StringArrayHashMapUnmanaged(void),
) !void {
    const idx_real = paths.resolveContainedRegularFile(a, io, root_real, dir, "model.safetensors.index.json") catch |err| switch (err) {
        error.MissingShard => return if (strict_utq) error.InvalidIndexJson else {},
        error.PathEscape => return error.PathEscape,
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidIndexJson,
    };
    const raw = std.Io.Dir.cwd().readFileAlloc(io, idx_real, a, .limited(64 << 20)) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidIndexJson,
    };
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, a, raw, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidIndexJson,
    };
    if (parsed != .object) return error.InvalidIndexJson;
    const wm = parsed.object.get("weight_map") orelse return error.InvalidIndexJson;
    if (wm != .object) return error.InvalidIndexJson;
    var it = wm.object.iterator();
    while (it.next()) |kv| {
        if (kv.value_ptr.* != .string) return error.InvalidIndexJson;
        try paths.validateSafeRelPath(kv.value_ptr.string);
        try out.put(a, kv.value_ptr.string, {});
    }
}

/// Verifies `dir` via `manifest.verifyDirPlan` and builds one backend-independent `CheckpointPlan`.
pub fn buildCheckpointPlan(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, opts: manifest.DirOptions) !CheckpointPlan {
    var verified = try manifest.verifyDirPlan(gpa, io, dir, opts);
    var owns_aux = true;
    errdefer if (owns_aux) verified.deinit(gpa);

    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();

    const root_real = std.Io.Dir.cwd().realPathFileAlloc(io, dir, a) catch return error.MissingConfig;
    var shard_set: std.StringArrayHashMapUnmanaged(void) = .empty;
    var tied_map: std.StringHashMapUnmanaged(bool) = .empty;
    for (verified.utq_shards) |s| try shard_set.put(a, try a.dupe(u8, s), {});
    try collectManifestExtras(a, io, root_real, dir, &shard_set, &tied_map);
    try collectIndexedShards(a, io, root_real, dir, opts.strict_utq, &shard_set);

    var trellis_map: std.StringArrayHashMapUnmanaged(TrellisEntry) = .empty;
    var pass_map: std.StringArrayHashMapUnmanaged(PassthroughEntry) = .empty;
    var aux_canon: std.StringHashMapUnmanaged([]const u8) = .empty;
    var budget: WeightBudget = .{ .unaligned_shard_count = verified.summary.unaligned_shard_count };

    var ait = verified.auxiliary.tensors.iterator();
    while (ait.next()) |akv| {
        const at = akv.value_ptr.*;
        try aux_canon.put(a, try a.dupe(u8, canonicalPrefix(akv.key_ptr.*)), akv.key_ptr.*);
        const groups = try std.math.mul(u64, try std.math.mul(u64, at.planes, at.rows), at.groups_per_row);
        const w_per_g: u64 = if (at.kind == .int8_gs64) 64 else 32;
        const abytes = try std.math.add(u64, try std.math.mul(u64, groups, w_per_g), try std.math.mul(u64, groups, 2));
        budget.auxiliary_bytes = try std.math.add(u64, budget.auxiliary_bytes, abytes);
        budget.auxiliary_count += 1;
    }

    for (shard_set.keys()) |rel| {
        const sreal = try paths.resolveContainedRegularFile(a, io, root_real, dir, rel);
        var sinfo = try shard.validateFile(gpa, io, sreal, .{ .strict_utq = false, .strict_align = opts.strict_align });
        defer sinfo.deinit();

        var tit = sinfo.trellis_tensors.iterator();
        while (tit.next()) |tkv| {
            const t = tkv.value_ptr.*;
            const rate: RateLayout = if (t.per_expert) |r| .{ .per_expert = try r.clone(a) } else blk: {
                const cb = t.codebook orelse sinfo.meta_cb orelse return error.MissingCodebookMetadata;
                if (!luts.validRateCodebook(t.bpw_x2, cb)) return error.InvalidRateCodebook;
                break :blk .{ .uniform = .{ .bpw_x2 = t.bpw_x2, .codebook = cb } };
            };
            const kind = fmt.inferKind(t.prefix, t.is_moe, t.kind);
            const pad_n = try std.math.mul(usize, t.n_rt, fmt.tile_rows);
            const pad_k = try std.math.mul(usize, t.n_cb, fmt.tile_cols);
            const orig_n: usize = if (t.orig_rank == 3) t.orig_shape[1] else if (t.orig_rank == 2) t.orig_shape[0] else pad_n;
            const orig_k: usize = if (t.orig_rank == 3) t.orig_shape[2] else if (t.orig_rank == 2) t.orig_shape[1] else pad_k;
            const key = try a.dupe(u8, canonicalPrefix(t.prefix));
            const tied = t.tied_weights orelse tied_map.get(t.prefix);
            const entry: TrellisEntry = .{
                .prefix = try a.dupe(u8, t.prefix),
                .shard_rel = rel,
                .data_start = sinfo.data_start,
                .aligned_16kb = sinfo.aligned_16kb,
                .kind = kind,
                .rate = rate,
                .is_moe = t.is_moe,
                .experts = t.experts,
                .n_rt = t.n_rt,
                .n_cb = t.n_cb,
                .orig_n = orig_n,
                .orig_k = orig_k,
                .words_off = try std.math.add(u64, sinfo.data_start, t.trellis.begin),
                .words_bytes = t.trellis.end - t.trellis.begin,
                .scales_off = try std.math.add(u64, sinfo.data_start, t.scales.begin),
                .scales_bytes = t.scales.end - t.scales.begin,
                .signs_off = try std.math.add(u64, sinfo.data_start, t.signs.begin),
                .signs_bytes = t.signs.end - t.signs.begin,
                .signs_name = try a.dupe(u8, t.signs_name),
                .signs_alias = if (t.signs_alias) |al| try a.dupe(u8, al) else null,
                .signs_per_expert = t.signs_per_expert,
                .tied_weights = tied,
            };
            const gop = try trellis_map.getOrPut(a, key);
            if (gop.found_existing) return error.DuplicatePlannedTensor;
            gop.value_ptr.* = entry;
            budget.trellis_bytes = try std.math.add(u64, budget.trellis_bytes, try entry.uniquePackedBytes());
            budget.trellis_count += 1;
        }

        var eit = sinfo.tensors.iterator();
        while (eit.next()) |ekv| {
            const name = ekv.key_ptr.*;
            if (isUtqCompanion(&sinfo, name) or isAuxMember(&aux_canon, &verified.auxiliary, name)) continue;
            const te = ekv.value_ptr.*;
            const bytes = te.end - te.begin;
            const pkey = try a.dupe(u8, canonicalPrefix(name));
            const pe: PassthroughEntry = .{
                .name = try a.dupe(u8, name),
                .shard_rel = rel,
                .data_start = sinfo.data_start,
                .dtype = te.dtype,
                .rank = te.rank,
                .shape = te.shape,
                .data_off = try std.math.add(u64, sinfo.data_start, te.begin),
                .bytes = bytes,
            };
            const gop = try pass_map.getOrPut(a, pkey);
            if (gop.found_existing) return error.DuplicatePlannedTensor;
            gop.value_ptr.* = pe;
            budget.passthrough_bytes = try std.math.add(u64, budget.passthrough_bytes, bytes);
            budget.passthrough_count += 1;
        }
    }

    budget.total_bytes = try std.math.add(u64, try std.math.add(u64, budget.trellis_bytes, budget.auxiliary_bytes), budget.passthrough_bytes);

    const shard_list = try a.dupe([]const u8, shard_set.keys());
    const aux_moved = verified.auxiliary;
    for (verified.utq_shards) |s| gpa.free(s);
    gpa.free(verified.utq_shards);
    owns_aux = false;

    return .{
        .arena = arena,
        .summary = verified.summary,
        .shards = shard_list,
        .trellis = trellis_map,
        .passthrough = pass_map,
        .aux_by_canonical = aux_canon,
        .auxiliary = aux_moved,
        .budget = budget,
    };
}
