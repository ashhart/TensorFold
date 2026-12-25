//! SiOQ-DynaMoE `SIQPROF2` domain prototype bank, prompt sketchers, and compact prefix-cache expert manifests.

const std = @import("std");
const sioq = @import("sioq_v098_types");

pub const SKETCH_DIM: usize = 64;
pub const DEFAULT_PROTO_K: usize = 16;
pub const MAX_PROTO_K: usize = 32;
pub const MAX_PROTO_LAYERS: usize = 1024;
pub const MAX_PROTO_EXPERTS: usize = 4096;
pub const PROTO_TOP_M: usize = 256;
pub const PREFIX_MANIFEST_MAX: usize = 256;

pub const SIQPROF2_MAGIC: [8]u8 = "SIQPROF2".*;
pub const SIQPROF2_VERSION: u32 = 2;

/// Compact 32-bit per-prefix expert entry (at most 1 KiB for 256 entries).
pub const PrefixExpertEntry = packed struct(u32) {
    layer: u10,
    expert: u12,
    was_hot: u1,
    mass_q9: u9,
};

/// Packed domain prototype expert entry (8-byte aligned).
pub const PackedExpertScore = extern struct {
    layer: u16 = 0,
    expert: u16 = 0,
    weight_f16: u16 = 0,
    _pad: u16 = 0,
};

pub const ProtoFileHeader = extern struct {
    magic: [8]u8 = SIQPROF2_MAGIC,
    version: u32 = SIQPROF2_VERSION,
    crc32c: u32 = 0,
    proto_k: u32 = 0,
    top_m: u32 = PROTO_TOP_M,
    n_layers: u32 = 0,
    n_experts: u32 = 0,
    used_k: u32 = 0,
    _pad: u32 = 0,
};

pub const ProtoSlot = extern struct {
    centroid: [SKETCH_DIM]f32 = @splat(0.0),
    hit_count: u32 = 0,
    top_len: u32 = 0,
    last_used_ns: u64 = 0,
    top_experts: [PROTO_TOP_M]PackedExpertScore = @splat(.{}),
};

comptime {
    if (@sizeOf(PrefixExpertEntry) != 4) @compileError("PrefixExpertEntry must be 4 bytes");
    if (@sizeOf(PackedExpertScore) != 8) @compileError("PackedExpertScore must be 8 bytes");
    if (@sizeOf(ProtoFileHeader) != 40) @compileError("ProtoFileHeader must be 40 bytes");
}

/// 64-dim L2-normalized token-ID unigram and bigram sketch operating directly on prompt token IDs.
pub fn computeTokenSketch(tokens: []const u32) [SKETCH_DIM]f32 {
    var vec: [SKETCH_DIM]f32 = @splat(0.0);
    if (tokens.len == 0) return vec;

    const slice = if (tokens.len > 2048) tokens[tokens.len - 2048 ..] else tokens;
    const n = slice.len;
    const stride = @max(1, n / 256);

    var i: usize = 0;
    while (i < n) : (i += stride) {
        const t0: u64 = slice[i];
        const h1 = (t0 *% 0x9E3779B97F4A7C15) ^ (t0 >> 17);
        const idx1: usize = @intCast(h1 & (SKETCH_DIM - 1));
        vec[idx1] += if ((h1 & 64) != 0) 2.0 else -2.0;

        if (i + 1 < n) {
            const t1: u64 = slice[i + 1];
            const h2 = (t0 *% 0x9E3779B97F4A7C15) ^ (t1 *% 0xBF58476D1CE4E5B9);
            const idx2: usize = @intCast(h2 & (SKETCH_DIM - 1));
            vec[idx2] += if ((h2 & 64) != 0) 0.35 else -0.35;
        }
    }

    normalizeSketch(&vec);
    return vec;
}

/// 64-dim L2-normalized character 3-gram and punctuation density sketch for raw prompt text.
pub fn computeTextSketch(text: []const u8) [SKETCH_DIM]f32 {
    var vec: [SKETCH_DIM]f32 = @splat(0.0);
    if (text.len == 0) return vec;
    const s = if (text.len > 2048) text[0..2048] else text;
    const n = s.len;
    const stride = @max(1, n / 256);

    var i: usize = 0;
    while (i + 3 <= n) : (i += stride) {
        var h: u32 = 0x811c9dc5;
        h ^= s[i];
        h *%= 0x01000193;
        h ^= s[i + 1];
        h *%= 0x01000193;
        h ^= s[i + 2];
        h *%= 0x01000193;
        const idx: usize = @intCast(h & (SKETCH_DIM - 1));
        vec[idx] += if ((h & 64) != 0) 1.0 else -1.0;
    }

    var braces: f32 = 0.0;
    var semis: f32 = 0.0;
    var quotes: f32 = 0.0;
    var math_ops: f32 = 0.0;
    var digits: f32 = 0.0;
    for (s) |c| {
        if (c == '{' or c == '}') {
            braces += 1.0;
        } else if (c == ';') {
            semis += 1.0;
        } else if (c == '"') {
            quotes += 1.0;
        } else if (c == '=' or c == '+' or c == '^' or c == '\\') {
            math_ops += 1.0;
        } else if (c >= '0' and c <= '9') {
            digits += 1.0;
        }
    }
    const inv_n: f32 = 16.0 / @as(f32, @floatFromInt(@max(1, n)));
    vec[0] += braces * inv_n;
    vec[1] += semis * inv_n;
    vec[2] += quotes * inv_n;
    vec[3] += math_ops * inv_n;
    vec[4] += digits * inv_n;

    normalizeSketch(&vec);
    return vec;
}

/// Decodes a standard-base64 64-byte signed int8 sketch header into a unit vector, or null on malformed input.
pub fn decodeSketchHeader(b64_raw: []const u8) ?[SKETCH_DIM]f32 {
    const b64 = std.mem.trim(u8, b64_raw, " \t\r\n");
    if (b64.len == 0 or b64.len > 128) return null;
    const dec_len = std.base64.standard.Decoder.calcSizeForSlice(b64) catch return null;
    if (dec_len != SKETCH_DIM) return null;
    var raw: [SKETCH_DIM]u8 = undefined;
    std.base64.standard.Decoder.decode(&raw, b64) catch return null;
    var vec: [SKETCH_DIM]f32 = undefined;
    var norm2: f32 = 0.0;
    for (0..SKETCH_DIM) |i| {
        const q: i8 = @bitCast(raw[i]);
        const v: f32 = @as(f32, @floatFromInt(q)) / 127.0;
        vec[i] = v;
        norm2 += v * v;
    }
    if (norm2 <= 1e-12) return null;
    normalizeSketch(&vec);
    return vec;
}

/// Parses an up-to-8-hex-digit domain bucket ID header, returning `error.InvalidDomainId` on malformed input.
pub fn parseDomainIdHeader(raw_id: []const u8) error{InvalidDomainId}!u32 {
    const s = std.mem.trim(u8, raw_id, " \t\r\n");
    if (s.len == 0 or s.len > 8) return error.InvalidDomainId;
    return std.fmt.parseInt(u32, s, 16) catch return error.InvalidDomainId;
}

fn isFiniteSketch(vec: *const [SKETCH_DIM]f32) bool {
    for (vec) |v| {
        if (!std.math.isFinite(v)) return false;
    }
    return true;
}

pub fn normalizeSketch(vec: *[SKETCH_DIM]f32) void {
    var norm2: f32 = 0.0;
    for (vec) |v| norm2 += v * v;
    if (norm2 > 1e-12) {
        const inv = 1.0 / @sqrt(norm2);
        for (vec) |*v| v.* *= inv;
    }
}

pub inline fn cosineSim(a: *const [SKETCH_DIM]f32, b: *const [SKETCH_DIM]f32) f32 {
    var dot: f32 = 0.0;
    for (0..SKETCH_DIM) |i| dot += a[i] * b[i];
    return dot;
}

pub fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(std.math.clamp(x, -65504.0, 65504.0));
    return @bitCast(h);
}

pub fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    const f: f32 = @floatCast(h);
    return if (std.math.isFinite(f)) f else 0.0;
}

/// Single-owner `SIQPROF2` domain prototype bank (`K <= 32`); concurrent callers must hold an external lock.
pub const ProtoBank = struct {
    gpa: std.mem.Allocator,
    n_layers: usize,
    n_experts: usize,
    max_k: usize,
    used_k: usize = 0,
    slots: []ProtoSlot,
    active_proto: i32 = -1,
    match_threshold: f32 = 0.30,
    cluster_threshold: f32 = 0.42,

    pub const Match = struct {
        idx: usize,
        sim: f32,
        switched: bool,
    };

    pub fn init(gpa: std.mem.Allocator, n_layers: usize, n_experts: usize, proto_k: usize) !ProtoBank {
        if (n_layers == 0 or n_layers > MAX_PROTO_LAYERS) return error.InvalidDimensions;
        if (n_experts == 0 or n_experts > MAX_PROTO_EXPERTS) return error.InvalidDimensions;
        if (proto_k == 0 or proto_k > MAX_PROTO_K) return error.InvalidProtoK;
        _ = std.math.mul(usize, n_layers, n_experts) catch return error.Overflow;
        const slots = try gpa.alloc(ProtoSlot, proto_k);
        for (slots) |*s| s.* = .{};
        return .{
            .gpa = gpa,
            .n_layers = n_layers,
            .n_experts = n_experts,
            .max_k = proto_k,
            .slots = slots,
        };
    }

    pub fn deinit(self: *ProtoBank) void {
        self.gpa.free(self.slots);
        self.slots = &.{};
        self.used_k = 0;
    }

    /// Finds the closest matching domain prototype at or above `self.match_threshold`.
    pub fn match(self: *const ProtoBank, sketch: *const [SKETCH_DIM]f32) ?Match {
        if (self.used_k == 0 or !isFiniteSketch(sketch)) return null;
        var best_idx: ?usize = null;
        var best_sim: f32 = self.match_threshold;
        for (0..self.used_k) |i| {
            if (self.slots[i].hit_count == 0 or self.slots[i].top_len == 0) continue;
            const sim = cosineSim(sketch, &self.slots[i].centroid);
            if (std.math.isFinite(sim) and sim >= best_sim) {
                best_sim = sim;
                best_idx = i;
            }
        }
        const bi = best_idx orelse return null;
        const bi_i32 = std.math.cast(i32, bi) orelse return null;
        return .{
            .idx = bi,
            .sim = best_sim,
            .switched = (bi_i32 != self.active_proto),
        };
    }

    /// Updates or allocates a prototype slot after validating dimensions and finiteness of all inputs.
    pub fn updateFromScores(
        self: *ProtoBank,
        sketch: *const [SKETCH_DIM]f32,
        cur_scores: []const f32,
        global_scores: []const f32,
        sens: ?[]const f32,
        now_ns: u64,
    ) error{ InvalidArg, NonFiniteValue, Overflow }!usize {
        if (!isFiniteSketch(sketch)) return error.NonFiniteValue;
        const total_e = std.math.mul(usize, self.n_layers, self.n_experts) catch return error.Overflow;
        if (cur_scores.len < total_e or global_scores.len < total_e) return error.InvalidArg;
        if (sens) |sv| {
            if (sv.len < total_e) return error.InvalidArg;
        }
        for (0..total_e) |idx| {
            if (!std.math.isFinite(cur_scores[idx]) or !std.math.isFinite(global_scores[idx])) {
                return error.NonFiniteValue;
            }
            if (sens) |sv| {
                if (!std.math.isFinite(sv[idx])) return error.NonFiniteValue;
            }
        }

        var top_vals: [PROTO_TOP_M]f32 = @splat(0.0);
        var top_ents: [PROTO_TOP_M]PackedExpertScore = @splat(.{});
        var top_n: usize = 0;

        var target: ?usize = null;
        var best_sim: f32 = self.cluster_threshold;
        for (0..self.used_k) |i| {
            const sim = cosineSim(sketch, &self.slots[i].centroid);
            if (std.math.isFinite(sim) and sim >= best_sim) {
                best_sim = sim;
                target = i;
            }
        }

        if (target) |t| {
            const prev_len = @min(self.slots[t].top_len, PROTO_TOP_M);
            for (self.slots[t].top_experts[0..prev_len]) |prev| {
                const w = f16BitsToF32(prev.weight_f16) * 0.70;
                if (w <= 1e-7) continue;
                insertTop(&top_vals, &top_ents, &top_n, prev.layer, prev.expert, w);
            }
        }

        for (0..total_e) |idx| {
            const c = cur_scores[idx];
            if (c <= 1e-7) continue;
            const g = global_scores[idx];
            const excess = @max(c * 0.25, c - 0.5 * g);
            const sw = if (sens) |sv| sv[idx] else 1.0;
            const w = excess * sw;
            if (!std.math.isFinite(w)) return error.NonFiniteValue;
            if (top_n == PROTO_TOP_M and w <= top_vals[PROTO_TOP_M - 1]) continue;
            const l = std.math.cast(u16, idx / self.n_experts) orelse return error.Overflow;
            const e = std.math.cast(u16, idx % self.n_experts) orelse return error.Overflow;
            insertTop(&top_vals, &top_ents, &top_n, l, e, w);
        }

        const pidx: usize = if (target) |t| t else blk: {
            if (self.used_k < self.max_k) {
                const idx = self.used_k;
                self.used_k += 1;
                self.slots[idx] = .{};
                break :blk idx;
            }
            var lru_i: usize = 0;
            var lru_ns: u64 = self.slots[0].last_used_ns;
            for (1..self.used_k) |i| {
                if (self.slots[i].last_used_ns < lru_ns) {
                    lru_ns = self.slots[i].last_used_ns;
                    lru_i = i;
                }
            }
            self.slots[lru_i] = .{};
            break :blk lru_i;
        };

        var slot = &self.slots[pidx];
        if (slot.hit_count == 0) {
            slot.centroid = sketch.*;
        } else {
            const alpha: f32 = 0.25;
            for (0..SKETCH_DIM) |i| {
                slot.centroid[i] = (1.0 - alpha) * slot.centroid[i] + alpha * sketch[i];
            }
            normalizeSketch(&slot.centroid);
        }
        slot.hit_count +|= 1;
        slot.last_used_ns = now_ns;
        self.active_proto = std.math.cast(i32, pidx) orelse return error.Overflow;
        slot.top_len = std.math.cast(u32, top_n) orelse return error.Overflow;
        for (0..top_n) |i| {
            top_ents[i].weight_f16 = f32ToF16Bits(top_vals[i]);
            slot.top_experts[i] = top_ents[i];
        }
        return pidx;
    }

    fn insertTop(
        vals: *[PROTO_TOP_M]f32,
        ents: *[PROTO_TOP_M]PackedExpertScore,
        len: *usize,
        layer: u16,
        expert: u16,
        weight: f32,
    ) void {
        var i: usize = 0;
        while (i < len.*) : (i += 1) {
            if (ents[i].layer == layer and ents[i].expert == expert) {
                vals[i] = @max(vals[i], weight);
                while (i > 0 and vals[i] > vals[i - 1]) : (i -= 1) {
                    std.mem.swap(f32, &vals[i], &vals[i - 1]);
                    std.mem.swap(PackedExpertScore, &ents[i], &ents[i - 1]);
                }
                return;
            }
        }
        if (len.* == PROTO_TOP_M and weight <= vals[PROTO_TOP_M - 1]) return;
        var pos: usize = if (len.* < PROTO_TOP_M) blk: {
            const p = len.*;
            len.* += 1;
            break :blk p;
        } else PROTO_TOP_M - 1;
        while (pos > 0 and weight > vals[pos - 1]) : (pos -= 1) {
            vals[pos] = vals[pos - 1];
            ents[pos] = ents[pos - 1];
        }
        vals[pos] = weight;
        ents[pos] = .{ .layer = layer, .expert = expert, .weight_f16 = 0, ._pad = 0 };
    }

    /// Serializes the bank into an owned CRC32C-verified `SIQPROF2` byte buffer.
    pub fn serialize(self: *const ProtoBank, gpa: std.mem.Allocator) ![]u8 {
        const body_bytes = std.math.mul(usize, self.used_k, @sizeOf(ProtoSlot)) catch return error.Overflow;
        const total = std.math.add(usize, @sizeOf(ProtoFileHeader), body_bytes) catch return error.Overflow;
        const hdr: ProtoFileHeader = .{
            .crc32c = 0,
            .proto_k = std.math.cast(u32, self.max_k) orelse return error.Overflow,
            .top_m = PROTO_TOP_M,
            .n_layers = std.math.cast(u32, self.n_layers) orelse return error.Overflow,
            .n_experts = std.math.cast(u32, self.n_experts) orelse return error.Overflow,
            .used_k = std.math.cast(u32, self.used_k) orelse return error.Overflow,
        };
        const buf = try gpa.alloc(u8, total);
        errdefer gpa.free(buf);
        const body = buf[@sizeOf(ProtoFileHeader)..];
        if (body_bytes > 0) {
            @memcpy(body, std.mem.sliceAsBytes(self.slots[0..self.used_k]));
        }
        var sealed = hdr;
        sealed.crc32c = sioq.crc32c(body, 0);
        @memcpy(buf[0..@sizeOf(ProtoFileHeader)], std.mem.asBytes(&sealed));
        return buf;
    }

    /// Deserializes into scratch and commits only after header, CRC32C, bounds, and finiteness all pass.
    pub fn deserialize(self: *ProtoBank, data: []const u8) bool {
        if (data.len < @sizeOf(ProtoFileHeader)) return false;
        var hdr: ProtoFileHeader = undefined;
        @memcpy(std.mem.asBytes(&hdr), data[0..@sizeOf(ProtoFileHeader)]);
        if (!std.mem.eql(u8, &hdr.magic, &SIQPROF2_MAGIC)) return false;
        if (hdr.version != SIQPROF2_VERSION or hdr.top_m != PROTO_TOP_M) return false;
        if (hdr.proto_k == 0 or hdr.proto_k > MAX_PROTO_K or hdr.used_k > hdr.proto_k) return false;
        if (hdr.used_k > self.max_k) return false;
        if (hdr.n_layers != self.n_layers or hdr.n_experts != self.n_experts) return false;
        const uk: usize = hdr.used_k;
        const body_bytes = std.math.mul(usize, uk, @sizeOf(ProtoSlot)) catch return false;
        const expected_len = std.math.add(usize, @sizeOf(ProtoFileHeader), body_bytes) catch return false;
        if (data.len != expected_len) return false;
        const body = data[@sizeOf(ProtoFileHeader)..];
        if (sioq.crc32c(body, 0) != hdr.crc32c) return false;

        const scratch = self.gpa.alloc(ProtoSlot, uk) catch return false;
        defer self.gpa.free(scratch);
        for (0..uk) |i| {
            const off = i * @sizeOf(ProtoSlot);
            var slot: ProtoSlot = undefined;
            @memcpy(std.mem.asBytes(&slot), body[off .. off + @sizeOf(ProtoSlot)]);
            if (slot.top_len > PROTO_TOP_M) return false;
            if (!isFiniteSketch(&slot.centroid)) return false;
            for (slot.top_experts[0..slot.top_len]) |ent| {
                if (ent.layer >= self.n_layers or ent.expert >= self.n_experts) return false;
                const w: f16 = @bitCast(ent.weight_f16);
                if (!std.math.isFinite(@as(f32, w))) return false;
            }
            scratch[i] = slot;
        }
        if (uk > 0) @memcpy(self.slots[0..uk], scratch);
        self.used_k = uk;
        self.active_proto = -1;
        return true;
    }
};

/// Builds a mass-ranked `PrefixExpertEntry` manifest (at most 1 KiB) from histogram mass and residency.
pub fn buildPrefixManifestFromHist(
    gpa: std.mem.Allocator,
    n_layers: usize,
    n_experts: usize,
    hist: []const u32,
    h_slot_map: []const i32,
    max_entries: usize,
) ![]PrefixExpertEntry {
    if (n_layers == 0 or n_experts == 0 or max_entries == 0) return error.InvalidArg;
    if (n_layers > MAX_PROTO_LAYERS or n_experts > MAX_PROTO_EXPERTS) return error.Overflow;
    const total_e = std.math.mul(usize, n_layers, n_experts) catch return error.Overflow;
    if (hist.len < total_e or h_slot_map.len < total_e) return error.InvalidArg;
    const cap = @min(max_entries, PREFIX_MANIFEST_MAX);

    var top_mass: [PREFIX_MANIFEST_MAX]u32 = @splat(0);
    var top_idx: [PREFIX_MANIFEST_MAX]usize = @splat(0);
    var top_n: usize = 0;

    for (0..total_e) |idx| {
        const m = hist[idx];
        if (m == 0) continue;
        if (top_n == cap and m <= top_mass[cap - 1]) continue;
        var pos: usize = if (top_n < cap) blk: {
            const p = top_n;
            top_n += 1;
            break :blk p;
        } else cap - 1;
        while (pos > 0 and m > top_mass[pos - 1]) : (pos -= 1) {
            top_mass[pos] = top_mass[pos - 1];
            top_idx[pos] = top_idx[pos - 1];
        }
        top_mass[pos] = m;
        top_idx[pos] = idx;
    }

    const out = try gpa.alloc(PrefixExpertEntry, top_n);
    errdefer gpa.free(out);
    const max_m: f32 = if (top_n > 0 and top_mass[0] > 0) @floatFromInt(top_mass[0]) else 1.0;
    for (0..top_n) |i| {
        const idx = top_idx[i];
        const l = std.math.cast(u10, idx / n_experts) orelse return error.Overflow;
        const e = std.math.cast(u12, idx % n_experts) orelse return error.Overflow;
        const norm: f32 = @as(f32, @floatFromInt(top_mass[i])) / max_m;
        const q9: u9 = @intFromFloat(std.math.clamp(@round(norm * 511.0), 1.0, 511.0));
        out[i] = .{
            .layer = l,
            .expert = e,
            .was_hot = if (h_slot_map[idx] >= 0) 1 else 0,
            .mass_q9 = q9,
        };
    }
    return out;
}
