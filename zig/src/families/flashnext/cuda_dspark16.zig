//! Native Jetson AGX Thor (sm_110a) Q4-DSpark-16 + WideEngram-56 + INT8 DP4A Markov external drafter.
//! Implements TensorFold's `lanes.drafter.Drafter` VTable over `thor_dspark16.fatbin` loaded via
//! `cuda.Module.loadExternal(d, "thor_dspark16", fallback_dir)`.
//! Adapted from ALDRISE qwen4-spark (Apache-2.0):
//!   - 5-layer 3-bit Had-32 block-diffusion backbone (`block_size = 16`, causal SWA=2048 ring KV)
//!   - Dual conditioning: `fc(tap5)` (`[2048, 10240]`) + `fc_hc4(hn_buf)` (`[2048, 8192]`) from post-L39 HC4 streams
//!   - 3-bit Had-32 32K `lm_head` + 8-table 62-bit `WideEngram-56` + Rank-256 `INT8 __dp4a` Markov head (`8.52 MB` L2-hot)
//!   - Confidence-selected dynamic verify horizon `M in {4, 6, 8, 10, 12, 16}` maximizing `E[accepted(M)] / step_ms(M)`
//!   - Strictly 0-TV exact target verification (`Plain === Spec` greedy parity).

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const lanes = @import("lanes");
const wt = @import("cuda_prompt_wt.zig");
const prompt = @import("cuda_prompt.zig");
const mtp = @import("cuda_mtp.zig");
const mtp_ops = @import("cuda_mtp_ops.zig");
const lanes_draft = @import("cuda_lanes_draft.zig");
const taps = @import("cuda_batch_taps.zig");
const Glue = @import("cuda_glue.zig").Glue;
const Tri = @import("cuda_launch.zig").Tri;
const seq_sizes = @import("cuda_seq_bytes.zig");
const window_graph = @import("cuda_window_graph.zig");

pub const Cost = lanes.config.Cost;

// ---- Binary Formats (100% layout-compatible with ALDRISE include/q4_dspark16_loader.h) ---------

pub const Q3_MAGIC: u64 = 0x5134445350313601; // "Q4DSP16\x01"
pub const MK8_MAGIC: u64 = 0x51344D4B49380100; // "Q4MKI8\x01\x00"

pub const Q3BinHeader = extern struct {
    magic: u64,
    num_layers: u32,
    draft_vocab_size: u32,
    has_fc_finalx: u32,
    has_fc_hc4: u32,
    num_tensors: u32,
    reserved: u32,
};

pub const Q3TensorEntry = extern struct {
    name: [64]u8,
    rows: u32,
    cols: u32,
    ws2: f32,
    reserved: u32,
    q3_bytes: u64,
    s3_bytes: u64,
};

pub const Mk8BinHeader = extern struct {
    magic: u64,
    vocab_size: u32,
    rank: u32,
    reserved0: u32,
    reserved1: u32,
};

comptime {
    if (@sizeOf(Q3BinHeader) != 32) @compileError("Q3BinHeader must be 32 bytes");
    if (@sizeOf(Q3TensorEntry) != 96) @compileError("Q3TensorEntry must be 96 bytes");
    if (@sizeOf(Mk8BinHeader) != 24) @compileError("Mk8BinHeader must be 24 bytes");
}

pub const Q3TensorView = struct {
    name: []const u8,
    rows: u32,
    cols: u32,
    ws2: f32,
    q3: []const u8,
    s3: []const u8,
};

pub const Q3Parsed = struct {
    header: Q3BinHeader,
    tensors: []Q3TensorView,

    pub fn deinit(self: *Q3Parsed, gpa: std.mem.Allocator) void {
        gpa.free(self.tensors);
        self.tensors = &.{};
    }

    pub fn find(self: *const Q3Parsed, name: []const u8) ?*const Q3TensorView {
        for (self.tensors) |*t| if (std.mem.eql(u8, t.name, name)) return t;
        return null;
    }
};

pub const Mk8Parsed = struct {
    header: Mk8BinHeader,
    q8: []const u8,
    scales: []const u8,
};

fn readU32(bytes: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, bytes[off..][0..4], .little);
}

fn readU64(bytes: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, bytes[off..][0..8], .little);
}

fn readF32(bytes: []const u8, off: usize) f32 {
    return @bitCast(readU32(bytes, off));
}

pub fn parseQ3Bytes(gpa: std.mem.Allocator, bytes: []const u8) !Q3Parsed {
    if (bytes.len < @sizeOf(Q3BinHeader)) return error.BadDsparkQ3File;
    const hdr: Q3BinHeader = .{
        .magic = readU64(bytes, 0),
        .num_layers = readU32(bytes, 8),
        .draft_vocab_size = readU32(bytes, 12),
        .has_fc_finalx = readU32(bytes, 16),
        .has_fc_hc4 = readU32(bytes, 20),
        .num_tensors = readU32(bytes, 24),
        .reserved = readU32(bytes, 28),
    };
    if (hdr.magic != Q3_MAGIC or hdr.num_tensors == 0 or hdr.num_tensors > 256) return error.BadDsparkQ3File;
    const tensors = try gpa.alloc(Q3TensorView, hdr.num_tensors);
    errdefer gpa.free(tensors);

    var off: usize = @sizeOf(Q3BinHeader);
    for (tensors) |*out| {
        if (off + @sizeOf(Q3TensorEntry) > bytes.len) return error.BadDsparkQ3File;
        const name_raw = bytes[off..][0..64];
        const name_len = std.mem.indexOfScalar(u8, name_raw, 0) orelse 64;
        const rows = readU32(bytes, off + 64);
        const cols = readU32(bytes, off + 68);
        const ws2 = readF32(bytes, off + 72);
        const q3_bytes_u64 = readU64(bytes, off + 80);
        const s3_bytes_u64 = readU64(bytes, off + 88);
        off += @sizeOf(Q3TensorEntry);

        const q3_bytes = std.math.cast(usize, q3_bytes_u64) orelse return error.BadDsparkQ3File;
        const s3_bytes = std.math.cast(usize, s3_bytes_u64) orelse return error.BadDsparkQ3File;
        if ((q3_bytes & 15) != 0 or (s3_bytes & 3) != 0) return error.BadDsparkQ3File;
        if (q3_bytes > bytes.len - off) return error.BadDsparkQ3File;
        const q3 = bytes[off..][0..q3_bytes];
        off += q3_bytes;
        if (s3_bytes > bytes.len - off) return error.BadDsparkQ3File;
        const s3 = bytes[off..][0..s3_bytes];
        off += s3_bytes;

        out.* = .{
            .name = name_raw[0..name_len],
            .rows = rows,
            .cols = cols,
            .ws2 = ws2,
            .q3 = q3,
            .s3 = s3,
        };
    }
    return .{ .header = hdr, .tensors = tensors };
}

pub fn parseMk8Bytes(bytes: []const u8) !Mk8Parsed {
    if (bytes.len < @sizeOf(Mk8BinHeader)) return error.BadDsparkMk8File;
    const hdr: Mk8BinHeader = .{
        .magic = readU64(bytes, 0),
        .vocab_size = readU32(bytes, 8),
        .rank = readU32(bytes, 12),
        .reserved0 = readU32(bytes, 16),
        .reserved1 = readU32(bytes, 20),
    };
    if (hdr.magic != MK8_MAGIC or hdr.vocab_size == 0 or hdr.rank == 0) return error.BadDsparkMk8File;
    const q8_bytes = std.math.mul(usize, hdr.vocab_size, hdr.rank) catch return error.BadDsparkMk8File;
    const sc_bytes = std.math.mul(usize, hdr.vocab_size, 4) catch return error.BadDsparkMk8File;
    const need = @sizeOf(Mk8BinHeader) + q8_bytes + sc_bytes;
    if (bytes.len < need) return error.BadDsparkMk8File;
    return .{
        .header = hdr,
        .q8 = bytes[@sizeOf(Mk8BinHeader)..][0..q8_bytes],
        .scales = bytes[@sizeOf(Mk8BinHeader) + q8_bytes ..][0..sc_bytes],
    };
}

pub fn parseSubVocabBytes(bytes: []const u8) ![]align(1) const i32 {
    if (bytes.len == 0 or (bytes.len & 3) != 0) return error.BadDsparkSubVocabFile;
    return std.mem.bytesAsSlice(i32, bytes);
}

// ---- Exact 62-bit WideEngram-56 Hashing (bit-exact to q4_dspark16_loader.h & thor_dspark16.cu) -

pub const MASK62: u64 = 0x3FFFFFFFFFFFFFFF;

pub fn engramMix62(x_in: u64, p1: u64, p2: u64, slot_mask: u64) u64 {
    var x = (x_in *% p1) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    x = (x *% p2) & MASK62;
    x = (x ^ (x >> 25)) & MASK62;
    return x & slot_mask;
}

pub fn engramChain62(prev_key: u64, tok18: u64, seed: u64, mul: u64) u64 {
    var x = ((prev_key ^ seed) *% mul) & MASK62;
    x = (x ^ (x >> 29)) & MASK62;
    return (x ^ tok18) & MASK62;
}

pub const EngramHashes56 = struct {
    h3a: u32,
    h3b: u32,
    h4a: u32,
    h4b: u32,
    h5a: u32,
    h5b: u32,
    h6a: u32,
    h6b: u32,
};

pub fn computeEngramHashes56(t5: i32, t4: i32, t3: i32, t2: i32, t1: i32, slots_34: u32, slots_56: u32) EngramHashes56 {
    const sm34: u64 = @as(u64, slots_34 - 1);
    const sm56: u64 = @as(u64, slots_56 - 1);
    const a1: u64 = @as(u64, @bitCast(@as(i64, t1))) & 0x3FFFF;
    const a2: u64 = @as(u64, @bitCast(@as(i64, t2))) & 0x3FFFF;
    const a3: u64 = @as(u64, @bitCast(@as(i64, t3))) & 0x3FFFF;
    const a4: u64 = @as(u64, @bitCast(@as(i64, t4))) & 0x3FFFF;
    const a5: u64 = @as(u64, @bitCast(@as(i64, t5))) & 0x3FFFF;

    const key2: u64 = (a2 << 18) | a1;
    const key3: u64 = (a3 << 36) | key2;
    const key4: u64 = engramChain62(key3, a4, 0x243F6A8885A308D3, 0x13198A2E03707345);
    const key5: u64 = engramChain62(key4, a5, 0x2B7E151628AED2A7, 0x3C6EF372FE94F82B);

    return .{
        .h3a = @intCast(engramMix62(key2 ^ 0x1A2B3C4D5E6F7081, 0x2545F4914F6CDD1D, 0x369DEA0F31A53F85, sm34)),
        .h3b = @intCast(engramMix62(key2 ^ 0x2938475610293847, 0x1D8E4E27C47D124F, 0x27BB2EE687B0B0FD, sm34)),
        .h4a = @intCast(engramMix62(key3 ^ 0x3141592653589793, 0x21F0AAAD1B873593, 0x1E35A7BD29A5B7C5, sm34)),
        .h4b = @intCast(engramMix62(key3 ^ 0x0F1E2D3C4B5A6978, 0x3243F6A8885A308D, 0x13198A2E03707345, sm34)),
        .h5a = @intCast(engramMix62(key4 ^ 0x1428571428571429, 0x2A5B7C9D1E3F5071, 0x3719283746556473, sm56)),
        .h5b = @intCast(engramMix62(key4 ^ 0x2F1E0D9C8B7A6957, 0x19B8A79685746351, 0x2C3D4E5F60718293, sm56)),
        .h6a = @intCast(engramMix62(key5 ^ 0x336699CCFF001123, 0x2718281828459045, 0x1618033988749895, sm56)),
        .h6b = @intCast(engramMix62(key5 ^ 0x0D1E2F3A4B5C6D79, 0x3579BDF13579BDF1, 0x1F2E3D4C5B6A7987, sm56)),
    };
}

// ---- Config.json Parser & Detection ------------------------------------------------------------

pub const Config = struct {
    num_layers: u32 = 5,
    hidden_size: u32 = 2048,
    intermediate_size: u32 = 6144,
    num_heads: u32 = 16,
    num_kv_heads: u32 = 2,
    head_dim: u32 = 128,
    vocab_size: u32 = 248320,
    draft_vocab_size: u32 = 32768,
    block_size: u32 = 16,
    sliding_window: u32 = 2048,
    mask_token_id: u32 = 248077,
    selector_rank: u32 = 256,
    engram_slots_34: u32 = 524288,
    engram_slots_56: u32 = 524288,
    engram_gate_dim: u32 = 64,
    is_causal: bool = true,
    rms_norm_eps: f32 = 1e-6,
    taps: [8]u32 = .{ 19, 23, 27, 31, 35, 0, 0, 0 },
    n_taps: usize = 5,
};

fn jsonU32(obj: std.json.ObjectMap, key: []const u8, default: u32) u32 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else default,
        else => default,
    };
}

fn jsonF32(obj: std.json.ObjectMap, key: []const u8, default: f32) f32 {
    const v = obj.get(key) orelse return default;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => default,
    };
}

pub fn parseConfigJson(gpa: std.mem.Allocator, text: []const u8) !Config {
    var cfg: Config = .{};
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadDsparkConfig;
    const obj = parsed.value.object;
    cfg.num_layers = jsonU32(obj, "num_hidden_layers", cfg.num_layers);
    cfg.hidden_size = jsonU32(obj, "hidden_size", cfg.hidden_size);
    cfg.intermediate_size = jsonU32(obj, "intermediate_size", cfg.intermediate_size);
    cfg.num_heads = jsonU32(obj, "num_attention_heads", cfg.num_heads);
    cfg.num_kv_heads = jsonU32(obj, "num_key_value_heads", cfg.num_kv_heads);
    cfg.head_dim = jsonU32(obj, "head_dim", cfg.head_dim);
    cfg.vocab_size = jsonU32(obj, "vocab_size", cfg.vocab_size);
    cfg.draft_vocab_size = jsonU32(obj, "draft_vocab_size", cfg.draft_vocab_size);
    cfg.block_size = jsonU32(obj, "block_size", cfg.block_size);
    cfg.sliding_window = jsonU32(obj, "sliding_window", cfg.sliding_window);
    cfg.mask_token_id = jsonU32(obj, "mask_token_id", cfg.mask_token_id);
    cfg.selector_rank = jsonU32(obj, "selector_rank", cfg.selector_rank);
    cfg.engram_slots_34 = jsonU32(obj, "engram_slots", cfg.engram_slots_34);
    cfg.engram_slots_56 = jsonU32(obj, "engram_slots_56", cfg.engram_slots_56);
    cfg.engram_gate_dim = jsonU32(obj, "engram_gate_dim", cfg.engram_gate_dim);
    cfg.rms_norm_eps = jsonF32(obj, "rms_norm_eps", cfg.rms_norm_eps);
    if (obj.get("is_causal")) |v| if (v == .bool) {
        cfg.is_causal = v.bool;
    };
    if (obj.get("dflash_config")) |dc| if (dc == .object) {
        if (dc.object.get("mask_token_id")) |v| if (v == .integer and v.integer >= 0) {
            cfg.mask_token_id = @intCast(v.integer);
        };
        if (dc.object.get("target_capture_layer_ids") orelse dc.object.get("target_layer_ids")) |arr| if (arr == .array) {
            const n = @min(arr.array.items.len, cfg.taps.len);
            if (n > 0) {
                cfg.n_taps = n;
                for (arr.array.items[0..n], 0..) |item, i| {
                    if (item == .integer and item.integer >= 1) {
                        // TensorFold captures after layer (L - 1); ALDRISE lists 1-based capture layer IDs [20, 24, 28, 32, 36] -> [19, 23, 27, 31, 35].
                        cfg.taps[i] = @intCast(item.integer - 1);
                    }
                }
            }
        };
    };
    return cfg;
}

pub fn envDir() ?[]const u8 {
    const raw = std.c.getenv("TF_THOR_DSPARK16_DIR") orelse return null;
    const s = std.mem.span(raw);
    return if (s.len > 0) s else null;
}

fn fileExists(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8) bool {
    const path = std.fs.path.join(gpa, &.{ dir, name }) catch return false;
    defer gpa.free(path);
    const f = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

/// True when `dir` holds a Q4-DSpark-16 checkpoint (3-bit Had-32 + INT8 DP4A Markov + 32K subvocab).
pub fn declared(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    return fileExists(gpa, io, dir, "q4_dspark16_3bit_had32.bin") and
        fileExists(gpa, io, dir, "q4_dspark16_markov_int8.bin") and
        fileExists(gpa, io, dir, "vocab_q4_dspark_32768.bin");
}

// ---- Confidence-Selected Dynamic Verify Horizon (M in {4, 6, 8, 10, 12, 16}) --------------------

pub const conf_horizons = [_]u32{ 4, 6, 8, 10, 12, 16 };

pub fn confHorizonMode() u8 {
    // 0 = disabled (uniform prior), 1 = calibrated ALDRISE survival curve to lanes allocator (default),
    // 2 = calibrated survival + hard cutoff at selectConfidenceHorizon M in {4,6,8,10,12,16}.
    const raw = std.c.getenv("TF_THOR_DSPARK_CONF_M") orelse return 1;
    const s = std.mem.span(raw);
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false")) return 0;
    if (std.mem.eql(u8, s, "2") or std.mem.eql(u8, s, "cut")) return 2;
    return 1;
}

pub fn calibrateConfProb(p_raw: f32, temp: f32) f64 {
    // Exact ALDRISE V5.9.2 temperature-calibrated acceptance mapping: q = min(1, scale * p^gamma).
    const t_eff: f64 = if (temp > 0.0) @floatCast(temp) else 0.15;
    var eff_scale: f64 = 0.96;
    var eff_gamma: f64 = 0.75;
    if (t_eff > 0.35 and t_eff <= 0.70) {
        const u = (t_eff - 0.35) / 0.35;
        eff_scale = 0.96 - 0.04 * u;
        eff_gamma = 0.75 + 0.18 * u;
    } else if (t_eff > 0.70) {
        const u = @min(1.0, (t_eff - 0.70) / 0.35);
        eff_scale = 0.92 - 0.03 * u;
        eff_gamma = 0.93 + 0.10 * u;
    }
    const p = @min(1.0, @max(1e-4, @as(f64, p_raw)));
    return @min(1.0, eff_scale * std.math.pow(f64, p, eff_gamma));
}

fn lookupWindowMs(costs: []const Cost, width: u32) f64 {
    if (costs.len == 0) {
        // Calibrated Jetson AGX Thor default curve (1..16 rows, Head2+graph).
        return 11.5 + 0.42 * @as(f64, @floatFromInt(width -| 1));
    }
    if (width <= costs[0].width) return costs[0].ms;
    for (costs[0 .. costs.len - 1], costs[1..]) |a, b| {
        if (width <= b.width) {
            const span: f64 = @floatFromInt(@max(@as(u32, 1), b.width - a.width));
            return a.ms + (b.ms - a.ms) * @as(f64, @floatFromInt(width - a.width)) / span;
        }
    }
    const last = costs[costs.len - 1];
    if (costs.len >= 2) {
        const prev = costs[costs.len - 2];
        const slope = (last.ms - prev.ms) / @as(f64, @floatFromInt(@max(@as(u32, 1), last.width - prev.width)));
        return last.ms + @max(0.05, slope) * @as(f64, @floatFromInt(width - last.width));
    }
    return last.ms;
}

/// Choose the optimal verify window `M in {4, 6, 8, 10, 12, 16}` (clamped to `<= max_depth + 1`)
/// maximizing `E[accepted(M)] / (verify_ms(M) + draft_ms)` using ALDRISE calibrated survival probabilities.
pub fn selectConfidenceHorizon(
    conf_probs: []const f32,
    limit_depth: u32,
    window_costs: []const Cost,
    draft_ms: f64,
    temp: f32,
    surv_out: ?[]f64,
) u32 {
    const n_eff: usize = @min(conf_probs.len, @as(usize, limit_depth));
    if (n_eff == 0) return 1;
    var surv: [16]f64 = @splat(0.0);
    var prod: f64 = 1.0;
    for (0..n_eff) |j| {
        const q = calibrateConfProb(conf_probs[j], temp);
        prod *= q;
        surv[j] = prod;
        if (surv_out) |out| if (j < out.len) {
            out[j] = prod;
        };
    }

    const max_m: u32 = @intCast(n_eff + 1);
    var best_m: u32 = @min(@as(u32, 4), max_m);
    var best_tps: f64 = -1.0;
    for (conf_horizons) |cand| {
        if (cand > max_m) continue;
        var expected: f64 = 1.0; // bonus token
        for (0..cand - 1) |j| expected += surv[j];
        const step_ms = @max(0.1, lookupWindowMs(window_costs, cand) + draft_ms);
        const tps = expected / step_ms;
        if (tps > best_tps) {
            best_tps = tps;
            best_m = cand;
        }
    }
    // Also check exact max_m if it falls outside the preset set (e.g. small depth=2 or 7).
    if (best_tps < 0.0) {
        best_m = max_m;
    }
    return best_m;
}

/// Build the exact 5-token rolling history `{t5, t4, t3, t2, anchor}` for WideEngram-56 + Markov.
pub fn buildHist5(tokens: []const u32, pending: u32, position: u64) [5]i32 {
    var out: [5]i32 = @splat(@intCast(pending));
    if (tokens.len == 0) return out;
    const includes_pending = tokens.len >= position and position > 0;
    if (includes_pending) {
        const n = tokens.len;
        for (0..5) |i| {
            const idx = if (n + i >= 5) n + i - 5 else 0;
            out[i] = @intCast(tokens[idx]);
        }
    } else {
        const n = tokens.len;
        for (0..4) |i| {
            const idx = if (n + i >= 4) n + i - 4 else 0;
            out[i] = @intCast(tokens[idx]);
        }
        out[4] = @intCast(pending);
    }
    return out;
}

// ---- GPU Module, Weights, Scratch, Per-Stream KV Ring & Drafter Implementation -----------------

const max_layers = 8;
const max_block = 16;
const max_depth: u32 = max_block - 1;
const absorb_tile: usize = 24;
const ring_cap: usize = 2048;
const attn_splits: usize = 16;
pub const batch_max_lanes: usize = 64;
pub const default_batched_uniform_b: usize = 8;
pub const default_batched_c64_depth: u32 = 3;
const batch_absorb_tile: usize = 512;
const batch_pin_absorb_off: usize = 0;
const batch_pin_hold_off: usize = 49152; // strictly disjoint from absorb DMA region (48 KiB each, 96 KiB total)
const batch_pin_bytes: usize = 98304;

// ---- V14-P1B Batched CUDA ABI Descriptors (must match static_asserts in thor_dspark16.cu) ------

pub const DsparkAbsorbRow = extern struct {
    tap_ring: u64 = 0,
    hc4_row: u64 = 0,
    kv_ring: u64 = 0,
    src_pos: i64 = 0,
    dst_pos: i64 = 0,
};

pub const DsparkAttnLane = extern struct {
    kv_ring: u64 = 0,
    anchor_pos: i64 = 0,
    bs: i32 = 0,
    eff_swa: i32 = 0,
    _pad0: i32 = 0,
    _pad1: i32 = 0,
};

pub const DsparkHeadLane = extern struct {
    seed: u64 = 0,
    step_idx: u64 = 0,
    temp: f32 = 0.0,
    inv_temp: f32 = 1.0,
    top_p: f32 = 1.0,
    top_k: i32 = 0,
    depth: i32 = 0,
    _pad: i32 = 0,
};

comptime {
    if (@sizeOf(DsparkAbsorbRow) != 40) @compileError("DsparkAbsorbRow must be 40 bytes");
    if (@sizeOf(DsparkAttnLane) != 32) @compileError("DsparkAttnLane must be 32 bytes");
    if (@sizeOf(DsparkHeadLane) != 40) @compileError("DsparkHeadLane must be 40 bytes");
}

/// Pure V14-P1 per-stream synchronization & transition state between Q4-DSpark-16 (`B < min_b`) and Batched MTP (`B >= min_b`).
/// Guarantees zero stale KV reads across arbitrary dynamic batch-width transitions (`B=1 -> B=8 -> B=1`).
pub const StreamSyncState = struct {
    mtp_synced: bool = false,
    dspark_synced: bool = false,
    ctx_min_pos: i64 = -1,

    pub fn onPrefill(self: *StreamSyncState, first_pos: i64, mtp_warmed: bool) void {
        if (self.ctx_min_pos < 0 or first_pos < self.ctx_min_pos) self.ctx_min_pos = first_pos;
        self.dspark_synced = true;
        self.mtp_synced = mtp_warmed;
    }

    /// Prepare MTP KV cache before a Batched MTP step: resets stale/overflowing KV cache cleanly to 0.
    pub fn shouldResetMtpKv(self: *const StreamSyncState, cur_len: usize, incoming: usize, cap: usize) bool {
        if (!self.mtp_synced) return true;
        return cur_len + incoming + max_depth > cap;
    }

    pub fn onFinishMtp(self: *StreamSyncState) void {
        self.mtp_synced = true;
        self.dspark_synced = false;
    }

    pub fn onEnterDsparkAbsorb(self: *StreamSyncState, first_pos: i64) void {
        if (!self.dspark_synced or self.ctx_min_pos < 0 or first_pos < self.ctx_min_pos) {
            self.ctx_min_pos = first_pos;
        }
        self.dspark_synced = true;
        self.mtp_synced = false;
    }

    pub fn onEnterDsparkHold(self: *StreamSyncState) void {
        self.mtp_synced = false;
    }

    pub fn effectiveSwa(self: *const StreamSyncState, anchor_pos: i64, sliding_window: u32) u32 {
        if (!self.dspark_synced) return 1;
        if (self.ctx_min_pos > 0 and anchor_pos >= self.ctx_min_pos) {
            const avail: i64 = (anchor_pos - self.ctx_min_pos) + 1;
            return @intCast(@min(@as(i64, @intCast(sliding_window)), @max(@as(i64, 1), avail)));
        }
        return sliding_window;
    }
};

/// Populate held tokens & cumulative survival probabilities from a Batched MTP chain, zero-prob padding
/// to `req_depth` so `heldFn` never raises `TooFewHeldDrafts` when MTP confidence stop cuts early.
pub fn packMtpHeldChain(
    dst_toks: []u32,
    dst_probs: []f64,
    chain_toks: []const u32,
    chain_probs: []const f64,
    pending: u32,
    req_depth: u32,
) struct { held_depth: u32, chosen_m: u32 } {
    const d_eff: usize = @min(@as(usize, req_depth), @min(dst_toks.len, dst_probs.len));
    const keep_n: usize = @min(chain_toks.len, @min(chain_probs.len, d_eff));
    var prod: f64 = 1.0;
    for (0..keep_n) |j| {
        dst_toks[j] = chain_toks[j];
        prod *= @min(1.0, @max(0.0, chain_probs[j]));
        dst_probs[j] = prod;
    }
    for (keep_n..d_eff) |j| {
        dst_toks[j] = pending;
        dst_probs[j] = 0.0;
    }
    return .{ .held_depth = @intCast(d_eff), .chosen_m = @intCast(keep_n + 1) };
}

pub const RoundDispatch = enum(u8) {
    mtp_batched,
    dspark_batched,
    dspark_serial,
};

pub fn planRoundDispatch(
    mode: lanes_draft.HybridMode,
    mtp_min_b: usize,
    has_mtp: bool,
    has_batch_kernels: bool,
    holds_len: usize,
) RoundDispatch {
    if (lanes_draft.routeToMtp(mode, holds_len, mtp_min_b) and has_mtp and holds_len <= mtp_ops.max_lanes) {
        return .mtp_batched;
    }
    if (mode == .batched_dspark and has_batch_kernels and holds_len >= 2) {
        return .dspark_batched;
    }
    return .dspark_serial;
}

/// Shared hold dispatch loop exercised by both production `DSpark16` and host unit tests verifying
/// `1` batched sync vs `64` serial syncs at `C=64`.
pub fn dispatchHolds(
    comptime Runner: type,
    runner: *Runner,
    mode: lanes_draft.HybridMode,
    has_batch_kernels: bool,
    n_holds: usize,
) !void {
    if (n_holds == 0) return;
    if (mode == .batched_dspark and has_batch_kernels and n_holds >= 2) {
        var at: usize = 0;
        while (at < n_holds) {
            const take = @min(batch_max_lanes, n_holds - at);
            if (take >= 2) {
                try runner.holdBatchSlice(at, at + take);
            } else {
                try runner.holdSingle(at);
            }
            at += take;
        }
        return;
    }
    for (0..n_holds) |i| try runner.holdSingle(i);
}

pub fn parseUniformMinB(raw: ?[]const u8) usize {
    const s = raw orelse return default_batched_uniform_b;
    const trimmed = std.mem.trim(u8, s, " \t");
    if (trimmed.len == 0) return default_batched_uniform_b;
    if (std.mem.eql(u8, trimmed, "0") or std.mem.eql(u8, trimmed, "false") or std.mem.eql(u8, trimmed, "off")) return 0;
    const v = std.fmt.parseInt(usize, trimmed, 10) catch return default_batched_uniform_b;
    if (v == 0) return 0;
    return @max(@as(usize, 2), @min(batch_max_lanes, v));
}

pub fn parseDsparkC64Depth(dspark_raw: ?[]const u8, shared_raw: ?[]const u8) u32 {
    if (dspark_raw) |r| {
        const trimmed = std.mem.trim(u8, r, " \t");
        if (std.fmt.parseInt(u32, trimmed, 10)) |v| return @max(@as(u32, 1), @min(max_depth, v)) else |_| {}
    }
    if (shared_raw) |r| {
        const trimmed = std.mem.trim(u8, r, " \t");
        if (std.fmt.parseInt(u32, trimmed, 10)) |v| return @max(@as(u32, 1), @min(max_depth, v)) else |_| {}
    }
    return default_batched_c64_depth;
}

/// True when wide batched Q4-DSpark-16 should hold & verify uniform per-stream depth across all lanes,
/// bypassing per-stream variable `conf_m` survival curves so `SharedKey` graph cache hits 1 constant shape.
pub fn useUniformDepth(mode: lanes_draft.HybridMode, uniform_min_b: usize, b_cnt: usize) bool {
    return mode == .batched_dspark and uniform_min_b > 0 and b_cnt >= uniform_min_b;
}

// ---- V16.1 / V16.2 Batched Prefill Absorb Policy (TF_THOR_V161_PREFILL_MANY=1 / TF_THOR_V162_PREFILL_MANY=1) ---

pub const v161_prefill_many_env = "TF_THOR_V161_PREFILL_MANY";
pub const v162_prefill_many_env = "TF_THOR_V162_PREFILL_MANY";

pub fn parseV161PrefillMany(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

pub fn parseV162PrefillMany(raw: ?[]const u8) bool {
    return parseV161PrefillMany(raw);
}

pub fn prefillManyActiveFor(v161_raw: ?[]const u8, v162_raw: ?[]const u8) bool {
    return parseV161PrefillMany(v161_raw) or parseV162PrefillMany(v162_raw);
}

fn prefillManyEnabled() bool {
    const v161 = if (std.c.getenv(v161_prefill_many_env)) |v| std.mem.span(v) else null;
    const v162 = if (std.c.getenv(v162_prefill_many_env)) |v| std.mem.span(v) else null;
    return prefillManyActiveFor(v161, v162);
}

pub const AbsorbDispatch = enum(u8) {
    serial,
    batched_dspark,
    skip_dspark_mtp_only,
};

/// Pure prefill-absorb dispatch planner for `DSpark16.absorbFn` (host-testable without GPU):
/// - Default OFF (`v161_many == false`) or solo (`items_len < 2`): exact legacy `.serial`.
/// - V16.1 ON + `hybrid_mtp` when `prefillMany` skipped unused DSpark taps (`items_len >= skip_min_lanes`):
///   `.skip_dspark_mtp_only` (avoids reading unpopulated tap rings; batches MTP warm-up via `forwardHeadMany`).
/// - V16.1 ON + batch kernels present (`batched_dspark` or narrow `hybrid_mtp`): `.batched_dspark` (1 batched `absorbBatch`).
pub fn planAbsorbDispatch(
    v161_many: bool,
    mode: lanes_draft.HybridMode,
    has_bk: bool,
    has_mtp: bool,
    skip_min_lanes: usize,
    items_len: usize,
    all_prompt: bool,
) AbsorbDispatch {
    if (!v161_many or items_len < 2) return .serial;
    if (all_prompt and mode == .hybrid_mtp and has_mtp and skip_min_lanes > 0 and items_len >= skip_min_lanes) {
        return .skip_dspark_mtp_only;
    }
    if (has_bk) return .batched_dspark;
    return .serial;
}

// ---- V16.5 DSpark-16 Opt-In Levers (Default OFF = Exact V16.4 Behavior) -----------------------

pub const v165_mma_topk_env = "TF_THOR_V165_DSPARK_MMA_TOPK";
pub const v165_kv_pool_env = "TF_THOR_V165_DSPARK_KV_POOL";
pub const kv_ring_pool_cap: usize = batch_max_lanes;

pub fn parseV165Flag(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.ascii.eqlIgnoreCase(t, "true") or std.ascii.eqlIgnoreCase(t, "on");
}

// ---- V16.6-B3 Multimodal DSpark-16 Prefill Fast Path (Default OFF = Exact V16.5 Behavior) ------
//   (a) Single-token multimodal requests (`images.len > 0` and `max_new <= 1`): skip DSpark-16 KV init &
//       prefill absorb completely (zero speculative rounds can run -> 100% exact, 0 B alloc, 0 launches).
//   (b) Multi-token multimodal requests (`images.len > 0` and `max_new > 1`): route solo prefill absorb
//       (`effective_rows > absorb_tile`) through `absorbBatch` (`tile=512`, MXFP8 tcgen05 when loaded)
//       instead of serial `absorbOne` (`tile=24`, ~595 `m24` launches), keeping full 2048-tok SWA & Plain==Spec.
//   All text-only requests (`images.len == 0`) remain 100% untouched / bit-identical.
pub const v166_dspark_media_fast_env = "TF_THOR_V166_DSPARK_MEDIA_FAST";

pub fn dsparkMediaFastEnabledFor(raw: ?[]const u8) bool {
    return parseV165Flag(raw);
}

fn dsparkMediaFastEnabled() bool {
    const raw = if (std.c.getenv(v166_dspark_media_fast_env)) |v| std.mem.span(v) else null;
    return dsparkMediaFastEnabledFor(raw);
}

pub fn shouldSkipMediaSingleTokenAbsorb(fast_on: bool, is_prompt: bool, has_images: bool, max_new: u32) bool {
    return fast_on and is_prompt and has_images and max_new <= 1;
}

pub fn effectiveAbsorbRows(total: usize, has_explicit_rows: bool) usize {
    if (total == 0) return 0;
    const skip: usize = if (!has_explicit_rows and total > ring_cap) total - ring_cap else 0;
    return total - skip;
}

pub fn shouldUseMediaBatchAbsorb(
    fast_on: bool,
    has_bk: bool,
    is_prompt: bool,
    has_images: bool,
    max_new: u32,
    effective_rows: usize,
) bool {
    return fast_on and has_bk and is_prompt and has_images and max_new > 1 and effective_rows > absorb_tile;
}

// ---- V15-C3 DSpark-16 MXFP8 tcgen05 Batch Config, Layout & Pure Helpers ------------------------

pub const default_v15_mx8_min_m: usize = 64;
pub const mx8_workspace_bytes: usize = 32 << 20;
pub const mx8_max_act_m: usize = 1024;
pub const mx8_buckets = [_]u64{ 64, 128, 192, 256 };
pub const mx8_prewarm_ms = [_]u64{ 64, 80, 96, 128, 144, 160, 192, 256 };
pub const conv_prewarm_ms = [_]u64{ 32, 48, 56, 64, 80, 96, 128, 144, 160, 192, 256 };

pub fn parseV15Mx8Enabled(raw: ?[]const u8) bool {
    const s = raw orelse return false;
    const t = std.mem.trim(u8, s, " \t\r\n");
    return std.mem.eql(u8, t, "1") or std.mem.eql(u8, t, "true") or std.mem.eql(u8, t, "on");
}

pub fn parseV15Mx8MinM(raw: ?[]const u8) usize {
    const s = raw orelse return default_v15_mx8_min_m;
    const t = std.mem.trim(u8, s, " \t\r\n");
    const v = std.fmt.parseInt(usize, t, 10) catch return default_v15_mx8_min_m;
    return @max(@as(usize, 16), @min(@as(usize, 512), v));
}

pub fn parseV15Mx8Autotune(raw: ?[]const u8) bool {
    const s = raw orelse return true;
    const t = std.mem.trim(u8, s, " \t\r\n");
    if (std.mem.eql(u8, t, "0") or std.mem.eql(u8, t, "false") or std.mem.eql(u8, t, "off")) return false;
    return true;
}

pub fn up256(n: usize) usize {
    return (n + 255) & ~@as(usize, 255);
}

pub fn alignUp16(m: usize) usize {
    return (m + 15) & ~@as(usize, 15);
}

/// Map padded row count `m_pad` to one of the 4 load-time autotuned cuBLASLt buckets `{64, 128, 192, 256}`.
pub fn mx8Bucket(m_pad: usize) u64 {
    if (m_pad <= 64) return 64;
    if (m_pad <= 128) return 128;
    if (m_pad <= 192) return 192;
    return 256;
}

/// Pure host mirror of `ds_sf_swizzle_128x4` / `rht4_epi::sf_swizzle_128x4`.
pub fn sfSwizzle128x4(row: usize, col: usize, cp: usize) usize {
    return ((((row >> 7) * (cp >> 2) + (col >> 2)) << 9) +
        ((row & 31) << 4) + (((row >> 5) & 3) << 2) + (col & 3));
}

pub const Mx8WeightLayout = struct {
    sf_off: usize,
    total: usize,
    cp: usize,
    rp_n: usize,
};

pub fn mx8WeightLayout(n: usize, k: usize) Mx8WeightLayout {
    const cp = ((k / 32) + 3) & ~@as(usize, 3);
    const rp_n = (n + 127) & ~@as(usize, 127);
    const sf_off = up256(n * k);
    return .{ .sf_off = sf_off, .total = sf_off + up256(rp_n * cp), .cp = cp, .rp_n = rp_n };
}

pub const Mx8ActLayout = struct {
    sf_off: usize,
    total: usize,
    cp: usize,
    rp_m: usize,
};

pub fn mx8ActLayout(m_pad: usize, k: usize) Mx8ActLayout {
    const cp = ((k / 32) + 3) & ~@as(usize, 3);
    const rp_m = (m_pad + 127) & ~@as(usize, 127);
    const sf_off = up256(m_pad * k);
    return .{ .sf_off = sf_off, .total = sf_off + up256(rp_m * cp), .cp = cp, .rp_m = rp_m };
}

/// Zero-copy KV-only slice offsets inside unpacked MXFP8 `w_qkv [q_rows + kv_rows, hidden_size]`.
/// Because `q_rows` (2048) is a multiple of 128, both `q_off` and `128x4` swizzled `sf_off` are exact & 256B-aligned.
pub fn mx8KvSliceOffsets(hq: usize, hkv: usize, head_dim: usize, hidden_size: usize) struct { q_off: usize, sf_off: usize, kv_rows: usize } {
    const q_rows = hq * head_dim;
    const kv_rows = 2 * hkv * head_dim;
    const cp = ((hidden_size / 32) + 3) & ~@as(usize, 3);
    std.debug.assert(q_rows % 128 == 0 and hidden_size % 128 == 0);
    return .{
        .q_off = q_rows * hidden_size,
        .sf_off = q_rows * cp,
        .kv_rows = kv_rows,
    };
}

/// Total device bytes for one-time load-time unpacked MXFP8 weights across all DSpark-16 linears (~335 MiB).
pub fn totalMx8WeightBytes(cfg: Config, has_fc_hc4: bool) usize {
    const h: usize = cfg.hidden_size;
    const inter: usize = cfg.intermediate_size;
    const qkv: usize = (@as(usize, cfg.num_heads) + 2 * @as(usize, cfg.num_kv_heads)) * @as(usize, cfg.head_dim);
    const tap_in: usize = cfg.n_taps * h;
    var sum: usize = mx8WeightLayout(h, tap_in).total;
    if (has_fc_hc4) sum += mx8WeightLayout(h, wt.wide).total;
    const per_layer: usize = mx8WeightLayout(qkv, h).total +
        mx8WeightLayout(h, h).total +
        mx8WeightLayout(2 * inter, h).total +
        mx8WeightLayout(h, inter).total;
    sum += @as(usize, cfg.num_layers) * per_layer;
    sum += mx8WeightLayout(cfg.draft_vocab_size, h).total;
    return sum;
}

fn parseEnvU32(name: [*:0]const u8, default: u32, lo: u32, hi: u32) u32 {
    const raw = std.c.getenv(name) orelse return default;
    const v = std.fmt.parseInt(u32, std.mem.trim(u8, std.mem.span(raw), " \t"), 10) catch return default;
    return @max(lo, @min(hi, v));
}

fn parseEnvF64(name: [*:0]const u8, default: f64) f64 {
    const raw = std.c.getenv(name) orelse return default;
    return std.fmt.parseFloat(f64, std.mem.trim(u8, std.mem.span(raw), " \t")) catch default;
}

fn loadDsparkFatbin(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, drafter_dir: []const u8) !cuda.Module {
    if (cuda.Module.loadExternal(d, "thor_dspark16", drafter_dir)) |m| return m else |_| {}
    if (std.process.executableDirPathAlloc(io, gpa)) |exe_dir| {
        defer gpa.free(exe_dir);
        const rels = [_][]const u8{ "fatbins", "../fatbins", "../fatbins-ext", "" };
        var path_buf: [1024]u8 = undefined;
        for (rels) |rel| {
            const cand = if (rel.len == 0)
                exe_dir
            else
                std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ exe_dir, rel }) catch continue;
            if (cuda.Module.loadExternal(d, "thor_dspark16", cand)) |m| return m else |_| {}
        }
    } else |_| {}
    return error.Invalid;
}

const Q3Weight = struct {
    q3: cuda.DeviceBuffer,
    s3: cuda.DeviceBuffer,
    ws2: f32,

    fn free(self: *Q3Weight) void {
        self.q3.free();
        self.s3.free();
    }
};

const LayerWeights = struct {
    w_qkv: Q3Weight,
    w_o: Q3Weight,
    w_gu_q3: cuda.DeviceBuffer,
    w_gu_s3: cuda.DeviceBuffer,
    w_gu_ws2: [2]f32,
    w_dn: Q3Weight,
    input_ln_w: cuda.DeviceBuffer,
    post_attn_ln_w: cuda.DeviceBuffer,
    q_norm_w: cuda.DeviceBuffer,
    k_norm_w: cuda.DeviceBuffer,
    attn_conv_base: cuda.DeviceBuffer,
    attn_conv_proj: cuda.DeviceBuffer,
    mlp_conv_base: cuda.DeviceBuffer,
    mlp_conv_proj: cuda.DeviceBuffer,

    fn free(self: *LayerWeights) void {
        self.w_qkv.free();
        self.w_o.free();
        self.w_gu_q3.free();
        self.w_gu_s3.free();
        self.w_dn.free();
        self.input_ln_w.free();
        self.post_attn_ln_w.free();
        self.q_norm_w.free();
        self.k_norm_w.free();
        self.attn_conv_base.free();
        self.attn_conv_proj.free();
        self.mlp_conv_base.free();
        self.mlp_conv_proj.free();
    }
};

const Kernels = struct {
    gather_taps_had32: cuda.Function,
    hc4_norm_had32: cuda.Function,
    add_rmsnorm_had32: cuda.Function,
    gemm_q3_m1: cuda.Function,
    gemm_q3_tc_m8: cuda.Function,
    gemm_q3_tc_m16: cuda.Function,
    gemm_q3_tc_m24: cuda.Function,
    lm_head_q3_bf16_m8: cuda.Function,
    lm_head_q3_bf16_m16: cuda.Function,
    embed_rmsnorm: cuda.Function,
    conv_proj: cuda.Function,
    conv_prepare: cuda.Function,
    conv_finish_res_norm: cuda.Function,
    prep_qkv_rope_ring: cuda.Function,
    attn_splitk_ring: cuda.Function,
    attn_merge_had32: cuda.Function,
    swiglu_had32: cuda.Function,
    had32_k2048_scaled: cuda.Function,
    prep_slot_projs: cuda.Function,
    engram56_markov_vec: cuda.Function,
    dp4a_score_topk: cuda.Function,
    topk_reduce: cuda.Function,
    prep_pass2: cuda.Function,

    fn resolve(m: cuda.Module) !Kernels {
        return .{
            .gather_taps_had32 = try m.function("tf_dspark16_gather_taps_had32"),
            .hc4_norm_had32 = try m.function("tf_dspark16_hc4_norm_had32"),
            .add_rmsnorm_had32 = try m.function("tf_dspark16_add_rmsnorm_had32"),
            .gemm_q3_m1 = try m.function("tf_dspark16_gemm_q3_m1"),
            .gemm_q3_tc_m8 = try m.function("tf_dspark16_gemm_q3_tc_m8"),
            .gemm_q3_tc_m16 = try m.function("tf_dspark16_gemm_q3_tc_m16"),
            .gemm_q3_tc_m24 = try m.function("tf_dspark16_gemm_q3_tc_m24"),
            .lm_head_q3_bf16_m8 = try m.function("tf_dspark16_lm_head_q3_bf16_m8"),
            .lm_head_q3_bf16_m16 = try m.function("tf_dspark16_lm_head_q3_bf16_m16"),
            .embed_rmsnorm = try m.function("tf_dspark16_embed_rmsnorm"),
            .conv_proj = try m.function("tf_dspark16_conv_proj"),
            .conv_prepare = try m.function("tf_dspark16_conv_prepare"),
            .conv_finish_res_norm = try m.function("tf_dspark16_conv_finish_res_norm"),
            .prep_qkv_rope_ring = try m.function("tf_dspark16_prep_qkv_rope_ring"),
            .attn_splitk_ring = try m.function("tf_dspark16_attn_splitk_ring"),
            .attn_merge_had32 = try m.function("tf_dspark16_attn_merge_had32"),
            .swiglu_had32 = try m.function("tf_dspark16_swiglu_had32"),
            .had32_k2048_scaled = try m.function("tf_dspark16_had32_k2048_scaled"),
            .prep_slot_projs = try m.function("tf_dspark16_prep_slot_projs"),
            .engram56_markov_vec = try m.function("tf_dspark16_engram56_markov_vec"),
            .dp4a_score_topk = try m.function("tf_dspark16_dp4a_score_topk"),
            .topk_reduce = try m.function("tf_dspark16_topk_reduce"),
            .prep_pass2 = try m.function("tf_dspark16_prep_pass2"),
        };
    }
};

/// V14-P1 optional batched & device-table tap kernels (resolved gracefully when new fatbin is present).
const BatchKernels = struct {
    tap_rows_lanes: cuda.Function,
    gemm_q3_tc_batch: cuda.Function,
    lm_head_q3_bf16_batch: cuda.Function,
    gather_taps_had32_batch: cuda.Function,
    hc4_norm_had32_batch: cuda.Function,
    prep_kv_rope_ring_batch: cuda.Function,
    conv_prepare_batch: cuda.Function,
    conv_finish_res_norm_batch: cuda.Function,
    prep_qkv_rope_batch: cuda.Function,
    attn_splitk_ring_batch: cuda.Function,
    had32_k2048_scaled_batch: cuda.Function,
    prep_slot_projs_batch: cuda.Function,
    engram56_markov_vec_batch: cuda.Function,
    dp4a_score_topk_batch: cuda.Function,
    topk_reduce_batch: cuda.Function,
    // V15-C3 optional kernels (gracefully null on older fatbins -> exact V14 W15D fallback)
    unpack_q3_to_mxfp8: ?cuda.Function = null,
    quant_h2_mxfp8: ?cuda.Function = null,
    dp4a_score_topk_batch_t8: ?cuda.Function = null,
    // V16.5 optional INT8 MMA Top-8 + LSE kernel (opt-in behind TF_THOR_V165_DSPARK_MMA_TOPK=1)
    dp4a_score_topk_batch_v165: ?cuda.Function = null,

    fn resolveOptional(m: cuda.Module) ?BatchKernels {
        return .{
            .tap_rows_lanes = m.function("tf_dspark16_tap_rows_lanes") catch return null,
            .gemm_q3_tc_batch = m.function("tf_dspark16_gemm_q3_tc_batch") catch return null,
            .lm_head_q3_bf16_batch = m.function("tf_dspark16_lm_head_q3_bf16_batch") catch return null,
            .gather_taps_had32_batch = m.function("tf_dspark16_gather_taps_had32_batch") catch return null,
            .hc4_norm_had32_batch = m.function("tf_dspark16_hc4_norm_had32_batch") catch return null,
            .prep_kv_rope_ring_batch = m.function("tf_dspark16_prep_kv_rope_ring_batch") catch return null,
            .conv_prepare_batch = m.function("tf_dspark16_conv_prepare_batch") catch return null,
            .conv_finish_res_norm_batch = m.function("tf_dspark16_conv_finish_res_norm_batch") catch return null,
            .prep_qkv_rope_batch = m.function("tf_dspark16_prep_qkv_rope_batch") catch return null,
            .attn_splitk_ring_batch = m.function("tf_dspark16_attn_splitk_ring_batch") catch return null,
            .had32_k2048_scaled_batch = m.function("tf_dspark16_had32_k2048_scaled_batch") catch return null,
            .prep_slot_projs_batch = m.function("tf_dspark16_prep_slot_projs_batch") catch return null,
            .engram56_markov_vec_batch = m.function("tf_dspark16_engram56_markov_vec_batch") catch return null,
            .dp4a_score_topk_batch = m.function("tf_dspark16_dp4a_score_topk_batch") catch return null,
            .topk_reduce_batch = m.function("tf_dspark16_topk_reduce_batch") catch return null,
            .unpack_q3_to_mxfp8 = m.function("tf_dspark16_unpack_q3_to_mxfp8") catch null,
            .quant_h2_mxfp8 = m.function("tf_dspark16_quant_h2_mxfp8") catch null,
            .dp4a_score_topk_batch_t8 = m.function("tf_dspark16_dp4a_score_topk_batch_t8") catch null,
            .dp4a_score_topk_batch_v165 = m.function("tf_dspark16_dp4a_score_topk_batch_v165") catch null,
        };
    }
};

// ---- V15-C3 Load-Time Unpacked MXFP8 Weights + Pre-Warmed cuBLASLt tcgen05 Engine --------------

const Mx8Weight = struct {
    buf: cuda.DeviceBuffer,
    sf_off: usize,
    n: usize,
    k: usize,

    fn qPtr(self: Mx8Weight) u64 {
        return self.buf.ptr;
    }

    fn sfPtr(self: Mx8Weight) u64 {
        return self.buf.ptr + self.sf_off;
    }

    fn free(self: *Mx8Weight) void {
        self.buf.free();
    }
};

const Mx8LayerWeights = struct {
    w_qkv: Mx8Weight,
    w_o: Mx8Weight,
    w_gu: Mx8Weight,
    w_dn: Mx8Weight,

    fn free(self: *Mx8LayerWeights) void {
        self.w_dn.free();
        self.w_gu.free();
        self.w_o.free();
        self.w_qkv.free();
    }
};

const Mx8PlanKind = enum(u8) { mx8 = 0, bf16 = 1 };
const Mx8AlgoKey = struct { kind: Mx8PlanKind, n: u64, k: u64, bucket: u64 };
const Mx8PlanKey = struct { kind: Mx8PlanKind, m: u64, n: u64, k: u64 };

const Mx8Plan = struct {
    desc: cuda.cublaslt.MatmulDesc = null,
    a: cuda.cublaslt.Layout = null,
    b: cuda.cublaslt.Layout = null,
    c: cuda.cublaslt.Layout = null,
    algo: cuda.cublaslt.Algo = undefined,
    ws: usize = 0,

    fn deinit(p: *Mx8Plan, api: cuda.cublaslt.Api) void {
        if (p.c != null) _ = api.cublasLtMatrixLayoutDestroy(p.c);
        if (p.b != null) _ = api.cublasLtMatrixLayoutDestroy(p.b);
        if (p.a != null) _ = api.cublasLtMatrixLayoutDestroy(p.a);
        if (p.desc != null) _ = api.cublasLtMatmulDescDestroy(p.desc);
        p.* = .{};
    }
};

const Mx8State = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    lt: cuda.cublaslt.Library,
    handle: cuda.cublaslt.Handle,
    workspace: cuda.DeviceBuffer,
    act_buf: cuda.DeviceBuffer,
    max_act_m: usize,
    max_act_k: usize,
    min_m: usize,
    autotune: bool,
    algos: std.AutoHashMapUnmanaged(Mx8AlgoKey, cuda.cublaslt.Algo) = .empty,
    plans: std.AutoHashMapUnmanaged(Mx8PlanKey, Mx8Plan) = .empty,
    fc: Mx8Weight,
    fc_hc4: ?Mx8Weight = null,
    lm_head: Mx8Weight,
    layers: [max_layers]Mx8LayerWeights = undefined,
    n_layers: usize = 0,
    total_weight_bytes: usize = 0,

    fn makePlanDesc(self: *const Mx8State, kind: Mx8PlanKind, m: u64, n: u64, k: u64, w_sf: u64, x_sf: u64) !Mx8Plan {
        const lt_ = cuda.cublaslt;
        const api = self.lt.api;
        var p: Mx8Plan = .{};
        try self.lt.check(api.cublasLtMatmulDescCreate(&p.desc, lt_.compute_32f, .f32), "dspark mx8 descCreate");
        errdefer p.deinit(api);
        const ta: c_int = @intFromEnum(lt_.Op.t);
        const tb: c_int = @intFromEnum(lt_.Op.n);
        try self.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transa, &ta, @sizeOf(c_int)), "dspark set transa");
        try self.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_transb, &tb, @sizeOf(c_int)), "dspark set transb");
        const in_dt: lt_.DataType = if (kind == .mx8) .e4m3 else .bf16;
        if (kind == .mx8) {
            const sm: c_int = lt_.scale_vec32_ue8m0;
            try self.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_mode, &sm, @sizeOf(c_int)), "dspark set a scale mode");
            try self.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_mode, &sm, @sizeOf(c_int)), "dspark set b scale mode");
            try self.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "dspark set a scale ptr");
            try self.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "dspark set b scale ptr");
        }
        try self.lt.check(api.cublasLtMatrixLayoutCreate(&p.a, in_dt, k, n, @intCast(k)), "dspark layout W");
        try self.lt.check(api.cublasLtMatrixLayoutCreate(&p.b, in_dt, k, m, @intCast(k)), "dspark layout X");
        try self.lt.check(api.cublasLtMatrixLayoutCreate(&p.c, .bf16, n, m, @intCast(n)), "dspark layout D");
        return p;
    }

    fn selectAlgoForBucket(
        self: *Mx8State,
        stream: cuda.Stream,
        kind: Mx8PlanKind,
        n: usize,
        k: usize,
        bucket: u64,
        w_q: u64,
        w_sf: u64,
        x_q: u64,
        x_sf: u64,
        probe_y: u64,
    ) !cuda.cublaslt.Algo {
        const key: Mx8AlgoKey = .{ .kind = kind, .n = n, .k = k, .bucket = bucket };
        if (self.algos.get(key)) |a| return a;

        const lt_ = cuda.cublaslt;
        const api = self.lt.api;
        var p = try self.makePlanDesc(kind, bucket, n, k, w_sf, x_sf);
        defer p.deinit(api);
        const min_check_m: u64 = if (kind == .mx8) 16 else 32;
        var p_min = try self.makePlanDesc(kind, min_check_m, n, k, w_sf, x_sf);
        defer p_min.deinit(api);

        var pref: lt_.Preference = null;
        try self.lt.check(api.cublasLtMatmulPreferenceCreate(&pref), "dspark prefCreate");
        defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
        const ws_lim: u64 = self.workspace.len;
        try self.lt.check(api.cublasLtMatmulPreferenceSetAttribute(pref, lt_.pref_max_workspace_bytes, &ws_lim, @sizeOf(u64)), "dspark pref ws");

        var found: [16]lt_.Heuristic = undefined;
        var count: c_int = 0;
        try self.lt.check(api.cublasLtMatmulAlgoGetHeuristic(self.handle, p.desc, p.a, p.b, p.c, p.c, pref, 16, &found, &count), "dspark getHeuristic");
        if (count <= 0) return error.NoAlgorithm;
        const n_cand: usize = @min(@as(usize, @intCast(count)), found.len);

        var fallback_idx: ?usize = null;
        for (0..n_cand) |i| {
            if (found[i].state == 0 and found[i].workspace_size <= self.workspace.len) {
                fallback_idx = i;
                break;
            }
        }
        var best_idx: usize = fallback_idx orelse return error.NoAlgorithm;

        if (self.autotune and n_cand > 1) {
            var ev_start = cuda.Event.init(self.d, true) catch null;
            defer if (ev_start) |*e| e.deinit();
            var ev_end = cuda.Event.init(self.d, true) catch null;
            defer if (ev_end) |*e| e.deinit();
            if (ev_start != null and ev_end != null) {
                const one: f32 = 1.0;
                const zero: f32 = 0.0;
                var best_ms: f32 = std.math.inf(f32);
                for (0..n_cand) |i| {
                    if (found[i].state != 0 or found[i].workspace_size > self.workspace.len) continue;
                    var chk: lt_.Heuristic = undefined;
                    const st_min = api.cublasLtMatmulAlgoCheck(self.handle, p_min.desc, p_min.a, p_min.b, p_min.c, p_min.c, &found[i].algo, &chk);
                    if (st_min != 0 or chk.state != 0 or chk.workspace_size > self.workspace.len) continue;
                    if (api.cublasLtMatmul(self.handle, p.desc, &one, w_q, p.a, x_q, p.b, &zero, probe_y, p.c, probe_y, p.c, &found[i].algo, self.workspace.ptr, self.workspace.len, stream.handle) != 0) continue;
                    ev_start.?.record(stream) catch continue;
                    var ok = true;
                    for (0..3) |_| {
                        if (api.cublasLtMatmul(self.handle, p.desc, &one, w_q, p.a, x_q, p.b, &zero, probe_y, p.c, probe_y, p.c, &found[i].algo, self.workspace.ptr, self.workspace.len, stream.handle) != 0) {
                            ok = false;
                            break;
                        }
                    }
                    if (!ok) continue;
                    ev_end.?.record(stream) catch continue;
                    ev_end.?.synchronize() catch continue;
                    const ms = (ev_start.?.elapsedMs(ev_end.?) catch continue) / 3.0;
                    if (ms > 0.0 and ms < best_ms) {
                        best_ms = ms;
                        best_idx = i;
                    }
                }
            }
        }

        const chosen = found[best_idx].algo;
        try self.algos.put(self.gpa, key, chosen);
        return chosen;
    }

    fn getOrCreatePlan(self: *Mx8State, kind: Mx8PlanKind, m: usize, n: usize, k: usize) !*const Mx8Plan {
        const key: Mx8PlanKey = .{ .kind = kind, .m = m, .n = n, .k = k };
        if (self.plans.getPtr(key)) |p| return p;

        const lt_ = cuda.cublaslt;
        const api = self.lt.api;
        const bucket = mx8Bucket(m);
        var p = try self.makePlanDesc(kind, m, n, k, self.act_buf.ptr, self.act_buf.ptr);
        errdefer p.deinit(api);

        var algo_ok = false;
        var checked: lt_.Heuristic = undefined;
        if (self.algos.get(.{ .kind = kind, .n = n, .k = k, .bucket = bucket })) |cached_algo| {
            const st = api.cublasLtMatmulAlgoCheck(self.handle, p.desc, p.a, p.b, p.c, p.c, &cached_algo, &checked);
            if (st == 0 and checked.state == 0 and checked.workspace_size <= self.workspace.len) {
                p.algo = cached_algo;
                p.ws = checked.workspace_size;
                algo_ok = true;
            }
        }
        if (!algo_ok) {
            var pref: lt_.Preference = null;
            try self.lt.check(api.cublasLtMatmulPreferenceCreate(&pref), "dspark fallback pref");
            defer _ = api.cublasLtMatmulPreferenceDestroy(pref);
            const ws_lim: u64 = self.workspace.len;
            try self.lt.check(api.cublasLtMatmulPreferenceSetAttribute(pref, lt_.pref_max_workspace_bytes, &ws_lim, @sizeOf(u64)), "dspark fallback ws");
            var found: [1]lt_.Heuristic = undefined;
            var count: c_int = 0;
            try self.lt.check(api.cublasLtMatmulAlgoGetHeuristic(self.handle, p.desc, p.a, p.b, p.c, p.c, pref, 1, &found, &count), "dspark fallback heur");
            if (count < 1 or found[0].state != 0 or found[0].workspace_size > self.workspace.len) return error.NoAlgorithm;
            p.algo = found[0].algo;
            p.ws = found[0].workspace_size;
        }
        try self.plans.put(self.gpa, key, p);
        return self.plans.getPtr(key).?;
    }

    fn prewarmShape(
        self: *Mx8State,
        stream: cuda.Stream,
        kind: Mx8PlanKind,
        n: usize,
        k: usize,
        w_q: u64,
        w_sf: u64,
        probe_y: u64,
        warm_ms: []const u64,
    ) !void {
        const lt_ = cuda.cublaslt;
        const api = self.lt.api;
        const one: f32 = 1.0;
        const zero: f32 = 0.0;

        // 1. Autotune all 4 canonical buckets {64, 128, 192, 256}
        for (mx8_buckets) |b| {
            const x_q = self.act_buf.ptr;
            var x_sf: u64 = 0;
            if (kind == .mx8) {
                const lay = mx8ActLayout(@intCast(b), k);
                x_sf = self.act_buf.ptr + lay.sf_off;
                try self.d.check(self.d.api.cuMemsetD8Async(x_q, 0, lay.sf_off, stream.handle), "prewarm x_q zero");
                try self.d.check(self.d.api.cuMemsetD8Async(x_sf, 127, lay.total - lay.sf_off, stream.handle), "prewarm x_sf 127");
            } else {
                try self.d.check(self.d.api.cuMemsetD8Async(x_q, 0, @as(usize, @intCast(b)) * k * 2, stream.handle), "prewarm bf16 zero");
            }
            _ = try self.selectAlgoForBucket(stream, kind, n, k, b, w_q, w_sf, x_q, x_sf, probe_y);
        }
        // 2. Pre-create plans and execute 1 warmup launch per common M so cuBLASLt cubins are loaded pre-capture.
        for (warm_ms) |m_u64| {
            const m: usize = @intCast(m_u64);
            const p = try self.getOrCreatePlan(kind, m, n, k);
            const x_q = self.act_buf.ptr;
            if (kind == .mx8) {
                const lay = mx8ActLayout(m, k);
                const x_sf = self.act_buf.ptr + lay.sf_off;
                try self.d.check(self.d.api.cuMemsetD8Async(x_q, 0, lay.sf_off, stream.handle), "prewarm x_q zero");
                try self.d.check(self.d.api.cuMemsetD8Async(x_sf, 127, lay.total - lay.sf_off, stream.handle), "prewarm x_sf 127");
                try self.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "prewarm a sf");
                try self.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "prewarm b sf");
            }
            try self.lt.check(api.cublasLtMatmul(self.handle, p.desc, &one, w_q, p.a, x_q, p.b, &zero, probe_y, p.c, probe_y, p.c, &p.algo, self.workspace.ptr, self.workspace.len, stream.handle), "prewarm matmul");
        }
    }

    fn unpackQ3Weight(
        d: *const cuda.Driver,
        stream: cuda.Stream,
        unpack_fn: cuda.Function,
        w_q3: u64,
        w_s3: u64,
        n: usize,
        k: usize,
        split1: usize,
        ws2_0: f32,
        ws2_1: f32,
    ) !Mx8Weight {
        const lay = mx8WeightLayout(n, k);
        var buf = try cuda.DeviceBuffer.alloc(d, lay.total);
        errdefer buf.free();
        const n_sg = k / 128;
        var a: cuda.Args = .{};
        a.add(w_q3);
        a.add(w_s3);
        a.add(buf.ptr);
        a.add(buf.ptr + lay.sf_off);
        a.add(@as(c_int, @intCast(n)));
        a.add(@as(c_int, @intCast(k)));
        a.add(@as(c_int, @intCast(split1)));
        a.add(ws2_0);
        a.add(ws2_1);
        const cfg: cuda.Config = .{
            .grid = .{ .x = @intCast(lay.rp_n / 32), .y = @intCast((n_sg + 3) / 4), .z = 1 },
            .block = .{ .x = 128, .y = 1, .z = 1 },
        };
        try cuda.launch.launch(unpack_fn, cfg, stream, &a);
        return .{ .buf = buf, .sf_off = lay.sf_off, .n = n, .k = k };
    }

    fn init(ds: *const DSpark16, unpack_fn: cuda.Function, min_m: usize, autotune: bool) !Mx8State {
        const d = ds.d;
        const stream = ds.stream;
        const cfg = ds.cfg;
        const h_dim: usize = cfg.hidden_size;
        const inter: usize = cfg.intermediate_size;
        const qkv_dim: usize = (@as(usize, cfg.num_heads) + 2 * @as(usize, cfg.num_kv_heads)) * @as(usize, cfg.head_dim);
        const tap_in: usize = cfg.n_taps * h_dim;
        const v_sub: usize = cfg.draft_vocab_size;

        var lt = try cuda.cublaslt.Library.open();
        errdefer lt.close();
        var handle: cuda.cublaslt.Handle = null;
        try lt.check(lt.api.cublasLtCreate(&handle), "dspark cublasLtCreate");
        errdefer _ = lt.api.cublasLtDestroy(handle);

        var workspace = try cuda.DeviceBuffer.alloc(d, mx8_workspace_bytes);
        errdefer workspace.free();

        const max_act_k: usize = @max(tap_in, @max(@as(usize, wt.wide), @max(inter, h_dim)));
        // Size act_buf to hold max_act_m rows of MXFP8 E4M3 + UE8M0 (also >= max_act_m * 2048 * 2 B BF16 for conv_proj warmup).
        const act_bytes = @max(mx8ActLayout(mx8_max_act_m, max_act_k).total, 256 * h_dim * 2);
        var act_buf = try cuda.DeviceBuffer.alloc(d, act_bytes);
        errdefer act_buf.free();

        // 1. One-time load-time GPU unpack of all DSpark-16 Q3 weights -> MXFP8 (~335 MiB total)
        var fc = try unpackQ3Weight(d, stream, unpack_fn, ds.fc.q3.ptr, ds.fc.s3.ptr, h_dim, tap_in, h_dim, ds.fc.ws2, ds.fc.ws2);
        errdefer fc.free();

        var fc_hc4: ?Mx8Weight = null;
        errdefer if (fc_hc4) |*w| w.free();
        if (ds.fc_hc4) |hc4_w| {
            fc_hc4 = try unpackQ3Weight(d, stream, unpack_fn, hc4_w.q3.ptr, hc4_w.s3.ptr, h_dim, wt.wide, h_dim, hc4_w.ws2, hc4_w.ws2);
        }

        var lm_head = try unpackQ3Weight(d, stream, unpack_fn, ds.lm_head.q3.ptr, ds.lm_head.s3.ptr, v_sub, h_dim, v_sub, ds.lm_head.ws2, ds.lm_head.ws2);
        errdefer lm_head.free();

        var layers: [max_layers]Mx8LayerWeights = undefined;
        var n_layers: usize = 0;
        errdefer for (0..n_layers) |i| layers[i].free();

        for (0..cfg.num_layers) |dl| {
            const ly = &ds.layers[dl];
            var w_qkv = try unpackQ3Weight(d, stream, unpack_fn, ly.w_qkv.q3.ptr, ly.w_qkv.s3.ptr, qkv_dim, h_dim, qkv_dim, ly.w_qkv.ws2, ly.w_qkv.ws2);
            errdefer w_qkv.free();
            var w_o = try unpackQ3Weight(d, stream, unpack_fn, ly.w_o.q3.ptr, ly.w_o.s3.ptr, h_dim, h_dim, h_dim, ly.w_o.ws2, ly.w_o.ws2);
            errdefer w_o.free();
            var w_gu = try unpackQ3Weight(d, stream, unpack_fn, ly.w_gu_q3.ptr, ly.w_gu_s3.ptr, 2 * inter, h_dim, inter, ly.w_gu_ws2[0], ly.w_gu_ws2[1]);
            errdefer w_gu.free();
            const w_dn = try unpackQ3Weight(d, stream, unpack_fn, ly.w_dn.q3.ptr, ly.w_dn.s3.ptr, h_dim, inter, h_dim, ly.w_dn.ws2, ly.w_dn.ws2);
            layers[dl] = .{ .w_qkv = w_qkv, .w_o = w_o, .w_gu = w_gu, .w_dn = w_dn };
            n_layers += 1;
        }
        try stream.synchronize();

        var state: Mx8State = .{
            .gpa = ds.gpa,
            .d = d,
            .lt = lt,
            .handle = handle,
            .workspace = workspace,
            .act_buf = act_buf,
            .max_act_m = mx8_max_act_m,
            .max_act_k = max_act_k,
            .min_m = min_m,
            .autotune = autotune,
            .fc = fc,
            .fc_hc4 = fc_hc4,
            .lm_head = lm_head,
            .layers = layers,
            .n_layers = n_layers,
            .total_weight_bytes = totalMx8WeightBytes(cfg, fc_hc4 != null),
        };
        errdefer state.deinitMaps();

        // 2. Alloc temporary probe_y for load-time prewarm (act_buf zero/127 initialized per shape in prewarmShape).
        const max_n: usize = @max(v_sub, @max(2 * inter, qkv_dim));
        var probe_y = try cuda.DeviceBuffer.alloc(d, 256 * max_n * 2);
        defer probe_y.free();
        try state.act_buf.fill8(0, stream.handle);
        try probe_y.fill8(0, stream.handle);

        // 3. Autotune + prewarm all unique DSpark-16 MXFP8 shapes & BF16 conv_proj (CUDA Graph capture safe!).
        const kv_sl = mx8KvSliceOffsets(cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, h_dim);
        try state.prewarmShape(stream, .mx8, h_dim, tap_in, state.fc.qPtr(), state.fc.sfPtr(), probe_y.ptr, &mx8_prewarm_ms);
        if (state.fc_hc4) |w| {
            try state.prewarmShape(stream, .mx8, h_dim, wt.wide, w.qPtr(), w.sfPtr(), probe_y.ptr, &mx8_prewarm_ms);
        }
        try state.prewarmShape(stream, .mx8, kv_sl.kv_rows, h_dim, state.layers[0].w_qkv.qPtr() + kv_sl.q_off, state.layers[0].w_qkv.sfPtr() + kv_sl.sf_off, probe_y.ptr, &mx8_prewarm_ms);
        try state.prewarmShape(stream, .mx8, qkv_dim, h_dim, state.layers[0].w_qkv.qPtr(), state.layers[0].w_qkv.sfPtr(), probe_y.ptr, &mx8_prewarm_ms);
        try state.prewarmShape(stream, .mx8, h_dim, h_dim, state.layers[0].w_o.qPtr(), state.layers[0].w_o.sfPtr(), probe_y.ptr, &mx8_prewarm_ms);
        try state.prewarmShape(stream, .mx8, 2 * inter, h_dim, state.layers[0].w_gu.qPtr(), state.layers[0].w_gu.sfPtr(), probe_y.ptr, &mx8_prewarm_ms);
        try state.prewarmShape(stream, .mx8, h_dim, inter, state.layers[0].w_dn.qPtr(), state.layers[0].w_dn.sfPtr(), probe_y.ptr, &mx8_prewarm_ms);
        try state.prewarmShape(stream, .mx8, v_sub, h_dim, state.lm_head.qPtr(), state.lm_head.sfPtr(), probe_y.ptr, &mx8_prewarm_ms);

        // BF16 conv_proj [512, 2048]
        try state.act_buf.fill8(0, stream.handle);
        try state.prewarmShape(stream, .bf16, 512, h_dim, ds.layers[0].attn_conv_proj.ptr, 0, probe_y.ptr, &conv_prewarm_ms);
        try stream.synchronize();

        return state;
    }

    fn deinitMaps(self: *Mx8State) void {
        var it = self.plans.valueIterator();
        while (it.next()) |p| p.deinit(self.lt.api);
        self.plans.deinit(self.gpa);
        self.algos.deinit(self.gpa);
    }

    fn deinit(self: *Mx8State) void {
        self.deinitMaps();
        for (0..self.n_layers) |i| self.layers[i].free();
        self.lm_head.free();
        if (self.fc_hc4) |*w| w.free();
        self.fc.free();
        self.act_buf.free();
        self.workspace.free();
        _ = self.lt.api.cublasLtDestroy(self.handle);
        self.lt.close();
    }
};

/// Lazily allocated multi-stream scratch for Phase 1B Batched Q4-DSpark-16 (0 B allocated in solo / Phase 1A).
const BatchScratch = struct {
    cap_m: usize,
    cap_b: usize,
    absorb_meta: cuda.DeviceBuffer,
    attn_lanes: cuda.DeviceBuffer,
    head_lanes: cuda.DeviceBuffer,
    tap_had_h2: cuda.DeviceBuffer,
    hc4_had_h2: cuda.DeviceBuffer,
    dr_fc_out: cuda.DeviceBuffer,
    dr_hc4_out: cuda.DeviceBuffer,
    dr_fc_had_h2: cuda.DeviceBuffer,
    dr_qkv: cuda.DeviceBuffer,
    dr_x: cuda.DeviceBuffer,
    dr_norm: cuda.DeviceBuffer,
    dr_conv_dyn: cuda.DeviceBuffer,
    dr_conv_h2: cuda.DeviceBuffer,
    dr_conv_sc: cuda.DeviceBuffer,
    dr_q: cuda.DeviceBuffer,
    dr_k_blk: cuda.DeviceBuffer,
    dr_v_blk: cuda.DeviceBuffer,
    dr_part_o: cuda.DeviceBuffer,
    dr_part_m: cuda.DeviceBuffer,
    dr_part_l: cuda.DeviceBuffer,
    dr_attn_h2: cuda.DeviceBuffer,
    dr_sub_out: cuda.DeviceBuffer,
    dr_gu: cuda.DeviceBuffer,
    dr_act_h2: cuda.DeviceBuffer,
    pred_had_h2: cuda.DeviceBuffer,
    pred_sc: cuda.DeviceBuffer,
    base_bf16: cuda.DeviceBuffer,
    d_hp: cuda.DeviceBuffer,
    d_q34: cuda.DeviceBuffer,
    d_q56: cuda.DeviceBuffer,
    d_tok_ids: cuda.DeviceBuffer,
    d_hist_init: cuda.DeviceBuffer,
    d_hist_cur: cuda.DeviceBuffer,
    d_ei8: cuda.DeviceBuffer,
    d_esc: cuda.DeviceBuffer,
    d_blk_ids: cuda.DeviceBuffer,
    d_blk_vals: cuda.DeviceBuffer,
    d_blk_max: cuda.DeviceBuffer,
    d_blk_sum: cuda.DeviceBuffer,
    d_draft_toks: cuda.DeviceBuffer,
    d_conf_probs: cuda.DeviceBuffer,
    host_pin: cuda.HostBuffer,

    fn alloc(d: *const cuda.Driver, cfg: Config, cap_m: usize, cap_b: usize) !BatchScratch {
        const v_sub: usize = cfg.draft_vocab_size;
        const n_blks: usize = (v_sub + 255) / 256;
        const inter: usize = cfg.intermediate_size;
        const hq: usize = cfg.num_heads;
        const hkv: usize = cfg.num_kv_heads;
        const hd: usize = cfg.head_dim;
        const tap_in: usize = cfg.n_taps * cfg.hidden_size;

        var s: BatchScratch = undefined;
        s.cap_m = cap_m;
        s.cap_b = cap_b;
        s.absorb_meta = try cuda.DeviceBuffer.alloc(d, cap_m * @sizeOf(DsparkAbsorbRow));
        errdefer s.absorb_meta.free();
        s.attn_lanes = try cuda.DeviceBuffer.alloc(d, cap_b * @sizeOf(DsparkAttnLane));
        errdefer s.attn_lanes.free();
        s.head_lanes = try cuda.DeviceBuffer.alloc(d, cap_b * @sizeOf(DsparkHeadLane));
        errdefer s.head_lanes.free();
        s.tap_had_h2 = try cuda.DeviceBuffer.alloc(d, cap_m * (tap_in / 2) * 4);
        errdefer s.tap_had_h2.free();
        s.hc4_had_h2 = try cuda.DeviceBuffer.alloc(d, cap_m * (wt.wide / 2) * 4);
        errdefer s.hc4_had_h2.free();
        s.dr_fc_out = try cuda.DeviceBuffer.alloc(d, cap_m * cfg.hidden_size * 2);
        errdefer s.dr_fc_out.free();
        s.dr_hc4_out = try cuda.DeviceBuffer.alloc(d, cap_m * cfg.hidden_size * 2);
        errdefer s.dr_hc4_out.free();
        s.dr_fc_had_h2 = try cuda.DeviceBuffer.alloc(d, cap_m * (cfg.hidden_size / 2) * 4);
        errdefer s.dr_fc_had_h2.free();
        s.dr_qkv = try cuda.DeviceBuffer.alloc(d, cap_m * (hq + 2 * hkv) * hd * 2);
        errdefer s.dr_qkv.free();
        s.dr_x = try cuda.DeviceBuffer.alloc(d, cap_m * cfg.hidden_size * 2);
        errdefer s.dr_x.free();
        s.dr_norm = try cuda.DeviceBuffer.alloc(d, cap_m * cfg.hidden_size * 2);
        errdefer s.dr_norm.free();
        s.dr_conv_dyn = try cuda.DeviceBuffer.alloc(d, cap_m * 512 * 2);
        errdefer s.dr_conv_dyn.free();
        s.dr_conv_h2 = try cuda.DeviceBuffer.alloc(d, cap_m * (cfg.hidden_size / 2) * 4);
        errdefer s.dr_conv_h2.free();
        s.dr_conv_sc = try cuda.DeviceBuffer.alloc(d, cap_m * 4);
        errdefer s.dr_conv_sc.free();
        s.dr_q = try cuda.DeviceBuffer.alloc(d, cap_m * hq * hd * 2);
        errdefer s.dr_q.free();
        s.dr_k_blk = try cuda.DeviceBuffer.alloc(d, cap_m * hkv * hd * 2);
        errdefer s.dr_k_blk.free();
        s.dr_v_blk = try cuda.DeviceBuffer.alloc(d, cap_m * hkv * hd * 2);
        errdefer s.dr_v_blk.free();
        s.dr_part_o = try cuda.DeviceBuffer.alloc(d, cap_m * hq * attn_splits * hd * 4);
        errdefer s.dr_part_o.free();
        s.dr_part_m = try cuda.DeviceBuffer.alloc(d, cap_m * hq * attn_splits * 4);
        errdefer s.dr_part_m.free();
        s.dr_part_l = try cuda.DeviceBuffer.alloc(d, cap_m * hq * attn_splits * 4);
        errdefer s.dr_part_l.free();
        s.dr_attn_h2 = try cuda.DeviceBuffer.alloc(d, cap_m * (cfg.hidden_size / 2) * 4);
        errdefer s.dr_attn_h2.free();
        s.dr_sub_out = try cuda.DeviceBuffer.alloc(d, cap_m * cfg.hidden_size * 2);
        errdefer s.dr_sub_out.free();
        s.dr_gu = try cuda.DeviceBuffer.alloc(d, cap_m * 2 * inter * 2);
        errdefer s.dr_gu.free();
        s.dr_act_h2 = try cuda.DeviceBuffer.alloc(d, cap_m * (inter / 2) * 4);
        errdefer s.dr_act_h2.free();
        s.pred_had_h2 = try cuda.DeviceBuffer.alloc(d, cap_m * (cfg.hidden_size / 2) * 4);
        errdefer s.pred_had_h2.free();
        s.pred_sc = try cuda.DeviceBuffer.alloc(d, cap_m * 4);
        errdefer s.pred_sc.free();
        s.base_bf16 = try cuda.DeviceBuffer.alloc(d, cap_m * v_sub * 2);
        errdefer s.base_bf16.free();
        s.d_hp = try cuda.DeviceBuffer.alloc(d, cap_m * cfg.selector_rank * 4);
        errdefer s.d_hp.free();
        s.d_q34 = try cuda.DeviceBuffer.alloc(d, cap_m * cfg.engram_gate_dim * 4);
        errdefer s.d_q34.free();
        s.d_q56 = try cuda.DeviceBuffer.alloc(d, cap_m * cfg.engram_gate_dim * 4);
        errdefer s.d_q56.free();
        s.d_tok_ids = try cuda.DeviceBuffer.alloc(d, cap_m * 4);
        errdefer s.d_tok_ids.free();
        s.d_hist_init = try cuda.DeviceBuffer.alloc(d, cap_b * 5 * 4);
        errdefer s.d_hist_init.free();
        s.d_hist_cur = try cuda.DeviceBuffer.alloc(d, cap_b * 5 * 4);
        errdefer s.d_hist_cur.free();
        s.d_ei8 = try cuda.DeviceBuffer.alloc(d, cap_b * cfg.selector_rank);
        errdefer s.d_ei8.free();
        s.d_esc = try cuda.DeviceBuffer.alloc(d, cap_b * 4);
        errdefer s.d_esc.free();
        s.d_blk_ids = try cuda.DeviceBuffer.alloc(d, cap_b * n_blks * 8 * 4);
        errdefer s.d_blk_ids.free();
        s.d_blk_vals = try cuda.DeviceBuffer.alloc(d, cap_b * n_blks * 8 * 4);
        errdefer s.d_blk_vals.free();
        s.d_blk_max = try cuda.DeviceBuffer.alloc(d, cap_b * n_blks * 4);
        errdefer s.d_blk_max.free();
        s.d_blk_sum = try cuda.DeviceBuffer.alloc(d, cap_b * n_blks * 4);
        errdefer s.d_blk_sum.free();
        s.d_draft_toks = try cuda.DeviceBuffer.alloc(d, cap_b * max_block * 4);
        errdefer s.d_draft_toks.free();
        s.d_conf_probs = try cuda.DeviceBuffer.alloc(d, cap_b * max_block * 4);
        errdefer s.d_conf_probs.free();
        s.host_pin = try cuda.HostBuffer.alloc(d, batch_pin_bytes);
        return s;
    }

    fn free(s: *BatchScratch) void {
        s.host_pin.free();
        s.d_conf_probs.free();
        s.d_draft_toks.free();
        s.d_blk_sum.free();
        s.d_blk_max.free();
        s.d_blk_vals.free();
        s.d_blk_ids.free();
        s.d_esc.free();
        s.d_ei8.free();
        s.d_hist_cur.free();
        s.d_hist_init.free();
        s.d_tok_ids.free();
        s.d_q56.free();
        s.d_q34.free();
        s.d_hp.free();
        s.base_bf16.free();
        s.pred_sc.free();
        s.pred_had_h2.free();
        s.dr_act_h2.free();
        s.dr_gu.free();
        s.dr_sub_out.free();
        s.dr_attn_h2.free();
        s.dr_part_l.free();
        s.dr_part_m.free();
        s.dr_part_o.free();
        s.dr_v_blk.free();
        s.dr_k_blk.free();
        s.dr_q.free();
        s.dr_conv_sc.free();
        s.dr_conv_h2.free();
        s.dr_conv_dyn.free();
        s.dr_norm.free();
        s.dr_x.free();
        s.dr_qkv.free();
        s.dr_fc_had_h2.free();
        s.dr_hc4_out.free();
        s.dr_fc_out.free();
        s.hc4_had_h2.free();
        s.tap_had_h2.free();
        s.head_lanes.free();
        s.attn_lanes.free();
        s.absorb_meta.free();
    }
};

const Scratch = struct {
    // Absorb scratch (up to absorb_tile = 24 rows)
    tap_had_h2: cuda.DeviceBuffer,
    hc4_had_h2: cuda.DeviceBuffer,
    dr_fc_out: cuda.DeviceBuffer,
    dr_hc4_out: cuda.DeviceBuffer,
    dr_fc_had_h2: cuda.DeviceBuffer,
    dr_qkv: cuda.DeviceBuffer,
    rows_dev: cuda.DeviceBuffer,
    // Backbone scratch (bs <= 16)
    dr_x: cuda.DeviceBuffer,
    dr_norm: cuda.DeviceBuffer,
    dr_conv_dyn: cuda.DeviceBuffer,
    dr_conv_h2: cuda.DeviceBuffer,
    dr_conv_sc: cuda.DeviceBuffer,
    dr_q: cuda.DeviceBuffer,
    dr_k_blk: cuda.DeviceBuffer,
    dr_v_blk: cuda.DeviceBuffer,
    dr_part_o: cuda.DeviceBuffer,
    dr_part_m: cuda.DeviceBuffer,
    dr_part_l: cuda.DeviceBuffer,
    dr_attn_h2: cuda.DeviceBuffer,
    dr_sub_out: cuda.DeviceBuffer,
    dr_gu: cuda.DeviceBuffer,
    dr_act_h2: cuda.DeviceBuffer,
    pred_had_h2: cuda.DeviceBuffer,
    pred_sc: cuda.DeviceBuffer,
    // Head + WideEngram-56 + INT8 DP4A Markov scratch
    base_bf16: cuda.DeviceBuffer,
    d_hp: cuda.DeviceBuffer,
    d_q34: cuda.DeviceBuffer,
    d_q56: cuda.DeviceBuffer,
    d_tok_ids: cuda.DeviceBuffer,
    d_hist_init: cuda.DeviceBuffer,
    d_hist_cur: cuda.DeviceBuffer,
    d_ei8: cuda.DeviceBuffer,
    d_esc: cuda.DeviceBuffer,
    d_blk_ids: cuda.DeviceBuffer,
    d_blk_vals: cuda.DeviceBuffer,
    d_blk_max: cuda.DeviceBuffer,
    d_blk_sum: cuda.DeviceBuffer,
    d_draft_toks: cuda.DeviceBuffer,
    d_conf_probs: cuda.DeviceBuffer,
    // Pinned host staging (4 KiB)
    host_pin: cuda.HostBuffer,

    fn alloc(d: *const cuda.Driver, cfg: Config) !Scratch {
        const v_sub: usize = cfg.draft_vocab_size;
        const n_blks: usize = (v_sub + 255) / 256;
        const inter: usize = cfg.intermediate_size;
        const hq: usize = cfg.num_heads;
        const hkv: usize = cfg.num_kv_heads;
        const hd: usize = cfg.head_dim;
        const tap_in: usize = cfg.n_taps * cfg.hidden_size;

        var s: Scratch = undefined;
        s.tap_had_h2 = try cuda.DeviceBuffer.alloc(d, absorb_tile * (tap_in / 2) * 4);
        errdefer s.tap_had_h2.free();
        s.hc4_had_h2 = try cuda.DeviceBuffer.alloc(d, absorb_tile * (wt.wide / 2) * 4);
        errdefer s.hc4_had_h2.free();
        s.dr_fc_out = try cuda.DeviceBuffer.alloc(d, absorb_tile * cfg.hidden_size * 2);
        errdefer s.dr_fc_out.free();
        s.dr_hc4_out = try cuda.DeviceBuffer.alloc(d, absorb_tile * cfg.hidden_size * 2);
        errdefer s.dr_hc4_out.free();
        s.dr_fc_had_h2 = try cuda.DeviceBuffer.alloc(d, absorb_tile * (cfg.hidden_size / 2) * 4);
        errdefer s.dr_fc_had_h2.free();
        s.dr_qkv = try cuda.DeviceBuffer.alloc(d, absorb_tile * (hq + 2 * hkv) * hd * 2);
        errdefer s.dr_qkv.free();
        s.rows_dev = try cuda.DeviceBuffer.alloc(d, absorb_tile * 4);
        errdefer s.rows_dev.free();

        s.dr_x = try cuda.DeviceBuffer.alloc(d, max_block * cfg.hidden_size * 2);
        errdefer s.dr_x.free();
        s.dr_norm = try cuda.DeviceBuffer.alloc(d, max_block * cfg.hidden_size * 2);
        errdefer s.dr_norm.free();
        s.dr_conv_dyn = try cuda.DeviceBuffer.alloc(d, max_block * 512 * 2);
        errdefer s.dr_conv_dyn.free();
        s.dr_conv_h2 = try cuda.DeviceBuffer.alloc(d, max_block * (cfg.hidden_size / 2) * 4);
        errdefer s.dr_conv_h2.free();
        s.dr_conv_sc = try cuda.DeviceBuffer.alloc(d, max_block * 4);
        errdefer s.dr_conv_sc.free();
        s.dr_q = try cuda.DeviceBuffer.alloc(d, max_block * hq * hd * 2);
        errdefer s.dr_q.free();
        s.dr_k_blk = try cuda.DeviceBuffer.alloc(d, max_block * hkv * hd * 2);
        errdefer s.dr_k_blk.free();
        s.dr_v_blk = try cuda.DeviceBuffer.alloc(d, max_block * hkv * hd * 2);
        errdefer s.dr_v_blk.free();
        s.dr_part_o = try cuda.DeviceBuffer.alloc(d, max_block * hq * attn_splits * hd * 4);
        errdefer s.dr_part_o.free();
        s.dr_part_m = try cuda.DeviceBuffer.alloc(d, max_block * hq * attn_splits * 4);
        errdefer s.dr_part_m.free();
        s.dr_part_l = try cuda.DeviceBuffer.alloc(d, max_block * hq * attn_splits * 4);
        errdefer s.dr_part_l.free();
        s.dr_attn_h2 = try cuda.DeviceBuffer.alloc(d, max_block * (cfg.hidden_size / 2) * 4);
        errdefer s.dr_attn_h2.free();
        s.dr_sub_out = try cuda.DeviceBuffer.alloc(d, max_block * cfg.hidden_size * 2);
        errdefer s.dr_sub_out.free();
        s.dr_gu = try cuda.DeviceBuffer.alloc(d, max_block * 2 * inter * 2);
        errdefer s.dr_gu.free();
        s.dr_act_h2 = try cuda.DeviceBuffer.alloc(d, max_block * (inter / 2) * 4);
        errdefer s.dr_act_h2.free();
        s.pred_had_h2 = try cuda.DeviceBuffer.alloc(d, max_block * (cfg.hidden_size / 2) * 4);
        errdefer s.pred_had_h2.free();
        s.pred_sc = try cuda.DeviceBuffer.alloc(d, max_block * 4);
        errdefer s.pred_sc.free();

        s.base_bf16 = try cuda.DeviceBuffer.alloc(d, max_block * v_sub * 2);
        errdefer s.base_bf16.free();
        s.d_hp = try cuda.DeviceBuffer.alloc(d, max_block * cfg.selector_rank * 4);
        errdefer s.d_hp.free();
        s.d_q34 = try cuda.DeviceBuffer.alloc(d, max_block * cfg.engram_gate_dim * 4);
        errdefer s.d_q34.free();
        s.d_q56 = try cuda.DeviceBuffer.alloc(d, max_block * cfg.engram_gate_dim * 4);
        errdefer s.d_q56.free();
        s.d_tok_ids = try cuda.DeviceBuffer.alloc(d, max_block * 4);
        errdefer s.d_tok_ids.free();
        s.d_hist_init = try cuda.DeviceBuffer.alloc(d, 5 * 4);
        errdefer s.d_hist_init.free();
        s.d_hist_cur = try cuda.DeviceBuffer.alloc(d, 5 * 4);
        errdefer s.d_hist_cur.free();
        s.d_ei8 = try cuda.DeviceBuffer.alloc(d, cfg.selector_rank);
        errdefer s.d_ei8.free();
        s.d_esc = try cuda.DeviceBuffer.alloc(d, 4);
        errdefer s.d_esc.free();
        s.d_blk_ids = try cuda.DeviceBuffer.alloc(d, n_blks * 8 * 4);
        errdefer s.d_blk_ids.free();
        s.d_blk_vals = try cuda.DeviceBuffer.alloc(d, n_blks * 8 * 4);
        errdefer s.d_blk_vals.free();
        s.d_blk_max = try cuda.DeviceBuffer.alloc(d, n_blks * 4);
        errdefer s.d_blk_max.free();
        s.d_blk_sum = try cuda.DeviceBuffer.alloc(d, n_blks * 4);
        errdefer s.d_blk_sum.free();
        s.d_draft_toks = try cuda.DeviceBuffer.alloc(d, max_block * 4);
        errdefer s.d_draft_toks.free();
        s.d_conf_probs = try cuda.DeviceBuffer.alloc(d, max_block * 4);
        errdefer s.d_conf_probs.free();
        s.host_pin = try cuda.HostBuffer.alloc(d, 4096);
        return s;
    }

    fn free(s: *Scratch) void {
        s.host_pin.free();
        s.d_conf_probs.free();
        s.d_draft_toks.free();
        s.d_blk_sum.free();
        s.d_blk_max.free();
        s.d_blk_vals.free();
        s.d_blk_ids.free();
        s.d_esc.free();
        s.d_ei8.free();
        s.d_hist_cur.free();
        s.d_hist_init.free();
        s.d_tok_ids.free();
        s.d_q56.free();
        s.d_q34.free();
        s.d_hp.free();
        s.base_bf16.free();
        s.pred_sc.free();
        s.pred_had_h2.free();
        s.dr_act_h2.free();
        s.dr_gu.free();
        s.dr_sub_out.free();
        s.dr_attn_h2.free();
        s.dr_part_l.free();
        s.dr_part_m.free();
        s.dr_part_o.free();
        s.dr_v_blk.free();
        s.dr_k_blk.free();
        s.dr_q.free();
        s.dr_conv_sc.free();
        s.dr_conv_h2.free();
        s.dr_conv_dyn.free();
        s.dr_norm.free();
        s.dr_x.free();
        s.rows_dev.free();
        s.dr_qkv.free();
        s.dr_fc_had_h2.free();
        s.dr_hc4_out.free();
        s.dr_fc_out.free();
        s.hc4_had_h2.free();
        s.tap_had_h2.free();
    }
};

const StreamState = struct {
    /// Device buffer holding `[num_layers, 2 (K/V), 2048, hkv, 128] bf16` (`10 MiB` for 5 layers).
    kv_ring: cuda.DeviceBuffer,
    held_toks: [max_block]u32 = @splat(0),
    held_conf: [max_block]f32 = @splat(0.0),
    held_probs: [max_block]f64 = @splat(0.0),
    held_depth: u32 = 0,
    chosen_m: u32 = 1,
    step_idx: u64 = 0,
    sync: StreamSyncState = .{},
    /// Phase 1A hybrid Batched MTP per-stream lean state (lazily allocated only in `hybrid_mtp` mode).
    mtp_draft: ?mtp.Draft = null,
    mtp_chain: mtp.Chain = .{},
    mtp_last_h: ?cuda.DeviceBuffer = null,
    mtp_last_valid: bool = false,
};

const Stats = struct {
    asked: [16]u64 = @splat(0),
    kept: [16]u64 = @splat(0),
    last: std.AutoHashMapUnmanaged(*lanes.Stream, u32) = .empty,
};

pub const DSpark16 = struct {
    gpa: std.mem.Allocator,
    engine: *prompt.Engine,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    mod: cuda.Module,
    k: Kernels,
    bk: ?BatchKernels = null,
    cfg: Config,
    ring_rows: usize,
    /// Borrowed target device pointers (outlive the drafter).
    embed_table: u64,
    hc4_scale_f32: u64,
    // V14-P1 hybrid & batched configuration
    mode: lanes_draft.HybridMode = .hybrid_mtp,
    mtp_min_b: usize = lanes_draft.default_v14_mtp_min_b,
    uniform_min_b: usize = default_batched_uniform_b,
    c64_depth: u32 = default_batched_c64_depth,
    // V15-C5 dynamic drain-tail adaptive depth & V15-C3 load-time MXFP8 tcgen05 batch path
    adaptive_depth: lanes.windows.AdaptiveDepthPolicy = .{},
    mx8: ?Mx8State = null,
    mx8_enabled: bool = false,
    mx8_min_m: usize = default_v15_mx8_min_m,
    mx8_autotune: bool = true,
    // V16.5 opt-in INT8 MMA Top-8 + bounded FIFO kv_ring pool (default OFF = exact V16.4)
    v165_mma_topk: bool = false,
    kv_pool_enabled: bool = false,
    kv_ring_pool: std.ArrayListUnmanaged(cuda.DeviceBuffer) = .empty,
    mtp_confidence: f64 = mtp.default_confidence,
    mtp_prefill_max: usize = 4096,
    mtp_head: ?*mtp.Head = null,
    mtp_glue: ?Glue = null,
    batch_scratch: ?BatchScratch = null,
    // Weights
    fc: Q3Weight,
    fc_hc4: ?Q3Weight = null,
    lm_head: Q3Weight,
    layers: [max_layers]LayerWeights = undefined,
    n_layers_loaded: usize = 0,
    hidden_norm_w: cuda.DeviceBuffer,
    norm_w: cuda.DeviceBuffer,
    sel_hidden_proj: cuda.DeviceBuffer,
    sel_pred_cb: cuda.DeviceBuffer,
    sel_succ_i8: cuda.DeviceBuffer,
    sel_succ_sc: cuda.DeviceBuffer,
    d_sub_ids: cuda.DeviceBuffer,
    has_engram56: bool = false,
    eng_tables: [8]cuda.DeviceBuffer = undefined,
    eng_q_proj: cuda.DeviceBuffer = undefined,
    eng_q_proj_56: cuda.DeviceBuffer = undefined,
    eng_k_proj: cuda.DeviceBuffer = undefined,
    eng_k_proj_56: cuda.DeviceBuffer = undefined,
    eng_gate_scale: f32 = 1.0,
    eng_gate_bias: f32 = 0.0,
    eng_gate_scale_56: f32 = 1.0,
    eng_gate_bias_56: f32 = 0.0,
    // Scratch & stream states
    scratch: Scratch,
    streams: std.AutoHashMapUnmanaged(*lanes.Stream, StreamState) = .empty,
    // Cost table & dynamic horizon configuration
    costs: [32]Cost = undefined,
    n_costs: usize = 0,
    draft_ms: f64 = 2.4,
    conf_m_mode: u8 = 1,
    pass2_unmask: u32 = 0,
    stats: Stats = .{},
    vtable: lanes.drafter.Drafter.VTable = undefined,

    fn layerKvBytes(self: *const DSpark16) usize {
        return ring_cap * @as(usize, self.cfg.num_kv_heads) * @as(usize, self.cfg.head_dim) * 2;
    }

    fn streamKvBytes(self: *const DSpark16) usize {
        return @as(usize, self.cfg.num_layers) * 2 * self.layerKvBytes();
    }

    fn mtpLeanCap(self: *const DSpark16) usize {
        return if (self.engine.kv_nvfp4) 8192 else 4096;
    }

    fn mtpLeanStreamBytes(self: *const DSpark16) usize {
        const h = self.mtp_head orelse return 0;
        const cap = self.mtpLeanCap();
        const nv4 = self.engine.kv_nvfp4;
        return 2 * seq_sizes.kvBytesMode(cap, .full, nv4) + seq_sizes.indexBytes(cap) + seq_sizes.pooledBytes(cap) + 2 * wt.wide * 2 + h.ids.len * 2;
    }

    fn mtpOps(self: *DSpark16) mtp.Ops(Tri) {
        const tri: Tri = .{ .set = null, .own = &self.mtp_glue.?, .s = self.stream };
        return .{ .e = self.engine, .tri = tri, .h = self.mtp_head.? };
    }

    fn ensureMtpDraft(self: *DSpark16, st: *StreamState) !*mtp.Draft {
        if (st.mtp_draft) |*dr| return dr;
        const h = self.mtp_head orelse return error.UnsupportedDrafterFormat;
        const cap = self.mtpLeanCap();
        const nv4 = self.engine.kv_nvfp4;
        const empty: cuda.DeviceBuffer = .{ .d = self.d, .ptr = 0, .len = 0, .borrowed = true };

        var kc = try cuda.DeviceBuffer.alloc(self.d, seq_sizes.kvBytesMode(cap, .full, nv4));
        errdefer kc.free();
        var vc = try cuda.DeviceBuffer.alloc(self.d, seq_sizes.kvBytesMode(cap, .full, nv4));
        errdefer vc.free();
        var ikc = try cuda.DeviceBuffer.alloc(self.d, seq_sizes.indexBytes(cap));
        errdefer ikc.free();
        var pooled = try cuda.DeviceBuffer.alloc(self.d, seq_sizes.pooledBytes(cap));
        errdefer pooled.free();
        var streams_buf = try cuda.DeviceBuffer.alloc(self.d, wt.wide * 2);
        errdefer streams_buf.free();
        var out_buf = try cuda.DeviceBuffer.alloc(self.d, wt.wide * 2);
        errdefer out_buf.free();
        var dlogits_buf = try cuda.DeviceBuffer.alloc(self.d, h.ids.len * 2);
        errdefer dlogits_buf.free();
        const host = try self.gpa.alloc(u16, h.ids.len);
        errdefer self.gpa.free(host);

        for ([_]cuda.DeviceBuffer{ kc, vc, ikc, pooled, streams_buf, out_buf }) |b| {
            try b.fill8(0, self.stream.handle);
        }

        st.mtp_draft = .{
            .gen = window_graph.nextGen(),
            .stream = self.stream,
            .gpa = self.gpa,
            .kc = kc,
            .vc = vc,
            .ikc = ikc,
            .pooled = pooled,
            .kv_nvfp4 = nv4,
            .cap = cap,
            .streams = streams_buf,
            .rows_cap = 1,
            .out = out_buf,
            .logits = empty,
            .dlogits = dlogits_buf,
            .best = empty,
            .saved = empty,
            .spare = @splat(empty),
            .layout = mtp.Draft.Layout.of(.full),
            .host = host,
        };
        return &st.mtp_draft.?;
    }

    fn acquireKvRing(self: *DSpark16) !cuda.DeviceBuffer {
        const want_bytes = self.streamKvBytes();
        if (self.kv_pool_enabled) {
            while (self.kv_ring_pool.items.len > 0) {
                var buf = self.kv_ring_pool.orderedRemove(0);
                if (buf.len == want_bytes and buf.ptr != 0 and !buf.borrowed) {
                    return buf;
                }
                buf.free();
            }
        }
        return try cuda.DeviceBuffer.alloc(self.d, want_bytes);
    }

    fn flushKvRingPool(self: *DSpark16) void {
        for (self.kv_ring_pool.items) |*b| b.free();
        self.kv_ring_pool.clearRetainingCapacity();
    }

    fn freeStreamState(self: *DSpark16, st: *StreamState, allow_pool: bool) void {
        if (st.mtp_draft) |*dr| {
            dr.dlogits.free();
            dr.out.free();
            dr.streams.free();
            dr.pooled.free();
            dr.ikc.free();
            dr.vc.free();
            dr.kc.free();
            self.gpa.free(dr.host);
            st.mtp_draft = null;
        }
        if (st.mtp_last_h) |*b| {
            b.free();
            st.mtp_last_h = null;
        }
        const want_bytes = self.streamKvBytes();
        if (allow_pool and self.kv_pool_enabled and !st.kv_ring.borrowed and st.kv_ring.ptr != 0 and
            st.kv_ring.len == want_bytes and self.kv_ring_pool.items.len < kv_ring_pool_cap)
        {
            if (self.kv_ring_pool.append(self.gpa, st.kv_ring)) |_| {
                st.kv_ring = .{ .d = self.d, .ptr = 0, .len = 0, .borrowed = true };
                return;
            } else |_| {}
        }
        st.kv_ring.free();
    }

    fn ensureBatchScratch(self: *DSpark16, need_m: usize, need_b: usize) !*BatchScratch {
        const want_m = alignUp16(@max(@as(usize, 384), need_m));
        const want_b = @max(batch_max_lanes, need_b);
        if (self.batch_scratch) |*bs| {
            if (bs.cap_m >= want_m and bs.cap_b >= want_b) return bs;
            try self.stream.synchronize();
            bs.free();
            self.batch_scratch = null;
        }
        self.batch_scratch = try BatchScratch.alloc(self.d, self.cfg, want_m, want_b);
        return &self.batch_scratch.?;
    }

    /// V15-C3 batched MXFP8 tcgen05 dispatch for Had-32 linear weights when `m >= mx.min_m`.
    /// Returns true on execution, false to fall through transparently to exact Q3 path.
    fn tryGemmMx8Batch(
        self: *DSpark16,
        bk: BatchKernels,
        x_h2: u64,
        x_sc: u64,
        w_q: u64,
        w_sf: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k_dim: usize,
    ) !bool {
        const mx = if (self.mx8) |*s| s else return false;
        const quant_fn = bk.quant_h2_mxfp8 orelse return false;
        if (m < mx.min_m or (k_dim & 255) != 0 or (n & 127) != 0) return false;
        const m_pad = alignUp16(m);
        if (m_pad > mx.max_act_m or k_dim > mx.max_act_k) return false;

        const p = mx.getOrCreatePlan(.mx8, m_pad, n, k_dim) catch return false;
        const lay = mx8ActLayout(m_pad, k_dim);
        const x_q = mx.act_buf.ptr;
        const x_sf = mx.act_buf.ptr + lay.sf_off;

        const total_warps = lay.rp_m * (k_dim / 256);
        try self.run(quant_fn, .{ (total_warps + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, .{
            x_h2,
            x_sc,
            x_q,
            x_sf,
            @as(c_int, @intCast(m)),
            @as(c_int, @intCast(m_pad)),
            @as(c_int, @intCast(k_dim)),
        });

        const lt_ = cuda.cublaslt;
        const api = mx.lt.api;
        try mx.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_a_scale_pointer, &w_sf, @sizeOf(u64)), "dspark mx8 a sf");
        try mx.lt.check(api.cublasLtMatmulDescSetAttribute(p.desc, lt_.desc_b_scale_pointer, &x_sf, @sizeOf(u64)), "dspark mx8 b sf");
        const one: f32 = 1.0;
        const zero: f32 = 0.0;
        try mx.lt.check(api.cublasLtMatmul(mx.handle, p.desc, &one, w_q, p.a, x_q, p.b, &zero, y_bf16, p.c, y_bf16, p.c, &p.algo, mx.workspace.ptr, mx.workspace.len, self.stream.handle), "dspark mx8 matmul");
        return true;
    }

    /// V15-C3 batched BF16 cuBLASLt dispatch for `conv_proj` (`[m, 2048] x [512, 2048]^T -> [m, 512]` BF16)
    /// when `TF_THOR_V15_DSPARK_MX8=1` and `m >= 32` (exact BF16 parity; falls back to `self.k.conv_proj`).
    fn convProjBatch(self: *DSpark16, x_bf16: u64, w_bf16: u64, dyn_out: u64, m: usize) !void {
        if (self.mx8) |*mx| {
            if (m >= 32 and m <= mx.max_act_m) {
                if (mx.getOrCreatePlan(.bf16, m, 512, self.cfg.hidden_size)) |p| {
                    const one: f32 = 1.0;
                    const zero: f32 = 0.0;
                    try mx.lt.check(mx.lt.api.cublasLtMatmul(mx.handle, p.desc, &one, w_bf16, p.a, x_bf16, p.b, &zero, dyn_out, p.c, dyn_out, p.c, &p.algo, mx.workspace.ptr, mx.workspace.len, self.stream.handle), "dspark conv_proj bf16");
                    return;
                } else |_| {}
            }
        }
        try self.run(self.k.conv_proj, .{ 512, 1, 1 }, .{ 128, 1, 1 }, .{
            x_bf16,
            w_bf16,
            dyn_out,
            @as(c_int, @intCast(m)),
        });
    }

    fn gemmQ3Batch(
        self: *DSpark16,
        bk: BatchKernels,
        x_h2: u64,
        x_sc: u64,
        w_q3: u64,
        w_s3: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k_dim: usize,
        split1: usize,
        split2: usize,
        ws2_0: f32,
        ws2_1: f32,
        ws2_2: f32,
    ) !void {
        if (m <= 24) {
            return self.gemmQ3(x_h2, x_sc, w_q3, w_s3, y_bf16, m, n, k_dim, split1, split2, ws2_0, ws2_1, ws2_2);
        }
        const m_tiles = (m + 23) / 24;
        try self.run(bk.gemm_q3_tc_batch, .{ m_tiles, n / 32, 1 }, .{ 128, 1, 1 }, .{
            x_h2,
            x_sc,
            w_q3,
            w_s3,
            y_bf16,
            @as(c_int, @intCast(m)),
            @as(c_int, @intCast(n)),
            @as(c_int, @intCast(k_dim)),
            @as(c_int, @intCast(split1)),
            @as(c_int, @intCast(split2)),
            ws2_0,
            ws2_1,
            ws2_2,
        });
    }

    fn run(self: *DSpark16, f: cuda.Function, grid: [3]usize, block: [3]usize, args: anytype) !void {
        var a: cuda.Args = .{};
        inline for (args) |v| a.add(v);
        const cfg: cuda.Config = .{
            .grid = .{ .x = @intCast(grid[0]), .y = @intCast(grid[1]), .z = @intCast(grid[2]) },
            .block = .{ .x = @intCast(block[0]), .y = @intCast(block[1]), .z = @intCast(block[2]) },
        };
        try cuda.launch.launch(f, cfg, self.stream, &a);
    }

    fn gemmQ3(
        self: *DSpark16,
        x_h2: u64,
        x_sc: u64,
        w_q3: u64,
        w_s3: u64,
        y_bf16: u64,
        m: usize,
        n: usize,
        k_dim: usize,
        split1: usize,
        split2: usize,
        ws2_0: f32,
        ws2_1: f32,
        ws2_2: f32,
    ) !void {
        const f = if (m <= 1)
            self.k.gemm_q3_m1
        else if (m <= 8)
            self.k.gemm_q3_tc_m8
        else if (m <= 16)
            self.k.gemm_q3_tc_m16
        else
            self.k.gemm_q3_tc_m24;
        try self.run(f, .{ n / 32, 1, 1 }, .{ 128, 1, 1 }, .{
            x_h2,
            x_sc,
            w_q3,
            w_s3,
            y_bf16,
            @as(c_int, @intCast(m)),
            @as(c_int, @intCast(n)),
            @as(c_int, @intCast(k_dim)),
            @as(c_int, @intCast(split1)),
            @as(c_int, @intCast(split2)),
            ws2_0,
            ws2_1,
            ws2_2,
        });
    }

    fn absorbOne(self: *DSpark16, it: lanes.drafter.Absorb) !void {
        const st = self.streams.getPtr(it.stream) orelse return error.UnknownStream;
        const total: usize = if (it.rows) |r| r.len else it.features.rows;
        if (total == 0) return;

        // Long sequential prefill chunks only need the final SWA=2048 rows in the circular KV ring.
        const skip: usize = if (it.rows == null and total > ring_cap) total - ring_cap else 0;
        const effective = total - skip;
        const first_pos: i64 = @intCast(it.start + skip);
        st.sync.onEnterDsparkAbsorb(first_pos);
        const tap_in: usize = self.cfg.n_taps * self.cfg.hidden_size;
        const hkv: usize = self.cfg.num_kv_heads;
        const hd: usize = self.cfg.head_dim;
        const kv_rows: usize = 2 * hkv * hd;
        const kv_q3_off: u64 = 64 * 16 * 3 * 32 * 16; // rows 2048..2559 of [2560, 2048]
        const kv_s3_off: u64 = 64 * 16 * 32 * 4;
        const layer_kv_bytes = self.layerKvBytes();

        var done: usize = 0;
        while (done < effective) {
            const tile = @min(absorb_tile, effective - done);
            var rows_dev_ptr: u64 = 0;
            if (it.rows) |rows_slice| {
                const pin_i32 = self.scratch.host_pin.slice(i32)[0..tile];
                for (0..tile) |i| pin_i32[i] = @intCast(rows_slice[skip + done + i]);
                try self.scratch.rows_dev.uploadAsync(0, std.mem.sliceAsBytes(pin_i32), self.stream.handle);
                rows_dev_ptr = self.scratch.rows_dev.ptr;
            }
            const src_start: u64 = it.start + (if (it.rows == null) skip + done else 0);
            const dst_pos_base: i64 = @intCast(it.start + skip + done);

            // 1. Circular tap ring gather + Had-32 -> tap_had_h2 [tile, tap_in / 2]
            try self.run(self.k.gather_taps_had32, .{ tile, tap_in / 256, 1 }, .{ 256, 1, 1 }, .{
                it.features.buffer,
                @as(i64, @intCast(self.ring_rows)),
                @as(i64, @intCast(src_start)),
                rows_dev_ptr,
                self.scratch.tap_had_h2.ptr,
                @as(c_int, @intCast(tile)),
                @as(c_int, @intCast(tap_in)),
            });

            // 2. fc(tap5) [2048, 10240]
            try self.gemmQ3(
                self.scratch.tap_had_h2.ptr,
                0,
                self.fc.q3.ptr,
                self.fc.s3.ptr,
                self.scratch.dr_fc_out.ptr,
                tile,
                self.cfg.hidden_size,
                tap_in,
                self.cfg.hidden_size,
                self.cfg.hidden_size,
                self.fc.ws2,
                self.fc.ws2,
                self.fc.ws2,
            );

            // 3. Optional fc_hc4(hn_buf) [2048, 8192] directly from post-L39 HC4 streams (`Features.normalized`)
            var hc4_out_ptr: u64 = 0;
            if (self.fc_hc4) |hc4_w| {
                if (it.features.normalized) |norm| {
                    if (norm.buffer != 0 and norm.row_bytes == wt.wide * 2 and src_start >= norm.start) {
                        const rel_base = src_start - norm.start;
                        const max_need: u64 = if (it.rows) |rs| blk: {
                            var mx: u64 = 0;
                            for (rs[skip + done ..][0..tile]) |r| mx = @max(mx, r);
                            break :blk rel_base + mx + 1;
                        } else rel_base + tile;
                        if (max_need <= norm.rows) {
                            const hc4_src = norm.buffer + norm.byte_offset + rel_base * norm.row_bytes;
                            try self.run(self.k.hc4_norm_had32, .{ tile, 4, 1 }, .{ 256, 1, 1 }, .{
                                hc4_src,
                                self.hc4_scale_f32,
                                rows_dev_ptr,
                                self.scratch.hc4_had_h2.ptr,
                                @as(c_int, @intCast(tile)),
                                wt.eps,
                            });
                            try self.gemmQ3(
                                self.scratch.hc4_had_h2.ptr,
                                0,
                                hc4_w.q3.ptr,
                                hc4_w.s3.ptr,
                                self.scratch.dr_hc4_out.ptr,
                                tile,
                                self.cfg.hidden_size,
                                wt.wide,
                                self.cfg.hidden_size,
                                self.cfg.hidden_size,
                                hc4_w.ws2,
                                hc4_w.ws2,
                                hc4_w.ws2,
                            );
                            hc4_out_ptr = self.scratch.dr_hc4_out.ptr;
                        }
                    }
                }
            }

            // 4. Add fc_hc4 + hidden_norm RMSNorm + Had-32 -> dr_fc_had_h2 [tile, 1024]
            try self.run(self.k.add_rmsnorm_had32, .{ tile, 1, 1 }, .{ 256, 1, 1 }, .{
                self.scratch.dr_fc_out.ptr,
                hc4_out_ptr,
                self.hidden_norm_w.ptr,
                self.scratch.dr_fc_had_h2.ptr,
                @as(c_int, @intCast(tile)),
                self.cfg.rms_norm_eps,
            });

            // 5. Project KV-only slice per layer and store into SWA=2048 circular ring
            for (0..self.cfg.num_layers) |dl| {
                const ly = &self.layers[dl];
                try self.gemmQ3(
                    self.scratch.dr_fc_had_h2.ptr,
                    0,
                    ly.w_qkv.q3.ptr + kv_q3_off,
                    ly.w_qkv.s3.ptr + kv_s3_off,
                    self.scratch.dr_qkv.ptr,
                    tile,
                    kv_rows,
                    self.cfg.hidden_size,
                    kv_rows,
                    kv_rows,
                    ly.w_qkv.ws2,
                    ly.w_qkv.ws2,
                    ly.w_qkv.ws2,
                );
                const k_ring = st.kv_ring.ptr + (dl * 2 + 0) * layer_kv_bytes;
                const v_ring = st.kv_ring.ptr + (dl * 2 + 1) * layer_kv_bytes;
                try self.run(self.k.prep_qkv_rope_ring, .{ tile, hkv, 1 }, .{ 128, 1, 1 }, .{
                    self.scratch.dr_qkv.ptr,
                    ly.q_norm_w.ptr,
                    ly.k_norm_w.ptr,
                    @as(u64, 0),
                    k_ring,
                    v_ring,
                    dst_pos_base,
                    @as(c_int, @intCast(tile)),
                    @as(c_int, @intCast(self.cfg.num_heads)),
                    @as(c_int, @intCast(hkv)),
                    @as(c_int, @intCast(ring_cap)),
                    @as(c_int, 1),
                });
            }

            done += tile;
        }
    }

    fn runBackbone(self: *DSpark16, st: *const StreamState, anchor_pos: i64, bs: usize) !void {
        const h_dim: usize = self.cfg.hidden_size;
        const inter: usize = self.cfg.intermediate_size;
        const hq: usize = self.cfg.num_heads;
        const hkv: usize = self.cfg.num_kv_heads;
        const qkv_dim: usize = (hq + 2 * hkv) * self.cfg.head_dim;
        const layer_kv_bytes = self.layerKvBytes();

        // Embed lookup (target BF16 embed_tokens) + Layer 0 input_layernorm
        try self.run(self.k.embed_rmsnorm, .{ bs, 1, 1 }, .{ 256, 1, 1 }, .{
            self.embed_table,
            self.scratch.d_tok_ids.ptr,
            self.layers[0].input_ln_w.ptr,
            self.scratch.dr_x.ptr,
            self.scratch.dr_norm.ptr,
            @as(c_int, @intCast(bs)),
            self.cfg.rms_norm_eps,
        });

        for (0..self.cfg.num_layers) |dl| {
            const ly = &self.layers[dl];
            // 1. Attention GroupedDynamicCausalConv prepare (fused scaled Had-32)
            try self.run(self.k.conv_proj, .{ 512, 1, 1 }, .{ 128, 1, 1 }, .{
                self.scratch.dr_norm.ptr,
                ly.attn_conv_proj.ptr,
                self.scratch.dr_conv_dyn.ptr,
                @as(c_int, @intCast(bs)),
            });
            try self.run(self.k.conv_prepare, .{ bs, 1, 1 }, .{ 256, 1, 1 }, .{
                self.scratch.dr_norm.ptr,
                ly.attn_conv_base.ptr,
                self.scratch.dr_conv_dyn.ptr,
                self.scratch.dr_conv_h2.ptr,
                self.scratch.dr_conv_sc.ptr,
                @as(c_int, @intCast(bs)),
            });

            // 2. QKV [2560, 2048]
            try self.gemmQ3(
                self.scratch.dr_conv_h2.ptr,
                self.scratch.dr_conv_sc.ptr,
                ly.w_qkv.q3.ptr,
                ly.w_qkv.s3.ptr,
                self.scratch.dr_qkv.ptr,
                bs,
                qkv_dim,
                h_dim,
                qkv_dim,
                qkv_dim,
                ly.w_qkv.ws2,
                ly.w_qkv.ws2,
                ly.w_qkv.ws2,
            );

            // 3. QKV RMSNorm + NeoX RoPE + Split-K Ring Attention + Merge Had-32
            try self.run(self.k.prep_qkv_rope_ring, .{ bs, hq + hkv, 1 }, .{ 128, 1, 1 }, .{
                self.scratch.dr_qkv.ptr,
                ly.q_norm_w.ptr,
                ly.k_norm_w.ptr,
                self.scratch.dr_q.ptr,
                self.scratch.dr_k_blk.ptr,
                self.scratch.dr_v_blk.ptr,
                anchor_pos,
                @as(c_int, @intCast(bs)),
                @as(c_int, @intCast(hq)),
                @as(c_int, @intCast(hkv)),
                @as(c_int, @intCast(max_block)),
                @as(c_int, 0),
            });

            const k_ring = st.kv_ring.ptr + (dl * 2 + 0) * layer_kv_bytes;
            const v_ring = st.kv_ring.ptr + (dl * 2 + 1) * layer_kv_bytes;
            // On cached KV resume or after a Phase 1A MTP -> DSpark transition, clamp sliding window to populated ring rows
            // so attention never attends over stale or zeroed unabsorbed KV positions.
            const eff_swa: u32 = st.sync.effectiveSwa(anchor_pos, self.cfg.sliding_window);
            try self.run(self.k.attn_splitk_ring, .{ attn_splits, hkv, (bs + 7) / 8 }, .{ 256, 1, 1 }, .{
                self.scratch.dr_q.ptr,
                k_ring,
                v_ring,
                self.scratch.dr_k_blk.ptr,
                self.scratch.dr_v_blk.ptr,
                self.scratch.dr_part_o.ptr,
                self.scratch.dr_part_m.ptr,
                self.scratch.dr_part_l.ptr,
                anchor_pos,
                @as(c_int, @intCast(bs)),
                @as(c_int, @intCast(hq)),
                @as(c_int, @intCast(hkv)),
                @as(c_int, @intCast(eff_swa)),
                @as(c_int, if (self.cfg.is_causal) 1 else 0),
                @as(c_int, @intCast(attn_splits)),
            });

            try self.run(self.k.attn_merge_had32, .{ bs, hq, 1 }, .{ 32, 1, 1 }, .{
                self.scratch.dr_part_o.ptr,
                self.scratch.dr_part_m.ptr,
                self.scratch.dr_part_l.ptr,
                self.scratch.dr_attn_h2.ptr,
                @as(c_int, @intCast(hq)),
                @as(c_int, @intCast(attn_splits)),
            });

            // 4. O-proj [2048, 2048] + Conv finish + Residual + post_attn_ln
            try self.gemmQ3(
                self.scratch.dr_attn_h2.ptr,
                0,
                ly.w_o.q3.ptr,
                ly.w_o.s3.ptr,
                self.scratch.dr_sub_out.ptr,
                bs,
                h_dim,
                h_dim,
                h_dim,
                h_dim,
                ly.w_o.ws2,
                ly.w_o.ws2,
                ly.w_o.ws2,
            );
            try self.run(self.k.conv_finish_res_norm, .{ bs, 1, 1 }, .{ 256, 1, 1 }, .{
                self.scratch.dr_sub_out.ptr,
                ly.attn_conv_base.ptr,
                self.scratch.dr_conv_dyn.ptr,
                self.scratch.dr_x.ptr,
                ly.post_attn_ln_w.ptr,
                self.scratch.dr_norm.ptr,
                @as(c_int, @intCast(bs)),
                self.cfg.rms_norm_eps,
            });

            // 5. MLP Conv prepare + Gate+Up + SwiGLU Had-32 + Down + Conv finish + Residual + Next LN
            try self.run(self.k.conv_proj, .{ 512, 1, 1 }, .{ 128, 1, 1 }, .{
                self.scratch.dr_norm.ptr,
                ly.mlp_conv_proj.ptr,
                self.scratch.dr_conv_dyn.ptr,
                @as(c_int, @intCast(bs)),
            });
            try self.run(self.k.conv_prepare, .{ bs, 1, 1 }, .{ 256, 1, 1 }, .{
                self.scratch.dr_norm.ptr,
                ly.mlp_conv_base.ptr,
                self.scratch.dr_conv_dyn.ptr,
                self.scratch.dr_conv_h2.ptr,
                self.scratch.dr_conv_sc.ptr,
                @as(c_int, @intCast(bs)),
            });
            try self.gemmQ3(
                self.scratch.dr_conv_h2.ptr,
                self.scratch.dr_conv_sc.ptr,
                ly.w_gu_q3.ptr,
                ly.w_gu_s3.ptr,
                self.scratch.dr_gu.ptr,
                bs,
                2 * inter,
                h_dim,
                inter,
                2 * inter,
                ly.w_gu_ws2[0],
                ly.w_gu_ws2[1],
                ly.w_gu_ws2[1],
            );
            try self.run(self.k.swiglu_had32, .{ (bs * inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, .{
                self.scratch.dr_gu.ptr,
                self.scratch.dr_act_h2.ptr,
                @as(c_int, @intCast(bs)),
                @as(c_int, @intCast(inter)),
            });
            try self.gemmQ3(
                self.scratch.dr_act_h2.ptr,
                0,
                ly.w_dn.q3.ptr,
                ly.w_dn.s3.ptr,
                self.scratch.dr_sub_out.ptr,
                bs,
                h_dim,
                inter,
                h_dim,
                h_dim,
                ly.w_dn.ws2,
                ly.w_dn.ws2,
                ly.w_dn.ws2,
            );
            const next_nw = if (dl + 1 < self.cfg.num_layers) self.layers[dl + 1].input_ln_w.ptr else self.norm_w.ptr;
            try self.run(self.k.conv_finish_res_norm, .{ bs, 1, 1 }, .{ 256, 1, 1 }, .{
                self.scratch.dr_sub_out.ptr,
                ly.mlp_conv_base.ptr,
                self.scratch.dr_conv_dyn.ptr,
                self.scratch.dr_x.ptr,
                next_nw,
                self.scratch.dr_norm.ptr,
                @as(c_int, @intCast(bs)),
                self.cfg.rms_norm_eps,
            });
        }
    }

    fn runHeadRange(
        self: *DSpark16,
        j_start: usize,
        j_end: usize,
        temp: f32,
        top_k: c_int,
        top_p: f32,
        seed: u64,
        step_idx: u64,
    ) !void {
        const k_cnt = j_end - j_start;
        if (k_cnt == 0) return;
        const v_sub: usize = self.cfg.draft_vocab_size;
        const n_blks: usize = (v_sub + 255) / 256;
        const red_threads: usize = ((n_blks + 31) / 32) * 32;
        const inv_t: f32 = if (temp > 0.0) (1.0 / temp) else 1.0;

        // pred_h = dr_norm + 2048 bf16 (skip slot 0 anchor)
        const ph_sub = self.scratch.dr_norm.ptr + (1 + j_start) * self.cfg.hidden_size * 2;
        try self.run(self.k.had32_k2048_scaled, .{ k_cnt, 1, 1 }, .{ 256, 1, 1 }, .{
            ph_sub,
            self.scratch.pred_had_h2.ptr,
            self.scratch.pred_sc.ptr,
            @as(c_int, @intCast(k_cnt)),
        });

        const lm_fn = if (k_cnt <= 8) self.k.lm_head_q3_bf16_m8 else self.k.lm_head_q3_bf16_m16;
        try self.run(lm_fn, .{ (v_sub + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, .{
            self.scratch.pred_had_h2.ptr,
            self.scratch.pred_sc.ptr,
            self.lm_head.q3.ptr,
            self.lm_head.s3.ptr,
            self.scratch.base_bf16.ptr + j_start * v_sub * 2,
            @as(c_int, @intCast(k_cnt)),
            @as(c_int, @intCast(v_sub)),
            self.lm_head.ws2,
        });

        const eng_q34: u64 = if (self.has_engram56) self.eng_q_proj.ptr else 0;
        const eng_q56: u64 = if (self.has_engram56) self.eng_q_proj_56.ptr else 0;
        const d_q34: u64 = if (self.has_engram56) self.scratch.d_q34.ptr + j_start * self.cfg.engram_gate_dim * 4 else 0;
        const d_q56: u64 = if (self.has_engram56) self.scratch.d_q56.ptr + j_start * self.cfg.engram_gate_dim * 4 else 0;
        try self.run(self.k.prep_slot_projs, .{ k_cnt, if (self.has_engram56) @as(usize, 384) else @as(usize, 256), 1 }, .{ 128, 1, 1 }, .{
            ph_sub,
            self.sel_hidden_proj.ptr,
            eng_q34,
            eng_q56,
            self.scratch.d_hp.ptr + j_start * self.cfg.selector_rank * 4,
            d_q34,
            d_q56,
            @as(c_int, @intCast(k_cnt)),
        });

        var j = j_start;
        while (j < j_end) : (j += 1) {
            try self.run(self.k.engram56_markov_vec, .{ 1, 1, 1 }, .{ 256, 1, 1 }, .{
                self.scratch.d_hp.ptr,
                if (self.has_engram56) self.scratch.d_q34.ptr else @as(u64, 0),
                if (self.has_engram56) self.scratch.d_q56.ptr else @as(u64, 0),
                self.sel_pred_cb.ptr,
                if (self.has_engram56) self.eng_tables[0].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[1].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[2].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[3].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[4].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[5].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[6].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[7].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_k_proj.ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_k_proj_56.ptr else @as(u64, 0),
                self.eng_gate_scale,
                self.eng_gate_bias,
                self.eng_gate_scale_56,
                self.eng_gate_bias_56,
                @as(c_int, @intCast(self.cfg.engram_slots_34)),
                @as(c_int, @intCast(self.cfg.engram_slots_56)),
                self.scratch.d_hist_init.ptr,
                self.scratch.d_hist_cur.ptr,
                self.scratch.d_ei8.ptr,
                self.scratch.d_esc.ptr,
                @as(c_int, @intCast(j)),
            });

            try self.run(self.k.dp4a_score_topk, .{ n_blks, 1, 1 }, .{ 256, 1, 1 }, .{
                self.scratch.base_bf16.ptr,
                self.sel_succ_i8.ptr,
                self.sel_succ_sc.ptr,
                self.scratch.d_ei8.ptr,
                self.scratch.d_esc.ptr,
                self.scratch.d_blk_ids.ptr,
                self.scratch.d_blk_vals.ptr,
                self.scratch.d_blk_max.ptr,
                self.scratch.d_blk_sum.ptr,
                @as(c_int, @intCast(j)),
                @as(c_int, @intCast(v_sub)),
                inv_t,
                @as(c_int, @intCast(v_sub)),
                @as(f32, -0.65),
            });

            try self.run(self.k.topk_reduce, .{ 1, 1, 1 }, .{ red_threads, 1, 1 }, .{
                self.scratch.d_blk_ids.ptr,
                self.scratch.d_blk_vals.ptr,
                self.scratch.d_blk_max.ptr,
                self.scratch.d_blk_sum.ptr,
                self.d_sub_ids.ptr,
                self.scratch.d_hist_cur.ptr,
                self.scratch.d_draft_toks.ptr,
                self.scratch.d_conf_probs.ptr,
                @as(c_int, @intCast(j)),
                @as(c_int, 16),
                temp,
                top_k,
                top_p,
                seed,
                step_idx,
                @as(c_int, @intCast(n_blks)),
            });
        }
    }

    fn holdOne(self: *DSpark16, it: lanes.drafter.Hold) !void {
        const st = self.streams.getPtr(it.stream) orelse return error.UnknownStream;
        const depth: u32 = @min(it.depth, max_depth);
        if (depth == 0) {
            st.held_depth = 0;
            return;
        }
        const bs: usize = @as(usize, depth) + 1;
        const anchor_pos: i64 = @intCast(it.position -| 1);

        // Stage tok_ids [bs] and hist5 [5] into pinned buffer
        const pin_toks = self.scratch.host_pin.slice(i32)[0..bs];
        pin_toks[0] = @intCast(it.pending);
        for (1..bs) |i| pin_toks[i] = @intCast(self.cfg.mask_token_id);
        const hist5 = buildHist5(it.tokens, it.pending, it.position);
        const pin_hist = self.scratch.host_pin.slice(i32)[32..37];
        @memcpy(pin_hist, &hist5);

        try self.scratch.d_tok_ids.uploadAsync(0, std.mem.sliceAsBytes(pin_toks), self.stream.handle);
        try self.scratch.d_hist_init.uploadAsync(0, std.mem.sliceAsBytes(pin_hist), self.stream.handle);

        var temp: f32 = 0.0;
        var top_k: c_int = 0;
        var top_p: f32 = 1.0;
        var seed: u64 = 42;
        if (it.sampling) |sm| {
            if (sm.temperature > 0.0) {
                temp = @floatCast(sm.temperature);
                top_k = @intCast(sm.top_k);
                top_p = @floatCast(sm.top_p);
                seed = sm.seed;
            }
        }

        const step_idx = st.step_idx;
        st.step_idx += 1;
        st.sync.onEnterDsparkHold();

        const do_2pass = self.pass2_unmask > 0 and self.cfg.is_causal and depth > self.pass2_unmask;
        if (do_2pass) {
            const u_2p: usize = @min(@as(usize, self.pass2_unmask), @min(@as(usize, 3), @as(usize, depth) - 1));
            try self.runBackbone(st, anchor_pos, u_2p + 1);
            try self.runHeadRange(0, u_2p, temp, top_k, top_p, seed, step_idx);
            try self.run(self.k.prep_pass2, .{ 1, 1, 1 }, .{ 32, 1, 1 }, .{
                self.scratch.d_tok_ids.ptr,
                self.scratch.d_draft_toks.ptr,
                self.scratch.d_hist_init.ptr,
                self.scratch.d_hist_cur.ptr,
                @as(c_int, @intCast(self.cfg.mask_token_id)),
                @as(c_int, @intCast(bs)),
                @as(c_int, @intCast(u_2p)),
            });
            try self.runBackbone(st, anchor_pos, bs);
            try self.runHeadRange(u_2p, depth, temp, top_k, top_p, seed, step_idx);
        } else {
            try self.runBackbone(st, anchor_pos, bs);
            try self.runHeadRange(0, depth, temp, top_k, top_p, seed, step_idx);
        }

        // Read back drafted tokens and calibrated confidences in one sync
        const out_toks_pin = self.scratch.host_pin.slice(u32)[64..][0..depth];
        const out_conf_pin = self.scratch.host_pin.slice(f32)[96..][0..depth];
        try self.scratch.d_draft_toks.downloadAsync(0, std.mem.sliceAsBytes(out_toks_pin), self.stream.handle);
        try self.scratch.d_conf_probs.downloadAsync(0, std.mem.sliceAsBytes(out_conf_pin), self.stream.handle);
        try self.stream.synchronize();

        @memcpy(st.held_toks[0..depth], out_toks_pin);
        @memcpy(st.held_conf[0..depth], out_conf_pin);
        st.held_depth = depth;

        // Compute temperature-calibrated cumulative survival probabilities for lanes.allocateDrafts.
        const chosen_m = selectConfidenceHorizon(
            st.held_conf[0..depth],
            depth,
            self.costs[0..self.n_costs],
            self.draft_ms,
            temp,
            st.held_probs[0..depth],
        );
        st.chosen_m = chosen_m;
        if (self.conf_m_mode == 2) {
            const keep_drafts: usize = @min(@as(usize, depth), @as(usize, chosen_m -| 1));
            for (keep_drafts..depth) |j| st.held_probs[j] = 0.0;
        }
    }

    // ---- V14-P1B Batched Q4-DSpark-16 Absorb & Hold (1x weight read, 1 sync across B streams) --

    fn flushAbsorbBatchTile(
        self: *DSpark16,
        bk: BatchKernels,
        bs: *BatchScratch,
        m_tile: usize,
        any_hc4: bool,
    ) !void {
        if (m_tile == 0) return;
        const tap_in: usize = self.cfg.n_taps * self.cfg.hidden_size;
        const hkv: usize = self.cfg.num_kv_heads;
        const hd: usize = self.cfg.head_dim;
        const kv_rows: usize = 2 * hkv * hd;
        const kv_q3_off: u64 = 64 * 16 * 3 * 32 * 16;
        const kv_s3_off: u64 = 64 * 16 * 32 * 4;
        const layer_kv_bytes = self.layerKvBytes();

        const meta_bytes = m_tile * @sizeOf(DsparkAbsorbRow);
        const pin_u8 = bs.host_pin.slice(u8);
        try bs.absorb_meta.uploadAsync(0, pin_u8[batch_pin_absorb_off .. batch_pin_absorb_off + meta_bytes], self.stream.handle);

        // 1. Batched tap-ring gather + Had-32
        try self.run(bk.gather_taps_had32_batch, .{ m_tile, tap_in / 256, 1 }, .{ 256, 1, 1 }, .{
            bs.absorb_meta.ptr,
            @as(i64, @intCast(self.ring_rows)),
            bs.tap_had_h2.ptr,
            @as(c_int, @intCast(m_tile)),
            @as(c_int, @intCast(tap_in)),
        });

        // 2. fc(tap5) [2048, 10240] — read 1x across all B streams (V15-C3 MXFP8 tcgen05 when m >= min_m)!
        const used_fc_mx8 = if (self.mx8) |*mx|
            try self.tryGemmMx8Batch(bk, bs.tap_had_h2.ptr, 0, mx.fc.qPtr(), mx.fc.sfPtr(), bs.dr_fc_out.ptr, m_tile, self.cfg.hidden_size, tap_in)
        else
            false;
        if (!used_fc_mx8) {
            try self.gemmQ3Batch(
                bk,
                bs.tap_had_h2.ptr,
                0,
                self.fc.q3.ptr,
                self.fc.s3.ptr,
                bs.dr_fc_out.ptr,
                m_tile,
                self.cfg.hidden_size,
                tap_in,
                self.cfg.hidden_size,
                self.cfg.hidden_size,
                self.fc.ws2,
                self.fc.ws2,
                self.fc.ws2,
            );
        }

        // 3. Optional fc_hc4(hn_buf) [2048, 8192] — read 1x across all B streams!
        var hc4_out_ptr: u64 = 0;
        if (any_hc4) if (self.fc_hc4) |hc4_w| {
            try self.run(bk.hc4_norm_had32_batch, .{ m_tile, 4, 1 }, .{ 256, 1, 1 }, .{
                bs.absorb_meta.ptr,
                self.hc4_scale_f32,
                bs.hc4_had_h2.ptr,
                @as(c_int, @intCast(m_tile)),
                wt.eps,
            });
            const used_hc4_mx8 = if (self.mx8) |*mx|
                if (mx.fc_hc4) |mx_hc4|
                    try self.tryGemmMx8Batch(bk, bs.hc4_had_h2.ptr, 0, mx_hc4.qPtr(), mx_hc4.sfPtr(), bs.dr_hc4_out.ptr, m_tile, self.cfg.hidden_size, wt.wide)
                else
                    false
            else
                false;
            if (!used_hc4_mx8) {
                try self.gemmQ3Batch(
                    bk,
                    bs.hc4_had_h2.ptr,
                    0,
                    hc4_w.q3.ptr,
                    hc4_w.s3.ptr,
                    bs.dr_hc4_out.ptr,
                    m_tile,
                    self.cfg.hidden_size,
                    wt.wide,
                    self.cfg.hidden_size,
                    self.cfg.hidden_size,
                    hc4_w.ws2,
                    hc4_w.ws2,
                    hc4_w.ws2,
                );
            }
            hc4_out_ptr = bs.dr_hc4_out.ptr;
        };

        // 4. Add fc_hc4 + hidden_norm RMSNorm + Had-32 -> dr_fc_had_h2
        try self.run(self.k.add_rmsnorm_had32, .{ m_tile, 1, 1 }, .{ 256, 1, 1 }, .{
            bs.dr_fc_out.ptr,
            hc4_out_ptr,
            self.hidden_norm_w.ptr,
            bs.dr_fc_had_h2.ptr,
            @as(c_int, @intCast(m_tile)),
            self.cfg.rms_norm_eps,
        });

        // 5. Batched per-layer KV projection + per-stream SWA=2048 circular ring store
        const kv_sl = mx8KvSliceOffsets(self.cfg.num_heads, hkv, hd, self.cfg.hidden_size);
        for (0..self.cfg.num_layers) |dl| {
            const ly = &self.layers[dl];
            const used_kv_mx8 = if (self.mx8) |*mx|
                try self.tryGemmMx8Batch(
                    bk,
                    bs.dr_fc_had_h2.ptr,
                    0,
                    mx.layers[dl].w_qkv.qPtr() + kv_sl.q_off,
                    mx.layers[dl].w_qkv.sfPtr() + kv_sl.sf_off,
                    bs.dr_qkv.ptr,
                    m_tile,
                    kv_rows,
                    self.cfg.hidden_size,
                )
            else
                false;
            if (!used_kv_mx8) {
                try self.gemmQ3Batch(
                    bk,
                    bs.dr_fc_had_h2.ptr,
                    0,
                    ly.w_qkv.q3.ptr + kv_q3_off,
                    ly.w_qkv.s3.ptr + kv_s3_off,
                    bs.dr_qkv.ptr,
                    m_tile,
                    kv_rows,
                    self.cfg.hidden_size,
                    kv_rows,
                    kv_rows,
                    ly.w_qkv.ws2,
                    ly.w_qkv.ws2,
                    ly.w_qkv.ws2,
                );
            }
            const layer_kv_off: u64 = @intCast(dl * 2 * layer_kv_bytes);
            try self.run(bk.prep_kv_rope_ring_batch, .{ m_tile, hkv, 1 }, .{ 128, 1, 1 }, .{
                bs.dr_qkv.ptr,
                ly.k_norm_w.ptr,
                bs.absorb_meta.ptr,
                layer_kv_off,
                @as(u64, @intCast(layer_kv_bytes)),
                @as(c_int, @intCast(m_tile)),
                @as(c_int, @intCast(hkv)),
            });
        }
    }

    fn absorbBatch(self: *DSpark16, bk: BatchKernels, items: []const lanes.drafter.Absorb) !void {
        var total_rows: usize = 0;
        for (items) |it| {
            const total: usize = if (it.rows) |r| r.len else it.features.rows;
            if (total == 0) continue;
            const skip: usize = if (it.rows == null and total > ring_cap) total - ring_cap else 0;
            total_rows += total - skip;
        }
        if (total_rows == 0) return;

        const tile_cap: usize = @min(batch_absorb_tile, @max(@as(usize, 384), total_rows));
        const bs = try self.ensureBatchScratch(tile_cap, batch_max_lanes);
        const pin_u8 = bs.host_pin.slice(u8);
        const meta_slice: []DsparkAbsorbRow = @alignCast(std.mem.bytesAsSlice(
            DsparkAbsorbRow,
            pin_u8[batch_pin_absorb_off .. batch_pin_absorb_off + tile_cap * @sizeOf(DsparkAbsorbRow)],
        ));

        var m_cur: usize = 0;
        var any_hc4 = false;
        for (items) |it| {
            const st = self.streams.getPtr(it.stream) orelse return error.UnknownStream;
            const total: usize = if (it.rows) |r| r.len else it.features.rows;
            if (total == 0) continue;
            const skip: usize = if (it.rows == null and total > ring_cap) total - ring_cap else 0;
            const first_pos: i64 = @intCast(it.start + skip);
            st.sync.onEnterDsparkAbsorb(first_pos);

            const norm_opt = if (self.fc_hc4 != null) it.features.normalized else null;
            var idx: usize = skip;
            while (idx < total) : (idx += 1) {
                const src_pos_u: u64 = if (it.rows) |rs| it.start + rs[idx] else it.start + idx;
                const dst_pos_u: u64 = it.start + idx;
                var hc4_row: u64 = 0;
                if (norm_opt) |norm| {
                    if (norm.buffer != 0 and norm.row_bytes == wt.wide * 2 and src_pos_u >= norm.start) {
                        const rel = src_pos_u - norm.start;
                        if (rel < norm.rows) {
                            hc4_row = norm.buffer + norm.byte_offset + rel * norm.row_bytes;
                            any_hc4 = true;
                        }
                    }
                }
                meta_slice[m_cur] = .{
                    .tap_ring = it.features.buffer,
                    .hc4_row = hc4_row,
                    .kv_ring = st.kv_ring.ptr,
                    .src_pos = @intCast(src_pos_u),
                    .dst_pos = @intCast(dst_pos_u),
                };
                m_cur += 1;
                if (m_cur == tile_cap) {
                    try self.flushAbsorbBatchTile(bk, bs, m_cur, any_hc4);
                    // Sync only if another absorb tile must reuse host_pin[batch_pin_absorb_off..]
                    if (idx + 1 < total or it.stream != items[items.len - 1].stream) {
                        try self.stream.synchronize();
                    }
                    m_cur = 0;
                    any_hc4 = false;
                }
            }
        }
        if (m_cur > 0) {
            try self.flushAbsorbBatchTile(bk, bs, m_cur, any_hc4);
        }
    }

    fn holdBatch(self: *DSpark16, bk: BatchKernels, items: []const lanes.drafter.Hold) !void {
        const b_cnt = items.len;
        if (b_cnt == 0) return;
        std.debug.assert(b_cnt <= batch_max_lanes);

        var max_d: usize = 0;
        var depths: [batch_max_lanes]u32 = undefined;
        var states: [batch_max_lanes]*StreamState = undefined;
        var temps: [batch_max_lanes]f32 = undefined;
        for (items, 0..) |it, bi| {
            const st = self.streams.getPtr(it.stream) orelse return error.UnknownStream;
            states[bi] = st;
            const d_b: u32 = @min(it.depth, max_depth);
            depths[bi] = d_b;
            max_d = @max(max_d, d_b);
        }
        if (max_d == 0) {
            for (states[0..b_cnt]) |st| st.held_depth = 0;
            return;
        }

        const bs_stride: usize = max_d + 1;
        const m_tot: usize = b_cnt * bs_stride;
        const m_pred: usize = b_cnt * max_d;
        const bs = try self.ensureBatchScratch(@max(m_tot, m_pred), b_cnt);

        const pin_u8 = bs.host_pin.slice(u8);
        const tok_off: usize = batch_pin_hold_off + 0;
        const hist_off: usize = batch_pin_hold_off + 4096;
        const attn_off: usize = batch_pin_hold_off + 6144;
        const head_off: usize = batch_pin_hold_off + 8192;
        const out_toks_off: usize = batch_pin_hold_off + 12288;
        const out_conf_off: usize = batch_pin_hold_off + 16384;

        const tok_pin: []i32 = @alignCast(std.mem.bytesAsSlice(i32, pin_u8[tok_off .. tok_off + m_tot * 4]));
        const hist_pin: []i32 = @alignCast(std.mem.bytesAsSlice(i32, pin_u8[hist_off .. hist_off + b_cnt * 5 * 4]));
        const attn_pin: []DsparkAttnLane = @alignCast(std.mem.bytesAsSlice(DsparkAttnLane, pin_u8[attn_off .. attn_off + b_cnt * @sizeOf(DsparkAttnLane)]));
        const head_pin: []DsparkHeadLane = @alignCast(std.mem.bytesAsSlice(DsparkHeadLane, pin_u8[head_off .. head_off + b_cnt * @sizeOf(DsparkHeadLane)]));

        for (items, 0..) |it, bi| {
            const st = states[bi];
            const d_b = depths[bi];
            const bs_b: usize = @as(usize, d_b) + 1;
            const anchor_pos: i64 = @intCast(it.position -| 1);

            const row_base = bi * bs_stride;
            tok_pin[row_base] = @intCast(it.pending);
            for (1..bs_stride) |slot| tok_pin[row_base + slot] = @intCast(self.cfg.mask_token_id);

            const h5 = buildHist5(it.tokens, it.pending, it.position);
            @memcpy(hist_pin[bi * 5 ..][0..5], &h5);

            attn_pin[bi] = .{
                .kv_ring = st.kv_ring.ptr,
                .anchor_pos = anchor_pos,
                .bs = @intCast(bs_b),
                .eff_swa = @intCast(st.sync.effectiveSwa(anchor_pos, self.cfg.sliding_window)),
            };

            var temp: f32 = 0.0;
            var top_k: i32 = 0;
            var top_p: f32 = 1.0;
            var seed: u64 = 42;
            if (it.sampling) |sm| {
                if (sm.temperature > 0.0) {
                    temp = @floatCast(sm.temperature);
                    top_k = @intCast(sm.top_k);
                    top_p = @floatCast(sm.top_p);
                    seed = sm.seed;
                }
            }
            temps[bi] = temp;
            const step_idx = st.step_idx;
            st.step_idx += 1;
            st.sync.onEnterDsparkHold();

            head_pin[bi] = .{
                .seed = seed,
                .step_idx = step_idx,
                .temp = temp,
                .inv_temp = if (temp > 0.0) (1.0 / temp) else 1.0,
                .top_p = top_p,
                .top_k = top_k,
                .depth = @intCast(d_b),
            };
        }

        // 1. Single async metadata & input upload for all B streams (zero syncs)
        try bs.d_tok_ids.uploadAsync(0, pin_u8[tok_off .. tok_off + m_tot * 4], self.stream.handle);
        try bs.d_hist_init.uploadAsync(0, pin_u8[hist_off .. hist_off + b_cnt * 5 * 4], self.stream.handle);
        try bs.attn_lanes.uploadAsync(0, pin_u8[attn_off .. attn_off + b_cnt * @sizeOf(DsparkAttnLane)], self.stream.handle);
        try bs.head_lanes.uploadAsync(0, pin_u8[head_off .. head_off + b_cnt * @sizeOf(DsparkHeadLane)], self.stream.handle);

        const h_dim: usize = self.cfg.hidden_size;
        const inter: usize = self.cfg.intermediate_size;
        const hq: usize = self.cfg.num_heads;
        const hkv: usize = self.cfg.num_kv_heads;
        const qkv_dim: usize = (hq + 2 * hkv) * self.cfg.head_dim;
        const layer_kv_bytes = self.layerKvBytes();
        const t_tiles = (bs_stride + 7) / 8;

        // 2. Batched Embed + Layer-0 RMSNorm
        try self.run(self.k.embed_rmsnorm, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, .{
            self.embed_table,
            bs.d_tok_ids.ptr,
            self.layers[0].input_ln_w.ptr,
            bs.dr_x.ptr,
            bs.dr_norm.ptr,
            @as(c_int, @intCast(m_tot)),
            self.cfg.rms_norm_eps,
        });

        // 3. Batched 5-layer Had-32 backbone — V15-C3 MXFP8 tcgen05 when m_tot >= min_m, else Q3!
        for (0..self.cfg.num_layers) |dl| {
            const ly = &self.layers[dl];
            try self.convProjBatch(bs.dr_norm.ptr, ly.attn_conv_proj.ptr, bs.dr_conv_dyn.ptr, m_tot);
            try self.run(bk.conv_prepare_batch, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, .{
                bs.dr_norm.ptr,
                ly.attn_conv_base.ptr,
                bs.dr_conv_dyn.ptr,
                bs.dr_conv_h2.ptr,
                bs.dr_conv_sc.ptr,
                @as(c_int, @intCast(bs_stride)),
                @as(c_int, @intCast(m_tot)),
            });
            const used_qkv_mx8 = if (self.mx8) |*mx|
                try self.tryGemmMx8Batch(bk, bs.dr_conv_h2.ptr, bs.dr_conv_sc.ptr, mx.layers[dl].w_qkv.qPtr(), mx.layers[dl].w_qkv.sfPtr(), bs.dr_qkv.ptr, m_tot, qkv_dim, h_dim)
            else
                false;
            if (!used_qkv_mx8) {
                try self.gemmQ3Batch(
                    bk,
                    bs.dr_conv_h2.ptr,
                    bs.dr_conv_sc.ptr,
                    ly.w_qkv.q3.ptr,
                    ly.w_qkv.s3.ptr,
                    bs.dr_qkv.ptr,
                    m_tot,
                    qkv_dim,
                    h_dim,
                    qkv_dim,
                    qkv_dim,
                    ly.w_qkv.ws2,
                    ly.w_qkv.ws2,
                    ly.w_qkv.ws2,
                );
            }
            try self.run(bk.prep_qkv_rope_batch, .{ m_tot, hq + hkv, 1 }, .{ 128, 1, 1 }, .{
                bs.dr_qkv.ptr,
                ly.q_norm_w.ptr,
                ly.k_norm_w.ptr,
                bs.dr_q.ptr,
                bs.dr_k_blk.ptr,
                bs.dr_v_blk.ptr,
                bs.attn_lanes.ptr,
                @as(c_int, @intCast(bs_stride)),
                @as(c_int, @intCast(m_tot)),
                @as(c_int, @intCast(hq)),
                @as(c_int, @intCast(hkv)),
            });
            const layer_kv_off: u64 = @intCast(dl * 2 * layer_kv_bytes);
            try self.run(bk.attn_splitk_ring_batch, .{ attn_splits, hkv, b_cnt * t_tiles }, .{ 256, 1, 1 }, .{
                bs.dr_q.ptr,
                bs.attn_lanes.ptr,
                layer_kv_off,
                @as(u64, @intCast(layer_kv_bytes)),
                bs.dr_k_blk.ptr,
                bs.dr_v_blk.ptr,
                bs.dr_part_o.ptr,
                bs.dr_part_m.ptr,
                bs.dr_part_l.ptr,
                @as(c_int, @intCast(b_cnt)),
                @as(c_int, @intCast(bs_stride)),
                @as(c_int, @intCast(hq)),
                @as(c_int, @intCast(hkv)),
                @as(c_int, if (self.cfg.is_causal) 1 else 0),
                @as(c_int, @intCast(attn_splits)),
            });
            try self.run(self.k.attn_merge_had32, .{ m_tot, hq, 1 }, .{ 32, 1, 1 }, .{
                bs.dr_part_o.ptr,
                bs.dr_part_m.ptr,
                bs.dr_part_l.ptr,
                bs.dr_attn_h2.ptr,
                @as(c_int, @intCast(hq)),
                @as(c_int, @intCast(attn_splits)),
            });
            const used_o_mx8 = if (self.mx8) |*mx|
                try self.tryGemmMx8Batch(bk, bs.dr_attn_h2.ptr, 0, mx.layers[dl].w_o.qPtr(), mx.layers[dl].w_o.sfPtr(), bs.dr_sub_out.ptr, m_tot, h_dim, h_dim)
            else
                false;
            if (!used_o_mx8) {
                try self.gemmQ3Batch(
                    bk,
                    bs.dr_attn_h2.ptr,
                    0,
                    ly.w_o.q3.ptr,
                    ly.w_o.s3.ptr,
                    bs.dr_sub_out.ptr,
                    m_tot,
                    h_dim,
                    h_dim,
                    h_dim,
                    h_dim,
                    ly.w_o.ws2,
                    ly.w_o.ws2,
                    ly.w_o.ws2,
                );
            }
            try self.run(bk.conv_finish_res_norm_batch, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, .{
                bs.dr_sub_out.ptr,
                ly.attn_conv_base.ptr,
                bs.dr_conv_dyn.ptr,
                bs.dr_x.ptr,
                ly.post_attn_ln_w.ptr,
                bs.dr_norm.ptr,
                @as(c_int, @intCast(bs_stride)),
                @as(c_int, @intCast(m_tot)),
                self.cfg.rms_norm_eps,
            });
            try self.convProjBatch(bs.dr_norm.ptr, ly.mlp_conv_proj.ptr, bs.dr_conv_dyn.ptr, m_tot);
            try self.run(bk.conv_prepare_batch, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, .{
                bs.dr_norm.ptr,
                ly.mlp_conv_base.ptr,
                bs.dr_conv_dyn.ptr,
                bs.dr_conv_h2.ptr,
                bs.dr_conv_sc.ptr,
                @as(c_int, @intCast(bs_stride)),
                @as(c_int, @intCast(m_tot)),
            });
            const used_gu_mx8 = if (self.mx8) |*mx|
                try self.tryGemmMx8Batch(bk, bs.dr_conv_h2.ptr, bs.dr_conv_sc.ptr, mx.layers[dl].w_gu.qPtr(), mx.layers[dl].w_gu.sfPtr(), bs.dr_gu.ptr, m_tot, 2 * inter, h_dim)
            else
                false;
            if (!used_gu_mx8) {
                try self.gemmQ3Batch(
                    bk,
                    bs.dr_conv_h2.ptr,
                    bs.dr_conv_sc.ptr,
                    ly.w_gu_q3.ptr,
                    ly.w_gu_s3.ptr,
                    bs.dr_gu.ptr,
                    m_tot,
                    2 * inter,
                    h_dim,
                    inter,
                    2 * inter,
                    ly.w_gu_ws2[0],
                    ly.w_gu_ws2[1],
                    ly.w_gu_ws2[1],
                );
            }
            try self.run(self.k.swiglu_had32, .{ (m_tot * inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, .{
                bs.dr_gu.ptr,
                bs.dr_act_h2.ptr,
                @as(c_int, @intCast(m_tot)),
                @as(c_int, @intCast(inter)),
            });
            const used_dn_mx8 = if (self.mx8) |*mx|
                try self.tryGemmMx8Batch(bk, bs.dr_act_h2.ptr, 0, mx.layers[dl].w_dn.qPtr(), mx.layers[dl].w_dn.sfPtr(), bs.dr_sub_out.ptr, m_tot, h_dim, inter)
            else
                false;
            if (!used_dn_mx8) {
                try self.gemmQ3Batch(
                    bk,
                    bs.dr_act_h2.ptr,
                    0,
                    ly.w_dn.q3.ptr,
                    ly.w_dn.s3.ptr,
                    bs.dr_sub_out.ptr,
                    m_tot,
                    h_dim,
                    inter,
                    h_dim,
                    h_dim,
                    ly.w_dn.ws2,
                    ly.w_dn.ws2,
                    ly.w_dn.ws2,
                );
            }
            const next_nw = if (dl + 1 < self.cfg.num_layers) self.layers[dl + 1].input_ln_w.ptr else self.norm_w.ptr;
            try self.run(bk.conv_finish_res_norm_batch, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, .{
                bs.dr_sub_out.ptr,
                ly.mlp_conv_base.ptr,
                bs.dr_conv_dyn.ptr,
                bs.dr_x.ptr,
                next_nw,
                bs.dr_norm.ptr,
                @as(c_int, @intCast(bs_stride)),
                @as(c_int, @intCast(m_tot)),
                self.cfg.rms_norm_eps,
            });
        }

        // 4. Batched 32K lm_head (V15-C3 MXFP8 tcgen05 when m_pred >= min_m, else Q3) + WideEngram-56 + INT8 DP4A Markov
        const v_sub: usize = self.cfg.draft_vocab_size;
        const n_blks: usize = (v_sub + 255) / 256;
        const red_threads: usize = ((n_blks + 31) / 32) * 32;

        try self.run(bk.had32_k2048_scaled_batch, .{ m_pred, 1, 1 }, .{ 256, 1, 1 }, .{
            bs.dr_norm.ptr,
            bs.pred_had_h2.ptr,
            bs.pred_sc.ptr,
            @as(c_int, @intCast(b_cnt)),
            @as(c_int, @intCast(bs_stride)),
            @as(c_int, @intCast(max_d)),
        });

        const used_lm_mx8 = if (self.mx8) |*mx|
            try self.tryGemmMx8Batch(bk, bs.pred_had_h2.ptr, bs.pred_sc.ptr, mx.lm_head.qPtr(), mx.lm_head.sfPtr(), bs.base_bf16.ptr, m_pred, v_sub, h_dim)
        else
            false;
        if (!used_lm_mx8) {
            if (m_pred <= 16) {
                const lm_fn = if (m_pred <= 8) self.k.lm_head_q3_bf16_m8 else self.k.lm_head_q3_bf16_m16;
                try self.run(lm_fn, .{ (v_sub + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, .{
                    bs.pred_had_h2.ptr,
                    bs.pred_sc.ptr,
                    self.lm_head.q3.ptr,
                    self.lm_head.s3.ptr,
                    bs.base_bf16.ptr,
                    @as(c_int, @intCast(m_pred)),
                    @as(c_int, @intCast(v_sub)),
                    self.lm_head.ws2,
                });
            } else {
                try self.run(bk.lm_head_q3_bf16_batch, .{ (m_pred + 15) / 16, (v_sub + 127) / 128, 1 }, .{ 128, 1, 1 }, .{
                    bs.pred_had_h2.ptr,
                    bs.pred_sc.ptr,
                    self.lm_head.q3.ptr,
                    self.lm_head.s3.ptr,
                    bs.base_bf16.ptr,
                    @as(c_int, @intCast(m_pred)),
                    @as(c_int, @intCast(v_sub)),
                    self.lm_head.ws2,
                });
            }
        }

        const eng_q34: u64 = if (self.has_engram56) self.eng_q_proj.ptr else 0;
        const eng_q56: u64 = if (self.has_engram56) self.eng_q_proj_56.ptr else 0;
        try self.run(bk.prep_slot_projs_batch, .{ m_pred, if (self.has_engram56) @as(usize, 384) else @as(usize, 256), 1 }, .{ 128, 1, 1 }, .{
            bs.dr_norm.ptr,
            self.sel_hidden_proj.ptr,
            eng_q34,
            eng_q56,
            bs.d_hp.ptr,
            if (self.has_engram56) bs.d_q34.ptr else @as(u64, 0),
            if (self.has_engram56) bs.d_q56.ptr else @as(u64, 0),
            @as(c_int, @intCast(b_cnt)),
            @as(c_int, @intCast(bs_stride)),
            @as(c_int, @intCast(max_d)),
        });

        for (0..max_d) |j| {
            try self.run(bk.engram56_markov_vec_batch, .{ b_cnt, 1, 1 }, .{ 256, 1, 1 }, .{
                bs.d_hp.ptr,
                if (self.has_engram56) bs.d_q34.ptr else @as(u64, 0),
                if (self.has_engram56) bs.d_q56.ptr else @as(u64, 0),
                self.sel_pred_cb.ptr,
                if (self.has_engram56) self.eng_tables[0].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[1].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[2].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[3].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[4].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[5].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[6].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_tables[7].ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_k_proj.ptr else @as(u64, 0),
                if (self.has_engram56) self.eng_k_proj_56.ptr else @as(u64, 0),
                self.eng_gate_scale,
                self.eng_gate_bias,
                self.eng_gate_scale_56,
                self.eng_gate_bias_56,
                @as(c_int, @intCast(self.cfg.engram_slots_34)),
                @as(c_int, @intCast(self.cfg.engram_slots_56)),
                bs.d_hist_init.ptr,
                bs.d_hist_cur.ptr,
                bs.d_ei8.ptr,
                bs.d_esc.ptr,
                bs.head_lanes.ptr,
                @as(c_int, @intCast(b_cnt)),
                @as(c_int, @intCast(max_d)),
                @as(c_int, @intCast(j)),
            });
            const use_v165 = self.v165_mma_topk and bk.dp4a_score_topk_batch_v165 != null;
            const use_t8 = !use_v165 and self.mx8_enabled and b_cnt >= 4 and bk.dp4a_score_topk_batch_t8 != null;
            const dp4a_fn = if (use_v165)
                bk.dp4a_score_topk_batch_v165.?
            else if (use_t8)
                bk.dp4a_score_topk_batch_t8.?
            else
                bk.dp4a_score_topk_batch;
            const dp4a_grid_x = if (use_v165)
                (b_cnt + 15) / 16
            else if (use_t8)
                (b_cnt + 7) / 8
            else
                b_cnt;
            try self.run(dp4a_fn, .{ dp4a_grid_x, n_blks, 1 }, .{ 256, 1, 1 }, .{
                bs.base_bf16.ptr,
                self.sel_succ_i8.ptr,
                self.sel_succ_sc.ptr,
                bs.d_ei8.ptr,
                bs.d_esc.ptr,
                bs.d_blk_ids.ptr,
                bs.d_blk_vals.ptr,
                bs.d_blk_max.ptr,
                bs.d_blk_sum.ptr,
                bs.head_lanes.ptr,
                @as(c_int, @intCast(b_cnt)),
                @as(c_int, @intCast(max_d)),
                @as(c_int, @intCast(j)),
                @as(c_int, @intCast(v_sub)),
                @as(c_int, @intCast(v_sub)),
                @as(c_int, @intCast(n_blks)),
                @as(f32, -0.65),
            });
            try self.run(bk.topk_reduce_batch, .{ b_cnt, 1, 1 }, .{ red_threads, 1, 1 }, .{
                bs.d_blk_ids.ptr,
                bs.d_blk_vals.ptr,
                bs.d_blk_max.ptr,
                bs.d_blk_sum.ptr,
                self.d_sub_ids.ptr,
                bs.d_hist_cur.ptr,
                bs.d_draft_toks.ptr,
                bs.d_conf_probs.ptr,
                bs.head_lanes.ptr,
                @as(c_int, @intCast(b_cnt)),
                @as(c_int, @intCast(max_d)),
                @as(c_int, @intCast(j)),
                @as(c_int, 16),
                @as(c_int, @intCast(n_blks)),
            });
        }

        // 5. ONE single downloadAsync + ONE single stream.synchronize() for all B streams!
        const out_bytes = m_pred * 4;
        const out_toks_pin: []u32 = @alignCast(std.mem.bytesAsSlice(u32, pin_u8[out_toks_off .. out_toks_off + out_bytes]));
        const out_conf_pin: []f32 = @alignCast(std.mem.bytesAsSlice(f32, pin_u8[out_conf_off .. out_conf_off + out_bytes]));
        try bs.d_draft_toks.downloadAsync(0, pin_u8[out_toks_off .. out_toks_off + out_bytes], self.stream.handle);
        try bs.d_conf_probs.downloadAsync(0, pin_u8[out_conf_off .. out_conf_off + out_bytes], self.stream.handle);
        try self.stream.synchronize();

        const eff_uniform_min_b: usize = self.adaptive_depth.effectiveUniformMinB(@intCast(self.uniform_min_b));
        const uniform = useUniformDepth(self.mode, eff_uniform_min_b, b_cnt);
        for (0..b_cnt) |bi| {
            const st = states[bi];
            const d_b = depths[bi];
            if (d_b == 0) {
                st.held_depth = 0;
                continue;
            }
            const base = bi * max_d;
            @memcpy(st.held_toks[0..d_b], out_toks_pin[base..][0..d_b]);
            @memcpy(st.held_conf[0..d_b], out_conf_pin[base..][0..d_b]);
            st.held_depth = d_b;
            if (uniform) {
                // V14-W15B: uniform depth across wide batched DSpark16 lanes (bypass variable conf_m early-stop
                // so every lane verifies the same depth -> 1 constant SharedKey CUDA graph shape!).
                @memset(st.held_probs[0..d_b], 1.0);
                st.chosen_m = d_b + 1;
            } else {
                const chosen_m = selectConfidenceHorizon(
                    st.held_conf[0..d_b],
                    d_b,
                    self.costs[0..self.n_costs],
                    self.draft_ms,
                    temps[bi],
                    st.held_probs[0..d_b],
                );
                st.chosen_m = chosen_m;
                if (self.conf_m_mode == 2) {
                    const keep_drafts: usize = @min(@as(usize, d_b), @as(usize, chosen_m -| 1));
                    for (keep_drafts..d_b) |j| st.held_probs[j] = 0.0;
                }
            }
        }
    }

    // ---- V14-P1A Hybrid Batched MTP Routing (B >= mtp_min_b) -----------------------------------

    fn draftRoundMtp(
        self: *DSpark16,
        absorbs: []const lanes.drafter.Absorb,
        holds: []const lanes.drafter.Hold,
    ) !bool {
        if (self.mtp_head == null or self.mtp_glue == null) return false;
        const n = holds.len;
        if (n == 0 or n > mtp_ops.max_lanes) return false;

        var ds: [mtp_ops.max_lanes]*mtp.Draft = undefined;
        var nexts: [mtp_ops.max_lanes][]const u32 = undefined;
        var firsts: [mtp_ops.max_lanes][1]u32 = undefined;
        var rows: [mtp_ops.max_lanes]u64 = undefined;
        var counts: [mtp_ops.max_lanes]usize = undefined;
        var positions: [mtp_ops.max_lanes]u64 = undefined;
        var sms: [mtp_ops.max_lanes]?mtp.Sampling = undefined;
        var stops: [mtp_ops.max_lanes]f64 = undefined;
        var outs: [mtp_ops.max_lanes]*mtp.Chain = undefined;
        var states: [mtp_ops.max_lanes]*StreamState = undefined;
        var req_depths: [mtp_ops.max_lanes]u32 = undefined;

        const mtp_ladder_raw = if (std.c.getenv("TF_THOR_MTP_DEPTH_LADDER")) |v| std.mem.span(v) else null;

        // First validate all lanes have clean HC4 rows before mutating any draft state.
        for (holds, 0..) |h_it, i| {
            const st = self.streams.getPtr(h_it.stream) orelse return error.UnknownStream;
            states[i] = st;
            const abs_opt: ?lanes.drafter.Absorb = for (absorbs) |a| {
                if (a.stream == h_it.stream) break a;
            } else null;
            if (abs_opt) |abs| {
                if (abs.rows != null) return false;
                const norm = abs.features.normalized orelse return false;
                if (norm.buffer == 0 or norm.row_bytes != wt.wide * 2 or abs.follow.len == 0 or abs.follow.len > norm.rows) return false;
                rows[i] = norm.buffer + norm.byte_offset;
                nexts[i] = abs.follow;
            } else {
                const last_h = st.mtp_last_h orelse return false;
                if (!st.mtp_last_valid) return false;
                firsts[i] = .{h_it.pending};
                nexts[i] = &firsts[i];
                rows[i] = last_h.ptr;
            }
        }

        for (holds, 0..) |h_it, i| {
            const st = states[i];
            const d = try self.ensureMtpDraft(st);
            if (st.sync.shouldResetMtpKv(d.len, nexts[i].len, d.cap)) {
                d.len = 0;
                d.drafted = 0;
            }
            const d_req: u32 = @min(h_it.depth, max_depth);
            req_depths[i] = d_req;
            const cap_d = lanes_draft.hybridMtpDepthCap(n, d_req, mtp_ladder_raw);
            ds[i] = d;
            counts[i] = @min(cap_d, mtp.max_chain);
            positions[i] = h_it.position;
            sms[i] = h_it.sampling;
            stops[i] = self.mtp_confidence;
            outs[i] = &st.mtp_chain;
        }

        try self.mtpOps().draftMany(
            ds[0..n],
            nexts[0..n],
            rows[0..n],
            counts[0..n],
            positions[0..n],
            sms[0..n],
            stops[0..n],
            outs[0..n],
        );

        for (holds, 0..) |h_it, i| {
            const st = states[i];
            const ch = &st.mtp_chain;
            const pk = packMtpHeldChain(
                &st.held_toks,
                &st.held_probs,
                ch.tokens[0..ch.n],
                ch.probs[0..ch.n],
                h_it.pending,
                req_depths[i],
            );
            st.held_depth = pk.held_depth;
            st.chosen_m = pk.chosen_m;
            st.sync.onFinishMtp();
        }

        // Any absorbed stream that was not held in this MTP round must resync on next use.
        for (absorbs) |abs| {
            const held = for (holds) |h_it| {
                if (h_it.stream == abs.stream) break true;
            } else false;
            if (!held) if (self.streams.getPtr(abs.stream)) |st| {
                st.sync.mtp_synced = false;
                st.sync.dspark_synced = false;
            };
        }
        return true;
    }

    fn draftRoundImpl(
        self: *DSpark16,
        absorbs: []const lanes.drafter.Absorb,
        holds: []const lanes.drafter.Hold,
    ) !void {
        for (absorbs) |it| {
            if (!it.prompt) if (self.stats.last.fetchRemove(it.stream)) |asked| {
                const depth = @min(asked.value, 15);
                self.stats.asked[depth] += 1;
                self.stats.kept[depth] += (if (it.rows) |r| r.len else it.features.rows) -| 1;
            };
        }
        for (holds) |it| {
            self.stats.last.put(self.gpa, it.stream, it.depth) catch {};
        }

        const route = planRoundDispatch(
            self.mode,
            self.mtp_min_b,
            self.mtp_head != null and self.mtp_glue != null,
            self.bk != null,
            holds.len,
        );
        if (route == .mtp_batched) {
            if (try self.draftRoundMtp(absorbs, holds)) return;
        }

        if (self.mode == .batched_dspark) if (self.bk) |bk| {
            if (absorbs.len >= 2) {
                try self.absorbBatch(bk, absorbs);
            } else {
                for (absorbs) |it| try self.absorbOne(it);
            }
            const Runner = struct {
                s: *DSpark16,
                bk: BatchKernels,
                items: []const lanes.drafter.Hold,
                fn holdBatchSlice(r: *@This(), a: usize, b: usize) !void {
                    try r.s.holdBatch(r.bk, r.items[a..b]);
                }
                fn holdSingle(r: *@This(), i: usize) !void {
                    try r.s.holdOne(r.items[i]);
                }
            };
            var runner: Runner = .{ .s = self, .bk = bk, .items = holds };
            try dispatchHolds(Runner, &runner, self.mode, true, holds.len);
            return;
        };

        for (absorbs) |it| try self.absorbOne(it);
        for (holds) |it| try self.holdOne(it);
    }

    // ---- Drafter VTable Implementation ---------------------------------------------------------

    fn of(p: *anyopaque) *DSpark16 {
        return @ptrCast(@alignCast(p));
    }

    fn tapsFn(p: *anyopaque) []const u32 {
        const s = of(p);
        return s.cfg.taps[0..s.cfg.n_taps];
    }

    fn factsFn(p: *anyopaque) lanes.drafter.Facts {
        const s = of(p);
        const default_prior = [_]f64{ 0.88, 0.80, 0.74, 0.69, 0.64, 0.59, 0.55, 0.50, 0.46, 0.42, 0.39, 0.36, 0.33, 0.30, 0.28 };
        const is_batched = s.mode != .legacy_dspark;
        const ladder: [6]u32 = switch (s.mode) {
            .legacy_dspark => .{ 15, 7, 5, 3, 3, 2 },
            .hybrid_mtp => .{ 15, 7, 3, 3, 3, s.c64_depth },
            .batched_dspark => .{ 15, 7, 5, 4, 4, s.c64_depth },
        };
        const stream_bytes = s.streamKvBytes() + if (s.mtp_head != null) s.mtpLeanStreamBytes() else 0;
        return .{
            .draft_kv = .{ .bytes = stream_bytes, .dtype = .bf16, .scope = .stream },
            .fixed_block = true,
            .depth = @min(max_depth, s.cfg.block_size -| 1),
            .step_ms = s.draft_ms / @as(f64, @floatFromInt(max_depth)),
            .prior = &default_prior,
            .plain_guard = true,
            .batched = is_batched,
            .stream_bytes = stream_bytes,
            .window_costs = s.costs[0..s.n_costs],
            .lane_costs = s.costs[0..s.n_costs],
            .chances = s.conf_m_mode != 0,
            .confidence_floor = null,
            .slack = max_depth,
            .copy_first = true,
            .prefill_warm_last_row = true,
            .shared_depth_ladder = ladder,
            .uniform_shared_min_b = if (s.mode == .batched_dspark) s.adaptive_depth.effectiveUniformMinB(@intCast(s.uniform_min_b)) else 0,
        };
    }

    fn openStreamFn(p: *anyopaque, s: *lanes.Stream) anyerror!void {
        const self = of(p);
        const gop = try self.streams.getOrPut(self.gpa, s);
        if (gop.found_existing) self.freeStreamState(gop.value_ptr, true);
        if (shouldSkipMediaSingleTokenAbsorb(dsparkMediaFastEnabled(), true, s.images.len != 0, s.max_new)) {
            gop.value_ptr.* = .{
                .kv_ring = .{ .d = self.d, .ptr = 0, .len = 0, .borrowed = true },
            };
            return;
        }
        gop.value_ptr.* = .{
            .kv_ring = try self.acquireKvRing(),
        };
        errdefer {
            self.freeStreamState(gop.value_ptr, false);
            _ = self.streams.remove(s);
        }
        try gop.value_ptr.kv_ring.fill8(0, self.stream.handle);
        if (self.mtp_head != null) {
            gop.value_ptr.mtp_last_h = try cuda.DeviceBuffer.alloc(self.d, wt.wide * 2);
        }
    }

    fn absorbFn(p: *anyopaque, items: []const lanes.drafter.Absorb) anyerror!void {
        const self = of(p);
        const media_fast = dsparkMediaFastEnabled();
        var filtered_buf: [batch_max_lanes]lanes.drafter.Absorb = undefined;
        var active: []const lanes.drafter.Absorb = items;
        if (media_fast and items.len > 0) {
            var skip_count: usize = 0;
            for (items) |it| {
                if (shouldSkipMediaSingleTokenAbsorb(true, it.prompt, it.stream.images.len != 0, it.stream.max_new)) {
                    skip_count += 1;
                }
            }
            if (skip_count == items.len) return;
            if (skip_count > 0 and items.len <= batch_max_lanes) {
                var kept_n: usize = 0;
                for (items) |it| {
                    if (!shouldSkipMediaSingleTokenAbsorb(true, it.prompt, it.stream.images.len != 0, it.stream.max_new)) {
                        filtered_buf[kept_n] = it;
                        kept_n += 1;
                    }
                }
                active = filtered_buf[0..kept_n];
            }
        }
        var all_prompt = active.len > 0;
        for (active) |it| {
            if (!it.prompt) {
                all_prompt = false;
                if (self.stats.last.fetchRemove(it.stream)) |asked| {
                    const depth = @min(asked.value, 15);
                    self.stats.asked[depth] += 1;
                    self.stats.kept[depth] += (if (it.rows) |r| r.len else it.features.rows) -| 1;
                }
            }
        }
        var dispatch = planAbsorbDispatch(
            prefillManyEnabled(),
            self.mode,
            self.bk != null,
            self.mtp_head != null and self.mtp_glue != null,
            taps.skipMinLanes(),
            active.len,
            all_prompt,
        );
        if (dispatch == .serial and active.len == 1) {
            const it0 = active[0];
            const total0: usize = if (it0.rows) |r| r.len else it0.features.rows;
            const eff0 = effectiveAbsorbRows(total0, it0.rows != null);
            if (shouldUseMediaBatchAbsorb(media_fast, self.bk != null, it0.prompt, it0.stream.images.len != 0, it0.stream.max_new, eff0)) {
                dispatch = .batched_dspark;
            }
        }
        switch (dispatch) {
            .serial => {
                for (active) |it| {
                    try self.absorbOne(it);
                    if (it.prompt and self.mtp_head != null and self.mtp_glue != null) {
                        if (self.streams.getPtr(it.stream)) |st| {
                            if (it.features.normalized) |norm| {
                                if (norm.buffer != 0 and norm.row_bytes == wt.wide * 2 and norm.rows > 0) {
                                    // Keep final prompt HC4 row (16 KiB) for Turn-0 warmed_first Batched MTP.
                                    if (st.mtp_last_h) |last_buf| {
                                        const src_last = norm.buffer + norm.byte_offset + (norm.rows - 1) * norm.row_bytes;
                                        try self.d.check(self.d.api.cuMemcpyDtoDAsync_v2(last_buf.ptr, src_last, wt.wide * 2, self.stream.handle), "cuMemcpyDtoDAsync");
                                        st.mtp_last_valid = true;
                                    }
                                    // Warm MTP KV cache during prefill only when >= 2 streams are active and prompt <= mtp_prefill_max
                                    // (0.0 ms & 0 B overhead on solo B=1 and long 32K prefill!).
                                    var mtp_warmed = false;
                                    if (it.follow.len > 0 and self.streams.count() >= 2 and it.start + it.follow.len <= self.mtp_prefill_max) {
                                        const d = try self.ensureMtpDraft(st);
                                        if (d.len == it.start and d.len + it.follow.len <= d.cap) {
                                            try self.mtpOps().forwardHead(d, it.follow, norm.buffer + norm.byte_offset, false);
                                            mtp_warmed = true;
                                        }
                                    }
                                    const first_pos: i64 = @intCast(it.start);
                                    st.sync.onPrefill(first_pos, mtp_warmed);
                                }
                            }
                        }
                    }
                }
                return;
            },
            .batched_dspark => {
                try self.absorbBatch(self.bk.?, active);
            },
            .skip_dspark_mtp_only => {},
        }
        if (self.mtp_head != null and self.mtp_glue != null) {
            var m_ds: [mtp_ops.max_lanes]*mtp.Draft = undefined;
            var m_nexts: [mtp_ops.max_lanes][]const u32 = undefined;
            var m_rows: [mtp_ops.max_lanes]u64 = undefined;
            var nm: usize = 0;
            for (active) |it| {
                if (!it.prompt) continue;
                const st = self.streams.getPtr(it.stream) orelse continue;
                const norm = it.features.normalized orelse continue;
                if (norm.buffer == 0 or norm.row_bytes != wt.wide * 2 or norm.rows == 0) continue;
                if (st.mtp_last_h) |last_buf| {
                    const src_last = norm.buffer + norm.byte_offset + (norm.rows - 1) * norm.row_bytes;
                    try self.d.check(self.d.api.cuMemcpyDtoDAsync_v2(last_buf.ptr, src_last, wt.wide * 2, self.stream.handle), "cuMemcpyDtoDAsync");
                    st.mtp_last_valid = true;
                }
                var mtp_warmed = false;
                if (it.follow.len > 0 and self.streams.count() >= 2 and it.start + it.follow.len <= self.mtp_prefill_max) {
                    const d = try self.ensureMtpDraft(st);
                    if (d.len == it.start and d.len + it.follow.len <= d.cap) {
                        if (it.follow.len <= mtp.piece_rows) {
                            m_ds[nm] = d;
                            m_nexts[nm] = it.follow;
                            m_rows[nm] = norm.buffer + norm.byte_offset;
                            nm += 1;
                            if (nm == mtp_ops.max_lanes) {
                                try self.mtpOps().forwardHeadMany(m_ds[0..nm], m_nexts[0..nm], m_rows[0..nm], false);
                                nm = 0;
                            }
                        } else {
                            try self.mtpOps().forwardHead(d, it.follow, norm.buffer + norm.byte_offset, false);
                        }
                        mtp_warmed = true;
                    }
                }
                const first_pos: i64 = @intCast(it.start);
                if (dispatch == .skip_dspark_mtp_only) {
                    st.sync.mtp_synced = mtp_warmed;
                    st.sync.dspark_synced = false;
                } else {
                    st.sync.onPrefill(first_pos, mtp_warmed);
                }
            }
            if (nm > 0) try self.mtpOps().forwardHeadMany(m_ds[0..nm], m_nexts[0..nm], m_rows[0..nm], false);
        }
    }

    fn holdFn(p: *anyopaque, items: []const lanes.drafter.Hold) anyerror!void {
        const self = of(p);
        try self.draftRoundImpl(&.{}, items);
    }

    fn draftRoundFn(p: *anyopaque, absorbs: []const lanes.drafter.Absorb, holds: []const lanes.drafter.Hold) anyerror!void {
        const self = of(p);
        try self.draftRoundImpl(absorbs, holds);
    }

    fn heldFn(p: *anyopaque, streams_in: []const *lanes.Stream, out: []const []u32) anyerror!void {
        const self = of(p);
        for (streams_in, out) |s, dst| {
            const st = self.streams.getPtr(s) orelse return error.UnknownStream;
            if (dst.len > st.held_depth) return error.TooFewHeldDrafts;
            @memcpy(dst, st.held_toks[0..dst.len]);
        }
    }

    fn chancesFn(p: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
        const self = of(p);
        const st = self.streams.getPtr(s) orelse return false;
        if (st.held_depth == 0) return false;
        const n = @min(out.len, @as(usize, st.held_depth));
        @memcpy(out[0..n], st.held_probs[0..n]);
        for (n..out.len) |i| out[i] = 0.0;
        return true;
    }

    fn releaseFn(p: *anyopaque, s: *lanes.Stream) void {
        const self = of(p);
        _ = self.stats.last.remove(s);
        if (self.streams.fetchRemove(s)) |kv| {
            var st = kv.value;
            self.freeStreamState(&st, true);
        }
    }

    fn reserveFn(_: *anyopaque, _: u32) anyerror!void {}

    fn closeFn(p: *anyopaque) void {
        const self = of(p);
        taps.registerDevTap(null);
        taps.setSkipMinLanes(0);
        for (self.stats.asked, self.stats.kept, 0..) |asked, kept, depth| {
            if (asked != 0) std.log.info("flashnext(dspark16): holds of {d} drafts: {d} verified, {d:.2} drafts kept a round", .{
                depth, asked, @as(f64, @floatFromInt(kept)) / @as(f64, @floatFromInt(asked)),
            });
        }
        if (self.kv_ring_pool.items.len > 0) {
            cuda.completion.drain(self.d, self.stream, "flashnext(dspark16): kv_ring_pool close did not drain");
        }
        var it = self.streams.valueIterator();
        while (it.next()) |st| self.freeStreamState(st, false);
        self.streams.deinit(self.gpa);
        self.flushKvRingPool();
        self.kv_ring_pool.deinit(self.gpa);
        self.stats.last.deinit(self.gpa);
        if (self.batch_scratch) |*bs| bs.free();
        if (self.mx8) |*mx| mx.deinit();
        if (self.mtp_glue) |*g| g.deinit();
        if (self.mtp_head) |h| h.deinit();
        self.scratch.free();
        if (self.has_engram56) {
            for (&self.eng_tables) |*t| t.free();
            self.eng_q_proj.free();
            self.eng_q_proj_56.free();
            self.eng_k_proj.free();
            self.eng_k_proj_56.free();
        }
        self.d_sub_ids.free();
        self.sel_succ_sc.free();
        self.sel_succ_i8.free();
        self.sel_pred_cb.free();
        self.sel_hidden_proj.free();
        self.norm_w.free();
        self.hidden_norm_w.free();
        for (0..self.n_layers_loaded) |dl| self.layers[dl].free();
        self.lm_head.free();
        if (self.fc_hc4) |*h| h.free();
        self.fc.free();
        self.mod.unload();
        self.gpa.destroy(self);
    }
};

// ---- Helpers for Weight Upload & Open ----------------------------------------------------------

fn readWholeFile(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, name: []const u8, limit: usize) ![]u8 {
    const path = try std.fs.path.join(gpa, &.{ dir, name });
    defer gpa.free(path);
    return try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(limit));
}

fn uploadQ3Tensor(d: *const cuda.Driver, q3p: *const Q3Parsed, name: []const u8) !Q3Weight {
    const tv = q3p.find(name) orelse return error.MissingDsparkQ3Tensor;
    var q3 = try cuda.DeviceBuffer.fromHost(d, tv.q3);
    errdefer q3.free();
    const s3 = try cuda.DeviceBuffer.fromHost(d, tv.s3);
    return .{ .q3 = q3, .s3 = s3, .ws2 = tv.ws2 };
}

fn uploadStTensor(d: *const cuda.Driver, sf: *const core.safetensors.File, name: []const u8) !cuda.DeviceBuffer {
    const t = sf.get(name) orelse return error.MissingDsparkSafetensor;
    return try cuda.DeviceBuffer.fromHost(d, t.bytes);
}

fn readStScalarF32(sf: *const core.safetensors.File, name: []const u8, default: f32) f32 {
    const t = sf.get(name) orelse return default;
    if (t.dtype == .f32 and t.bytes.len >= 4) return @bitCast(std.mem.readInt(u32, t.bytes[0..4], .little));
    return default;
}

pub fn open(
    comptime Opened: type,
    gpa: std.mem.Allocator,
    io: std.Io,
    engine: *prompt.Engine,
    stream: cuda.Stream,
    ring_rows: usize,
    dir: []const u8,
) !Opened {
    const model = engine.model();
    if (!model.table_dense) return error.UnsupportedDrafterFormat;
    const d: *const cuda.Driver = engine.driver;

    // 1. Parse config.json
    const cfg_bytes = try readWholeFile(gpa, io, dir, "config.json", 1 << 20);
    defer gpa.free(cfg_bytes);
    const cfg = try parseConfigJson(gpa, cfg_bytes);
    if (cfg.num_layers == 0 or cfg.num_layers > max_layers or cfg.hidden_size != 2048) return error.UnsupportedDrafterFormat;

    // 2. Load thor_dspark16.fatbin via Module.loadExternal (TF_THOR_FATBIN_DIR -> drafter dir -> exe-relative fatbins)
    var mod = try loadDsparkFatbin(gpa, io, d, dir);
    errdefer mod.unload();
    const k = try Kernels.resolve(mod);

    // 3. Load 3-bit Had-32 weights (q4_dspark16_3bit_had32.bin)
    const q3_raw = try readWholeFile(gpa, io, dir, "q4_dspark16_3bit_had32.bin", 512 << 20);
    defer gpa.free(q3_raw);
    var q3p = try parseQ3Bytes(gpa, q3_raw);
    defer q3p.deinit(gpa);

    // 4. Load INT8 DP4A Markov weights (q4_dspark16_markov_int8.bin) + 32K subvocab
    const mk8_raw = try readWholeFile(gpa, io, dir, "q4_dspark16_markov_int8.bin", 64 << 20);
    defer gpa.free(mk8_raw);
    const mk8 = try parseMk8Bytes(mk8_raw);

    const sub_raw = try readWholeFile(gpa, io, dir, "vocab_q4_dspark_32768.bin", 4 << 20);
    defer gpa.free(sub_raw);
    _ = try parseSubVocabBytes(sub_raw);

    // 5. Map model.safetensors for norms, convs, selector projections, and 8-table WideEngram-56
    const st_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
    defer gpa.free(st_path);
    var sf = try core.safetensors.File.open(gpa, io, st_path);
    defer sf.closeCopied(io);

    const self = try gpa.create(DSpark16);
    errdefer gpa.destroy(self);

    var fc = try uploadQ3Tensor(d, &q3p, "fc.weight");
    errdefer fc.free();
    var fc_hc4: ?Q3Weight = if (q3p.find("fc_hc4.weight") != null) try uploadQ3Tensor(d, &q3p, "fc_hc4.weight") else null;
    errdefer if (fc_hc4) |*h| h.free();
    var lm_head = try uploadQ3Tensor(d, &q3p, "lm_head.weight");
    errdefer lm_head.free();

    var layers: [max_layers]LayerWeights = undefined;
    var n_loaded: usize = 0;
    errdefer for (0..n_loaded) |i| layers[i].free();

    var name_buf: [128]u8 = undefined;
    for (0..cfg.num_layers) |dl| {
        var w_qkv = try uploadQ3Tensor(d, &q3p, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.qkv_proj.weight", .{dl}));
        errdefer w_qkv.free();
        var w_o = try uploadQ3Tensor(d, &q3p, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.o_proj.weight", .{dl}));
        errdefer w_o.free();
        var w_dn = try uploadQ3Tensor(d, &q3p, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.down_proj.weight", .{dl}));
        errdefer w_dn.free();

        const tg = q3p.find(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.gate_proj.weight", .{dl})) orelse return error.MissingDsparkQ3Tensor;
        const tu = q3p.find(try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp.up_proj.weight", .{dl})) orelse return error.MissingDsparkQ3Tensor;
        var w_gu_q3 = try cuda.DeviceBuffer.alloc(d, tg.q3.len + tu.q3.len);
        errdefer w_gu_q3.free();
        try w_gu_q3.upload(0, tg.q3);
        try w_gu_q3.upload(tg.q3.len, tu.q3);
        var w_gu_s3 = try cuda.DeviceBuffer.alloc(d, tg.s3.len + tu.s3.len);
        errdefer w_gu_s3.free();
        try w_gu_s3.upload(0, tg.s3);
        try w_gu_s3.upload(tg.s3.len, tu.s3);

        var input_ln_w = try uploadStTensor(d, &sf, try std.fmt.bufPrint(&name_buf, "layers.{d}.input_layernorm.weight", .{dl}));
        errdefer input_ln_w.free();
        var post_attn_ln_w = try uploadStTensor(d, &sf, try std.fmt.bufPrint(&name_buf, "layers.{d}.post_attention_layernorm.weight", .{dl}));
        errdefer post_attn_ln_w.free();
        var q_norm_w = try uploadStTensor(d, &sf, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.q_norm.weight", .{dl}));
        errdefer q_norm_w.free();
        var k_norm_w = try uploadStTensor(d, &sf, try std.fmt.bufPrint(&name_buf, "layers.{d}.self_attn.k_norm.weight", .{dl}));
        errdefer k_norm_w.free();
        var attn_conv_base = try uploadStTensor(d, &sf, try std.fmt.bufPrint(&name_buf, "layers.{d}.attention_conv.base_kernel", .{dl}));
        errdefer attn_conv_base.free();
        var attn_conv_proj = try uploadStTensor(d, &sf, try std.fmt.bufPrint(&name_buf, "layers.{d}.attention_conv.kernel_projection.weight", .{dl}));
        errdefer attn_conv_proj.free();
        var mlp_conv_base = try uploadStTensor(d, &sf, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp_conv.base_kernel", .{dl}));
        errdefer mlp_conv_base.free();
        const mlp_conv_proj = try uploadStTensor(d, &sf, try std.fmt.bufPrint(&name_buf, "layers.{d}.mlp_conv.kernel_projection.weight", .{dl}));

        layers[dl] = .{
            .w_qkv = w_qkv,
            .w_o = w_o,
            .w_gu_q3 = w_gu_q3,
            .w_gu_s3 = w_gu_s3,
            .w_gu_ws2 = .{ tg.ws2, tu.ws2 },
            .w_dn = w_dn,
            .input_ln_w = input_ln_w,
            .post_attn_ln_w = post_attn_ln_w,
            .q_norm_w = q_norm_w,
            .k_norm_w = k_norm_w,
            .attn_conv_base = attn_conv_base,
            .attn_conv_proj = attn_conv_proj,
            .mlp_conv_base = mlp_conv_base,
            .mlp_conv_proj = mlp_conv_proj,
        };
        n_loaded += 1;
    }

    var hidden_norm_w = try uploadStTensor(d, &sf, "hidden_norm.weight");
    errdefer hidden_norm_w.free();
    var norm_w = try uploadStTensor(d, &sf, "norm.weight");
    errdefer norm_w.free();
    var sel_hidden_proj = try uploadStTensor(d, &sf, "sel_hidden_proj.weight");
    errdefer sel_hidden_proj.free();
    var sel_pred_cb = try uploadStTensor(d, &sf, "sel_pred_cb.weight");
    errdefer sel_pred_cb.free();
    var sel_succ_i8 = try cuda.DeviceBuffer.fromHost(d, mk8.q8);
    errdefer sel_succ_i8.free();
    var sel_succ_sc = try cuda.DeviceBuffer.fromHost(d, mk8.scales);
    errdefer sel_succ_sc.free();
    var d_sub_ids = try cuda.DeviceBuffer.fromHost(d, sub_raw);
    errdefer d_sub_ids.free();

    const eng_names = [_][]const u8{
        "engram.e3_0.weight", "engram.e3_1.weight", "engram.e4_0.weight", "engram.e4_1.weight",
        "engram.e5_0.weight", "engram.e5_1.weight", "engram.e6_0.weight", "engram.e6_1.weight",
    };
    const has_engram56 = sf.get(eng_names[0]) != null and sf.get("engram.q_proj.weight") != null;
    var eng_tables: [8]cuda.DeviceBuffer = undefined;
    var eng_loaded: usize = 0;
    errdefer for (0..eng_loaded) |i| eng_tables[i].free();
    var eng_q_proj: cuda.DeviceBuffer = undefined;
    var eng_q_proj_56: cuda.DeviceBuffer = undefined;
    var eng_k_proj: cuda.DeviceBuffer = undefined;
    var eng_k_proj_56: cuda.DeviceBuffer = undefined;
    var eng_q_ok = false;
    var eng_q56_ok = false;
    var eng_k_ok = false;
    errdefer {
        if (eng_k_ok) eng_k_proj.free();
        if (eng_q56_ok) eng_q_proj_56.free();
        if (eng_q_ok) eng_q_proj.free();
    }
    if (has_engram56) {
        for (eng_names, 0..) |ename, i| {
            eng_tables[i] = try uploadStTensor(d, &sf, ename);
            eng_loaded += 1;
        }
        eng_q_proj = try uploadStTensor(d, &sf, "engram.q_proj.weight");
        eng_q_ok = true;
        eng_q_proj_56 = try uploadStTensor(d, &sf, "engram.q_proj_56.weight");
        eng_q56_ok = true;
        eng_k_proj = try uploadStTensor(d, &sf, "engram.k_proj.weight");
        eng_k_ok = true;
        eng_k_proj_56 = try uploadStTensor(d, &sf, "engram.k_proj_56.weight");
    }

    var scratch = try Scratch.alloc(d, cfg);
    errdefer scratch.free();

    const bk = BatchKernels.resolveOptional(mod);
    const mode = lanes_draft.v14Mode();
    const mtp_min_b = lanes_draft.v14MtpMinB();
    const uniform_min_b = parseUniformMinB(if (std.c.getenv("TF_THOR_V14_BATCHED_UNIFORM_B")) |v| std.mem.span(v) else null);
    const adaptive_depth = lanes.windows.AdaptiveDepthPolicy.fromEnv();
    const mx8_enabled = parseV15Mx8Enabled(if (std.c.getenv("TF_THOR_V15_DSPARK_MX8")) |v| std.mem.span(v) else null);
    const mx8_min_m = parseV15Mx8MinM(if (std.c.getenv("TF_THOR_V15_DSPARK_MX8_MIN_M")) |v| std.mem.span(v) else null);
    const mx8_autotune = parseV15Mx8Autotune(if (std.c.getenv("TF_THOR_V15_DSPARK_MX8_AUTOTUNE")) |v| std.mem.span(v) else null);
    const v165_mma_topk = parseV165Flag(if (std.c.getenv(v165_mma_topk_env)) |v| std.mem.span(v) else null);
    const kv_pool_enabled = parseV165Flag(if (std.c.getenv(v165_kv_pool_env)) |v| std.mem.span(v) else null);
    const c64_depth: u32 = if (mode == .batched_dspark)
        parseDsparkC64Depth(
            if (std.c.getenv("TF_THOR_V14_DSPARK_C64_DEPTH")) |v| std.mem.span(v) else null,
            if (std.c.getenv("TF_THOR_V14_C64_DEPTH")) |v| std.mem.span(v) else null,
        )
    else
        parseEnvU32("TF_THOR_V14_C64_DEPTH", 3, 1, mtp.max_chain);
    const mtp_confidence = parseEnvF64("TF_THOR_V14_MTP_CONF", mtp.default_confidence);
    const mtp_prefill_max: usize = @intCast(parseEnvU32("TF_THOR_V14_MTP_PREFILL_MAX", 4096, 0, 65536));

    // Phase 1A hybrid mode: load built-in Batched MTP head + native Glue so B >= mtp_min_b routes seamlessly.
    var mtp_head: ?*mtp.Head = null;
    var mtp_glue: ?Glue = null;
    if (mode == .hybrid_mtp and engine.collective == null) {
        if (mtp.Head.init(gpa, io, engine.driver, engine.stream, engine.model_dir, engine.widths)) |h| {
            if (engine.batch_k.native_lane.thor) |tl| {
                @import("cuda_thor_lane.zig").attachMtp(gpa, io, tl, engine.driver, stream, h) catch |err| {
                    std.log.warn("flashnext(dspark16): hybrid MTP attachMtp skipped ({s})", .{@errorName(err)});
                };
            }
            if (Glue.load(engine.driver)) |g| {
                mtp_head = h;
                mtp_glue = g;
            } else |err| {
                std.log.warn("flashnext(dspark16): hybrid MTP Glue.load failed ({s}); staying on DSpark16", .{@errorName(err)});
                h.deinit();
            }
        } else |err| {
            std.log.warn("flashnext(dspark16): hybrid MTP Head.init failed ({s}); staying on DSpark16", .{@errorName(err)});
        }
    }

    const pass2_u: u32 = if (std.c.getenv("TF_THOR_DSPARK_2PASS")) |raw|
        (std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0)
    else
        0;

    self.* = .{
        .gpa = gpa,
        .engine = engine,
        .d = d,
        .stream = stream,
        .mod = mod,
        .k = k,
        .bk = bk,
        .cfg = cfg,
        .ring_rows = ring_rows,
        .embed_table = model.table_w,
        .hc4_scale_f32 = engine.mixer.scale.ptr,
        .mode = mode,
        .mtp_min_b = mtp_min_b,
        .uniform_min_b = uniform_min_b,
        .c64_depth = c64_depth,
        .adaptive_depth = adaptive_depth,
        .mx8_enabled = mx8_enabled,
        .mx8_min_m = mx8_min_m,
        .mx8_autotune = mx8_autotune,
        .v165_mma_topk = v165_mma_topk,
        .kv_pool_enabled = kv_pool_enabled,
        .mtp_confidence = mtp_confidence,
        .mtp_prefill_max = mtp_prefill_max,
        .mtp_head = mtp_head,
        .mtp_glue = mtp_glue,
        .fc = fc,
        .fc_hc4 = fc_hc4,
        .lm_head = lm_head,
        .layers = layers,
        .n_layers_loaded = n_loaded,
        .hidden_norm_w = hidden_norm_w,
        .norm_w = norm_w,
        .sel_hidden_proj = sel_hidden_proj,
        .sel_pred_cb = sel_pred_cb,
        .sel_succ_i8 = sel_succ_i8,
        .sel_succ_sc = sel_succ_sc,
        .d_sub_ids = d_sub_ids,
        .has_engram56 = has_engram56,
        .eng_tables = eng_tables,
        .eng_q_proj = eng_q_proj,
        .eng_q_proj_56 = eng_q_proj_56,
        .eng_k_proj = eng_k_proj,
        .eng_k_proj_56 = eng_k_proj_56,
        .eng_gate_scale = readStScalarF32(&sf, "engram.gate_scale", 1.0),
        .eng_gate_bias = readStScalarF32(&sf, "engram.gate_bias", 0.0),
        .eng_gate_scale_56 = readStScalarF32(&sf, "engram.gate_scale_56", 1.0),
        .eng_gate_bias_56 = readStScalarF32(&sf, "engram.gate_bias_56", 0.0),
        .scratch = scratch,
        .conf_m_mode = confHorizonMode(),
        .pass2_unmask = pass2_u,
    };

    // V15-C3: optional one-time load-time Q3 -> MXFP8 unpack + pre-warmed cuBLASLt tcgen05 engine.
    if (mx8_enabled) {
        if (bk) |b| {
            if (b.unpack_q3_to_mxfp8) |unpack_fn| {
                if (b.quant_h2_mxfp8 != null) {
                    if (Mx8State.init(self, unpack_fn, mx8_min_m, mx8_autotune)) |mx| {
                        self.mx8 = mx;
                        std.log.info(
                            "flashnext(thor): V15-C3 DSpark-16 MXFP8 tcgen05 ready (weights={d:.1} MiB, min_m={d}, autotune={}, plans={d}, tiled_dp4a={})",
                            .{
                                @as(f64, @floatFromInt(mx.total_weight_bytes)) / (1024.0 * 1024.0),
                                mx.min_m,
                                mx.autotune,
                                mx.plans.count(),
                                b.dp4a_score_topk_batch_t8 != null,
                            },
                        );
                    } else |err| {
                        std.log.warn("flashnext(thor): V15-C3 DSpark-16 MXFP8 init skipped ({s}); staying on Q3", .{@errorName(err)});
                    }
                } else {
                    std.log.warn("flashnext(thor): V15-C3 DSpark-16 MXFP8 requested but thor_dspark16.fatbin lacks tf_dspark16_quant_h2_mxfp8; staying on Q3", .{});
                }
            } else {
                std.log.warn("flashnext(thor): V15-C3 DSpark-16 MXFP8 requested but thor_dspark16.fatbin lacks tf_dspark16_unpack_q3_to_mxfp8; staying on Q3", .{});
            }
        } else {
            std.log.warn("flashnext(thor): V15-C3 DSpark-16 MXFP8 requested but BatchKernels unavailable; staying on Q3", .{});
        }
    }

    // Register device-table multi-lane tap kernel (unlocks dev_ok=true pooled CUDA graphs even with taps active!)
    // and configure Phase 1A hybrid tap skipping when B >= mtp_min_b routes to Batched MTP.
    taps.registerDevTap(if (bk) |b| b.tap_rows_lanes else null);
    taps.setSkipMinLanes(if (mode == .hybrid_mtp and mtp_head != null) mtp_min_b else 0);

    self.vtable = .{
        .taps = DSpark16.tapsFn,
        .facts = DSpark16.factsFn,
        .open = DSpark16.openStreamFn,
        .absorb = DSpark16.absorbFn,
        .hold = DSpark16.holdFn,
        .draft_round = DSpark16.draftRoundFn,
        .held = DSpark16.heldFn,
        .release = DSpark16.releaseFn,
        .chances = DSpark16.chancesFn,
    };

    std.log.info(
        "flashnext(thor): Q4-DSpark-16 loaded ({d}L 3-bit Had-32, fc_hc4={}, WideEngram-56={}, INT8 DP4A Markov {d}x{d}, block={d}, conf_m={d}, 2pass={d}, v14_mode={s}, mtp_min_b={d}, mtp_ready={}, batch_k={}, dev_taps={}, c64_d={d}, uniform_b={d}, v15_mx8={}, v15_adaptive_d={}, v165_mma_topk={}, v165_kv_pool={})",
        .{ cfg.num_layers, fc_hc4 != null, has_engram56, mk8.header.vocab_size, mk8.header.rank, cfg.block_size, self.conf_m_mode, pass2_u, @tagName(mode), mtp_min_b, mtp_head != null, bk != null, taps.devReady(), c64_depth, uniform_min_b, self.mx8 != null, adaptive_depth.enabled, v165_mma_topk and (if (bk) |b| b.dp4a_score_topk_batch_v165 != null else false), kv_pool_enabled },
    );

    return .{
        .drafter = .{ .kind = "Q4-DSpark-16", .ptr = self, .vtable = &self.vtable },
        .ctx = self,
        .close = DSpark16.closeFn,
        .reserve = DSpark16.reserveFn,
    };
}

pub fn setCosts(p: *anyopaque, one: f64, row: f64) void {
    const self: *DSpark16 = @ptrCast(@alignCast(p));
    self.n_costs = 0;
    for (1..17) |w| {
        if (self.n_costs >= self.costs.len) break;
        self.costs[self.n_costs] = .{ .width = @intCast(w), .ms = one + row * @as(f64, @floatFromInt(w - 1)) };
        self.n_costs += 1;
    }
}

pub fn setCostsTable(p: *anyopaque, points: anytype) void {
    const self: *DSpark16 = @ptrCast(@alignCast(p));
    if (points.len == 0) return;
    self.n_costs = 0;
    const max_w = points[points.len - 1].width;
    const dense_end = @min(max_w, @as(u32, 16));
    var seg: usize = 0;
    var w: u32 = 1;
    while (w <= dense_end and self.n_costs < self.costs.len) : (w += 1) {
        while (seg + 1 < points.len and points[seg + 1].width < w) seg += 1;
        const ms = if (w <= points[0].width)
            points[0].ms
        else if (seg + 1 >= points.len)
            points[points.len - 1].ms
        else blk: {
            const a = points[seg];
            const b = points[seg + 1];
            const span: f64 = @floatFromInt(@max(@as(u32, 1), b.width - a.width));
            break :blk a.ms + (b.ms - a.ms) * @as(f64, @floatFromInt(w - a.width)) / span;
        };
        self.costs[self.n_costs] = .{ .width = w, .ms = ms };
        self.n_costs += 1;
    }
    for (points) |pt| {
        if (pt.width > dense_end and self.n_costs < self.costs.len) {
            self.costs[self.n_costs] = .{ .width = pt.width, .ms = pt.ms };
            self.n_costs += 1;
        }
    }
    if (self.n_costs > 0) {
        std.log.info("flashnext(thor): Q4-DSpark-16 window costs calibrated ({d} points: 1:{d:.2}ms 4:{d:.2}ms 8:{d:.2}ms 12:{d:.2}ms 16:{d:.2}ms 32:{d:.2}ms {d}:{d:.2}ms)", .{
            self.n_costs,
            lookupWindowMs(self.costs[0..self.n_costs], 1),
            lookupWindowMs(self.costs[0..self.n_costs], 4),
            lookupWindowMs(self.costs[0..self.n_costs], 8),
            lookupWindowMs(self.costs[0..self.n_costs], 12),
            lookupWindowMs(self.costs[0..self.n_costs], 16),
            lookupWindowMs(self.costs[0..self.n_costs], 32),
            self.costs[self.n_costs - 1].width,
            self.costs[self.n_costs - 1].ms,
        });
    }
}

// ---- Host Unit Tests ---------------------------------------------------------------------------

test "Q3BinHeader, Q3TensorEntry, and Mk8BinHeader binary round-trip and bad magic rejection" {
    const gpa = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(Q3BinHeader));
    try std.testing.expectEqual(@as(usize, 96), @sizeOf(Q3TensorEntry));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(Mk8BinHeader));

    // Build synthetic Q3 file with 1 tensor (16B q3, 4B s3)
    var q3_buf: [32 + 96 + 16 + 4]u8 = @splat(0);
    std.mem.writeInt(u64, q3_buf[0..8], Q3_MAGIC, .little);
    std.mem.writeInt(u32, q3_buf[8..12], 5, .little);
    std.mem.writeInt(u32, q3_buf[12..16], 32768, .little);
    std.mem.writeInt(u32, q3_buf[20..24], 1, .little); // has_fc_hc4
    std.mem.writeInt(u32, q3_buf[24..28], 1, .little); // num_tensors
    @memcpy(q3_buf[32 .. 32 + 9], "fc.weight");
    std.mem.writeInt(u32, q3_buf[32 + 64 ..][0..4], 2048, .little);
    std.mem.writeInt(u32, q3_buf[32 + 68 ..][0..4], 10240, .little);
    std.mem.writeInt(u32, q3_buf[32 + 72 ..][0..4], @bitCast(@as(f32, 0.0125)), .little);
    std.mem.writeInt(u64, q3_buf[32 + 80 ..][0..8], 16, .little);
    std.mem.writeInt(u64, q3_buf[32 + 88 ..][0..8], 4, .little);
    q3_buf[32 + 96] = 0xAB;
    q3_buf[32 + 96 + 16] = 0x3C;

    var parsed = try parseQ3Bytes(gpa, &q3_buf);
    defer parsed.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 5), parsed.header.num_layers);
    try std.testing.expectEqual(@as(u32, 1), parsed.header.has_fc_hc4);
    const tv = parsed.find("fc.weight").?;
    try std.testing.expectEqual(@as(u32, 2048), tv.rows);
    try std.testing.expectEqual(@as(u32, 10240), tv.cols);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0125), tv.ws2, 1e-7);
    try std.testing.expectEqual(@as(u8, 0xAB), tv.q3[0]);
    try std.testing.expectEqual(@as(u8, 0x3C), tv.s3[0]);

    // Corrupt magic must fail
    q3_buf[0] ^= 0xFF;
    try std.testing.expectError(error.BadDsparkQ3File, parseQ3Bytes(gpa, &q3_buf));

    // Build synthetic Mk8 file (vocab=2, rank=4 -> 8B q8 + 8B scales)
    var mk_buf: [24 + 8 + 8]u8 = @splat(0);
    std.mem.writeInt(u64, mk_buf[0..8], MK8_MAGIC, .little);
    std.mem.writeInt(u32, mk_buf[8..12], 2, .little);
    std.mem.writeInt(u32, mk_buf[12..16], 4, .little);
    mk_buf[24] = 0x7F;
    std.mem.writeInt(u32, mk_buf[32..36], @bitCast(@as(f32, 0.25)), .little);
    const mk = try parseMk8Bytes(&mk_buf);
    try std.testing.expectEqual(@as(u32, 2), mk.header.vocab_size);
    try std.testing.expectEqual(@as(u32, 4), mk.header.rank);
    try std.testing.expectEqual(@as(usize, 8), mk.q8.len);
    try std.testing.expectEqual(@as(u8, 0x7F), mk.q8[0]);

    mk_buf[7] ^= 1;
    try std.testing.expectError(error.BadDsparkMk8File, parseMk8Bytes(&mk_buf));
}

test "WideEngram-56 62-bit hashing matches C++ q4_dspark16_loader.h bit-for-bit" {
    // Exact golden vectors generated by ALDRISE C++ q4_dspark16::compute_engram_hashes_56 (slots=524288)
    const h0 = computeEngramHashes56(100, 101, 102, 103, 104, 524288, 524288);
    try std.testing.expectEqual(EngramHashes56{
        .h3a = 368178, .h3b = 264726, .h4a = 395279, .h4b = 115953,
        .h5a = 404435, .h5b = 319358, .h6a = 322242, .h6b = 289522,
    }, h0);
    const h1 = computeEngramHashes56(0, 1, 2, 3, 4, 524288, 524288);
    try std.testing.expectEqual(EngramHashes56{
        .h3a = 484252, .h3b = 147886, .h4a = 39525, .h4b = 191478,
        .h5a = 177606, .h5b = 367450, .h6a = 359228, .h6b = 312645,
    }, h1);
    const h2 = computeEngramHashes56(248068, 248069, 151644, 151645, 248077, 524288, 524288);
    try std.testing.expectEqual(EngramHashes56{
        .h3a = 234038, .h3b = 195320, .h4a = 475670, .h4b = 353020,
        .h5a = 482579, .h5b = 460626, .h6a = 409879, .h6b = 78917,
    }, h2);
    const h3 = computeEngramHashes56(99999, 123456, 77777, 13, 248319, 524288, 524288);
    try std.testing.expectEqual(EngramHashes56{
        .h3a = 321898, .h3b = 368187, .h4a = 415045, .h4b = 116550,
        .h5a = 263634, .h5b = 408245, .h6a = 193741, .h6b = 157823,
    }, h3);

    // Order sensitivity: modifying t5 changes ONLY h6a/h6b; modifying t4 preserves orders 3 & 4
    const h_t5 = computeEngramHashes56(999, 101, 102, 103, 104, 524288, 524288);
    try std.testing.expectEqual(h0.h3a, h_t5.h3a);
    try std.testing.expectEqual(h0.h3b, h_t5.h3b);
    try std.testing.expectEqual(h0.h4a, h_t5.h4a);
    try std.testing.expectEqual(h0.h4b, h_t5.h4b);
    try std.testing.expectEqual(h0.h5a, h_t5.h5a);
    try std.testing.expectEqual(h0.h5b, h_t5.h5b);
    try std.testing.expect(h0.h6a != h_t5.h6a);
    try std.testing.expect(h0.h6b != h_t5.h6b);

    const h_t4 = computeEngramHashes56(100, 999, 102, 103, 104, 524288, 524288);
    try std.testing.expectEqual(h0.h3a, h_t4.h3a);
    try std.testing.expectEqual(h0.h4a, h_t4.h4a);
    try std.testing.expect(h0.h5a != h_t4.h5a);
    try std.testing.expect(h0.h6a != h_t4.h6a);
}

test "confidence-selected verify horizon picks M=16 on high confidence and M=4 on sharp drop" {
    const costs = [_]Cost{
        .{ .width = 1, .ms = 11.5 },
        .{ .width = 4, .ms = 12.8 },
        .{ .width = 8, .ms = 14.5 },
        .{ .width = 12, .ms = 16.5 },
        .{ .width = 16, .ms = 18.8 },
    };
    const high = [_]f32{ 0.98, 0.97, 0.96, 0.95, 0.95, 0.94, 0.94, 0.93, 0.93, 0.92, 0.92, 0.91, 0.91, 0.90, 0.90 };
    var surv: [15]f64 = undefined;
    const m_high = selectConfidenceHorizon(&high, 15, &costs, 2.2, 0.0, &surv);
    try std.testing.expectEqual(@as(u32, 16), m_high);
    try std.testing.expect(surv[0] > 0.90 and surv[14] > 0.25);

    const low = [_]f32{ 0.80, 0.60, 0.20, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10 };
    const m_low = selectConfidenceHorizon(&low, 15, &costs, 2.2, 0.0, null);
    try std.testing.expectEqual(@as(u32, 4), m_low);

    // Medium confidence peaking around M=6..8
    const med = [_]f32{ 0.92, 0.88, 0.85, 0.80, 0.72, 0.55, 0.30, 0.20, 0.15, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10 };
    const m_med = selectConfidenceHorizon(&med, 15, &costs, 2.2, 0.0, null);
    try std.testing.expect(m_med == 6 or m_med == 8 or m_med == 10);
}

test "buildHist5 handles both pre-commit and post-commit token slices" {
    const h_inc = buildHist5(&.{ 10, 20, 30, 40, 50, 60 }, 60, 6);
    try std.testing.expectEqualSlices(i32, &.{ 20, 30, 40, 50, 60 }, &h_inc);

    const h_pre = buildHist5(&.{ 10, 20, 30, 40, 50 }, 60, 6);
    try std.testing.expectEqualSlices(i32, &.{ 20, 30, 40, 50, 60 }, &h_pre);

    const h_short = buildHist5(&.{ 7, 8 }, 9, 3);
    try std.testing.expectEqualSlices(i32, &.{ 7, 7, 7, 8, 9 }, &h_short);
}

test "parseConfigJson maps ALDRISE dspark16_v3_q3 config.json and 1-based capture taps" {
    const gpa = std.testing.allocator;
    const sample =
        \\{
        \\  "num_hidden_layers": 5,
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 6144,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 2,
        \\  "head_dim": 128,
        \\  "block_size": 16,
        \\  "draft_vocab_size": 32768,
        \\  "sliding_window": 2048,
        \\  "selector_rank": 256,
        \\  "engram_slots": 524288,
        \\  "engram_slots_56": 524288,
        \\  "engram_gate_dim": 64,
        \\  "is_causal": true,
        \\  "dflash_config": {
        \\    "mask_token_id": 248077,
        \\    "target_capture_layer_ids": [20, 24, 28, 32, 36]
        \\  }
        \\}
    ;
    const cfg = try parseConfigJson(gpa, sample);
    try std.testing.expectEqual(@as(u32, 5), cfg.num_layers);
    try std.testing.expectEqual(@as(u32, 16), cfg.block_size);
    try std.testing.expectEqual(@as(u32, 248077), cfg.mask_token_id);
    try std.testing.expectEqualSlices(u32, &.{ 19, 23, 27, 31, 35 }, cfg.taps[0..cfg.n_taps]);
}

test "V14-P1 ABI descriptors match thor_dspark16.cu static_asserts" {
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(DsparkAbsorbRow));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(DsparkAttnLane));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(DsparkHeadLane));
}

test "V14-P1 Phase 1A dynamic batch transition B=1 -> B=8 -> B=1 keeps KV/SWA and held depth 100% safe" {
    const t = std.testing;
    // Verify routing threshold across batch widths
    for ([_]usize{ 1, 2, 3 }) |b| {
        try t.expectEqual(RoundDispatch.dspark_serial, planRoundDispatch(.hybrid_mtp, 4, true, true, b));
    }
    for ([_]usize{ 4, 8, 32, 64 }) |b| {
        try t.expectEqual(RoundDispatch.mtp_batched, planRoundDispatch(.hybrid_mtp, 4, true, true, b));
    }
    // Phase 1B routes B >= 2 to batched DSpark16
    try t.expectEqual(RoundDispatch.dspark_serial, planRoundDispatch(.batched_dspark, 4, false, true, 1));
    for ([_]usize{ 2, 4, 8, 32, 64 }) |b| {
        try t.expectEqual(RoundDispatch.dspark_batched, planRoundDispatch(.batched_dspark, 4, false, true, b));
    }

    // Dynamic transition state machine for one stream shifting B=1 -> B=8 -> B=1
    var sync: StreamSyncState = .{};
    // 1. Solo prefill [0..64) without warming MTP (solo 0-overhead)
    sync.onPrefill(0, false);
    try t.expect(sync.dspark_synced);
    try t.expect(!sync.mtp_synced);
    try t.expectEqual(@as(u32, 2048), sync.effectiveSwa(63, 2048));

    // 2. Solo decode step at B=1 (DSpark16)
    sync.onEnterDsparkAbsorb(64);
    sync.onEnterDsparkHold();
    try t.expect(sync.dspark_synced and !sync.mtp_synced);
    try t.expectEqual(@as(i64, 0), sync.ctx_min_pos);

    // 3. Batch widens to B=8 -> enters Batched MTP: must reset stale MTP KV to 0 on entry
    try t.expect(sync.shouldResetMtpKv(50, 4, 8192));
    sync.onFinishMtp();
    try t.expect(sync.mtp_synced);
    try t.expect(!sync.dspark_synced);
    // Second consecutive B=8 MTP step: stays warm (no reset)
    try t.expect(!sync.shouldResetMtpKv(4, 3, 8192));
    // Overflow guard: resets cleanly before exceeding MTP KV cap
    try t.expect(sync.shouldResetMtpKv(8180, 3, 8192));

    // Verify early-stopped MTP chain zero-prob padding prevents TooFewHeldDrafts in heldFn
    var held_toks: [max_block]u32 = @splat(0);
    var held_probs: [max_block]f64 = @splat(0.0);
    const res = packMtpHeldChain(&held_toks, &held_probs, &.{ 101, 202 }, &.{ 0.9, 0.5 }, 999, 5);
    try t.expectEqual(@as(u32, 5), res.held_depth);
    try t.expectEqual(@as(u32, 3), res.chosen_m);
    try t.expectEqualSlices(u32, &.{ 101, 202, 999, 999, 999 }, held_toks[0..5]);
    try t.expectApproxEqAbs(@as(f64, 0.9), held_probs[0], 1e-9);
    try t.expectApproxEqAbs(@as(f64, 0.45), held_probs[1], 1e-9);
    try t.expectEqual(@as(f64, 0.0), held_probs[2]);
    try t.expectEqual(@as(f64, 0.0), held_probs[4]);

    // 4. Batch drops back to B=1 -> returns to DSpark16 at pos 120:
    // Before absorbing, defensive SWA=1; after absorbing [120..123), ctx_min_pos resets to 120 -> zero stale pre-MTP KV!
    try t.expectEqual(@as(u32, 1), sync.effectiveSwa(120, 2048));
    sync.onEnterDsparkAbsorb(120);
    try t.expectEqual(@as(i64, 120), sync.ctx_min_pos);
    try t.expect(sync.dspark_synced and !sync.mtp_synced);
    try t.expectEqual(@as(u32, 4), sync.effectiveSwa(123, 2048));
}

test "V14-P1 Phase 1B batched holdFn reduces C=64 syncs from 64 to 1 and weight reads from 64x to 1x" {
    const t = std.testing;
    const MockRunner = struct {
        syncs: usize = 0,
        weight_reads: usize = 0,
        streams_handled: usize = 0,
        fn holdBatchSlice(r: *@This(), a: usize, b: usize) !void {
            r.syncs += 1;
            r.weight_reads += 1;
            r.streams_handled += (b - a);
        }
        fn holdSingle(r: *@This(), _: usize) !void {
            r.syncs += 1;
            r.weight_reads += 1;
            r.streams_handled += 1;
        }
    };

    var legacy: MockRunner = .{};
    try dispatchHolds(MockRunner, &legacy, .legacy_dspark, true, 64);
    try t.expectEqual(@as(usize, 64), legacy.syncs);
    try t.expectEqual(@as(usize, 64), legacy.weight_reads);
    try t.expectEqual(@as(usize, 64), legacy.streams_handled);

    var batched: MockRunner = .{};
    try dispatchHolds(MockRunner, &batched, .batched_dspark, true, 64);
    try t.expectEqual(@as(usize, 1), batched.syncs);
    try t.expectEqual(@as(usize, 1), batched.weight_reads);
    try t.expectEqual(@as(usize, 64), batched.streams_handled);

    // Verify factsFn reports batched=true for Phase 1A and Phase 1B vs batched=false for legacy kill-switch
    var fake_ds: DSpark16 = undefined;
    fake_ds.cfg = .{};
    fake_ds.n_costs = 0;
    fake_ds.draft_ms = 2.4;
    fake_ds.conf_m_mode = 1;
    fake_ds.mtp_head = null;
    fake_ds.uniform_min_b = default_batched_uniform_b;
    fake_ds.c64_depth = 4;
    fake_ds.adaptive_depth = .{};

    fake_ds.mode = .legacy_dspark;
    try t.expect(!DSpark16.factsFn(&fake_ds).batched);
    try t.expectEqual(@as(u32, 0), DSpark16.factsFn(&fake_ds).uniform_shared_min_b);

    fake_ds.mode = .hybrid_mtp;
    try t.expect(DSpark16.factsFn(&fake_ds).batched);
    try t.expectEqual(@as(u32, 0), DSpark16.factsFn(&fake_ds).uniform_shared_min_b);

    fake_ds.mode = .batched_dspark;
    const f_b = DSpark16.factsFn(&fake_ds);
    try t.expect(f_b.batched);
    try t.expectEqual(@as(u32, 4), f_b.shared_depth_ladder[5]);
    try t.expectEqual(@as(u32, 8), f_b.uniform_shared_min_b);
}

test "V14-P1B uniform batched DSpark16 env parsing, c64 depth sweep {1..4}, and 1-shape SharedKey graph invariance" {
    const t = std.testing;
    // TF_THOR_V14_BATCHED_UNIFORM_B parsing: default 8, 0/false/off disables, clamped to [2, 64]
    try t.expectEqual(@as(usize, 8), parseUniformMinB(null));
    try t.expectEqual(@as(usize, 8), parseUniformMinB(""));
    try t.expectEqual(@as(usize, 8), parseUniformMinB("bad"));
    try t.expectEqual(@as(usize, 0), parseUniformMinB("0"));
    try t.expectEqual(@as(usize, 0), parseUniformMinB("false"));
    try t.expectEqual(@as(usize, 0), parseUniformMinB("off"));
    try t.expectEqual(@as(usize, 2), parseUniformMinB("1"));
    try t.expectEqual(@as(usize, 4), parseUniformMinB("4"));
    try t.expectEqual(@as(usize, 16), parseUniformMinB("16"));
    try t.expectEqual(@as(usize, 64), parseUniformMinB("128"));

    // TF_THOR_V14_DSPARK_C64_DEPTH default 3 and clean sweep across {1, 2, 3, 4}
    try t.expectEqual(@as(u32, 3), parseDsparkC64Depth(null, null));
    try t.expectEqual(@as(u32, 2), parseDsparkC64Depth(null, "2"));
    try t.expectEqual(@as(u32, 1), parseDsparkC64Depth("1", "4"));
    try t.expectEqual(@as(u32, 2), parseDsparkC64Depth("2", "4"));
    try t.expectEqual(@as(u32, 3), parseDsparkC64Depth("3", "4"));
    try t.expectEqual(@as(u32, 4), parseDsparkC64Depth("4", "2"));

    // Uniform gate applies ONLY to batched_dspark with b_cnt >= uniform_min_b (keeps solo/narrow dynamic conf_m!)
    for ([_]usize{ 1, 2, 4, 7 }) |b| try t.expect(!useUniformDepth(.batched_dspark, 8, b));
    for ([_]usize{ 8, 16, 32, 64 }) |b| try t.expect(useUniformDepth(.batched_dspark, 8, b));
    try t.expect(!useUniformDepth(.batched_dspark, 0, 64));
    try t.expect(!useUniformDepth(.hybrid_mtp, 8, 64));
    try t.expect(!useUniformDepth(.legacy_dspark, 8, 64));

    // Prove uniform depth across 64 lanes produces 1 constant total_verify_rows and 1 identical SharedKey graph
    // across consecutive rounds with advancing positions & rotating stream handles.
    const parts = @import("cuda_batch_state.zig");
    const saved_plan = taps.plan;
    defer taps.plan = saved_plan;
    taps.plan = .{ .layers = .{ 19, 23, 27, 31, 35, 0, 0, 0 }, .n = 5, .ring_rows = 2048, .mode = .mean };

    var drv: cuda.Driver = undefined;
    var bufs: [2 * wt.linear_n + 4 * wt.attn_n]cuda.DeviceBuffer = undefined;
    for (&bufs, 0..) |*b, i| b.* = .{ .d = &drv, .ptr = 0x1000_0000 + @as(u64, @intCast(i)) * 0x1000, .len = 0, .borrowed = true };
    var hist: [2]i64 = .{ 0, 0 };
    const ln = wt.linear_n;
    const an = wt.attn_n;

    var s: parts.Scratch = undefined;
    s.h = 0x3000;
    s.cap = 512;
    s.lanes_dev = 0x9000_0000;
    s.part_zero = true;

    const uniform_rows: usize = default_batched_c64_depth + 1; // 4 verify rows/lane -> 256 total
    var lanes_r1: [64]parts.Lane = undefined;
    var lanes_r2: [64]parts.Lane = undefined;
    for (0..64) |i| {
        const iu: u64 = @intCast(i);
        const rev_u: u64 = @intCast(63 - i);
        const seq_base = parts.SeqState{
            .gen = 1000 + iu,
            .conv = bufs[0..ln],
            .state = bufs[ln .. 2 * ln],
            .kc = bufs[2 * ln .. 2 * ln + an],
            .vc = bufs[2 * ln + an .. 2 * ln + 2 * an],
            .ikc = bufs[2 * ln + 2 * an .. 2 * ln + 3 * an],
            .pooled = bufs[2 * ln + 3 * an .. 2 * ln + 4 * an],
            .tail = .{ .d = &drv, .ptr = bufs[0].ptr + 0x90000, .len = 0, .borrowed = true },
            .history = &hist,
            .cap = 4096,
            .scores = 0,
            .pg = .{},
        };
        lanes_r1[i] = .{ .seq = seq_base, .pos = 128 + i * 3, .rows = uniform_rows, .streams = 0x4000_0000 + iu * 0x1000 };
        var seq_r2 = seq_base;
        seq_r2.gen = 2000 + rev_u;
        lanes_r2[i] = .{ .seq = seq_r2, .pos = 160 + i * 4, .rows = uniform_rows, .streams = 0x5000_0000 + rev_u * 0x1000 };
    }
    const k1 = window_graph.SharedKey.initPooledTaps(&lanes_r1, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000, 1);
    const k2 = window_graph.SharedKey.initPooledTaps(&lanes_r2, &s, 0x5000, 0x4000, 0x6000, true, true, 1, 0x7000, 1);
    try t.expectEqual(@as(u32, 64), k1.lanes);
    try t.expectEqual(@as(u32, 256), k1.rows);
    try t.expectEqual(k1, k2);
}

test "V15-C3 DSpark-16 MXFP8 env parsing, buckets, ~335 MiB footprint, and zero-copy KV 128x4 swizzle identity" {
    const t = std.testing;

    // 1. Env parsing defaults (V14 W15D exact fallback when unset/0)
    try t.expect(!parseV15Mx8Enabled(null));
    try t.expect(!parseV15Mx8Enabled("0"));
    try t.expect(!parseV15Mx8Enabled("false"));
    try t.expect(parseV15Mx8Enabled("1"));
    try t.expect(parseV15Mx8Enabled("true"));
    try t.expect(parseV15Mx8Enabled("on"));

    try t.expectEqual(@as(usize, 64), parseV15Mx8MinM(null));
    try t.expectEqual(@as(usize, 64), parseV15Mx8MinM("bad"));
    try t.expectEqual(@as(usize, 16), parseV15Mx8MinM("4"));
    try t.expectEqual(@as(usize, 128), parseV15Mx8MinM("128"));
    try t.expectEqual(@as(usize, 512), parseV15Mx8MinM("999"));

    try t.expect(parseV15Mx8Autotune(null));
    try t.expect(parseV15Mx8Autotune("1"));
    try t.expect(!parseV15Mx8Autotune("0"));
    try t.expect(!parseV15Mx8Autotune("false"));

    // 2. Bucket mapping covers {64, 128, 192, 256}
    try t.expectEqual(@as(u64, 64), mx8Bucket(64));
    try t.expectEqual(@as(u64, 128), mx8Bucket(80));
    try t.expectEqual(@as(u64, 128), mx8Bucket(128));
    try t.expectEqual(@as(u64, 192), mx8Bucket(160));
    try t.expectEqual(@as(u64, 192), mx8Bucket(192));
    try t.expectEqual(@as(u64, 256), mx8Bucket(256));
    try t.expectEqual(@as(u64, 256), mx8Bucket(320));

    // 3. Total unpacked MXFP8 weight footprint for 5L DSpark-16 + fc_hc4 (~335 MiB < 360 MiB)
    const cfg: Config = .{};
    const total_b = totalMx8WeightBytes(cfg, true);
    const total_mib = @as(f64, @floatFromInt(total_b)) / (1024.0 * 1024.0);
    try t.expect(total_mib > 330.0 and total_mib < 345.0);

    // 4. Exhaustive proof of zero-copy KV-only slice 128x4 swizzle identity inside w_qkv [2560, 2048]:
    //    sfSwizzle128x4(2048 + r, c, 64) == kv_sl.sf_off + sfSwizzle128x4(r, c, 64) for ALL (r, c)!
    const kv_sl = mx8KvSliceOffsets(cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, cfg.hidden_size);
    try t.expectEqual(@as(usize, 512), kv_sl.kv_rows);
    try t.expectEqual(@as(usize, 0), kv_sl.q_off % 256);
    try t.expectEqual(@as(usize, 0), kv_sl.sf_off % 256);
    const cp: usize = cfg.hidden_size / 32; // 64
    for (0..kv_sl.kv_rows) |r| {
        for (0..cp) |c| {
            try t.expectEqual(
                sfSwizzle128x4(2048 + r, c, cp),
                kv_sl.sf_off + sfSwizzle128x4(r, c, cp),
            );
        }
    }
}

test "V15-C3 Q3->MXFP8 unpack + Had-32 quant achieves >= 0.999 cosine similarity and >= 99.9% draft argmax parity" {
    const t = std.testing;
    // Host mirror of ds_decode_u3_lm, ds_mxfp8_ue8m0_from_amax, and E4M3 round-trip quantization.
    const lm_tbl = [_]f32{ 0.24509, 0.75601, 1.34391, 2.15195, -0.24509, -0.75601, -1.34391, -2.15195 };
    const Helper = struct {
        fn quantE4M3(x: f32) f32 {
            const sign: f32 = if (x < 0.0) -1.0 else 1.0;
            const ax = @min(@abs(x), 448.0);
            if (ax == 0.0) return 0.0;
            // Subnormal (< 2^-6 = 0.015625): step 2^-9
            if (ax < 0.015625) {
                const q = @round(ax * 512.0);
                return sign * (q / 512.0);
            }
            // Normal: 3-bit mantissa (8 steps per octave)
            const exp_f = @floor(@log2(ax));
            const base = std.math.pow(f32, 2.0, exp_f);
            const mant = @round((ax / base - 1.0) * 8.0);
            const val = @min(448.0, base * (1.0 + mant / 8.0));
            return sign * val;
        }
        fn quantBlock32(vals: *[32]f32) void {
            var amax: f32 = 0.0;
            for (vals) |v| amax = @max(amax, @abs(v));
            if (amax == 0.0) return;
            const ratio: f32 = amax * (1.0 / 448.0);
            const bits: u32 = @bitCast(ratio);
            var e: u32 = ((bits +% 0x007FFFFF) >> 23) & 0xFF;
            if (e < 1) e = 1;
            if (e > 254) e = 254;
            const scale: f32 = @bitCast(e << 23);
            const inv_scale: f32 = 1.0 / scale;
            for (vals) |*v| v.* = quantE4M3(v.* * inv_scale) * scale;
        }
    };

    var prng = std.Random.DefaultPrng.init(0xD5A1_0015);
    const rng = prng.random();

    // Realistic DSpark-16 lm_head scale: K=2048 (64 groups of 32), RMS-1 Had-32 activations, ws2 ~ 0.022.
    const M = 1000;
    const N = 16;
    const K = 2048;
    const n_grp = K / 32;

    var w_q3: [N][K]f32 = undefined;
    var w_mx8: [N][K]f32 = undefined;
    for (0..N) |r| {
        const ws2: f32 = if (r < N / 2) 0.022 else 0.019;
        for (0..n_grp) |g| {
            const sc: f32 = 0.4 + rng.float(f32) * 0.8;
            var blk: [32]f32 = undefined;
            for (0..32) |i| {
                const code = rng.intRangeAtMost(usize, 0, 7);
                const val = lm_tbl[code] * sc * ws2;
                w_q3[r][g * 32 + i] = val;
                blk[i] = val;
            }
            Helper.quantBlock32(&blk);
            for (0..32) |i| w_mx8[r][g * 32 + i] = blk[i];
        }
    }

    var dot_xy: f64 = 0.0;
    var norm_x: f64 = 0.0;
    var norm_y: f64 = 0.0;
    var argmax_match: usize = 0;

    for (0..M) |m| {
        const x_sc: f32 = 0.5 + rng.float(f32) * 1.5;
        var x_ref: [K]f32 = undefined;
        var x_mx8: [K]f32 = undefined;
        for (0..n_grp) |g| {
            var blk: [32]f32 = undefined;
            for (0..32) |i| {
                const v: f32 = (rng.float(f32) * 2.0 - 1.0) * x_sc;
                x_ref[g * 32 + i] = v;
                blk[i] = v;
            }
            Helper.quantBlock32(&blk);
            for (0..32) |i| x_mx8[g * 32 + i] = blk[i];
        }

        // Realistic peaked drafter logit margin (+4.0 on target token vs ~0.8 background std)
        const peak_tok = m % N;
        var best_ref: usize = 0;
        var best_mx8: usize = 0;
        var best_ref_v: f32 = -1e30;
        var best_mx8_v: f32 = -1e30;
        for (0..N) |r| {
            var y_ref: f32 = if (r == peak_tok) 4.0 else 0.0;
            var y_mx8: f32 = if (r == peak_tok) 4.0 else 0.0;
            for (0..K) |k| {
                y_ref += x_ref[k] * w_q3[r][k];
                y_mx8 += x_mx8[k] * w_mx8[r][k];
            }
            dot_xy += @as(f64, y_ref) * @as(f64, y_mx8);
            norm_x += @as(f64, y_ref) * @as(f64, y_ref);
            norm_y += @as(f64, y_mx8) * @as(f64, y_mx8);
            if (y_ref > best_ref_v) {
                best_ref_v = y_ref;
                best_ref = r;
            }
            if (y_mx8 > best_mx8_v) {
                best_mx8_v = y_mx8;
                best_mx8 = r;
            }
        }
        if (best_ref == best_mx8) argmax_match += 1;
    }

    const cos_sim = dot_xy / (@sqrt(norm_x) * @sqrt(norm_y));
    try t.expect(cos_sim >= 0.999);
    // >= 99.9% draft token agreement across 1000 samples
    try t.expect(argmax_match >= 999);
}

test "V15-C4 thor_gdn_recover.cuh SMEM bank-conflict-free permutation is an exact bijection on [0..127]" {
    const t = std.testing;
    // Exact host mirror of thor_gdn_rec::gdn_smem_wr_idx + quarter-warp LDS.128 reader indexing.
    var smem: [128]u32 = @splat(0xFFFF_FFFF);
    for (0..128) |tid| {
        const wr = (tid & 0x43) | ((tid & 0x04) << 3) | ((((tid >> 3) & 7) ^ (tid & 0x04)) << 2);
        try t.expect(wr < 128);
        try t.expectEqual(@as(u32, 0xFFFF_FFFF), smem[wr]); // injective
        smem[wr] = @intCast(tid);
    }
    // Check 0-way STS bank conflicts per warp (every 32 threads hit 32 distinct banks mod 32)
    for (0..4) |warp| {
        var banks: [32]bool = @splat(false);
        for (0..32) |lane| {
            const tid = warp * 32 + lane;
            const wr = (tid & 0x43) | ((tid & 0x04) << 3) | ((((tid >> 3) & 7) ^ (tid & 0x04)) << 2);
            try t.expect(!banks[wr & 31]);
            banks[wr & 31] = true;
        }
    }
    // Check every quarter-warp lane reads the exact original 16 columns [8*q..8*q+7] and [64+8*q..64+8*q+7]
    for (0..8) |qlane| {
        const ql_swiz = qlane ^ 4;
        const base0 = qlane * 4;
        const base1 = (8 + ql_swiz) * 4;
        const base2 = (16 + qlane) * 4;
        const base3 = (24 + ql_swiz) * 4;
        for (0..4) |e| {
            try t.expectEqual(@as(u32, @intCast(8 * qlane + e)), smem[base0 + e]);
            try t.expectEqual(@as(u32, @intCast(8 * qlane + 4 + e)), smem[base1 + e]);
            try t.expectEqual(@as(u32, @intCast(64 + 8 * qlane + e)), smem[base2 + e]);
            try t.expectEqual(@as(u32, @intCast(64 + 8 * qlane + 4 + e)), smem[base3 + e]);
        }
    }
}

test "V15-C5 DSpark16.factsFn aligns uniform_shared_min_b with AdaptiveDepthPolicy while preserving V14 fallback" {
    const t = std.testing;
    var fake_ds: DSpark16 = undefined;
    fake_ds.cfg = .{};
    fake_ds.n_costs = 0;
    fake_ds.draft_ms = 2.4;
    fake_ds.conf_m_mode = 1;
    fake_ds.mtp_head = null;
    fake_ds.mode = .batched_dspark;
    fake_ds.uniform_min_b = default_batched_uniform_b;
    fake_ds.c64_depth = 2;

    // Default V14 fallback (adaptive OFF): uniform_shared_min_b stays 8
    fake_ds.adaptive_depth = .{};
    try t.expectEqual(@as(u32, 8), DSpark16.factsFn(&fake_ds).uniform_shared_min_b);

    // V15-C5 adaptive ON: lowers uniform_shared_min_b to 2 so B=2..64 stay in uniform-B graph buckets (B=1 solo)
    fake_ds.adaptive_depth = lanes.windows.AdaptiveDepthPolicy.parse("1");
    try t.expectEqual(@as(u32, 2), DSpark16.factsFn(&fake_ds).uniform_shared_min_b);
    try t.expect(!useUniformDepth(.batched_dspark, DSpark16.factsFn(&fake_ds).uniform_shared_min_b, 1));
    try t.expect(useUniformDepth(.batched_dspark, DSpark16.factsFn(&fake_ds).uniform_shared_min_b, 2));
    try t.expect(useUniformDepth(.batched_dspark, DSpark16.factsFn(&fake_ds).uniform_shared_min_b, 64));

    // Explicit kill-switch TF_THOR_V14_BATCHED_UNIFORM_B=0 still disables uniform mode even with adaptive ON
    fake_ds.uniform_min_b = 0;
    try t.expectEqual(@as(u32, 0), DSpark16.factsFn(&fake_ds).uniform_shared_min_b);
}

test "V16.1 DSpark16 batched prefill absorb dispatch and holdBatch chunking > max_batch" {
    const t = std.testing;
    try t.expect(!parseV161PrefillMany(null));
    try t.expect(!parseV161PrefillMany("0"));
    try t.expect(!parseV161PrefillMany("false"));
    try t.expect(parseV161PrefillMany("1"));
    try t.expect(parseV161PrefillMany("true"));
    try t.expect(parseV161PrefillMany("ON"));

    // Default OFF preserves exact legacy serial absorbFn across all modes.
    try t.expectEqual(AbsorbDispatch.serial, planAbsorbDispatch(false, .batched_dspark, true, false, 0, 64, true));
    try t.expectEqual(AbsorbDispatch.serial, planAbsorbDispatch(false, .hybrid_mtp, true, true, 4, 64, true));

    // Solo (items_len == 1) always uses serial absorbOne.
    try t.expectEqual(AbsorbDispatch.serial, planAbsorbDispatch(true, .batched_dspark, true, false, 0, 1, true));

    // V16.1 ON + batched_dspark (63 streams): routes to 1 batched absorbBatch instead of 63 serial absorbOne calls.
    try t.expectEqual(AbsorbDispatch.batched_dspark, planAbsorbDispatch(true, .batched_dspark, true, false, 0, 63, true));
    try t.expectEqual(AbsorbDispatch.batched_dspark, planAbsorbDispatch(true, .batched_dspark, true, false, 0, 2, true));
    try t.expectEqual(AbsorbDispatch.serial, planAbsorbDispatch(true, .batched_dspark, false, false, 0, 63, true));

    // V16.1 ON + hybrid_mtp with skip_min_lanes=4: B>=4 skips unpopulated DSpark taps; B=2..3 batches DSpark absorb.
    try t.expectEqual(AbsorbDispatch.skip_dspark_mtp_only, planAbsorbDispatch(true, .hybrid_mtp, true, true, 4, 63, true));
    try t.expectEqual(AbsorbDispatch.skip_dspark_mtp_only, planAbsorbDispatch(true, .hybrid_mtp, true, true, 4, 4, true));
    try t.expectEqual(AbsorbDispatch.batched_dspark, planAbsorbDispatch(true, .hybrid_mtp, true, true, 4, 3, true));

    // Verify dispatchHolds safely chunks N > batch_max_lanes (64) without scratch overflow (e.g. 64 + 10 or 64 + 1).
    const ChunkProbe = struct {
        batch_calls: usize = 0,
        single_calls: usize = 0,
        max_slice: usize = 0,
        total: usize = 0,
        fn holdBatchSlice(r: *@This(), a: usize, b: usize) !void {
            r.batch_calls += 1;
            r.max_slice = @max(r.max_slice, b - a);
            r.total += b - a;
        }
        fn holdSingle(r: *@This(), _: usize) !void {
            r.single_calls += 1;
            r.total += 1;
        }
    };
    var p74: ChunkProbe = .{};
    try dispatchHolds(ChunkProbe, &p74, .batched_dspark, true, 74);
    try t.expectEqual(@as(usize, 2), p74.batch_calls);
    try t.expectEqual(@as(usize, 0), p74.single_calls);
    try t.expectEqual(@as(usize, 64), p74.max_slice);
    try t.expectEqual(@as(usize, 74), p74.total);

    var p65: ChunkProbe = .{};
    try dispatchHolds(ChunkProbe, &p65, .batched_dspark, true, 65);
    try t.expectEqual(@as(usize, 1), p65.batch_calls);
    try t.expectEqual(@as(usize, 1), p65.single_calls);
    try t.expectEqual(@as(usize, 64), p65.max_slice);
    try t.expectEqual(@as(usize, 65), p65.total);
}

test "V16.2 DSpark16 prefill absorb env gating and C32/C64 batched absorb staging headroom" {
    const t = std.testing;
    try t.expect(!parseV162PrefillMany(null));
    try t.expect(!parseV162PrefillMany("0"));
    try t.expect(parseV162PrefillMany("1"));
    try t.expect(parseV162PrefillMany("true"));
    try t.expect(!prefillManyActiveFor(null, null));
    try t.expect(prefillManyActiveFor("1", null));
    try t.expect(prefillManyActiveFor(null, "1"));

    // C32 (32 streams) and C64 (64 streams) route to batched_dspark / skip_dspark_mtp_only under V16.2.
    try t.expectEqual(AbsorbDispatch.batched_dspark, planAbsorbDispatch(prefillManyActiveFor(null, "1"), .batched_dspark, true, false, 0, 32, true));
    try t.expectEqual(AbsorbDispatch.batched_dspark, planAbsorbDispatch(prefillManyActiveFor(null, "1"), .batched_dspark, true, false, 0, 64, true));
    try t.expectEqual(AbsorbDispatch.skip_dspark_mtp_only, planAbsorbDispatch(prefillManyActiveFor(null, "1"), .hybrid_mtp, true, true, 4, 32, true));
    try t.expectEqual(AbsorbDispatch.skip_dspark_mtp_only, planAbsorbDispatch(prefillManyActiveFor(null, "1"), .hybrid_mtp, true, true, 4, 64, true));
    try t.expectEqual(AbsorbDispatch.serial, planAbsorbDispatch(prefillManyActiveFor(null, null), .batched_dspark, true, false, 0, 64, true));

    // Pinned absorb metadata fits strictly below hold staging region for 512-row tiles (C32: 3 tiles, C64: 6 tiles).
    try t.expect(batch_absorb_tile * @sizeOf(DsparkAbsorbRow) <= batch_pin_hold_off);
    try t.expect(batch_absorb_tile <= mx8_max_act_m);
}

test "V16.5 DSpark16 env flags and bounded FIFO kv_ring_pool zero-free lifecycle" {
    const t = std.testing;
    try t.expect(!parseV165Flag(null));
    try t.expect(!parseV165Flag(""));
    try t.expect(!parseV165Flag("0"));
    try t.expect(!parseV165Flag("false"));
    try t.expect(!parseV165Flag("off"));
    try t.expect(parseV165Flag("1"));
    try t.expect(parseV165Flag("true"));
    try t.expect(parseV165Flag("TRUE"));
    try t.expect(parseV165Flag("on"));

    const Mock = struct {
        var next_ptr: u64 = 0x2000_0000;
        var allocs: usize = 0;
        var frees: usize = 0;
        var memsets: usize = 0;
        var last_memset_bytes: usize = 0;

        fn reset() void {
            next_ptr = 0x2000_0000;
            allocs = 0;
            frees = 0;
            memsets = 0;
            last_memset_bytes = 0;
        }
        fn allocFn(out: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
            allocs += 1;
            out.* = next_ptr;
            next_ptr += ((len + 255) & ~@as(usize, 255));
            return cuda.abi.success;
        }
        fn freeFn(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
            frees += 1;
            return cuda.abi.success;
        }
        fn memsetFn(_: cuda.abi.DevicePtr, _: u8, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            memsets += 1;
            last_memset_bytes = len;
            return cuda.abi.success;
        }
    };

    var drv: cuda.Driver = .{ .lib = undefined, .api = undefined };
    drv.api.cuMemAlloc_v2 = Mock.allocFn;
    drv.api.cuMemFree_v2 = Mock.freeFn;
    drv.api.cuMemsetD8Async = Mock.memsetFn;

    var fake_ds: DSpark16 = undefined;
    fake_ds.gpa = t.allocator;
    fake_ds.d = &drv;
    fake_ds.stream = .{ .d = &drv, .handle = @ptrFromInt(0x1000) };
    fake_ds.cfg = .{};
    fake_ds.mtp_head = null;
    fake_ds.streams = .empty;
    fake_ds.stats = .{};
    fake_ds.kv_ring_pool = .empty;
    defer {
        var it = fake_ds.streams.valueIterator();
        while (it.next()) |st| fake_ds.freeStreamState(st, false);
        fake_ds.streams.deinit(t.allocator);
        fake_ds.stats.last.deinit(t.allocator);
        fake_ds.flushKvRingPool();
        fake_ds.kv_ring_pool.deinit(t.allocator);
    }

    var s1: lanes.Stream = undefined;
    var s2: lanes.Stream = undefined;
    var s3: lanes.Stream = undefined;

    // 1. Default OFF (kv_pool_enabled = false): exact V16.4 alloc & free on every open/release.
    Mock.reset();
    fake_ds.kv_pool_enabled = false;
    try DSpark16.openStreamFn(&fake_ds, &s1);
    try t.expectEqual(@as(usize, 1), Mock.allocs);
    try t.expectEqual(@as(usize, 0), Mock.frees);
    try t.expectEqual(@as(usize, 1), Mock.memsets);
    try t.expectEqual(fake_ds.streamKvBytes(), Mock.last_memset_bytes);
    DSpark16.releaseFn(&fake_ds, &s1);
    try t.expectEqual(@as(usize, 1), Mock.frees);
    try t.expectEqual(@as(usize, 0), fake_ds.kv_ring_pool.items.len);

    // 2. Opt-in ON (kv_pool_enabled = true): FIFO recycle with 0 frees, 0 extra allocs, async zero on reuse.
    Mock.reset();
    fake_ds.kv_pool_enabled = true;
    try DSpark16.openStreamFn(&fake_ds, &s1);
    try DSpark16.openStreamFn(&fake_ds, &s2);
    const p1 = fake_ds.streams.get(&s1).?.kv_ring.ptr;
    const p2 = fake_ds.streams.get(&s2).?.kv_ring.ptr;
    try t.expectEqual(@as(usize, 2), Mock.allocs);
    try t.expectEqual(@as(usize, 0), Mock.frees);

    DSpark16.releaseFn(&fake_ds, &s1);
    DSpark16.releaseFn(&fake_ds, &s2);
    try t.expectEqual(@as(usize, 0), Mock.frees);
    try t.expectEqual(@as(usize, 2), fake_ds.kv_ring_pool.items.len);

    // FIFO reuse: s3 gets p1 first, then re-opening s1 gets p2 (0 new allocs, 2 new async memsets).
    try DSpark16.openStreamFn(&fake_ds, &s3);
    try t.expectEqual(p1, fake_ds.streams.get(&s3).?.kv_ring.ptr);
    try DSpark16.openStreamFn(&fake_ds, &s1);
    try t.expectEqual(p2, fake_ds.streams.get(&s1).?.kv_ring.ptr);
    try t.expectEqual(@as(usize, 2), Mock.allocs);
    try t.expectEqual(@as(usize, 0), Mock.frees);
    try t.expectEqual(@as(usize, 4), Mock.memsets);
    try t.expectEqual(@as(usize, 0), fake_ds.kv_ring_pool.items.len);

    // 3. Release both back into pool, then flush -> every single buffer freed once (zero leak, zero double-free).
    DSpark16.releaseFn(&fake_ds, &s3);
    DSpark16.releaseFn(&fake_ds, &s1);
    try t.expectEqual(@as(usize, 2), fake_ds.kv_ring_pool.items.len);
    fake_ds.flushKvRingPool();
    try t.expectEqual(@as(usize, 0), fake_ds.kv_ring_pool.items.len);
    try t.expectEqual(@as(usize, 2), Mock.frees);
}

test "V16.6-B3 DSpark16 media fast path: skip max_new<=1 (0 alloc/launch), batch max_new>1, text 100% invariant" {
    const t = std.testing;
    const env = @import("sys").env;

    try t.expect(!dsparkMediaFastEnabledFor(null));
    try t.expect(!dsparkMediaFastEnabledFor("0"));
    try t.expect(!dsparkMediaFastEnabledFor("false"));
    try t.expect(dsparkMediaFastEnabledFor("1"));
    try t.expect(dsparkMediaFastEnabledFor("true"));
    try t.expect(dsparkMediaFastEnabledFor("ON"));

    // (a) Single-token skip: ONLY active when fast_on + prompt + has_images + max_new <= 1.
    try t.expect(shouldSkipMediaSingleTokenAbsorb(true, true, true, 1));
    try t.expect(shouldSkipMediaSingleTokenAbsorb(true, true, true, 0));
    try t.expect(!shouldSkipMediaSingleTokenAbsorb(false, true, true, 1)); // default OFF = V16.5 parity
    try t.expect(!shouldSkipMediaSingleTokenAbsorb(true, false, true, 1)); // never skip non-prompt
    try t.expect(!shouldSkipMediaSingleTokenAbsorb(true, true, false, 1)); // NEVER touch text-only
    try t.expect(!shouldSkipMediaSingleTokenAbsorb(true, true, true, 64)); // multi-token captioning must absorb

    // (b) Multi-token batched absorb: ONLY active when fast_on + has_bk + prompt + has_images + max_new > 1 + effective > 24.
    try t.expectEqual(@as(usize, 2048), effectiveAbsorbRows(3589, false));
    try t.expectEqual(@as(usize, 258), effectiveAbsorbRows(258, false));
    try t.expectEqual(@as(usize, 24), effectiveAbsorbRows(24, false));
    try t.expect(shouldUseMediaBatchAbsorb(true, true, true, true, 64, 2048));
    try t.expect(shouldUseMediaBatchAbsorb(true, true, true, true, 64, 258));
    try t.expect(!shouldUseMediaBatchAbsorb(true, true, true, true, 64, 24)); // <= absorb_tile stays serial
    try t.expect(!shouldUseMediaBatchAbsorb(false, true, true, true, 64, 2048)); // default OFF = V16.5 parity
    try t.expect(!shouldUseMediaBatchAbsorb(true, false, true, true, 64, 2048)); // no batch kernels -> serial fallback
    try t.expect(!shouldUseMediaBatchAbsorb(true, true, false, true, 64, 2048)); // decode verify untouched
    try t.expect(!shouldUseMediaBatchAbsorb(true, true, true, false, 64, 2048)); // NEVER touch text-only
    try t.expect(!shouldUseMediaBatchAbsorb(true, true, true, true, 1, 2048)); // single-token handled by skip

    // End-to-end mock openStreamFn + absorbFn + releaseFn verification for single-token media skip: 0 alloc, 0 memset, 0 frees!
    const Mock = struct {
        var allocs: usize = 0;
        var frees: usize = 0;
        var memsets: usize = 0;
        fn allocFn(out: *u64, _: usize) callconv(.c) c_int {
            allocs += 1;
            out.* = 0x5000_0000 + @as(u64, allocs) * 0x100_0000;
            return 0;
        }
        fn freeFn(_: u64) callconv(.c) c_int {
            frees += 1;
            return 0;
        }
        fn memsetFn(_: u64, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) c_int {
            memsets += 1;
            return 0;
        }
        fn reset() void {
            allocs = 0;
            frees = 0;
            memsets = 0;
        }
    };
    var drv: cuda.Driver = undefined;
    drv.api.cuMemAlloc_v2 = &Mock.allocFn;
    drv.api.cuMemFree_v2 = &Mock.freeFn;
    drv.api.cuMemsetD8Async = &Mock.memsetFn;

    var fake_ds: DSpark16 = undefined;
    fake_ds.gpa = t.allocator;
    fake_ds.d = &drv;
    fake_ds.stream = .{ .d = &drv, .handle = null };
    fake_ds.cfg = .{};
    fake_ds.streams = .{};
    fake_ds.kv_ring_pool = .empty;
    fake_ds.kv_pool_enabled = true;
    fake_ds.mtp_head = null;
    fake_ds.mtp_glue = null;
    fake_ds.bk = null;
    fake_ds.mode = .batched_dspark;
    fake_ds.stats = .{};
    defer {
        fake_ds.flushKvRingPool();
        fake_ds.kv_ring_pool.deinit(t.allocator);
        fake_ds.streams.deinit(t.allocator);
        fake_ds.stats.last.deinit(t.allocator);
    }

    var prev_buf: [64:0]u8 = undefined;
    var has_prev = false;
    if (std.c.getenv(v166_dspark_media_fast_env)) |v| {
        const span = std.mem.span(v);
        if (span.len < prev_buf.len) {
            @memcpy(prev_buf[0..span.len], span);
            prev_buf[span.len] = 0;
            has_prev = true;
        }
    }
    defer {
        if (has_prev) {
            _ = env.setenv(v166_dspark_media_fast_env, &prev_buf, 1);
        } else {
            _ = env.unsetenv(v166_dspark_media_fast_env);
        }
    }

    const dummy_img = [_]lanes.stream.Image{.{ .pixels = &.{ 1.0, 2.0, 3.0 }, .gh = 2, .gw = 2, .at = 1, .tokens = 1 }};
    var s_media_1 = try lanes.Stream.init(t.allocator, .{ .id = "m1", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 1, .images = &dummy_img });
    defer s_media_1.deinit(t.allocator);
    var s_text_1 = try lanes.Stream.init(t.allocator, .{ .id = "t1", .prompt = &.{ 1, 2, 3, 4 }, .max_new = 1 });
    defer s_text_1.deinit(t.allocator);

    try t.expectEqual(@as(c_int, 0), env.setenv(v166_dspark_media_fast_env, "1", 1));
    Mock.reset();
    try DSpark16.openStreamFn(&fake_ds, &s_media_1);
    try DSpark16.absorbFn(&fake_ds, &.{.{
        .stream = &s_media_1,
        .features = .{ .buffer = 0x1000, .row_bytes = 5 * 2048 * 2, .rows = 3589, .space = .device, .dtype = .bf16 },
        .start = 0,
        .follow = &.{ 2, 3, 4 },
        .prompt = true,
    }});
    DSpark16.releaseFn(&fake_ds, &s_media_1);
    // Single-token media stream: 0 device allocs, 0 memsets, 0 frees, 0 kernel launches!
    try t.expectEqual(@as(usize, 0), Mock.allocs);
    try t.expectEqual(@as(usize, 0), Mock.memsets);
    try t.expectEqual(@as(usize, 0), Mock.frees);
    try t.expectEqual(@as(usize, 0), fake_ds.kv_ring_pool.items.len);

    // Text-only stream with max_new=1 stays 100% untouched (still allocates & zeroes KV ring normally).
    Mock.reset();
    try DSpark16.openStreamFn(&fake_ds, &s_text_1);
    try t.expectEqual(@as(usize, 1), Mock.allocs);
    try t.expectEqual(@as(usize, 1), Mock.memsets);
    DSpark16.releaseFn(&fake_ds, &s_text_1);
    try t.expectEqual(@as(usize, 1), fake_ds.kv_ring_pool.items.len);
}
