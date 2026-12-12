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
    ctx_min_pos: i64 = -1,
};

const Stats = struct {
    asked: [16]u64 = @splat(0),
    kept: [16]u64 = @splat(0),
    last: std.AutoHashMapUnmanaged(*lanes.Stream, u32) = .empty,
};

pub const DSpark16 = struct {
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    stream: cuda.Stream,
    mod: cuda.Module,
    k: Kernels,
    cfg: Config,
    ring_rows: usize,
    /// Borrowed target device pointers (outlive the drafter).
    embed_table: u64,
    hc4_scale_f32: u64,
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
        if (st.ctx_min_pos < 0 or first_pos < st.ctx_min_pos) {
            st.ctx_min_pos = first_pos;
        }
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
            // On cached KV resume (ctx_min_pos > 0), clamp sliding window to populated ring rows
            // so attention never attends over zeroed unabsorbed KV positions.
            const eff_swa: u32 = if (st.ctx_min_pos > 0 and anchor_pos >= st.ctx_min_pos) blk: {
                const avail: i64 = (anchor_pos - st.ctx_min_pos) + 1;
                break :blk @intCast(@min(@as(i64, @intCast(self.cfg.sliding_window)), @max(@as(i64, 1), avail)));
            } else self.cfg.sliding_window;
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
        return .{
            .draft_kv = .{ .bytes = s.streamKvBytes(), .dtype = .bf16, .scope = .stream },
            .fixed_block = true,
            .depth = @min(max_depth, s.cfg.block_size -| 1),
            .step_ms = s.draft_ms / @as(f64, @floatFromInt(max_depth)),
            .prior = &default_prior,
            .plain_guard = true,
            .batched = false,
            .stream_bytes = s.streamKvBytes(),
            .window_costs = s.costs[0..s.n_costs],
            .lane_costs = s.costs[0..s.n_costs],
            .chances = s.conf_m_mode != 0,
            .confidence_floor = null,
            .slack = max_depth,
            .copy_first = true,
            .prefill_warm_last_row = true,
            .shared_depth_ladder = .{ 15, 7, 5, 3, 3, 2 },
        };
    }

    fn openStreamFn(p: *anyopaque, s: *lanes.Stream) anyerror!void {
        const self = of(p);
        const gop = try self.streams.getOrPut(self.gpa, s);
        if (gop.found_existing) gop.value_ptr.kv_ring.free();
        gop.value_ptr.* = .{
            .kv_ring = try cuda.DeviceBuffer.alloc(self.d, self.streamKvBytes()),
        };
        errdefer {
            gop.value_ptr.kv_ring.free();
            _ = self.streams.remove(s);
        }
        try gop.value_ptr.kv_ring.fill8(0, self.stream.handle);
    }

    fn absorbFn(p: *anyopaque, items: []const lanes.drafter.Absorb) anyerror!void {
        const self = of(p);
        for (items) |it| {
            if (!it.prompt) if (self.stats.last.fetchRemove(it.stream)) |asked| {
                const depth = @min(asked.value, 15);
                self.stats.asked[depth] += 1;
                self.stats.kept[depth] += (if (it.rows) |r| r.len else it.features.rows) -| 1;
            };
            try self.absorbOne(it);
        }
    }

    fn holdFn(p: *anyopaque, items: []const lanes.drafter.Hold) anyerror!void {
        const self = of(p);
        for (items) |it| {
            self.stats.last.put(self.gpa, it.stream, it.depth) catch {};
            try self.holdOne(it);
        }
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
            var ring = kv.value.kv_ring;
            ring.free();
        }
    }

    fn reserveFn(_: *anyopaque, _: u32) anyerror!void {}

    fn closeFn(p: *anyopaque) void {
        const self = of(p);
        for (self.stats.asked, self.stats.kept, 0..) |asked, kept, depth| {
            if (asked != 0) std.log.info("flashnext(dspark16): holds of {d} drafts: {d} verified, {d:.2} drafts kept a round", .{
                depth, asked, @as(f64, @floatFromInt(kept)) / @as(f64, @floatFromInt(asked)),
            });
        }
        var it = self.streams.valueIterator();
        while (it.next()) |st| st.kv_ring.free();
        self.streams.deinit(self.gpa);
        self.stats.last.deinit(self.gpa);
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

    const pass2_u: u32 = if (std.c.getenv("TF_THOR_DSPARK_2PASS")) |raw|
        (std.fmt.parseInt(u32, std.mem.span(raw), 10) catch 0)
    else
        0;

    self.* = .{
        .gpa = gpa,
        .d = d,
        .stream = stream,
        .mod = mod,
        .k = k,
        .cfg = cfg,
        .ring_rows = ring_rows,
        .embed_table = model.table_w,
        .hc4_scale_f32 = engine.mixer.scale.ptr,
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

    self.vtable = .{
        .taps = DSpark16.tapsFn,
        .facts = DSpark16.factsFn,
        .open = DSpark16.openStreamFn,
        .absorb = DSpark16.absorbFn,
        .hold = DSpark16.holdFn,
        .held = DSpark16.heldFn,
        .release = DSpark16.releaseFn,
        .chances = DSpark16.chancesFn,
    };

    std.log.info(
        "flashnext(thor): Q4-DSpark-16 loaded ({d}L 3-bit Had-32, fc_hc4={}, WideEngram-56={}, INT8 DP4A Markov {d}x{d}, block={d}, conf_m={d}, 2pass={d})",
        .{ cfg.num_layers, fc_hc4 != null, has_engram56, mk8.header.vocab_size, mk8.header.rank, cfg.block_size, self.conf_m_mode, pass2_u },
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
