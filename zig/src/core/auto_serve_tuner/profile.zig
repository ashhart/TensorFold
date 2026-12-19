const std = @import("std");

pub const Error = error{
    InvalidHardwareProfile,
    InsufficientMemory,
    InvalidKnobs,
    InvalidPersistedProfile,
    ProfileKeyMismatch,
    VersionMismatch,
};

pub const BackendKind = enum(u8) {
    metal = 0,
    cuda = 1,
    vulkan = 2,
    xpu = 3,
};

pub const min_chunk_tokens: u32 = 128;
pub const max_chunk_tokens: u32 = 4096;
pub const max_streams_cap: u32 = 256;
pub const max_spec_depth: u8 = 16;

pub const HardwareProfile = struct {
    backend: BackendKind,
    free_memory_bytes: u64,
    bandwidth_gbps: u32,
    compute_tflops: u32,
    model_weight_bytes: u64,
    kv_bytes_per_token: u64,
    vram_headroom_bytes: u64,
    min_context_tokens: u32 = 2048,
    max_model_context: u32 = 131072,
    supports_speculative: bool = true,
    unified_memory: bool = false,

    pub fn validate(self: HardwareProfile) Error!void {
        if (self.free_memory_bytes == 0 or self.bandwidth_gbps == 0 or self.compute_tflops == 0) {
            return error.InvalidHardwareProfile;
        }
        if (self.model_weight_bytes == 0 or self.kv_bytes_per_token == 0 or self.vram_headroom_bytes == 0) {
            return error.InvalidHardwareProfile;
        }
        if (self.min_context_tokens == 0 or self.max_model_context < self.min_context_tokens) {
            return error.InvalidHardwareProfile;
        }
        const fixed = std.math.add(u64, self.model_weight_bytes, self.vram_headroom_bytes) catch {
            return error.InsufficientMemory;
        };
        if (fixed >= self.free_memory_bytes) return error.InsufficientMemory;
    }

    pub fn hardwareDigest(self: HardwareProfile) u64 {
        var h: u64 = 0xcbf29ce484222325;
        h = fnvMixU64(h, @backingInt(self.backend));
        h = fnvMixU64(h, self.free_memory_bytes);
        h = fnvMixU64(h, self.bandwidth_gbps);
        h = fnvMixU64(h, self.compute_tflops);
        h = fnvMixU64(h, self.model_weight_bytes);
        h = fnvMixU64(h, self.kv_bytes_per_token);
        h = fnvMixU64(h, self.vram_headroom_bytes);
        h = fnvMixU64(h, self.min_context_tokens);
        h = fnvMixU64(h, self.max_model_context);
        h = fnvMixU64(h, @intFromBool(self.supports_speculative));
        h = fnvMixU64(h, @intFromBool(self.unified_memory));
        return h;
    }
};

// Strictly scheduling, chunking, concurrency, and cache knobs; zero sampling or precision drift.
pub const ServeKnobs = struct {
    prefill_chunk_tokens: u32,
    max_concurrent_streams: u32,
    kv_budget_tokens: u64,
    prompt_cache_bytes: u64,
    spec_draft_depth: u8,
    prefill_interleave_budget: u32,

    pub fn isValidChunk(tokens: u32) bool {
        return tokens >= min_chunk_tokens and
            tokens <= max_chunk_tokens and
            std.math.isPowerOfTwo(tokens);
    }

    pub fn scratchBytes(self: ServeKnobs) Error!u64 {
        const chunk_bytes = std.math.mul(u128, self.prefill_chunk_tokens, 65536) catch {
            return error.InvalidKnobs;
        };
        const stream_bytes = std.math.mul(u128, self.max_concurrent_streams, 4 * 1024 * 1024) catch {
            return error.InvalidKnobs;
        };
        const total = chunk_bytes + stream_bytes;
        if (total > std.math.maxInt(u64)) return error.InvalidKnobs;
        return @intCast(total);
    }

    pub fn footprintBytes(self: ServeKnobs, hw: HardwareProfile) Error!u64 {
        const kv_total: u128 = @as(u128, self.kv_budget_tokens) * @as(u128, hw.kv_bytes_per_token);
        if (kv_total > std.math.maxInt(u64)) return error.InsufficientMemory;
        const scratch: u128 = try self.scratchBytes();
        var total: u128 = std.math.add(u128, hw.model_weight_bytes, kv_total) catch {
            return error.InsufficientMemory;
        };
        total = std.math.add(u128, total, self.prompt_cache_bytes) catch {
            return error.InsufficientMemory;
        };
        total = std.math.add(u128, total, scratch) catch {
            return error.InsufficientMemory;
        };
        if (total > std.math.maxInt(u64)) return error.InsufficientMemory;
        return @intCast(total);
    }

    pub fn validateFor(self: ServeKnobs, hw: HardwareProfile) Error!void {
        try hw.validate();
        if (!isValidChunk(self.prefill_chunk_tokens)) return error.InvalidKnobs;
        if (self.max_concurrent_streams == 0 or self.max_concurrent_streams > max_streams_cap) {
            return error.InvalidKnobs;
        }
        if (self.kv_budget_tokens < hw.min_context_tokens) return error.InvalidKnobs;
        if (self.spec_draft_depth > max_spec_depth) return error.InvalidKnobs;
        if (!hw.supports_speculative and self.spec_draft_depth != 0) return error.InvalidKnobs;
        if (self.prefill_interleave_budget < 64 or self.prefill_interleave_budget > self.prefill_chunk_tokens) {
            return error.InvalidKnobs;
        }
        const foot = try self.footprintBytes(hw);
        const with_headroom = std.math.add(u64, foot, hw.vram_headroom_bytes) catch {
            return error.InsufficientMemory;
        };
        if (with_headroom > hw.free_memory_bytes) return error.InsufficientMemory;
    }
};

pub fn fnvMixU64(seed: u64, value: u64) u64 {
    var h = seed;
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, value, .little);
    for (buf) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

fn pickInitialChunk(hw: HardwareProfile, usable_bytes: u64) u32 {
    const ridge_milli: u64 = (@as(u64, hw.compute_tflops) * 1000) / @as(u64, hw.bandwidth_gbps);
    var chunk: u32 = if (ridge_milli >= 250 and hw.compute_tflops >= 250)
        2048
    else if (ridge_milli >= 120 and hw.compute_tflops >= 80)
        1024
    else if (hw.compute_tflops >= 35)
        512
    else
        256;
    if (hw.backend == .metal and hw.unified_memory and hw.bandwidth_gbps >= 700 and chunk < 1024) {
        chunk = 1024;
    }
    const scratch_cap: u64 = usable_bytes / 10;
    while (chunk > min_chunk_tokens and @as(u64, chunk) * 65536 > scratch_cap) {
        chunk >>= 1;
    }
    while (chunk > min_chunk_tokens and chunk > hw.min_context_tokens) {
        chunk >>= 1;
    }
    return chunk;
}

// Pure-integer Zero-Flag Auto-Config guaranteed never to exceed free memory minus headroom.
pub fn computeInitialKnobs(hw: HardwareProfile) Error!ServeKnobs {
    try hw.validate();
    const usable: u64 = hw.free_memory_bytes - hw.model_weight_bytes - hw.vram_headroom_bytes;
    var chunk = pickInitialChunk(hw, usable);
    const min_kv_u128: u128 = @as(u128, hw.min_context_tokens) * @as(u128, hw.kv_bytes_per_token);
    if (min_kv_u128 > usable) return error.InsufficientMemory;
    const min_kv_bytes: u64 = @intCast(min_kv_u128);

    const base_stream_scratch: u64 = 4 * 1024 * 1024;
    while (chunk > min_chunk_tokens) {
        const need = std.math.add(u64, min_kv_bytes, @as(u64, chunk) * 65536 + base_stream_scratch) catch {
            chunk >>= 1;
            continue;
        };
        if (need <= usable) break;
        chunk >>= 1;
    }
    const chunk_scratch: u64 = @as(u64, chunk) * 65536;
    const min_total = std.math.add(u64, min_kv_bytes, chunk_scratch + base_stream_scratch) catch {
        return error.InsufficientMemory;
    };
    if (min_total > usable) return error.InsufficientMemory;

    const surplus: u64 = usable - min_total;
    const cache_pct: u64 = if (hw.unified_memory) 15 else 20;
    var prompt_cache: u64 = @intCast((@as(u128, surplus) * cache_pct) / 100);
    prompt_cache = (prompt_cache / (1024 * 1024)) * (1024 * 1024);

    const bw_stream_cap: u32 = if (hw.bandwidth_gbps >= 1200)
        64
    else if (hw.bandwidth_gbps >= 500)
        32
    else if (hw.bandwidth_gbps >= 250)
        16
    else
        8;

    const after_cache_and_chunk: u64 = usable - prompt_cache - chunk_scratch;
    const max_tokens_cap: u64 = @as(u64, hw.max_model_context) * @as(u64, max_streams_cap);
    var streams: u32 = 1;
    var kv_tokens: u64 = hw.min_context_tokens;
    var try_streams: u32 = bw_stream_cap;
    while (try_streams >= 1) : (try_streams -= 1) {
        const s_scratch: u64 = @as(u64, try_streams) * base_stream_scratch;
        if (s_scratch >= after_cache_and_chunk) continue;
        const kv_room: u64 = after_cache_and_chunk - s_scratch;
        const toks: u64 = @min(kv_room / hw.kv_bytes_per_token, max_tokens_cap);
        const need_toks: u64 = @as(u64, try_streams) * @as(u64, hw.min_context_tokens);
        if (toks >= need_toks) {
            streams = try_streams;
            kv_tokens = toks;
            break;
        }
    }
    if (streams == 1) {
        const kv_room: u64 = after_cache_and_chunk - base_stream_scratch;
        kv_tokens = @min(kv_room / hw.kv_bytes_per_token, max_tokens_cap);
    }

    const spec_depth: u8 = if (!hw.supports_speculative)
        0
    else if (hw.bandwidth_gbps >= 800 and hw.compute_tflops >= 150)
        5
    else if (hw.bandwidth_gbps >= 300)
        4
    else
        3;

    const interleave: u32 = @min(chunk, @max(@as(u32, 128), chunk >> 1));
    const knobs = ServeKnobs{
        .prefill_chunk_tokens = chunk,
        .max_concurrent_streams = streams,
        .kv_budget_tokens = kv_tokens,
        .prompt_cache_bytes = prompt_cache,
        .spec_draft_depth = spec_depth,
        .prefill_interleave_budget = interleave,
    };
    try knobs.validateFor(hw);
    return knobs;
}

pub const persisted_magic: [8]u8 = "TFASTUN1".*;
pub const persisted_version: u32 = 1;
pub const persisted_wire_len: usize = 8 + 4 + 8 * 6 + 4 * 3 + 1 + 3;

pub const PersistedProfile = struct {
    magic: [8]u8 = persisted_magic,
    version: u32 = persisted_version,
    hardware_digest: u64,
    revision: u64,
    best_score: u64,
    knobs: ServeKnobs,
    checksum: u64,

    pub fn computeChecksum(self: PersistedProfile) u64 {
        var body: [68]u8 = undefined;
        writePersistedBody(self, &body);
        return fnvMixBytes(0xcbf29ce484222325, &body);
    }

    pub fn verifyIntegrity(self: PersistedProfile) Error!void {
        if (!std.mem.eql(u8, &self.magic, &persisted_magic)) return error.InvalidPersistedProfile;
        if (self.version != persisted_version) return error.VersionMismatch;
        if (self.checksum != self.computeChecksum()) return error.InvalidPersistedProfile;
    }
};

fn fnvMixBytes(seed: u64, bytes: []const u8) u64 {
    var h = seed;
    for (bytes) |b| {
        h ^= b;
        h *%= 0x100000001b3;
    }
    return h;
}

fn writePersistedBody(p: PersistedProfile, buf: *[68]u8) void {
    @memset(buf, 0);
    @memcpy(buf[0..8], &p.magic);
    std.mem.writeInt(u32, buf[8..12], p.version, .little);
    std.mem.writeInt(u64, buf[12..20], p.hardware_digest, .little);
    std.mem.writeInt(u64, buf[20..28], p.revision, .little);
    std.mem.writeInt(u64, buf[28..36], p.best_score, .little);
    std.mem.writeInt(u32, buf[36..40], p.knobs.prefill_chunk_tokens, .little);
    std.mem.writeInt(u32, buf[40..44], p.knobs.max_concurrent_streams, .little);
    std.mem.writeInt(u64, buf[44..52], p.knobs.kv_budget_tokens, .little);
    std.mem.writeInt(u64, buf[52..60], p.knobs.prompt_cache_bytes, .little);
    buf[60] = p.knobs.spec_draft_depth;
    std.mem.writeInt(u32, buf[64..68], p.knobs.prefill_interleave_budget, .little);
}

pub fn encodePersistedAlloc(gpa: std.mem.Allocator, p: PersistedProfile) ![]u8 {
    try p.verifyIntegrity();
    const buf = try gpa.alloc(u8, persisted_wire_len);
    writePersistedBody(p, buf[0..68]);
    std.mem.writeInt(u64, buf[68..76], p.checksum, .little);
    return buf;
}

pub fn decodePersisted(bytes: []const u8) Error!PersistedProfile {
    if (bytes.len != persisted_wire_len) return error.InvalidPersistedProfile;
    if (bytes[61] != 0 or bytes[62] != 0 or bytes[63] != 0) return error.InvalidPersistedProfile;
    const p = PersistedProfile{
        .magic = bytes[0..8].*,
        .version = std.mem.readInt(u32, bytes[8..12], .little),
        .hardware_digest = std.mem.readInt(u64, bytes[12..20], .little),
        .revision = std.mem.readInt(u64, bytes[20..28], .little),
        .best_score = std.mem.readInt(u64, bytes[28..36], .little),
        .knobs = .{
            .prefill_chunk_tokens = std.mem.readInt(u32, bytes[36..40], .little),
            .max_concurrent_streams = std.mem.readInt(u32, bytes[40..44], .little),
            .kv_budget_tokens = std.mem.readInt(u64, bytes[44..52], .little),
            .prompt_cache_bytes = std.mem.readInt(u64, bytes[52..60], .little),
            .spec_draft_depth = bytes[60],
            .prefill_interleave_budget = std.mem.readInt(u32, bytes[64..68], .little),
        },
        .checksum = std.mem.readInt(u64, bytes[68..76], .little),
    };
    try p.verifyIntegrity();
    return p;
}

pub fn rebalanceForMemory(hw: HardwareProfile, cand: *ServeKnobs) bool {
    hw.validate() catch return false;
    var next = cand.*;
    next.prefill_interleave_budget = @min(next.prefill_interleave_budget, next.prefill_chunk_tokens);
    next.prefill_interleave_budget = @max(next.prefill_interleave_budget, 64);
    const limit: u64 = hw.free_memory_bytes - hw.vram_headroom_bytes;
    var foot = next.footprintBytes(hw) catch return false;
    if (foot > limit) {
        const over: u64 = foot - limit;
        if (next.prompt_cache_bytes >= over) {
            next.prompt_cache_bytes -= over;
        } else {
            const rem: u64 = over - next.prompt_cache_bytes;
            next.prompt_cache_bytes = 0;
            const drop_u128 = std.math.divCeil(u128, rem, hw.kv_bytes_per_token) catch return false;
            const drop_toks: u64 = @intCast(drop_u128);
            const min_toks: u64 = @as(u64, next.max_concurrent_streams) * @as(u64, hw.min_context_tokens);
            if (next.kv_budget_tokens < min_toks or next.kv_budget_tokens - min_toks < drop_toks) {
                return false;
            }
            next.kv_budget_tokens -= drop_toks;
        }
        foot = next.footprintBytes(hw) catch return false;
    }
    if (foot > limit) return false;
    next.validateFor(hw) catch return false;
    cand.* = next;
    return true;
}
