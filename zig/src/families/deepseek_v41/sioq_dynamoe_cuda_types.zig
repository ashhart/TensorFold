//! Low-level constants, slot layouts, and header validators for CUDA SiOQ-DynaMoE.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const core = @import("core");
const sioq = core.sioq_v098_types;
const sioq_hi = core.sioq_v098_hi;
const lru = core.sioq_dynamoe_lru;
const dk = @import("dsv41_kernels");
const HotExpertPtrs = dk.release.sioq.HotExpertPtrs;

pub const c_io = struct {
    extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
    extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
    extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    extern "c" fn close(fd: c_int) c_int;
    extern "c" fn usleep(usec: u32) c_int;
};

pub const linux_fadv = if (builtin.os.tag == .linux) struct {
    extern "c" fn posix_fadvise(fd: c_int, offset: i64, len: i64, advice: c_int) c_int;
    pub const DONTNEED: c_int = 4;
    pub fn drop(fd: c_int, off: u64, len: u64) void {
        if (fd < 0 or len == 0) return;
        _ = posix_fadvise(fd, @intCast(off), @intCast(len), DONTNEED);
    }
} else struct {
    pub fn drop(_: c_int, _: u64, _: u64) void {}
};

pub const O_RDONLY: c_int = 0;
pub const SEEK_END: c_int = 2;
pub const SIOQ_ROT_NONE: u32 = 0;
pub const STREAM_CHUNK: usize = 64 * 1024 * 1024;
pub const HOST_ALLOC_PORTABLE: c_uint = 1;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 2;

pub const MAX_LAYERS: usize = 64;
pub const STAGING_SLOTS: u32 = 64;
pub const MAX_WORKERS: usize = 2;
pub const MIN_LAYER_FLOOR: u32 = 4;
pub const GRACE_STEPS: u64 = 48;
pub const Q_CAP: usize = 256;
pub const Q_MASK: usize = Q_CAP - 1;
pub const INVALID_SLOT: u32 = 0xFFFFFFFF;

// Exact lossless DeepSeek-V4.1-Flash MXFP4 expert record layout (H=5120, I=2304):
pub const OFF_W1P: usize = 0;
pub const OFF_W1S: usize = 5_898_240;
pub const OFF_W3P: usize = 6_266_880;
pub const OFF_W3S: usize = 12_165_120;
pub const OFF_W2P: usize = 12_533_760;
pub const OFF_W2S: usize = 18_432_000;
pub const OFF_W2S_REL: usize = OFF_W2S - OFF_W2P; // 5,898,240 B
pub const SLOT_BYTES: usize = 18_808_832;

pub const Mode = enum {
    off, // Pure cold CPT-I8 (0 hot slots)
    static, // Pre-warmed fixed MXFP4 hot pool (no live swaps)
    pinned, // 100% global top-K pinned at boot (Class A T=0 deterministic, 0 runtime swaps)
    adaptive, // Partitioned 70/30 pinned core + live async pread/H2D adaptive ring
};

pub const CommitMode = enum {
    async,
    prefill_sync,
};

pub const LayerCold = struct {
    buf: cuda.DeviceBuffer,
    w1_data: u64,
    w1_scale: u64,
    w3_data: u64,
    w3_scale: u64,
    w2_data: u64,
    w2_scale: u64,
    meta_w1: u64 = 0,
    meta_w3: u64 = 0,
    meta_w2: u64 = 0,
    per_expert_data_w1: u64,
    per_expert_data_w3: u64,
    per_expert_data_w2: u64,
    per_expert_scale_w1: u32,
    per_expert_scale_w3: u32,
    per_expert_scale_w2: u32,
    rate_q4_w1: u32,
    rate_q4_w3: u32,
    rate_q4_w2: u32,
    min_rate_q4_w1: u32 = 0,
    min_rate_q4_w3: u32 = 0,
    min_rate_q4_w2: u32 = 0,
    sum_rate_q4_w1: u64 = 0,
    sum_rate_q4_w3: u64 = 0,
    sum_rate_q4_w2: u64 = 0,
    state_bits_w1: u32,
    state_bits_w3: u32,
    state_bits_w2: u32,
    cb_w1: u32,
    cb_w3: u32,
    cb_w2: u32,
    scale_mode_w1: u32,
    scale_mode_w3: u32,
    scale_mode_w2: u32,
};

pub const DescEntry = struct {
    shard_idx: u32,
    is_mixed: bool = false,
    data_off: u64,
    data_bytes: u64 = 0,
    scale_off: u64,
    scale_bytes: u64 = 0,
    per_expert_data: u64,
    per_expert_scale: u64,
    rate_q4: u16,
    state_bits: u16,
    codebook: u32,
    scale_mode: u32,
    rows: u32 = 0,
    cols: u32 = 0,
    mixed_entries: ?[]sioq.ExpertTierEntry = null,
};

pub const HiLayerFile = struct {
    fd: c_int = -1,
    payload_offset: u64 = 0,
    expert_stride: u64 = SLOT_BYTES,
    num_experts: u32 = 0,
};

pub const PoolSlot = struct {
    in_use: bool = false,
    pinned: bool = false,
    kind: lru.SlotKind = .triple,
    layer: u16 = 0,
    local_slot: u16 = 0,
    last_touch_step: u64 = 0,
    last_touch_ns: u64 = 0,
    pin_until_step: u64 = 0,
};

pub const StagingEntry = struct {
    slot: u32,
    wait_ev: ?cuda.abi.Event = null,
};

pub const SwapJob = struct {
    layer: u16,
    local_slot: u16,
    staging_slot: u32,
    victim_slot: u32,
    kind: lru.SlotKind = .triple,
    wait_ev: ?cuda.abi.Event = null,
    ok: bool = false,
};

pub const SpinLock = struct {
    state: std.atomic.Value(u32) = .init(0),
    pub fn lock(s: *SpinLock) void {
        while (s.state.swap(1, .acquire) != 0) std.atomic.spinLoopHint();
    }
    pub fn unlock(s: *SpinLock) void {
        s.state.store(0, .release);
    }
};

pub fn computeHeaderCrc(h: *const sioq.FileHeader) u32 {
    var copy = h.*;
    copy.header_crc32 = 0;
    return sioq.crc32c(std.mem.asBytes(&copy), 0);
}

pub fn preadExact(fd: c_int, dst: []u8, offset: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const n = c_io.pread(fd, dst.ptr + done, dst.len - done, @intCast(offset + done));
        if (n <= 0) return error.ShortRead;
        done += @intCast(n);
    }
}

pub fn validateHiHeaderFd(fd: c_int, expected_weights_sha: [32]u8, expected_source_sha: [32]u8) !sioq_hi.HiCompanionHeader {
    var hdr_buf: [256]u8 = undefined;
    try preadExact(fd, &hdr_buf, 0);
    const fsize_raw = c_io.lseek(fd, 0, SEEK_END);
    if (fsize_raw < 256) return error.BadHotCompanion;
    const fsize: u64 = @intCast(fsize_raw);

    var hdr: sioq_hi.HiCompanionHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_buf);
    if (hdr.magic != sioq_hi.HI_COMPANION_MAGIC) return error.BadMagic;
    if (hdr.version_major != sioq_hi.HI_HEADER_VERSION or hdr.header_bytes != @sizeOf(sioq_hi.HiCompanionHeader)) return error.Unsupported;
    if ((hdr.flags & sioq_hi.HI_FLAG_SEALED) == 0) return error.BadHotCompanion;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    if (hdr.file_bytes != fsize) return error.BadHotCompanion;
    if (hdr.payload_align_bytes < sioq_hi.HI_ALIGN_UNIVERSAL or (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1)) != 0) return error.BadHotCompanion;
    if (hdr.companion_kind > @backingInt(sioq_hi.HiCompanionKind.rm13_halfbit)) return error.Unsupported;
    if ((hdr.flags & sioq_hi.HI_FLAG_SHARED_SOURCE) != 0) {
        if (hdr.companion_kind != @backingInt(sioq_hi.HiCompanionKind.full_replace)) return error.Unsupported;
        var sacc: u8 = 0;
        for (expected_source_sha) |b| sacc |= b;
        if (sacc == 0 or !std.mem.eql(u8, &hdr.target_weights_sha256, &expected_source_sha)) return error.KeyMismatch;
    } else {
        if (!std.mem.eql(u8, &hdr.target_weights_sha256, &expected_weights_sha)) return error.KeyMismatch;
    }
    if (hdr.expert_stride == 0 or (hdr.expert_stride & (@as(u64, hdr.payload_align_bytes) - 1)) != 0) return error.BadHotCompanion;
    if (hdr.payload_offset < @sizeOf(sioq_hi.HiCompanionHeader) or (hdr.payload_offset & (@as(u64, hdr.payload_align_bytes) - 1)) != 0 or hdr.payload_offset > hdr.file_bytes) return error.BadHotCompanion;
    const total_records: u64 = @as(u64, hdr.num_moe_layers) * @as(u64, hdr.num_experts);
    if (total_records == 0 or total_records > (hdr.file_bytes - hdr.payload_offset) / hdr.expert_stride) return error.BadHotCompanion;
    return hdr;
}

pub fn validateSensHeader(buf: *const [64]u8) !sioq.ExpertSensHeader {
    var hdr: sioq.ExpertSensHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), buf);
    if (hdr.magic != sioq.SENS_MAGIC or hdr.version != sioq.SENS_HEADER_VERSION) return error.BadMagic;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    return hdr;
}

/// True when `dir` holds a SiOQ v0.9.3 `moe_pop25-*.sioq` cold routed-expert pack.
pub fn hasPop25Pack(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    for ([_][]const u8{ "moe_pop25-00000.sioq", "moe_pop25.sioq" }) |name| {
        const p = std.fs.path.join(a, &.{ dir, name }) catch continue;
        defer a.free(p);
        _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch continue;
        return true;
    }
    return false;
}

/// True when `dir` holds a SiOQ v0.9.3 `moe_mtp*.sioq` compressed DSpark MTP routed-expert pack (`mtp.0..2`).
pub fn hasMtpPack(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    for ([_][]const u8{ "moe_mtp-00000.sioq", "moe_mtp.sioq" }) |name| {
        const p = std.fs.path.join(a, &.{ dir, name }) catch continue;
        defer a.free(p);
        _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch continue;
        return true;
    }
    return false;
}

pub fn parseMtpLayerAndProj(name: []const u8) ?struct { layer: u32, proj: u8 } {
    const needle = "mtp.";
    const pos = std.mem.indexOf(u8, name, needle) orelse return null;
    const rest = name[pos + needle.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];
    if (std.mem.eql(u8, tail, "ffn.experts.w1")) return .{ .layer = layer, .proj = 0 };
    if (std.mem.eql(u8, tail, "ffn.experts.w3")) return .{ .layer = layer, .proj = 1 };
    if (std.mem.eql(u8, tail, "ffn.experts.w2")) return .{ .layer = layer, .proj = 2 };
    return null;
}

pub fn parseLayerAndProj(name: []const u8) ?struct { layer: u32, proj: u8 } {
    const needle = "layers.";
    const pos = std.mem.indexOf(u8, name, needle) orelse return null;
    const rest = name[pos + needle.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];
    if (std.mem.eql(u8, tail, "ffn.experts.w1")) return .{ .layer = layer, .proj = 0 };
    if (std.mem.eql(u8, tail, "ffn.experts.w3")) return .{ .layer = layer, .proj = 1 };
    if (std.mem.eql(u8, tail, "ffn.experts.w2")) return .{ .layer = layer, .proj = 2 };
    return null;
}

pub fn slotPtrsFor(pool_gpu_addr: u64, layout: lru.SlabLayout, slot: u32, kind: lru.SlotKind) HotExpertPtrs {
    const base = pool_gpu_addr + @as(u64, layout.slotByteOffset(slot));
    if (kind == .down) {
        return .{
            .w1p = 0,
            .w1s = 0,
            .w3p = 0,
            .w3s = 0,
            .w2p = base,
            .w2s = base + OFF_W2S_REL,
        };
    }
    return .{
        .w1p = base + OFF_W1P,
        .w1s = base + OFF_W1S,
        .w3p = base + OFF_W3P,
        .w3s = base + OFF_W3S,
        .w2p = base + OFF_W2P,
        .w2s = base + OFF_W2S,
    };
}
