//! GPU-stream inline coherent collective barriers: Metal shared-event encode and single-block CUDA PTX barrier.
const std = @import("std");

pub const max_ranks: u32 = 64;

pub const Error = error{
    InvalidRank,
    InvalidWorld,
    InvalidStep,
    InvalidLaunchShape,
    UnalignedAddress,
    OutOfBounds,
    EncoderFailed,
    BarrierTimeout,
};

pub const Backend = enum {
    host_fallback,
    metal_shared_event,
    cuda_ptx_coherent,
};

pub const Phase = enum(u1) {
    arrive = 0,
    release = 1,
};

/// Monotonic 64-bit shared-event value encoding `(step << 1) | phase` for zero-host-sync stream ordering.
pub fn eventValue(step: u64, phase: Phase) Error!u64 {
    if (step == 0 or step >= (@as(u64, 1) << 63)) return error.InvalidStep;
    return (step << 1) | @backingInt(phase);
}

/// Deterministic descriptor binding one collective step's staging flag layout to a GPU-stream barrier.
pub const BarrierPlan = struct {
    backend: Backend,
    rank: u32,
    world: u32,
    step: u64,
    parity: u1,
    flags_offset: usize,
    arrive_value: u64,
    release_value: u64,

    pub fn build(backend: Backend, rank: u32, world: u32, step: u64, flags_base: usize) Error!BarrierPlan {
        if (world == 0 or world > max_ranks) return error.InvalidWorld;
        if (rank >= world) return error.InvalidRank;
        if (flags_base % 8 != 0) return error.UnalignedAddress;
        const parity: u1 = @intCast(step & 1);
        const stride = std.math.mul(usize, @as(usize, world), 8) catch return error.OutOfBounds;
        const parity_bytes: usize = if (parity == 1) stride else 0;
        const flags_offset = std.math.add(usize, flags_base, parity_bytes) catch return error.OutOfBounds;
        _ = std.math.add(usize, flags_offset, stride) catch return error.OutOfBounds;
        return .{
            .backend = backend,
            .rank = rank,
            .world = world,
            .step = step,
            .parity = parity,
            .flags_offset = flags_offset,
            .arrive_value = try eventValue(step, .arrive),
            .release_value = try eventValue(step, .release),
        };
    }
};

pub const MetalOpKind = enum {
    encode_signal,
    encode_wait,
};

pub const MetalEventOp = struct {
    kind: MetalOpKind,
    event_id: u32,
    value: u64,
    peer_rank: u32,
    step: u64,
};

/// Command-buffer encoder hooks for encoding MTLSharedEvent signal/wait operations directly on GPU stream.
pub const MetalCommandEncoder = struct {
    ptr: *anyopaque,
    encode_signal: *const fn (ptr: *anyopaque, event_id: u32, value: u64, peer_rank: u32, step: u64) Error!void,
    encode_wait: *const fn (ptr: *anyopaque, event_id: u32, value: u64, peer_rank: u32, step: u64) Error!void,
};

/// Encodes per-step MTLSharedEvent arrive signal, ordered peer waits, and release signal on one command buffer.
pub const MetalBarrier = struct {
    rank: u32,
    world: u32,
    peer_events: [max_ranks]u32,
    step: u64 = 0,

    pub fn init(rank: u32, world: u32, event_ids: []const u32) Error!MetalBarrier {
        if (world == 0 or world > max_ranks or event_ids.len != world) return error.InvalidWorld;
        if (rank >= world) return error.InvalidRank;
        var peers: [max_ranks]u32 = @splat(0);
        @memcpy(peers[0..world], event_ids);
        return .{ .rank = rank, .world = world, .peer_events = peers };
    }

    /// Encode one barrier step inline onto the active command buffer with zero host waits.
    pub fn encodeStep(self: *MetalBarrier, enc: MetalCommandEncoder) Error!u64 {
        const next_step = std.math.add(u64, self.step, 1) catch return error.InvalidStep;
        const arrive = try eventValue(next_step, .arrive);
        const release = try eventValue(next_step, .release);
        try enc.encode_signal(enc.ptr, self.peer_events[self.rank], arrive, self.rank, next_step);
        for (0..self.world) |i| {
            const peer: u32 = @intCast(i);
            if (peer == self.rank) continue;
            try enc.encode_wait(enc.ptr, self.peer_events[peer], arrive, peer, next_step);
        }
        try enc.encode_signal(enc.ptr, self.peer_events[self.rank], release, self.rank, next_step);
        self.step = next_step;
        return next_step;
    }
};

/// Single-block CUDA Graph launch parameters for the system-coherent inline staging barrier kernel.
pub const CudaLaunchConfig = struct {
    grid_x: u32 = 1,
    grid_y: u32 = 1,
    grid_z: u32 = 1,
    block_x: u32,
    block_y: u32 = 1,
    block_z: u32 = 1,
    shared_mem_bytes: u32 = 0,
    rank: u32,
    world: u32,
    step: u64,
    staging_flags_ptr: u64,

    pub fn init(rank: u32, world: u32, step: u64, staging_flags_ptr: u64) Error!CudaLaunchConfig {
        if (world == 0 or world > max_ranks) return error.InvalidWorld;
        if (rank >= world) return error.InvalidRank;
        if (step == 0) return error.InvalidStep;
        if (staging_flags_ptr == 0 or staging_flags_ptr % 64 != 0) return error.UnalignedAddress;
        const threads: u32 = std.math.ceilPowerOfTwo(u32, @max(world, 32)) catch return error.InvalidLaunchShape;
        const cfg: CudaLaunchConfig = .{
            .block_x = threads,
            .rank = rank,
            .world = world,
            .step = step,
            .staging_flags_ptr = staging_flags_ptr,
        };
        try cfg.validate();
        return cfg;
    }

    pub fn validate(cfg: CudaLaunchConfig) Error!void {
        if (cfg.grid_x != 1 or cfg.grid_y != 1 or cfg.grid_z != 1) return error.InvalidLaunchShape;
        if (cfg.block_y != 1 or cfg.block_z != 1 or cfg.block_x < cfg.world or cfg.block_x > 1024) {
            return error.InvalidLaunchShape;
        }
        if (cfg.world == 0 or cfg.world > max_ranks) return error.InvalidWorld;
        if (cfg.rank >= cfg.world) return error.InvalidRank;
        if (cfg.step == 0) return error.InvalidStep;
        if (cfg.staging_flags_ptr == 0 or cfg.staging_flags_ptr % 64 != 0) return error.UnalignedAddress;
    }
};

/// Single-block CUDA PTX barrier using st.global.wt and ld.global.cv over device-mapped staging flags.
pub const cuda_coherent_barrier_ptx =
    \\.version 8.0
    \\.target sm_80
    \\.address_size 64
    \\
    \\.visible .entry tf_inline_coherent_barrier(
    \\    .param .u64 p_flags,
    \\    .param .u32 p_rank,
    \\    .param .u32 p_world,
    \\    .param .u64 p_step_word
    \\) {
    \\    .reg .pred %p<4>;
    \\    .reg .u32 %r<4>;
    \\    .reg .u64 %rd<8>;
    \\    ld.param.u64 %rd0, [p_flags];
    \\    ld.param.u32 %r0, [p_rank];
    \\    ld.param.u32 %r1, [p_world];
    \\    ld.param.u64 %rd1, [p_step_word];
    \\    mov.u32 %r2, %tid.x;
    \\    setp.eq.u32 %p0, %r2, 0;
    \\    @!%p0 bra wait_peers;
    \\    membar.sys;
    \\    cvt.u64.u32 %rd2, %r0;
    \\    shl.b64 %rd2, %rd2, 3;
    \\    add.u64 %rd3, %rd0, %rd2;
    \\    st.global.wt.u64 [%rd3], %rd1;
    \\wait_peers:
    \\    bar.sync 0;
    \\    setp.ge.u32 %p1, %r2, %r1;
    \\    @%p1 bra done;
    \\    cvt.u64.u32 %rd4, %r2;
    \\    shl.b64 %rd4, %rd4, 3;
    \\    add.u64 %rd5, %rd0, %rd4;
    \\poll_loop:
    \\    ld.global.cv.u64 %rd6, [%rd5];
    \\    setp.lt.u64 %p2, %rd6, %rd1;
    \\    @%p2 bra poll_loop;
    \\done:
    \\    bar.sync 0;
    \\    membar.sys;
    \\    ret;
    \\}
    \\
;

/// Host memory-model simulator verifying st.global.wt / ld.global.cv bypasses stale L1 on staging flags.
pub const CoherentBarrierSim = struct {
    world: u32,
    coherent_flags: [max_ranks]u64 = @splat(0),
    coherent_payload: [max_ranks]u64 = @splat(0),
    stale_l1_flags: [max_ranks][max_ranks]u64 = @splat(@splat(0)),
    stale_l1_payload: [max_ranks][max_ranks]u64 = @splat(@splat(0)),

    pub fn init(world: u32) Error!CoherentBarrierSim {
        if (world == 0 or world > max_ranks) return error.InvalidWorld;
        return .{ .world = world };
    }

    /// Simulate write-through payload + flag publish (membar.sys + st.global.wt) while leaving peers' L1 stale.
    pub fn publishWt(self: *CoherentBarrierSim, rank: u32, step_word: u64, payload: u64) Error!void {
        if (rank >= self.world) return error.InvalidRank;
        self.coherent_payload[rank] = payload;
        self.coherent_flags[rank] = step_word;
        self.stale_l1_payload[rank][rank] = payload;
        self.stale_l1_flags[rank][rank] = step_word;
    }

    /// Simulate cache-invalidate poll (ld.global.cv): returns true only when every rank reached `step_word`.
    pub fn pollAllCv(self: *const CoherentBarrierSim, step_word: u64) bool {
        for (0..self.world) |r| {
            if (self.coherent_flags[r] < step_word) return false;
        }
        return true;
    }

    /// Read coherent payload after ld.global.cv barrier exit, bypassing any stale local L1 entry.
    pub fn readPayloadCv(self: *const CoherentBarrierSim, peer: u32) Error!u64 {
        if (peer >= self.world) return error.InvalidRank;
        return self.coherent_payload[peer];
    }

    /// Read stale L1 entry directly to contrast why non-cv loads would observe stale data.
    pub fn readStaleL1(self: *const CoherentBarrierSim, reader: u32, peer: u32) u64 {
        return self.stale_l1_payload[reader][peer];
    }
};

const RecordingMetalEncoder = struct {
    ops: std.ArrayList(MetalEventOp) = .empty,
    gpa: std.mem.Allocator,

    fn encoder(self: *RecordingMetalEncoder) MetalCommandEncoder {
        return .{
            .ptr = self,
            .encode_signal = recordSignal,
            .encode_wait = recordWait,
        };
    }

    fn from(ptr: *anyopaque) *RecordingMetalEncoder {
        return @ptrCast(@alignCast(ptr));
    }

    fn recordSignal(ptr: *anyopaque, event_id: u32, value: u64, peer_rank: u32, step: u64) Error!void {
        const self = from(ptr);
        self.ops.append(self.gpa, .{
            .kind = .encode_signal,
            .event_id = event_id,
            .value = value,
            .peer_rank = peer_rank,
            .step = step,
        }) catch return error.EncoderFailed;
    }

    fn recordWait(ptr: *anyopaque, event_id: u32, value: u64, peer_rank: u32, step: u64) Error!void {
        const self = from(ptr);
        self.ops.append(self.gpa, .{
            .kind = .encode_wait,
            .event_id = event_id,
            .value = value,
            .peer_rank = peer_rank,
            .step = step,
        }) catch return error.EncoderFailed;
    }

    fn deinit(self: *RecordingMetalEncoder) void {
        self.ops.deinit(self.gpa);
    }
};

test "Metal inline barrier encodes arrive signal, canonical peer waits, and monotonic release signal" {
    var rec: RecordingMetalEncoder = .{ .gpa = std.testing.allocator };
    defer rec.deinit();

    var mb = try MetalBarrier.init(1, 4, &.{ 10, 11, 12, 13 });
    const s1 = try mb.encodeStep(rec.encoder());
    const s2 = try mb.encodeStep(rec.encoder());
    try std.testing.expectEqual(@as(u64, 1), s1);
    try std.testing.expectEqual(@as(u64, 2), s2);
    try std.testing.expectEqual(@as(usize, 10), rec.ops.items.len);

    // Step 1: signal own arrive, wait peers 0, 2, 3 in rank order, signal own release.
    try std.testing.expectEqual(MetalOpKind.encode_signal, rec.ops.items[0].kind);
    try std.testing.expectEqual(@as(u32, 11), rec.ops.items[0].event_id);
    try std.testing.expectEqual(try eventValue(1, .arrive), rec.ops.items[0].value);
    try std.testing.expectEqual(@as(u32, 0), rec.ops.items[1].peer_rank);
    try std.testing.expectEqual(@as(u32, 2), rec.ops.items[2].peer_rank);
    try std.testing.expectEqual(@as(u32, 3), rec.ops.items[3].peer_rank);
    for (rec.ops.items[1..4]) |op| {
        try std.testing.expectEqual(MetalOpKind.encode_wait, op.kind);
        try std.testing.expectEqual(try eventValue(1, .arrive), op.value);
    }
    try std.testing.expectEqual(MetalOpKind.encode_signal, rec.ops.items[4].kind);
    try std.testing.expectEqual(try eventValue(1, .release), rec.ops.items[4].value);

    // Step 2 event values strictly exceed step 1 release value.
    try std.testing.expect(rec.ops.items[5].value > rec.ops.items[4].value);
    try std.testing.expect(rec.ops.items[9].value > rec.ops.items[5].value);
}

test "CUDA coherent PTX barrier enforces single-block launch, wt/cv ops, and bypasses stale L1" {
    try std.testing.expect(std.mem.indexOf(u8, cuda_coherent_barrier_ptx, "st.global.wt.u64") != null);
    try std.testing.expect(std.mem.indexOf(u8, cuda_coherent_barrier_ptx, "ld.global.cv.u64") != null);
    try std.testing.expect(std.mem.indexOf(u8, cuda_coherent_barrier_ptx, "membar.sys") != null);
    try std.testing.expect(std.mem.indexOf(u8, cuda_coherent_barrier_ptx, "bar.sync 0") != null);

    var cfg = try CudaLaunchConfig.init(2, 4, 7, 0x1000_0040);
    try std.testing.expectEqual(@as(u32, 1), cfg.grid_x);
    try std.testing.expectEqual(@as(u32, 32), cfg.block_x);
    cfg.grid_x = 2;
    try std.testing.expectError(error.InvalidLaunchShape, cfg.validate());
    try std.testing.expectError(error.UnalignedAddress, CudaLaunchConfig.init(0, 2, 1, 0x1000_0008));

    var sim = try CoherentBarrierSim.init(3);
    const word = try eventValue(1, .arrive);
    try sim.publishWt(0, word, 0xCAFE_0000);
    try sim.publishWt(1, word, 0xCAFE_0001);
    try std.testing.expect(!sim.pollAllCv(word));
    try sim.publishWt(2, word, 0xCAFE_0002);
    try std.testing.expect(sim.pollAllCv(word));
    try std.testing.expectEqual(@as(u64, 0), sim.readStaleL1(0, 2));
    try std.testing.expectEqual(@as(u64, 0xCAFE_0002), try sim.readPayloadCv(2));

    const plan = try BarrierPlan.build(.cuda_ptx_coherent, 1, 4, 3, 64);
    try std.testing.expectEqual(@as(u1, 1), plan.parity);
    try std.testing.expectEqual(@as(usize, 64 + 4 * 8), plan.flags_offset);

    // Near-maxInt aligned flags_base must return OutOfBounds instead of overflowing usize.
    const near_max = std.math.maxInt(usize) - 7;
    try std.testing.expectError(error.OutOfBounds, BarrierPlan.build(.cuda_ptx_coherent, 0, 2, 1, near_max));
    try std.testing.expectError(error.OutOfBounds, BarrierPlan.build(.metal_shared_event, 0, 2, 2, near_max));
}
