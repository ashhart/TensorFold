//! Background F_NOCACHE pread worker and resource residency for Metal SiOQ-DynaMoE.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ks = @import("kernel_sources");
const env = @import("sys").environment;
const sioq = core.sioq_v098_types;
const sioq_hi = core.sioq_v098_hi;
const proto = core.sioq_dynamoe_proto;
const lru = core.sioq_dynamoe_lru;
const host = @import("dsv41");
const sioq_math = host.sioq_v098_math;
const experts_mod = @import("experts.zig");
const weights_mod = @import("weights.zig");
const e8m0_lut = @import("e8m0_lut.zig");
const Config = host.config.Config;
const ExpertPtrs = experts_mod.ExpertPtrs;

const main_mod = @import("sioq_dynamoe.zig");
const DynaMoE = main_mod.DynaMoE;
const meta = @import("sioq_dynamoe_meta.zig");
const cfg = @import("sioq_dynamoe_cfg.zig");
const posix_c = meta.posix_c;
const O_RDONLY = meta.O_RDONLY;
const O_WRONLY_CREAT_TRUNC = meta.O_WRONLY_CREAT_TRUNC;
const F_NOCACHE = meta.F_NOCACHE;
const SEEK_END = meta.SEEK_END;
const SIOQ_ROT_NONE = meta.SIOQ_ROT_NONE;
const SIOQ_ROT_H128 = meta.SIOQ_ROT_H128;
const MAX_LAYERS = meta.MAX_LAYERS;
const MAX_EXPERTS = meta.MAX_EXPERTS;
const STAGING_SLOTS = meta.STAGING_SLOTS;
const MIN_LAYER_FLOOR = meta.MIN_LAYER_FLOOR;
const GRACE_STEPS = meta.GRACE_STEPS;
const Q_CAP = meta.Q_CAP;
const Q_MASK = meta.Q_MASK;
const OFF_W1P = meta.OFF_W1P;
const OFF_W1S = meta.OFF_W1S;
const OFF_W3P = meta.OFF_W3P;
const OFF_W3S = meta.OFF_W3S;
const OFF_W2P = meta.OFF_W2P;
const OFF_W2S = meta.OFF_W2S;
const OFF_W2S_REL = meta.OFF_W2S_REL;
const SLOT_BYTES = meta.SLOT_BYTES;
const Mode = meta.Mode;
const CommitMode = meta.CommitMode;
const MixedExpertMeta = meta.MixedExpertMeta;
const TensorView = meta.TensorView;
const LayerViews = meta.LayerViews;
const FwhtArgs = meta.FwhtArgs;
const UpArgs = meta.UpArgs;
const DownArgs = meta.DownArgs;
const TallyArgs = meta.TallyArgs;
const CombInvFwhtArgs = meta.CombInvFwhtArgs;
const InvFwhtYrArgs = meta.InvFwhtYrArgs;
const SpinLock = meta.SpinLock;
const ColdShard = meta.ColdShard;
const HiLayerFile = meta.HiLayerFile;
const PoolSlot = meta.PoolSlot;
const SwapJob = meta.SwapJob;
const INVALID_SLOT = meta.INVALID_SLOT;

pub fn setEngramBusy(dm: *DynaMoE, busy: bool) void {
    dm.engram_busy.store(busy, .release);
}

pub fn workerMain(dm: *DynaMoE) void {
    // IOPOL_TYPE_DISK=0, IOPOL_SCOPE_THREAD=1, IOPOL_UTILITY=4: yield NVMe queue immediately to Engram reads.
    _ = posix_c.setiopolicy_np(0, 1, 4);
    const pool_ptr = dm.hot_pool.?.contents();
    const lut_scratch: ?[]u8 = if (dm.use_e8m0_lut) (dm.a.alloc(u8, e8m0_lut.SLAB_SCALE_RAW_BYTES) catch null) else null;
    defer if (lut_scratch) |s| dm.a.free(s);
    const chunk_bytes: usize = 256 * 1024;
    while (!dm.stop_flag.load(.acquire)) {
        if (dm.engram_busy.load(.acquire)) {
            _ = posix_c.usleep(100);
            continue;
        }
        var job: SwapJob = undefined;
        var got = false;
        dm.q_lock.lock();
        if (dm.req_head != dm.req_tail) {
            job = dm.req_q[dm.req_head & Q_MASK];
            dm.req_head += 1;
            got = true;
        }
        dm.q_lock.unlock();

        if (!got) {
            _ = posix_c.usleep(250);
            continue;
        }

        const hf = dm.hi_files[job.layer];
        var ok = true;
        if (dm.use_e8m0_lut) {
            if (lut_scratch) |sc| {
                if (dm.loadSlotLut(hf, job.expert, job.staging_slot, job.kind, sc, true)) |ptrs| {
                    job.ptrs = ptrs;
                    job.has_ptrs = true;
                } else {
                    ok = false;
                }
            } else {
                ok = false;
            }
        } else {
            const is_down = (job.kind == .down);
            const copy_bytes: usize = if (is_down) lru.SLAB_BYTES else SLOT_BYTES;
            const dst = pool_ptr + dm.slab_layout.slotByteOffset(job.staging_slot);
            const foff: i64 = @intCast(hf.payload_offset + @as(u64, job.expert) * hf.expert_stride +
                (if (is_down) @as(u64, OFF_W2P) else 0));
            var off: usize = 0;
            while (off < copy_bytes) {
                while (dm.engram_busy.load(.acquire) and !dm.stop_flag.load(.acquire)) {
                    _ = posix_c.usleep(100);
                }
                if (dm.stop_flag.load(.acquire)) {
                    ok = false;
                    break;
                }
                const want = @min(chunk_bytes, copy_bytes - off);
                const nr = posix_c.pread(hf.fd, dst + off, want, foff + @as(i64, @intCast(off)));
                if (nr != @as(isize, @intCast(want))) {
                    ok = false;
                    break;
                }
                off += want;
            }
        }
        job.ok = ok;

        dm.q_lock.lock();
        dm.done_q[dm.done_tail & Q_MASK] = job;
        dm.done_tail += 1;
        dm.q_lock.unlock();
    }
}

/// Append all zero-copy cold shards + fixed hot pool + sign/LUT/scratch/tally buffers for ResidencySet pinning.
pub fn collectBuffers(dm: *const DynaMoE, a: std.mem.Allocator, out: *std.ArrayList(mtl.Buffer)) !void {
    for (dm.cold_shards) |s| try out.append(a, s.buf);
    try out.append(a, dm.signs_buf);
    try out.append(a, dm.cpt_lut12);
    try out.append(a, dm.cpt_lut12_fp8);
    try out.append(a, dm.cpt_lut12_i8);
    try out.append(a, dm.x_rot);
    try out.append(a, dm.act_rot);
    try out.append(a, dm.cpt_tiles);
    try out.append(a, dm.iota_buf);
    try out.append(a, dm.tally_buf);
    if (dm.hot_pool) |hp| try out.append(a, hp);
    for (dm.overflow_scale_bufs.items) |ob| try out.append(a, ob);
}

/// Ensure cold scratch buffers hold at least `rows` tokens. Pre-sized at init to max prompt chunk rows (4096..16384);
pub fn ensureScratch(dm: *DynaMoE, rows: u32) !void {
    if (rows <= dm.scratch_max_rows) return;
    const aligned = std.mem.alignForward(u32, rows, 256);
    const cap = @max(aligned, dm.scratch_max_rows *| 2);
    try dm.retired_scratch.ensureUnusedCapacity(dm.a, 4);
    const new_x = try dm.device.buffer(@as(usize, cap) * dm.hidden * 2, mtl.ResourceOptions.private);
    errdefer new_x.deinit();
    const new_a = try dm.device.buffer(@as(usize, cap) * dm.topk * dm.inter * 2, mtl.ResourceOptions.private);
    errdefer new_a.deinit();
    const max_tiles: usize = (@as(usize, cap) * dm.topk) / 64 + @min(dm.num_experts, cap * dm.topk) + 1;
    const new_t = try dm.device.buffer(max_tiles * 16, mtl.ResourceOptions.private);
    errdefer new_t.deinit();
    const new_iota = try dm.device.buffer(@as(usize, cap) * @sizeOf(u32), mtl.ResourceOptions.shared);
    for (new_iota.slice(u32, cap), 0..) |*v, i| v.* = @intCast(i);
    dm.retired_scratch.appendAssumeCapacity(dm.x_rot);
    dm.retired_scratch.appendAssumeCapacity(dm.act_rot);
    dm.retired_scratch.appendAssumeCapacity(dm.cpt_tiles);
    dm.retired_scratch.appendAssumeCapacity(dm.iota_buf);
    dm.x_rot = new_x;
    dm.act_rot = new_a;
    dm.cpt_tiles = new_t;
    dm.iota_buf = new_iota;
    dm.scratch_max_rows = cap;
}

pub fn useColdResources(dm: *const DynaMoE, e: mtl.ComputeEncoder, layer: u32) void {
    const lv = &dm.layers[layer];
    var ids: [10]mtl.objc.Id = undefined;
    var n: usize = 0;
    const cand = [_]mtl.Buffer{
        dm.cold_shards[lv.w1.shard_idx].buf,
        dm.cold_shards[lv.w3.shard_idx].buf,
        dm.cold_shards[lv.w2.shard_idx].buf,
        dm.signs_buf,
        dm.cpt_lut12,
        dm.cpt_lut12_fp8,
        dm.cpt_lut12_i8,
    };
    for (cand) |b| {
        var dup = false;
        for (ids[0..n]) |id| if (id == b.id) {
            dup = true;
            break;
        };
        if (!dup) {
            ids[n] = b.id;
            n += 1;
        }
    }
    if (dm.hot_pool) |hp| {
        ids[n] = hp.id;
        n += 1;
    }
    e.useResources(ids[0..n], mtl.ResourceUsage.read);
    const rw = mtl.ResourceUsage.read | mtl.ResourceUsage.write;
    e.useResource(dm.x_rot, rw);
    e.useResource(dm.act_rot, rw);
    e.useResource(dm.cpt_tiles, rw);
    e.useResource(dm.iota_buf, rw);
}
