//! The keyed sampler on the GPU forward: rank 0 sends each call's sampling on the plan link; followers run the steps.

const std = @import("std");
const cuda = @import("cuda");
const fwd = @import("forward.zig");
const kops = @import("dsv41_kernels").ops;
const pipe = @import("sampling_pipe.zig");
const Gpu = @import("sampling_dev.zig").Gpu;

pub const Sampling = pipe.Sampling;
pub const Seg = pipe.Pipe.Seg;
pub const sampled = pipe.sampled;

/// TF_DSV41_SAMPLING=1 (every rank alike): model.zig makes the sampler; unset, sampled requests are refused as before.
pub fn enabled() !bool {
    return @import("sys").environment.read(bool, "TF_DSV41_SAMPLING", false);
}

/// Registry blank defaults include whitespace-only text; the old exact-string batch reader rejected it.
fn invalidLegacyBlank(raw: ?[]const u8) bool {
    return raw != null and raw.?.len != 0 and std.mem.trim(u8, raw.?, " \t\r\n").len == 0;
}

/// One rank's sampler over its forward (model.zig makes one on every rank; it hooks the follower side itself).
pub const GpuSampler = struct {
    gpa: std.mem.Allocator,
    f: *fwd.Forward,
    gpu: Gpu,
    p: pipe.Pipe,
    /// the call in flight (rows, sampling, first draw position) and the device choice's pinned copy, event and tokens
    cur: ?Cur = null,
    pinned: ?cuda.HostBuffer = null,
    done: ?cuda.Event = null,
    chosen: ?cuda.DeviceBuffer = null,
    status_dev: ?cuda.DeviceBuffer = null,
    params_dev: ?cuda.DeviceBuffer = null,
    gpu_bufs: [6]?cuda.DeviceBuffer = @splat(null),
    emc_pinned: ?cuda.HostBuffer = null,
    emc_send: ?cuda.DeviceBuffer = null,
    emc_gath: ?cuda.DeviceBuffer = null,
    /// TF_DSV41_SAMP_BATCH=1 (rank 0 decides): a forward's keyed segments in one call, one gather a forward
    batch: bool = false,
    /// the batched call's per-segment device-choice start (null: none), for its hook
    seg_pos0: []const ?u64 = &.{},
    /// keyed paths already logged (`note`)
    seen: u8 = 0,

    const Cur = struct { row0: u32, s: Sampling, pos0: ?u64 };

    pub fn init(gpa: std.mem.Allocator, f: *fwd.Forward) !*GpuSampler {
        const x = try gpa.create(GpuSampler);
        errdefer gpa.destroy(x);
        x.* = .{ .gpa = gpa, .f = f, .gpu = try Gpu.init(f.runner.d, f.runner.stream, f.runner.kernels, f.runner.kernels.wideLogits()), .p = undefined };
        errdefer x.gpu.deinit();
        x.p = try pipe.Pipe.initVocabAt(gpa, f.comm, f.opts.rank, f.cfg.vocab, try pipe.nucleusEnv());
        errdefer x.p.deinit();
        x.batch = try batchEnv();
        x.p.after_gather = .{ .ctx = x, .run = afterGather };
        f.sampler = .{ .ptr = x, .follow = follow };
        return x;
    }

    /// TF_DSV41_SAMP_BATCH: 0 (default) | 1.
    pub fn batchEnv() !bool {
        if (invalidLegacyBlank(@import("sys").environment.rawText("TF_DSV41_SAMP_BATCH"))) return error.BadSampBatch;
        return @import("sys").environment.read(bool, "TF_DSV41_SAMP_BATCH", false) catch return error.BadSampBatch;
    }

    /// Whether `chooseSegments` takes a segment under `s`: a keyed candidates-path row or GPU full-vocab Gumbel-Max.
    pub fn batchable(x: *const GpuSampler, s: Sampling) bool {
        return x.batch and x.p.batchable(s);
    }

    pub fn batchableGumbel(x: *const GpuSampler, s: Sampling) bool {
        return x.batch and isFullGumbel(s) and x.canGpuGumbel();
    }

    pub fn canGpuGumbel(x: *const GpuSampler) bool {
        return x.gpu.fns.gpu_pick != null and x.gpu.fns.split != null;
    }

    /// The most segments one op_sample_many carries.
    pub const max_segments = 16;
    const seg_words = 8;

    /// Rank 0: several keyed segments of "w.logits" in one call (op 13 first), each choosing from the one gather.
    pub fn chooseSegments(x: *GpuSampler, segs: []const pipe.Pipe.Seg) !void {
        if (segs.len == 0 or segs.len > max_segments) return error.BadSegments;
        var msg: [2 + seg_words * max_segments]i64 = undefined;
        var pos0: [max_segments]?u64 = @splat(null);
        const emc_active = x.wantEmcSegments(segs);
        msg[0] = fwd.Forward.op_sample_many;
        msg[1] = @as(i64, @intCast(segs.len)) | (if (emc_active) @as(i64, 0x100) else 0);
        for (segs, 0..) |g, i| {
            if (g.positions) |ps| if (consecutive(ps[0..g.n])) {
                pos0[i] = ps[0];
            };
            const o = opOf(g.row0, g.n, g.s);
            @memcpy(msg[2 + seg_words * i ..][0..6], o[1..7]);
            msg[2 + seg_words * i + 6] = @bitCast(g.s.seed);
            msg[2 + seg_words * i + 7] = if (pos0[i]) |p0| @intCast(p0) else -1;
        }
        try x.f.sendSample(msg[0 .. 2 + seg_words * segs.len]);
        try x.runSegments(segs, pos0[0..segs.len], emc_active);
    }

    fn wantEmcSegments(x: *const GpuSampler, segs: []const pipe.Pipe.Seg) bool {
        if (x.gpu.fns.emc == null or !@import("dsv41_kernels").sampling.Functions.emcEnabled()) return false;
        var any = false;
        for (segs) |g| {
            if (g.s.min_p > 0.0 or g.s.top_k > 0 or !(g.s.temperature > 0.0)) return false;
            if (g.positions == null or !consecutive(g.positions.?[0..g.n])) return false;
            if (g.emc) |em| {
                for (em) |ep| if (ep.draft_tok >= 0 and ep.keep > 0) {
                    any = true;
                    break;
                };
            }
        }
        return any;
    }

    fn runSegments(x: *GpuSampler, segs: []const pipe.Pipe.Seg, pos0: []const ?u64, emc_active: bool) !void {
        const f = x.f;
        const lg = f.runner.addressOf("w.logits") orelse return error.Unbound;
        if (f.grammar) |g| for (segs) |sg| try g.apply(g.ptr, sg.row0, sg.n);
        x.cur = null; // the single call's hook stays off: the segments' own below
        x.seg_pos0 = pos0;
        defer x.seg_pos0 = &.{};
        for (segs) |sg| x.note(sg.s, true);
        if (x.canGpuGumbel()) {
            var all_gumbel = true;
            for (segs, pos0) |sg, p0| {
                if (p0 == null or !isFullGumbel(sg.s)) {
                    all_gumbel = false;
                    break;
                }
            }
            if (all_gumbel) return x.runGumbelSegments(lg, segs, pos0, emc_active);
        }
        if (x.gpu.fns.gpu_pick != null) {
            var all_nuc = true;
            const W: usize = f.comm.world();
            for (segs, pos0) |sg, p0| {
                const cnt = pipe.countOf(sg.s, x.p.vocab, x.p.nucleus);
                const k = @min(cnt, x.p.min_cols);
                if (p0 == null or !isNucleusRow(sg.s) or !x.p.batchable(sg.s) or W * k > 2048) {
                    all_nuc = false;
                    break;
                }
            }
            if (all_nuc) return x.runNucleusSegments(lg, segs, pos0, emc_active);
        }
        try x.p.chooseSegments(x.gpu.device(), lg, segs, .{ .ctx = x, .run = segGather });
        if (x.p.whole_rows > 0) std.log.scoped(.dsv41).debug("sampling: {d} rows taken whole ({d} segments)", .{ x.p.whole_rows, segs.len });
    }

    /// A follower: op_sample_many's segments (tokens dropped; device choices as the leader's).
    fn followSegments(x: *GpuSampler, msg: []const i64) !void {
        if (msg.len < 2) return error.BadPlan;
        const emc_active = (msg[1] & 0x100) != 0;
        const ns: usize = @intCast(msg[1] & 0xFF);
        if (ns == 0 or ns > max_segments or msg.len != 2 + seg_words * ns) return error.BadPlan;
        var segs: [max_segments]pipe.Pipe.Seg = undefined;
        var pos0: [max_segments]?u64 = undefined;
        var outs: [64]u32 = undefined;
        var used: usize = 0;
        for (0..ns) |i| {
            const w = msg[2 + seg_words * i ..][0..seg_words];
            const n: u32 = @intCast(w[1]);
            if (n == 0 or used + n > outs.len) return error.BadPlan;
            segs[i] = .{ .row0 = @intCast(w[0]), .n = n, .s = .{ .seed = @bitCast(w[6]), .temperature = @bitCast(w[2]), .top_k = @intCast(w[3]), .top_p = @bitCast(w[4]), .min_p = @bitCast(w[5]) }, .out = outs[used..][0..n] };
            pos0[i] = if (w[7] >= 0) @intCast(w[7]) else null;
            used += n;
        }
        try x.runSegments(segs[0..ns], pos0[0..ns], emc_active);
    }

    /// chooseSegments' hook (every rank): device choices from the shared gather, then wait for the copy; false: none.
    fn segGather(ctx: *anyopaque, gathered: u64, n: usize, k: usize, segs: []const pipe.Pipe.Seg, host: []u8) anyerror!bool {
        const x: *GpuSampler = @ptrCast(@alignCast(ctx));
        const h = x.f.after_sample orelse return false;
        const r = x.f.runner;
        const ops = r.kernels.others(r.stream);
        const W: usize = x.f.comm.world();
        if (ops.f.vs_choose == null or W * k > kops.glue.vs_max) return false;
        const r0 = segs[0].row0;
        var any = false;
        var skipped_nuc = false;
        for (segs, x.seg_pos0) |g, p0| {
            if (p0 != null and !isNucleusRow(g.s)) any = true;
            if (p0 != null and isNucleusRow(g.s)) skipped_nuc = true;
        }
        if (!any) {
            if (skipped_nuc) try h.run(h.ctx, segs[0].row0, 0, 0, null);
            return false;
        }
        if (skipped_nuc) {
            // Mixed top_k + nucleus batch: cancel armed device start symmetrically on both ranks so
            // nucleus segments never leave stale a.chosen == false entries in SlotPass.armed.
            try h.run(h.ctx, segs[0].row0, 0, 0, null);
            return false;
        }
        try x.ensureDevice(host.len, n);
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(x.pinned.?.bytes.ptr, gathered, host.len, r.stream.handle), "cuMemcpyDtoHAsync");
        try x.done.?.record(r.stream);
        const vocab: u32 = x.f.cfg.vocab;
        for (segs, x.seg_pos0) |g, p0| {
            const p = p0 orelse continue;
            const a = g.row0 - r0;
            if (isNucleusRow(g.s)) continue;
            const count = pipe.countOf(g.s, vocab, x.p.nucleus);
            try ops.vsChoose(gathered, W, n, k, count, g.s.seed, p -% a, g.s.top_k, g.s.temperature, g.s.top_p, g.s.min_p, x.chosen.?.ptr);
            try h.run(h.ctx, g.row0, g.n, x.chosen.?.ptr + 8 * @as(u64, a), sampleInfoOf(g.s));
        }
        try x.done.?.synchronize();
        @memcpy(host, x.pinned.?.bytes[0..host.len]);
        return true;
    }

    /// The pinned copy, its event and the device choices, grown to `bytes` / `n` rows.
    fn ensureDevice(x: *GpuSampler, bytes: usize, n: usize) !void {
        const r = x.f.runner;
        if (x.pinned == null or x.pinned.?.bytes.len < bytes) {
            if (x.pinned) |*b| b.free();
            x.pinned = null;
            x.pinned = try cuda.HostBuffer.alloc(r.d, @max(bytes, 1 << 16));
        }
        if (x.chosen == null or x.chosen.?.len < 8 * n) {
            if (x.chosen) |*b| b.free();
            x.chosen = null;
            x.chosen = try cuda.DeviceBuffer.alloc(r.d, @max(8 * n, 1024));
        }
        if (x.status_dev == null or x.status_dev.?.len < 8 * n) {
            if (x.status_dev) |*b| b.free();
            x.status_dev = null;
            x.status_dev = try cuda.DeviceBuffer.alloc(r.d, @max(8 * n, 1024));
        }
        if (x.params_dev == null or x.params_dev.?.len < 64 * n) {
            if (x.params_dev) |*b| b.free();
            x.params_dev = null;
            x.params_dev = try cuda.DeviceBuffer.alloc(r.d, @max(64 * n, 4096));
        }
        if (x.done == null) x.done = try cuda.Event.init(r.d, false);
    }

    fn gpuScratch(x: *GpuSampler, slot: usize, bytes: usize) !u64 {
        const r = x.f.runner;
        const b = &x.gpu_bufs[slot];
        if (b.* == null or b.*.?.len < bytes) {
            if (b.*) |*old| old.free();
            b.* = null;
            b.* = try cuda.DeviceBuffer.alloc(r.d, @max(bytes, 4096));
        }
        return b.*.?.ptr;
    }

    fn stageEmc(x: *GpuSampler, segs: []const pipe.Pipe.Seg, r0: usize, n: usize) !u64 {
        const EmcP = @import("draft/iface.zig").EmcProposal;
        const f = x.f;
        const r = f.runner;
        const W: usize = f.comm.world();
        const bytes = n * @sizeOf(EmcP);
        if (x.emc_pinned == null or x.emc_pinned.?.bytes.len < bytes) {
            if (x.emc_pinned) |*b| b.free();
            x.emc_pinned = null;
            x.emc_pinned = try cuda.HostBuffer.alloc(r.d, @max(bytes, 16 * @sizeOf(EmcP)));
        }
        if (x.emc_send == null or x.emc_send.?.len < bytes) {
            if (x.emc_send) |*b| b.free();
            x.emc_send = null;
            var sb = try cuda.DeviceBuffer.alloc(r.d, @max(bytes, 16 * @sizeOf(EmcP)));
            errdefer sb.free();
            try sb.fill8(0, r.stream.handle);
            x.emc_send = sb;
        }
        if (x.emc_gath == null or x.emc_gath.?.len < W * bytes) {
            if (x.emc_gath) |*b| b.free();
            x.emc_gath = null;
            x.emc_gath = try cuda.DeviceBuffer.alloc(r.d, @max(W * bytes, W * 16 * @sizeOf(EmcP)));
        }
        if (f.comm.rank() == 0) {
            const hp: []EmcP = @alignCast(std.mem.bytesAsSlice(EmcP, x.emc_pinned.?.bytes[0..bytes]));
            @memset(hp, .{});
            for (segs) |g| {
                const off = g.row0 - r0;
                if (g.emc) |em| {
                    const cnt = @min(em.len, g.n);
                    @memcpy(hp[off..][0..cnt], em[0..cnt]);
                }
            }
            try cuda.DeviceBuffer.uploadAsync(x.emc_send.?, 0, std.mem.sliceAsBytes(hp), r.stream.handle);
        }
        try f.comm.allGather(x.emc_send.?.ptr, x.emc_gath.?.ptr, n * (@sizeOf(EmcP) / 4), .f32, r.stream.handle);
        return x.emc_gath.?.ptr; // rank 0's slice is identical on every rank
    }

    fn runGumbelSegments(x: *GpuSampler, lg: u64, segs: []const pipe.Pipe.Seg, pos0: []const ?u64, emc_active: bool) !void {
        const f = x.f;
        const r = f.runner;
        const stream = r.stream;
        const W: usize = f.comm.world();
        const V: usize = x.p.V;
        const id0: u32 = x.p.lo orelse @intCast(f.comm.rank() * V);
        const r0: usize = segs[0].row0;
        var end: usize = r0;
        var any_minp = false;
        for (segs) |g| {
            end = @max(end, @as(usize, g.row0) + g.n);
            if (g.s.min_p > 0) any_minp = true;
        }
        const n = end - r0;
        const GParam = @import("dsv41_kernels").sampling.Functions.GumbelRowParam;
        const pbytes = @sizeOf(GParam) * n;
        const hbytes = std.mem.alignForward(usize, pbytes, 16) + 8 * n;
        try x.ensureDevice(hbytes, n);
        const hp: []GParam = @alignCast(std.mem.bytesAsSlice(GParam, x.pinned.?.bytes[0..pbytes]));
        for (hp) |*p| p.* = .{ .seed = 0, .pos = 0, .temp = 1.0, .min_p = 0.0 };
        for (segs, pos0) |g, p0_opt| {
            const p0 = p0_opt.?;
            const off = g.row0 - r0;
            for (0..g.n) |i| {
                hp[off + i] = .{ .seed = g.s.seed, .pos = p0 +% i, .temp = g.s.temperature, .min_p = g.s.min_p };
            }
        }
        try cuda.DeviceBuffer.uploadAsync(x.params_dev.?, 0, std.mem.sliceAsBytes(hp), stream.handle);
        const span = lg + 4 * @as(u64, r0) * V;
        if (emc_active and !any_minp and x.gpu.fns.emc != null) {
            const emc_dev = try x.stageEmc(segs, r0, n);
            const chunks = std.math.divCeil(usize, V, @import("dsv41_kernels").sampling.Functions.chunk) catch unreachable;
            const pmax = try x.gpuScratch(0, 4 * n * chunks);
            const psum = try x.gpuScratch(1, 8 * n * chunks);
            const local3 = try x.gpuScratch(2, 24 * n);
            const gath3 = try x.gpuScratch(3, 24 * W * n);
            try x.gpu.fns.emcStatsLocal(stream, span, V, n, V, id0, x.params_dev.?.ptr, emc_dev, pmax, psum, local3);
            try f.comm.allGather(local3, gath3, 3 * n, .f64, stream.handle);
            const part = try x.gpuScratch(0, @import("dsv41_kernels").sampling.Functions.gumbelPartBytes(n, V));
            const local_best = try x.gpuScratch(1, 16 * n);
            const gathered_best = try x.gpuScratch(2, 16 * W * n);
            try x.gpu.fns.emcGumbelLocal(stream, span, V, n, V, id0, x.params_dev.?.ptr, gath3, W, emc_dev, part, local_best);
            try f.comm.allGather(local_best, gathered_best, 2 * n, .f64, stream.handle);
            try x.gpu.fns.gumbelMerge(stream, gathered_best, W, n, x.chosen.?.ptr);
        } else {
            var gmax_dev: u64 = 0;
            if (any_minp) {
                const pmax = try x.gpuScratch(0, @import("dsv41_kernels").sampling.Functions.splitScratch(n, V));
                const lmax = try x.gpuScratch(1, 4 * n);
                const gmax = try x.gpuScratch(2, 4 * W * n);
                gmax_dev = try x.gpuScratch(3, 4 * n);
                try x.gpu.fns.maxLocal(stream, span, V, n, V, pmax, lmax);
                try f.comm.allGather(lmax, gmax, n, .f32, stream.handle);
                try x.gpu.fns.maxMerge(stream, gmax, W, n, gmax_dev);
            }
            const part = try x.gpuScratch(0, @import("dsv41_kernels").sampling.Functions.gumbelPartBytes(n, V));
            const local_best = try x.gpuScratch(1, 16 * n);
            const gathered_best = try x.gpuScratch(2, 16 * W * n);
            try x.gpu.fns.gumbelLocal(stream, span, V, n, V, id0, x.params_dev.?.ptr, gmax_dev, part, local_best);
            try f.comm.allGather(local_best, gathered_best, 2 * n, .f64, stream.handle);
            try x.gpu.fns.gumbelMerge(stream, gathered_best, W, n, x.chosen.?.ptr);
        }
        const cho_off = std.mem.alignForward(usize, pbytes, 16);
        const cho_host: []i64 = @alignCast(std.mem.bytesAsSlice(i64, x.pinned.?.bytes[cho_off..][0 .. 8 * n]));
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(cho_host.ptr), x.chosen.?.ptr, 8 * n, stream.handle), "cuMemcpyDtoHAsync");
        try x.done.?.record(stream);
        if (f.after_sample) |h| {
            for (segs) |g| {
                const a = g.row0 - r0;
                try h.run(h.ctx, g.row0, g.n, x.chosen.?.ptr + 8 * @as(u64, a), sampleInfoOf(g.s));
            }
        }
        try x.done.?.synchronize();
        for (segs) |g| {
            const a = g.row0 - r0;
            for (0..g.n) |i| g.out[i] = @intCast(cho_host[a + i]);
        }
    }

    fn runNucleusSegments(x: *GpuSampler, lg: u64, segs: []const pipe.Pipe.Seg, pos0: []const ?u64, emc_active: bool) !void {
        const f = x.f;
        const r = f.runner;
        const stream = r.stream;
        const W: usize = f.comm.world();
        const V: usize = x.p.V;
        const vocab = x.p.vocab;
        const r0: usize = segs[0].row0;
        var end: usize = r0;
        var count: usize = 0;
        for (segs) |g| {
            end = @max(end, @as(usize, g.row0) + g.n);
            count = @max(count, pipe.countOf(g.s, vocab, x.p.nucleus));
        }
        const n = end - r0;
        const k = @min(count, x.p.min_cols);
        const dev = x.gpu.device();
        const vt = dev.vtable;
        const span = lg + 4 * @as(u64, r0) * V;

        const NParam = @import("dsv41_kernels").sampling.Functions.NucleusRowParam;
        const pbytes = @sizeOf(NParam) * n;
        const cho_off = std.mem.alignForward(usize, pbytes, 16);
        try x.ensureDevice(cho_off + 8 * n, n);
        const hp: []NParam = @alignCast(std.mem.bytesAsSlice(NParam, x.pinned.?.bytes[0..pbytes]));
        for (hp) |*p| p.* = .{ .seed = 0, .pos = 0, .temp = 1.0, .top_p = 0.95, .min_p = 0.0, .count = @intCast(count) };
        for (segs, pos0) |g, p0_opt| {
            const p0 = p0_opt.?;
            const off = g.row0 - r0;
            const own: i32 = @intCast(pipe.countOf(g.s, vocab, x.p.nucleus));
            for (0..g.n) |i| {
                hp[off + i] = .{ .seed = g.s.seed, .pos = p0 +% i, .temp = g.s.temperature, .top_p = g.s.top_p, .min_p = g.s.min_p, .count = own };
            }
        }
        try cuda.DeviceBuffer.uploadAsync(x.params_dev.?, 0, std.mem.sliceAsBytes(hp), stream.handle);

        const use_fast = x.gpu.fns.nuc_fast != null and k <= 128;
        const use_emc_nuc = emc_active and use_fast and x.gpu.fns.emc != null;
        const nuc_compact = use_fast and !x.gpu.wide and W == 2 and k == 64 and x.p.stride <= 65536 and x.p.min_cols >= 64 and x.gpu.fns.nuc_fast.?.top_part_bf16 != null and x.gpu.fns.nuc_fast.?.top_merge_bf16 != null and (@import("sys").environment.read(bool, "TF_DSV41_NUC_COMPACT", true) catch true);
        const lo1: u32 = if (nuc_compact) (try @import("partition.zig").share(vocab, 1, @intCast(W))).lo else 0;
        var gathered_dev: u64 = 0;
        if (use_fast) {
            const emc_dev: u64 = if (use_emc_nuc) try x.stageEmc(segs, r0, n) else 0;
            const row_f32 = @import("dsv41_kernels").sampling.Functions.nucRowStride(k, nuc_compact);
            const chunks = std.math.divCeil(usize, V, @import("dsv41_kernels").sampling.Functions.chunk) catch unreachable;
            const packed_ = try vt.scratch(dev.ptr, 0, 4 * n * row_f32);
            const gathered = try vt.scratch(dev.ptr, 1, 4 * W * n * row_f32);
            gathered_dev = gathered;
            const part_keys = try vt.scratch(dev.ptr, 2, (if (nuc_compact) @as(usize, 4) else @as(usize, 8)) * n * 8 * k);
            const psum = try vt.scratch(dev.ptr, 3, 8 * n * chunks);
            const id0: u32 = x.p.lo orelse @intCast(f.comm.rank() * V);
            try x.gpu.fns.nucleusLocalPacked(stream, span, V, n, V, k, id0, x.params_dev.?.ptr, part_keys, psum, packed_, nuc_compact);
            try f.comm.allGather(packed_, gathered, n * row_f32, .f32, stream.handle);
            if (use_emc_nuc) {
                try x.gpu.fns.emcNucleusChoosePacked(stream, gathered, W, n, k, x.params_dev.?.ptr, emc_dev, x.chosen.?.ptr, x.status_dev.?.ptr, nuc_compact, lo1);
            } else {
                try x.gpu.fns.nucleusChoosePacked(stream, gathered, W, n, k, x.params_dev.?.ptr, x.chosen.?.ptr, x.status_dev.?.ptr, nuc_compact, lo1);
            }
        } else {
            const row_f32 = 2 * k;
            const packed_ = try vt.scratch(dev.ptr, 0, 4 * n * row_f32);
            const gathered = try vt.scratch(dev.ptr, 1, 4 * W * n * row_f32);
            const st = try vt.scratch(dev.ptr, 2, 16 * n);
            const stats_dev = try vt.scratch(dev.ptr, 3, 16 * W * n);
            try vt.top(dev.ptr, span, n, V, k, x.p.lo orelse @intCast(f.comm.rank() * V), packed_);
            try f.comm.allGather(packed_, gathered, n * row_f32, .f32, stream.handle);
            for (segs) |g| try vt.stats(dev.ptr, lg + 4 * @as(u64, g.row0) * V, g.n, V, g.s.temperature, st + 16 * (g.row0 - r0));
            try f.comm.allGather(st, stats_dev, 2 * n, .f64, stream.handle);
            try x.gpu.fns.nucleusChoose(stream, gathered, stats_dev, W, n, k, x.params_dev.?.ptr, x.chosen.?.ptr, x.status_dev.?.ptr);
        }
        const st_host: []i64 = @alignCast(std.mem.bytesAsSlice(i64, x.pinned.?.bytes[cho_off..][0 .. 8 * n]));
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(st_host.ptr), x.status_dev.?.ptr, 8 * n, stream.handle), "cuMemcpyDtoHAsync");
        try x.done.?.record(stream);
        try x.done.?.synchronize();

        // Tier-2 exact GPU nucleus certification on non-EMC failed Tier-1 rows, BEFORE launching DSpark (0046).
        if (use_fast and !use_emc_nuc and x.gpu.fns.nuc_top3 != null) {
            var fail_buf: [64]i32 = undefined;
            var n_fail: usize = 0;
            for (segs) |g| {
                const a = g.row0 - r0;
                for (0..g.n) |i| {
                    if (st_host[a + i] < 0 and n_fail < fail_buf.len) {
                        fail_buf[n_fail] = @intCast(a + i);
                        n_fail += 1;
                    }
                }
            }
            if (n_fail > 0) {
                const chunks = std.math.divCeil(usize, V, @import("dsv41_kernels").sampling.Functions.chunk) catch unreachable;
                const id0: u32 = x.p.lo orelse @intCast(f.comm.rank() * V);
                const row_idx_dev = try x.gpuScratch(0, 4 * n_fail);
                const part_dev = try x.gpuScratch(1, @max(48 * n_fail * chunks, 32 * n_fail * chunks));
                const local_dev = try x.gpuScratch(2, @max(48 * n_fail, 32 * n_fail));
                const gath_dev = try x.gpuScratch(3, @max(48 * W * n_fail, 32 * W * n_fail));
                const gtop3_dev = try x.gpuScratch(4, 48 * n_fail);
                try cuda.DeviceBuffer.uploadAsync(x.gpu_bufs[0].?, 0, std.mem.sliceAsBytes(fail_buf[0..n_fail]), stream.handle);
                try x.gpu.fns.top3Local(stream, span, V, V, id0, x.params_dev.?.ptr, gathered_dev, W, n, k, row_idx_dev, n_fail, part_dev, local_dev, nuc_compact);
                try f.comm.allGather(local_dev, gath_dev, 6 * n_fail, .f64, stream.handle);
                try x.gpu.fns.top3Merge(stream, gath_dev, W, n_fail, gtop3_dev);
                try x.gpu.fns.top3MassLocal(stream, span, V, V, id0, x.params_dev.?.ptr, gathered_dev, W, n, k, row_idx_dev, n_fail, gtop3_dev, part_dev, local_dev, nuc_compact);
                try f.comm.allGather(local_dev, gath_dev, 4 * n_fail, .f64, stream.handle);
                try x.gpu.fns.top3Certify(stream, gath_dev, gtop3_dev, W, n_fail, row_idx_dev, x.params_dev.?.ptr, x.chosen.?.ptr, x.status_dev.?.ptr);
                try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(@ptrCast(st_host.ptr), x.status_dev.?.ptr, 8 * n, stream.handle), "cuMemcpyDtoHAsync");
                try x.done.?.record(stream);
                try x.done.?.synchronize();
            }
        }

        // Launch device-started DSpark ONLY after every segment row is certified (Tier-1 or Tier-2).
        // If any row falls through to Tier-3 wholeRow, symmetrically clear armed state on both ranks.
        if (f.after_sample) |h| {
            var all_cert = true;
            for (segs) |g| {
                const a = g.row0 - r0;
                for (0..g.n) |i| {
                    if (st_host[a + i] < 0) {
                        all_cert = false;
                        break;
                    }
                }
                if (!all_cert) break;
            }
            if (all_cert) {
                for (segs) |g| {
                    const a = g.row0 - r0;
                    try h.run(h.ctx, g.row0, g.n, x.chosen.?.ptr + 8 * @as(u64, a), sampleInfoOf(g.s));
                }
            } else {
                try h.run(h.ctx, segs[0].row0, 0, 0, null);
            }
        }

        x.p.whole_rows = 0;
        const EmcP = @import("draft/iface.zig").EmcProposal;
        for (segs, pos0) |g, p0_opt| {
            const a = g.row0 - r0;
            const p0 = p0_opt.?;
            for (0..g.n) |i| {
                const v = st_host[a + i];
                if (v >= 0) {
                    g.out[i] = @intCast(v);
                } else if (use_emc_nuc) {
                    const ep: EmcP = if (g.emc) |em| (if (i < em.len) em[i] else .{}) else .{};
                    g.out[i] = try x.p.wholeRowEmc(dev, lg + 4 * @as(u64, g.row0 + i) * V, g.s, p0 +% i, ep);
                } else {
                    g.out[i] = try x.p.wholeRow(dev, lg + 4 * @as(u64, g.row0 + i) * V, g.s, 0, p0 +% i);
                }
            }
        }
    }

    /// Rank 0, once a path: which keyed path serving takes (the server's default sampling decides it).
    fn note(x: *GpuSampler, s: Sampling, batched: bool) void {
        if (x.f.comm.rank() != 0) return;
        const V: usize = x.p.V;
        const count = pipe.countOf(s, x.p.vocab, x.p.nucleus);
        const gpu_gumbel = isFullGumbel(s) and x.canGpuGumbel();
        const gpu_nuc = isNucleusRow(s) and x.gpu.fns.gpu_pick != null and x.p.batchable(s) and @as(usize, x.f.comm.world()) * @min(count, x.p.min_cols) <= 2048;
        const kind: u3 = if (gpu_gumbel) 3 else if (@min(count, V) > pipe.max_k or V > pipe.max_cols) 0 else if (isNucleusRow(s)) 1 else 2;
        const bit = @as(u8, 1) << (kind + @as(u3, if (batched) 4 else 0));
        if (x.seen & bit != 0) return;
        x.seen |= bit;
        const what = switch (kind) {
            3 => "GPU full-vocab Gumbel-Max (16 B/row RoCE)",
            0 => "whole rows (top_k 0 without the nucleus path, or past the device top-k)",
            1 => if (gpu_nuc) "GPU nucleus candidates + row statistics" else "nucleus candidates + row statistics",
            else => "top_k candidates",
        };
        const start = x.f.after_sample != null and (kind == 2 or kind == 3 or (kind == 1 and gpu_nuc));
        std.log.scoped(.dsv41).info("sampling: first keyed call ({s}): {s}, {d} candidates a rank (top_k {d}, top_p {d}, T {d}), device choice {s}", .{ if (batched) "one call a forward" else "one call a segment", what, @min(count, V), s.top_k, s.top_p, s.temperature, if (start) "on" else "off" });
    }

    pub fn deinit(x: *GpuSampler) void {
        x.f.sampler = null;
        if (x.pinned) |*b| b.free();
        if (x.done) |*e| e.deinit();
        if (x.chosen) |*b| b.free();
        if (x.status_dev) |*b| b.free();
        if (x.params_dev) |*b| b.free();
        for (&x.gpu_bufs) |*b| if (b.*) |*buf| buf.free();
        if (x.emc_pinned) |*b| b.free();
        if (x.emc_send) |*b| b.free();
        if (x.emc_gath) |*b| b.free();
        x.gpu.deinit();
        x.p.deinit();
        x.gpa.destroy(x);
    }

    /// Rank 0: the keyed choices of "w.logits" rows [row0, row0 + n) under `s` (T > 0), row i drawn at `draws[i]`.
    pub fn choose(x: *GpuSampler, row0: u32, n: u32, s: Sampling, draws: []const u64, out: []u32) !void {
        return x.chooseEmc(row0, n, s, draws, out, null);
    }

    pub fn chooseEmc(x: *GpuSampler, row0: u32, n: u32, s: Sampling, draws: []const u64, out: []u32, emc: ?[]const @import("draft/iface.zig").EmcProposal) !void {
        const pos0: ?u64 = if (consecutive(draws)) draws[0] else null;
        const one_seg = [_]pipe.Pipe.Seg{.{ .row0 = row0, .n = n, .s = s, .positions = draws, .out = out, .emc = emc }};
        const emc_active = pos0 != null and x.wantEmcSegments(&one_seg);
        if (pos0) |p0| {
            if (emc_active) {
                const msg = opDevice(row0, n, s, p0) ++ [1]i64{1};
                try x.f.sendSample(&msg);
            } else {
                try x.f.sendSample(&opDevice(row0, n, s, p0));
            }
        } else {
            try x.f.sendSample(&opOf(row0, n, s));
        }
        try x.run(row0, n, s, draws, out, pos0, emc, emc_active);
    }

    fn consecutive(draws: []const u64) bool {
        if (draws.len == 0) return false;
        for (draws, 0..) |d, i| if (d != draws[0] + i) return false;
        return true;
    }

    fn run(x: *GpuSampler, row0: u32, n: u32, s: Sampling, draws: ?[]const u64, out: []u32, pos0: ?u64, emc: ?[]const @import("draft/iface.zig").EmcProposal, emc_active: bool) !void {
        const f = x.f;
        const V: u64 = x.p.V;
        const lg_base = f.runner.addressOf("w.logits") orelse return error.Unbound;
        const lg = lg_base + 4 * V * row0;
        if (f.grammar) |g| try g.apply(g.ptr, row0, n);
        x.cur = .{ .row0 = row0, .s = s, .pos0 = pos0 };
        defer x.cur = null;
        x.note(s, false);
        if (pos0) |p0| {
            const one_seg = [_]pipe.Pipe.Seg{.{ .row0 = row0, .n = n, .s = s, .positions = draws, .out = out, .emc = emc }};
            const one_pos = [_]?u64{p0};
            if (isFullGumbel(s) and x.canGpuGumbel()) {
                return x.runGumbelSegments(lg_base, &one_seg, &one_pos, emc_active);
            }
            const cnt = pipe.countOf(s, x.p.vocab, x.p.nucleus);
            const k = @min(cnt, x.p.min_cols);
            if (isNucleusRow(s) and x.gpu.fns.gpu_pick != null and x.p.batchable(s) and @as(usize, f.comm.world()) * k <= 2048) {
                return x.runNucleusSegments(lg_base, &one_seg, &one_pos, emc_active);
            }
        }
        try x.p.choose(x.gpu.device(), lg, n, s, draws, out);
        if (x.p.whole_rows > 0) std.log.scoped(.dsv41).debug("sampling: {d} of {d} rows taken whole", .{ x.p.whole_rows, n });
    }

    /// The plan-link message: [op, row0, n, T, top_k, top_p, min_p] (floats as their bits; the seed stays on rank 0).
    pub fn opOf(row0: u32, n: u32, s: Sampling) [7]i64 {
        return .{ fwd.Forward.op_sample, row0, n, @bitCast(s.temperature), s.top_k, @bitCast(s.top_p), @bitCast(s.min_p) };
    }

    /// The message with the device start's seed and first draw position: [op 12 ..., seed, pos0] (9 words).
    pub fn opDevice(row0: u32, n: u32, s: Sampling, pos0: u64) [9]i64 {
        const o = opOf(row0, n, s);
        return o ++ [2]i64{ @bitCast(s.seed), @intCast(pos0) };
    }

    /// A follower: the leader's call from its message (tokens dropped; with 9/10 words its device choice too).
    fn follow(ptr: *anyopaque, msg: []const i64) anyerror!void {
        const x: *GpuSampler = @ptrCast(@alignCast(ptr));
        if (msg[0] == fwd.Forward.op_sample_many) return x.followSegments(msg);
        if (msg.len != 7 and msg.len != 9 and msg.len != 10) return error.BadPlan;
        const n: u32 = @intCast(msg[2]);
        const dev = msg.len >= 9;
        const emc_active = msg.len == 10 and msg[9] != 0;
        const s: Sampling = .{ .seed = if (dev) @bitCast(msg[7]) else 0, .temperature = @bitCast(msg[3]), .top_k = @intCast(msg[4]), .top_p = @bitCast(msg[5]), .min_p = @bitCast(msg[6]) };
        var out: [64]u32 = undefined;
        if (n == 0 or n > out.len) return error.BadPlan;
        try x.run(@intCast(msg[1]), n, s, null, out[0..n], if (dev) @intCast(msg[8]) else null, null, emc_active);
    }

    /// The download hook (every rank): device tokens before the pass when a start is wanted, then wait; false: none.
    fn afterGather(ctx: *anyopaque, gathered: u64, n: usize, k: usize, count: usize, host: []u8) anyerror!bool {
        const x: *GpuSampler = @ptrCast(@alignCast(ctx));
        const c = x.cur orelse return false;
        const h = x.f.after_sample orelse return false;
        const p0 = c.pos0 orelse return false;
        const r = x.f.runner;
        const ops = r.kernels.others(r.stream);
        const W: usize = x.f.comm.world();
        if (ops.f.vs_choose == null or pipe.sampled(c.s) == false or isNucleusRow(c.s) or W * k > kops.glue.vs_max) return false;
        try x.ensureDevice(host.len, n);
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(x.pinned.?.bytes.ptr, gathered, host.len, r.stream.handle), "cuMemcpyDtoHAsync");
        try x.done.?.record(r.stream);
        try ops.vsChoose(gathered, W, n, k, count, c.s.seed, p0, c.s.top_k, c.s.temperature, c.s.top_p, c.s.min_p, x.chosen.?.ptr);
        try h.run(h.ctx, c.row0, @intCast(n), x.chosen.?.ptr, sampleInfoOf(c.s));
        try x.done.?.synchronize();
        @memcpy(host, x.pinned.?.bytes[0..host.len]);
        return true;
    }

    fn sampleInfoOf(s: Sampling) fwd.Forward.SampleInfo {
        return .{ .seed = s.seed, .temperature = s.temperature, .top_k = s.top_k, .top_p = s.top_p, .min_p = s.min_p };
    }

    fn isNucleusRow(s: Sampling) bool {
        return s.temperature > 0 and s.top_k == 0 and s.top_p > 0 and s.top_p < 1;
    }

    fn isFullGumbel(s: Sampling) bool {
        return s.temperature > 0 and s.top_k == 0 and !(s.top_p > 0 and s.top_p < 1);
    }
};
