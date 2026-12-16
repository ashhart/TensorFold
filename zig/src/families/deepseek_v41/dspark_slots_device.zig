//! SlotPass on the device: rounds started from the row window's pick, graphed rounds, the passes' glue steps.

const std = @import("std");
const cuda = @import("cuda");
const calls = @import("block_calls.zig");
const run = @import("run.zig");
const fwd = @import("forward.zig");
const emit = @import("dspark_emit.zig");
const rows = @import("dspark_rows.zig");
const gpu = @import("dspark_gpu.zig");
const iface = @import("draft/iface.zig");
const dspark = @import("draft/dspark.zig");
const dsd = @import("dspark_dev.zig");
const ph = @import("phases.zig");
const core = @import("dspark_slots.zig");
const SlotPass = core.SlotPass;
const self = core.SlotPass.self;
const propose = core.SlotPass.propose;
const bySlot = core.SlotPass.bySlot;
const Begun = core.SlotPass.Begun;
const scr_ids = core.SlotPass.scr_ids;
const scr_picks = core.SlotPass.scr_picks;
const scr_segs = core.SlotPass.scr_segs;
const scr_acc = core.SlotPass.scr_acc;
const scr_mem = core.SlotPass.scr_mem;
const scr_len = core.SlotPass.scr_len;

fn resolveTopP(sampled: bool, top_p: f64) f64 {
    if (!sampled) return 1.0;
    const prop = dspark.proposalCalibration();
    if (top_p > 0.0 and top_p <= 1.0 and prop.top_p > 0.0) return prop.top_p;
    return top_p;
}

fn needsNucleus(p: @import("dsv41_kernels").sampling.Functions.FullSlotParam) bool {
    return p.sampled != 0 and p.top_p > 0.0 and p.top_p < 1.0;
}

fn fullAlg(d: *const dsd.Dev, fparams: []const @import("dsv41_kernels").sampling.Functions.FullSlotParam) u8 {
    if (!d.fullNucReady()) return 1;
    for (fparams) |fp| {
        if (needsNucleus(fp)) return 2;
    }
    return 1;
}

const FullShape = struct {
    width: u32,
    emit_j: u32,
    logit_width: u32,
    compact: bool,
    alg: u8,
    key_alg: u8,
};

fn resolveFullShape(x: *const SlotPass, d: *const dsd.Dev, width: u32, k: usize, fparams: []const @import("dsv41_kernels").sampling.Functions.FullSlotParam) FullShape {
    const alg = fullAlg(d, fparams);
    const can_compact = d.fullCompactReady() and x.compact_w3j2 != null and k >= 1 and k <= x.compact_w3j2.?.len;
    const ej: u32 = if (x.emit_j_cfg > 0 and x.emit_j_cfg < width)
        x.emit_j_cfg
    else if (can_compact and width == 3 and k >= 3)
        2
    else
        width;
    const compact = can_compact and width == 3 and ej == 2;
    const lw: u32 = if (compact) ej else width;
    const key_alg: u8 = alg | (if (compact) @as(u8, 0x8) else 0);
    return .{ .width = width, .emit_j = ej, .logit_width = lw, .compact = compact, .alg = alg, .key_alg = key_alg };
}

/// The device path is on and past its checks.
pub fn devReady(x: *const SlotPass) bool {
    const d = x.dev orelse return false;
    return d.on() and d.stats.passes >= dsd.check_passes;
}

/// Pass.arm (rank 0): the slot's coming row window; followers get op 43 [op, slot, start, rows, sampled, width, emit_j] first.
pub fn arm(p: *anyopaque, slot: u32, start: u64, n_rows: u32, sampled: bool) void {
    const x = self(p);
    if (x.dl != null) x.dropDevice();
    if (x.bat == null or slot >= x.nslots or !x.devReady()) return;
    if (sampled and x.f.after_sample == null) return;
    x.noteVerify(slot, n_rows);
    const w = x.widthOfSlot(slot);
    const ej = x.emitJForWidth(w);
    if (x.hasPortfolio()) {
        x.sendOp(&.{ gpu.GpuPass.op_arm, slot, @intCast(start), n_rows, @intFromBool(sampled), w, ej }) catch |e| {
            std.log.err("slot drafts: the arm did not reach the followers ({t})", .{e});
            return;
        };
    } else {
        x.sendOp(&.{ gpu.GpuPass.op_arm, slot, @intCast(start), n_rows, @intFromBool(sampled) }) catch |e| {
            std.log.err("slot drafts: the arm did not reach the followers ({t})", .{e});
            return;
        };
    }
    x.armed[slot] = .{ .start = start, .n = n_rows, .sampled = sampled, .width = w, .emit_j = ej };
}

pub fn dropDevice(x: *SlotPass) void {
    if (x.dl != null) x.dstats.device_dropped += 1;
    x.dl = null;
    x.armed = @splat(null);
}

/// After a row window's GPU pick (every rank): picks into the device choices; the round starts if all slots chose.
pub fn afterPick(ctx: *anyopaque, pick: fwd.Forward.PickDevice) anyerror!void {
    const x: *SlotPass = @ptrCast(@alignCast(ctx));
    const b = x.bat orelse return;
    if (pick.chain or pick.n != b.n or pick.n > 64) return;
    const r = x.f.runner;
    try r.d.check(r.d.api.cuMemcpyDtoDAsync_v2(x.dscr.?.ptr + 8 * scr_picks, pick.out, 8 * @as(usize, pick.n), r.stream.handle), "cuMemcpyDtoDAsync");
    for (&x.armed) |*am| if (am.*) |*a| if (!a.sampled) {
        a.chosen = true;
    };
    return x.tryLaunch();
}

/// After a sampled call's device choice (every rank): a sampled armed slot gets its rows; the round may start.
pub fn afterSample(ctx: *anyopaque, row0: u32, n: u32, chosen: u64, samp: ?fwd.Forward.SampleInfo) anyerror!void {
    const x: *SlotPass = @ptrCast(@alignCast(ctx));
    if (chosen == 0 or n == 0) {
        x.armed = @splat(null);
        return;
    }
    const b = x.bat orelse return;
    for (&x.armed, 0..) |*am, sl| if (am.*) |*a| if (a.sampled) {
        const pd = b.pend[sl] orelse continue;
        if (pd.stashed or pd.a != row0 or pd.n != n or pd.a + pd.n > 64) continue;
        const r = x.f.runner;
        try r.d.check(r.d.api.cuMemcpyDtoDAsync_v2(x.dscr.?.ptr + 8 * (scr_picks + pd.a), chosen, 8 * @as(usize, n), r.stream.handle), "cuMemcpyDtoDAsync");
        a.chosen = true;
        a.s = samp;
    };
    return x.tryLaunch();
}

/// The round from the window's device choices once every armed slot has its choice: accept, ingest, stage, pass.
pub fn tryLaunch(x: *SlotPass) !void {
    const b = x.bat orelse return;
    if (x.begun != null or !x.devReady()) return;
    var slots: [16]u32 = undefined;
    var k: usize = 0;
    for (x.armed[0..x.nslots], 0..) |am, sl| if (am) |a| {
        const pd = b.pend[sl] orelse continue;
        if (pd.stashed or pd.start != a.start or pd.n != a.n or pd.a + pd.n > b.n or a.n > x.one.ingest_rows) continue;
        if (!a.chosen) return; // a slot of this forward still waits for its choice
        slots[k] = @intCast(sl);
        k += 1;
    };
    if (k == 0) return;
    const d = x.dev.?;
    const f = x.f;
    const r = f.runner;
    var n: u32 = f.cfg.dspark_block;
    var ej: u32 = n;
    if (x.hasPortfolio()) {
        n = x.armed[slots[0]].?.width;
        ej = x.armed[slots[0]].?.emit_j;
        for (slots[1..k]) |sl| {
            const aw = x.armed[sl].?.width;
            if (aw < n) {
                n = aw;
                ej = x.armed[sl].?.emit_j;
            }
        }
        if (!x.hasWidth(n) or k > x.activeGroup(n)) {
            if (x.narrow > 0 and x.hasWidth(x.narrow) and k <= x.activeGroup(x.narrow)) {
                n = x.narrow;
            } else if (x.hasWidth(2) and k <= x.activeGroup(2)) {
                n = 2;
            } else if (x.hasWidth(1) and k <= x.activeGroup(1)) {
                n = 1;
            } else {
                n = f.cfg.dspark_block;
            }
            ej = x.emitJForWidth(n);
        }
        if (ej == 0 or ej > n) ej = n;
    }
    const grp = x.activeGroup(n);
    var gs0: [16][2]usize = undefined;
    const ng0 = rows.groups(k, grp, &gs0);
    const FullSlotParam = @import("dsv41_kernels").sampling.Functions.FullSlotParam;
    var fparams: [4]FullSlotParam = @splat(.{});
    var use_full = (ng0 == 1 and d.fullReady(n, k) and f.cfg.dspark_markov_rank == 256 and
        !x.draft_temp_adapt and x.draft_temp_scale > 0.0);
    if (use_full) {
        for (slots[0..k], 0..) |sl, j| {
            const am = x.armed[sl].?;
            const si = am.s orelse {
                use_full = false;
                break;
            };
            if (!am.sampled or !(si.temperature > 0.0) or si.top_k != 0 or si.min_p > 0.0) {
                use_full = false;
                break;
            }
            fparams[j] = .{
                .seed = si.seed & ((@as(u64, 1) << 63) - 1),
                .temp = si.temperature * x.draft_temp_scale,
                .top_p = resolveTopP(true, si.top_p),
                .sampled = 1,
            };
        }
    }
    const fshape: FullShape = if (use_full) resolveFullShape(x, d, n, k, fparams[0..k]) else .{ .width = n, .emit_j = n, .logit_width = n, .compact = false, .alg = 0, .key_alg = 0 };
    const eff_ej: u32 = fshape.emit_j;
    const alg: u8 = fshape.alg;
    const key_alg: u8 = fshape.key_alg;
    if (x.capture_first and d.active == .graphs) {
        // TF_DSV41_DRAFT_CAPTURE: rely only on symmetric `wasSeen` (never local cache eviction) so ranks never desync.
        for (gs0[0..ng0]) |g| {
            const k_key = passKey(key_alg, n, eff_ej, g[1] - g[0], g[0] * n);
            if (!x.wasSeen(k_key)) {
                x.armed = @splat(null);
                x.declined += 1;
                return;
            }
        }
    }
    x.armed = @splat(null);
    // the accept's inputs: the armed slots' window ids at their rows, their (first row, rows, start)
    const h: []i64 = @alignCast(std.mem.bytesAsSlice(i64, x.hscr.?.bytes[0 .. 8 * scr_len]));
    for (slots[0..k], 0..) |sl, j| {
        const pd = b.pend[sl].?;
        for (pd.ids[0..pd.n], 0..) |t, i| h[scr_ids + pd.a + i] = t;
        h[scr_segs + 3 * j ..][0..3].* = .{ pd.a, pd.n, @intCast(pd.start) };
    }
    const dev = x.dscr.?.ptr;
    // ids, then segs (the picks between them are the device's, written above)
    try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = dev, .len = 8 * scr_picks }, 0, std.mem.sliceAsBytes(h[0..scr_picks]), r.stream.handle);
    try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = dev + 8 * scr_segs, .len = 8 * (scr_acc - scr_segs) }, 0, std.mem.sliceAsBytes(h[scr_segs..scr_acc]), r.stream.handle);
    const ops = r.kernels.others(r.stream);
    try ops.dsAcceptRows(dev + 8 * scr_picks, dev + 8 * scr_ids, dev + 8 * scr_segs, k, dev + 8 * scr_acc);
    if (x.f.comm.rank() == 0 or x.f.link == null) {
        try r.d.check(r.d.api.cuMemcpyDtoHAsync_v2(x.hscr.?.bytes.ptr + 8 * scr_acc, dev + 8 * scr_acc, 8 * 3 * k, r.stream.handle), "cuMemcpyDtoHAsync");
        try x.staged.?.record(r.stream);
    }
    // each slot's whole window into its rings: overlapped from the taps mark when recorded, else here in the stream
    if (x.side != null and b.marked) {
        try x.ingestRound(slots[0..k], true);
    } else if (x.bproj != .off) {
        try x.ingestRound(slots[0..k], false);
        if (x.side) |*sd| sd.serial += 1;
    } else {
        for (slots[0..k]) |sl| {
            const pd = b.pend[sl].?;
            try x.ingestAsync(sl, pd.start, .{ .src = 0, .skip = pd.a }, pd.n);
        }
        if (x.side) |*sd| sd.serial += 1;
    }
    // the groups as devLaunchRound forms them (slots sorted, rows.groups), each staged on the device and launched
    var gs: [16][2]usize = undefined;
    const ng = rows.groups(k, grp, &gs);
    const W: u32 = f.cfg.window;
    const ring: u32 = @intCast(emit.ringRows(f.cfg));
    const s64 = r.addressOf("w.ds.i64") orelse return error.Unbound;
    const s32 = r.addressOf("w.ds.i32") orelse return error.Unbound;
    for (gs[0..ng]) |g| {
        var ms: [16]rows.Member = undefined;
        const gk = g[1] - g[0];
        const mem = h[scr_mem + 48 * (g[0] % 16) ..][0 .. 3 * gk];
        for (slots[g[0]..g[1]], ms[0..gk], 0..) |sl, *m, i| {
            m.* = .{ .slot = sl, .anchor = 0, .start = b.pend[sl].?.start, .valid = x.valid[sl] };
            mem[3 * i ..][0..3].* = .{ @intCast(g[0] + i), sl, @intCast(x.valid[sl]) };
        }
        const lay = emit.Layout.of(@intCast(gk), n, W);
        const at = g[0] * n;
        const sv = try d.statics(at / n, @intCast(lay.len64), @intCast(lay.len32));
        rows.stage(lay, n, W, ring, x.one.shape.noise, ms[0..gk], sv[0], sv[1]);
        try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = s64, .len = 8 * @as(usize, @intCast(lay.len64)) }, 0, std.mem.sliceAsBytes(sv[0]), r.stream.handle);
        try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = s32, .len = 4 * @as(usize, @intCast(lay.end32)) }, 0, std.mem.sliceAsBytes(sv[1][0..@intCast(lay.end32)]), r.stream.handle);
        const moff = 8 * (scr_mem + 48 * (g[0] % 16));
        try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = dev + moff, .len = 8 * 3 * gk }, 0, std.mem.sliceAsBytes(mem), r.stream.handle);
        try ops.dsStageRows(dev + 8 * scr_acc, dev + moff, gk, s64, s32, n, W, ring, x.one.shape.noise, .{ lay.ids, lay.positions, lay.tokens, lay.counts, lay.lo, lay.hi });
        if (use_full) try d.stageFullParams(fparams[0..gk]);
        x.stats.passes += 1;
        x.stats.slots += gk;
        x.cur_at = at;
        x.cur_k = gk;
        x.cur_width = n;
        x.cur_emit_j = eff_ej;
        x.cur_logit_width = fshape.logit_width;
        x.cur_compact = fshape.compact;
        x.cur_full = use_full;
        x.cur_full_alg = alg;
        x.cur_pos_off = @intCast(lay.positions);
        r.glue = .{ .ctx = x, .run = glueFn };
        const extra = [_]u64{ if (x.send) |sb| sb.ptr else 0, if (x.send) |sb| sb.len else 0 };
        if (use_full) {
            d.stats.full_passes += 1;
            if (fshape.compact) d.stats.full_compact_passes += 1;
        }
        try d.issueReplay(passKey(key_alg, n, eff_ej, gk, at), dsd.fingerprint(r, d, &extra), .{ .ctx = x, .run = groupBody });
        try d.settle(); // counted here on every rank (rank 0's collect does not count it again)
    }
    try d.mark();
    if (x.f.comm.rank() == 0 or x.f.link == null) {
        x.dl = .{ .k = k, .width = n, .emit_j = eff_ej, .slots = undefined, .full = use_full, .full_params = fparams };
        @memcpy(x.dl.?.slots[0..k], slots[0..k]);
    }
}

pub fn devOn(x: *const SlotPass) bool {
    const d = x.dev orelse return false;
    return d.on();
}

/// The speculative pass over several slots: every group launched (device path), collected by `collect`.
pub fn begin(p: *anyopaque, asks: []const iface.Ask) anyerror!void {
    const x = self(p);
    if (asks.len == 0 or asks.len > x.nslots) return error.Slots;
    if (x.begun != null) return error.PassBegun;
    @memcpy(x.begun_asks[0..asks.len], asks);
    if (x.dl != null and try x.takeDevice(x.begun_asks[0..asks.len])) return;
    if (!x.devOn()) {
        // the checks turned the device path off: the pass runs at `collect` (exact; only the overlap is lost)
        x.begun = .{ .n = asks.len, .width = x.f.cfg.dspark_block, .groups = undefined, .ng = 0 };
        x.begun_host = true;
        return;
    }
    try x.devLaunchRound(x.begun_asks[0..asks.len]);
}

/// `begin` over the device-launched round when its slots and (bonus, next position) match the asks; else false.
pub fn takeDevice(x: *SlotPass, asks: []const iface.Ask) !bool {
    const dl = x.dl.?;
    x.dl = null;
    for (x.order[0..asks.len], 0..) |*o, i| o.* = i;
    std.sort.insertion(usize, x.order[0..asks.len], asks, bySlot);
    var ok = asks.len == dl.k;
    if (ok) {
        try x.staged.?.synchronize(); // the accept's copy back (not the passes)
        const h: []const i64 = @alignCast(std.mem.bytesAsSlice(i64, x.hscr.?.bytes[0 .. 8 * scr_len]));
        for (x.order[0..asks.len], 0..) |i, j| {
            const a = asks[i];
            if (a.slot != dl.slots[j] or h[scr_acc + 3 * j + 1] != a.anchor or h[scr_acc + 3 * j + 2] != @as(i64, @intCast(a.start))) ok = false;
            if (dl.full) {
                if (!a.params.sampled or a.params.top_k != 0 or a.params.min_p > 0.0 or
                    a.params.seed != dl.full_params[j].seed or
                    @as(u64, @bitCast(a.params.temperature)) != @as(u64, @bitCast(dl.full_params[j].temp)) or
                    @as(u64, @bitCast(resolveTopP(true, a.params.top_p))) != @as(u64, @bitCast(dl.full_params[j].top_p)))
                {
                    ok = false;
                }
            }
        }
    }
    if (!ok) {
        x.dstats.device_dropped += 1;
        return false;
    }
    var bg: Begun = .{ .n = asks.len, .width = dl.width, .emit_j = dl.emit_j, .groups = undefined, .ng = 0, .full = dl.full };
    bg.ng = rows.groups(asks.len, x.activeGroup(dl.width), &bg.groups);
    x.begun = bg;
    x.begun_dev = true;
    x.dstats.device_starts += 1;
    if (bg.full) {
        // FULL3/FULL5 already ran the full-vocab chain + 192B DtoH inside the graphed pass!
        try x.dev.?.mark();
        return true;
    }
    // the chain after the round's passes (enqueued at the pick), the round's event re-recorded after it
    if (try x.launchChain(asks, dl.width) or x.dev.?.active == .graphs) try x.dev.?.mark();
    return true;
}

pub fn collect(p: *anyopaque, out: []iface.Proposal) anyerror!void {
    const x = self(p);
    const b = x.begun orelse return error.NoPassBegun;
    if (out.len != b.n) return error.Slots;
    if (x.begun_host) {
        x.begun = null;
        x.begun_host = false;
        errdefer {
            x.begun = b;
            x.begun_host = true;
        }
        try propose(p, x.begun_asks[0..b.n], out);
    } else try x.devFinishRound(x.begun_asks[0..b.n], out);
    x.begun_dev = false;
}

/// Every group of the round on the device in slot order; during the check passes each is waited for and checked.
pub fn devLaunchRound(x: *SlotPass, asks: []const iface.Ask) !void {
    const d = x.dev.?;
    for (x.order[0..asks.len], 0..) |*o, i| o.* = i;
    std.sort.insertion(usize, x.order[0..asks.len], asks, bySlot);
    var sls: [16]u32 = undefined;
    for (x.order[0..asks.len], 0..) |i, j| sls[j] = asks[i].slot;
    const width: u32 = if (d.stats.passes < dsd.check_passes) x.f.cfg.dspark_block else x.chooseWidthSlots(sls[0..asks.len]);
    const emit_j: u32 = x.emitJForWidth(width);
    const grp = x.activeGroup(width);
    var b: Begun = .{ .n = asks.len, .width = width, .emit_j = emit_j, .groups = undefined, .ng = 0 };
    b.ng = rows.groups(asks.len, grp, &b.groups);
    const n: usize = width;
    const FullSlotParam = @import("dsv41_kernels").sampling.Functions.FullSlotParam;
    var use_full = (b.ng == 1 and d.stats.passes >= dsd.check_passes and d.fullReady(width, asks.len) and
        x.f.cfg.dspark_markov_rank == 256 and !x.draft_temp_adapt and x.draft_temp_scale > 0.0);
    var fp: [4]FullSlotParam = @splat(.{});
    var fmsg: [4]rows.FullSlotMsg = undefined;
    if (use_full) {
        for (x.order[0..asks.len], 0..) |i, j| {
            const a = asks[i];
            if (!a.params.sampled or !(a.params.temperature > 0.0) or a.params.top_k != 0 or a.params.min_p > 0.0) {
                use_full = false;
                break;
            }
            const eff_p = resolveTopP(true, a.params.top_p);
            fp[j] = .{ .seed = a.params.seed, .temp = a.params.temperature, .top_p = eff_p, .sampled = 1 };
            fmsg[j] = .{ .seed = a.params.seed, .temp = a.params.temperature, .top_p = eff_p };
        }
    }
    b.full = use_full;
    if (!use_full) b.emit_j = width;
    if (use_full) {
        const fshape = resolveFullShape(x, d, width, asks.len, fp[0..asks.len]);
        b.emit_j = fshape.emit_j;
        var ms: [4]rows.Member = undefined;
        for (x.order[0..asks.len], ms[0..asks.len]) |i, *m| {
            const a = asks[i];
            if (a.slot >= x.nslots) return error.Slots;
            m.* = .{ .slot = a.slot, .anchor = a.anchor, .start = a.start, .valid = x.valid[a.slot] };
        }
        var buf: [4 + 6 * 4]i64 = undefined;
        try x.sendOp(try rows.proposeFullMsg(ms[0..asks.len], fmsg[0..asks.len], 0, width, fshape.emit_j, fshape.compact, &buf));
        try x.devGroupFull(ms[0..asks.len], fp[0..asks.len], 0, width, fshape.emit_j, fshape.compact);
        try d.settle();
        try d.mark();
        x.begun = b;
        return;
    }
    for (b.groups[0..b.ng], 0..) |g, gi| {
        var ms: [16]rows.Member = undefined;
        const idx = x.order[g[0]..g[1]];
        for (idx, ms[0..idx.len]) |i, *m| {
            const a = asks[i];
            if (a.slot >= x.nslots) return error.Slots;
            m.* = .{ .slot = a.slot, .anchor = a.anchor, .start = a.start, .valid = x.valid[a.slot] };
        }
        // the device path's op carries the group's first row of the round (and active width when portfolio active), last
        var buf: [4 + 3 * 16]i64 = undefined;
        const msg = try rows.proposeMsg(ms[0..idx.len], buf[0 .. 2 + 3 * 16]);
        buf[msg.len] = @intCast(g[0] * n);
        if (x.hasPortfolio()) {
            buf[msg.len + 1] = @intCast(width);
            try x.sendOp(buf[0 .. msg.len + 2]);
        } else {
            try x.sendOp(buf[0 .. msg.len + 1]);
        }
        _ = gi;
        try x.devGroup(ms[0..idx.len], g[0] * n, width);
        if (d.stats.passes < dsd.check_passes) {
            try d.mark();
            try d.wait();
            try d.check(x.last_logits, x.last_v, idx.len * n, g[0] * n);
        }
        try d.settle();
    }
    _ = try x.launchChain(asks, width);
    try d.mark();
    x.begun = b;
}

/// TF_DSV41_DRAFT_CHAIN: the round's chain on the device after its passes, slot order; false: host chain later.
pub fn launchChain(x: *SlotPass, asks: []const iface.Ask, width: u32) !bool {
    const d = x.dev orelse return false;
    const ch = d.chain orelse return false;
    var an: [16]u32 = undefined;
    var ps: [16]dspark.Params = undefined;
    for (x.order[0..asks.len], 0..) |i, j| {
        an[j] = asks[i].anchor;
        ps[j] = asks[i].params;
    }
    const launched = try ch.launch(x.f.runner, x.f.cfg, x.f.widths, x.f.opts, d.gathered.ptr, d.tailGatheredPtr(), d.mk_tail, d.world, d.k, width, x.activeGroup(width), an[0..asks.len], ps[0..asks.len]);
    // On-demand diagnostic DtoH download ONLY during the first 8 chain-check rounds (outside pass graphs!).
    if (d.active == .graphs and (!launched or ch.stats.rounds <= dsd.Chain.check_rounds)) {
        try d.downloadHost(asks.len * @as(usize, width));
    }
    return launched;
}

/// The round's results: the event waited for, each group's candidates unpacked, each slot's chain.
pub fn devFinishRound(x: *SlotPass, asks: []const iface.Ask, out: []iface.Proposal) !void {
    const d = x.dev.?;
    const b = x.begun.?;
    {
        const tw = ph.start(x.f.phases, .@"draft.wait");
        defer tw.stop();
        try d.wait();
    }
    const n: usize = b.width;
    const B: usize = x.f.cfg.dspark_block;
    const c: usize = x.f.comm.world() * x.one.k;
    const D: usize = x.f.cfg.hidden;
    if (b.full) {
        const res = d.fullResults();
        const ej: usize = if (b.emit_j > 0 and b.emit_j <= n) b.emit_j else n;
        for (x.order[0..b.n], 0..) |i, j| {
            const a = asks[i];
            const o = out[i];
            if (o.drafts.len != B or o.conf.len != B) return error.CandidateWidth;
            for (o.drafts[0..ej], res.draft[j * n ..][0..ej]) |*t, v| t.* = @intCast(v);
            if (x.one.conf != null) @memcpy(o.conf[0..ej], res.conf[j * n ..][0..ej]) else @memset(o.conf[0..ej], 0.5);
            x.recordConf(a.slot, @intCast(ej), o.conf[0..ej]);
            if (ej < B) {
                @memset(o.drafts[ej..B], o.drafts[ej - 1]);
                @memset(o.conf[ej..B], 0.0);
            }
            if (o.margin) |mg| {
                if (mg.len == B) {
                    @memcpy(mg[0..ej], res.margin[j * n ..][0..ej]);
                    if (ej < B) @memset(mg[ej..B], -1.0);
                } else @memset(mg, -1.0);
            }
            if (o.emc) |em| @memset(em, .{});
        }
        x.begun = null;
        return;
    }
    if (d.chain) |ch| if (ch.launched == b.n) {
        try x.chainResults(ch, asks, out, b);
        x.begun = null;
        return;
    };
    for (b.groups[0..b.ng]) |g| {
        const at = g[0] * n;
        const R = (g[1] - g[0]) * n;
        try d.unpack(R, at, x.f.cfg.vocab, x.cand[at * c ..], x.cval[at * c ..], if (x.one.conf != null) x.hid[at * D ..] else null);
    }
    var scratch = std.heap.ArenaAllocator.init(x.gpa);
    defer scratch.deinit();
    const tc = ph.start(x.f.phases, .@"draft.chain");
    defer tc.stop();
    // rows of the round are in sorted-slot order: the j-th sorted ask's rows at j x n
    for (x.order[0..b.n], 0..) |i, j| {
        const a = asks[i];
        const o = out[i];
        if (o.drafts.len != B or o.conf.len != B) return error.CandidateWidth;
        const cd = x.cand[j * n * c ..][0 .. n * c];
        const cv = x.cval[j * n * c ..][0 .. n * c];
        try dspark.chain(scratch.allocator(), x.one.markov, cd, cv, c, a.anchor, a.params, if (x.one.conf != null) x.hid[j * n * D ..][0 .. n * D] else null, o.drafts[0..n], o.conf[0..n]);
        x.recordConf(a.slot, @intCast(n), o.conf[0..n]);
        if (n < B) {
            @memset(o.drafts[n..B], o.drafts[n - 1]);
            @memset(o.conf[n..B], 0.0);
        }
        if (o.margin) |mg| @memset(mg, -1.0);
        if (o.emc) |em| @memset(em, .{});
        if (o.cand) |t| {
            if (t.len != B * c) return error.CandidateWidth;
            @memcpy(t[0 .. n * c], cd);
            if (n < B) @memset(t[n * c ..], -1);
        }
        if (o.base) |t| {
            if (t.len != B * c) return error.CandidateWidth;
            @memcpy(t[0 .. n * c], cv);
            if (n < B) @memset(t[n * c ..], -std.math.inf(f32));
        }
    }
    x.begun = null;
}

/// The device chain's drafts and confidences into each ask's proposal; a tree's candidates and base logits too.
pub fn chainResults(x: *SlotPass, ch: *dsd.Chain, asks: []const iface.Ask, out: []iface.Proposal, b: Begun) !void {
    const tc = ph.start(x.f.phases, .@"draft.chain");
    defer tc.stop();
    const n: usize = b.width;
    const B: usize = x.f.cfg.dspark_block;
    const c: usize = x.f.comm.world() * x.one.k;
    const res = ch.results();
    var trees = false;
    for (out) |o| trees = trees or o.cand != null or o.base != null;
    // the first rounds: the host's chain over the same candidates too (a near tie may differ by fp32 order)
    const checking = ch.stats.rounds <= dsd.Chain.check_rounds;
    const D: usize = x.f.cfg.hidden;
    if (trees and !checking and x.dev.?.active == .graphs) {
        try x.dev.?.downloadHost(b.n * n);
        try x.dev.?.mark();
        try x.dev.?.wait();
    }
    if (trees or checking) for (b.groups[0..b.ng]) |g| {
        const at = g[0] * n;
        try x.dev.?.unpack((g[1] - g[0]) * n, at, x.f.cfg.vocab, x.cand[at * c ..], x.cval[at * c ..], if (checking and x.one.conf != null) x.hid[at * D ..] else null);
    };
    if (checking) {
        var scratch = std.heap.ArenaAllocator.init(x.gpa);
        defer scratch.deinit();
        var drafts: [64]u32 = undefined;
        var conf: [64]f32 = undefined;
        for (x.order[0..b.n], 0..) |i, j| {
            const a = asks[i];
            var cp = a.params;
            if (ch.has_emc and cp.sampled and cp.top_k == 0 and cp.min_p <= 0.0) {
                cp.seed ^= @import("dsv41_kernels").sampling.Functions.emc_draft_salt;
            }
            try dspark.chain(scratch.allocator(), x.one.markov, x.cand[j * n * c ..][0 .. n * c], x.cval[j * n * c ..][0 .. n * c], c, a.anchor, cp, if (x.one.conf != null) x.hid[j * n * D ..][0 .. n * D] else null, drafts[0..n], conf[0..n]);
            for (drafts[0..n], res.draft[j * n ..][0..n]) |h, d| {
                ch.checked += 1;
                if (h != @as(u32, @intCast(d))) ch.differ += 1;
            }
        }
        if (ch.stats.rounds == dsd.Chain.check_rounds) ch.verdict();
    }
    for (x.order[0..b.n], 0..) |i, j| {
        const a = asks[i];
        const o = out[i];
        if (o.drafts.len != B or o.conf.len != B) return error.CandidateWidth;
        for (o.drafts[0..n], res.draft[j * n ..][0..n]) |*t, v| t.* = @intCast(v);
        if (ch.conf) @memcpy(o.conf[0..n], res.conf[j * n ..][0..n]) else @memset(o.conf[0..n], 0.5);
        x.recordConf(a.slot, @intCast(n), o.conf[0..n]);
        if (n < B) {
            @memset(o.drafts[n..B], o.drafts[n - 1]);
            @memset(o.conf[n..B], 0.0);
        }
        if (o.margin) |mg| {
            if (ch.has_margin and mg.len == B) {
                @memcpy(mg[0..n], res.margin[j * n ..][0..n]);
                if (n < B) @memset(mg[n..B], -1.0);
            } else @memset(mg, -1.0);
        }
        if (o.emc) |em| {
            if (ch.emcResults()) |er| {
                if (em.len == B) {
                    const src_bytes = std.mem.sliceAsBytes(er[j * n ..][0..n]);
                    @memcpy(std.mem.sliceAsBytes(em[0..n]), src_bytes);
                    if (n < B) @memset(em[n..B], .{});
                } else @memset(em, .{});
            } else @memset(em, .{});
        }
        if (o.cand) |t| {
            if (t.len != B * c) return error.CandidateWidth;
            @memcpy(t[0 .. n * c], x.cand[j * n * c ..][0 .. n * c]);
            if (n < B) @memset(t[n * c ..], -1);
        }
        if (o.base) |t| {
            if (t.len != B * c) return error.CandidateWidth;
            @memcpy(t[0 .. n * c], x.cval[j * n * c ..][0 .. n * c]);
            if (n < B) @memset(t[n * c ..], -std.math.inf(f32));
        }
    }
    ch.launched = 0;
}

/// One group on the device: statics from its pinned region (no sync), the pass; candidates land at round row `at`.
pub fn devGroup(x: *SlotPass, ms: []const rows.Member, at: usize, width: u32) !void {
    const d = x.dev.?;
    const f = x.f;
    const n: u32 = width;
    const lay = emit.Layout.of(@intCast(ms.len), n, f.cfg.window);
    const sv = try d.statics(at / @as(usize, n), @intCast(lay.len64), @intCast(lay.len32));
    rows.stage(lay, n, f.cfg.window, @intCast(emit.ringRows(f.cfg)), x.one.shape.noise, ms, sv[0], sv[1]);
    const r = f.runner;
    try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = r.addressOf("w.ds.i64") orelse return error.Unbound, .len = 8 * @as(usize, @intCast(lay.len64)) }, 0, std.mem.sliceAsBytes(sv[0]), r.stream.handle);
    try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = r.addressOf("w.ds.i32") orelse return error.Unbound, .len = 4 * @as(usize, @intCast(lay.end32)) }, 0, std.mem.sliceAsBytes(sv[1][0..@intCast(lay.end32)]), r.stream.handle);
    x.stats.passes += 1;
    x.stats.slots += ms.len;
    x.cur_at = at;
    x.cur_width = n;
    x.cur_emit_j = n;
    x.cur_logit_width = n;
    x.cur_compact = false;
    x.cur_full = false;
    x.cur_pos_off = @intCast(lay.positions);
    r.glue = .{ .ctx = x, .run = glueFn };
    const extra = [_]u64{ if (x.send) |b| b.ptr else 0, if (x.send) |b| b.len else 0 };
    x.cur_k = ms.len;
    const key = passKey(0, n, n, ms.len, at);
    try d.issue(key, dsd.fingerprint(r, d, &extra), .{ .ctx = x, .run = groupBody });
    if (x.capture_first and d.active == .graphs and d.cache.has(key)) x.markSeen(key);
}

/// One FULL group on the device: statics + FullSlotParam staged, full-vocab chain graphed inside ds_out.
pub fn devGroupFull(x: *SlotPass, ms: []const rows.Member, fparams: []const @import("dsv41_kernels").sampling.Functions.FullSlotParam, at: usize, width: u32, emit_j: u32, compact_req: bool) !void {
    const d = x.dev.?;
    const f = x.f;
    const n: u32 = width;
    const ej: u32 = if (emit_j > 0 and emit_j <= n) emit_j else n;
    const compact = compact_req and d.fullCompactReady() and x.compact_w3j2 != null and n == 3 and ej == 2 and ms.len <= x.compact_w3j2.?.len;
    if (compact_req and !compact) return error.Shape;
    const lay = emit.Layout.of(@intCast(ms.len), n, f.cfg.window);
    const sv = try d.statics(at / @as(usize, n), @intCast(lay.len64), @intCast(lay.len32));
    rows.stage(lay, n, f.cfg.window, @intCast(emit.ringRows(f.cfg)), x.one.shape.noise, ms, sv[0], sv[1]);
    const r = f.runner;
    try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = r.addressOf("w.ds.i64") orelse return error.Unbound, .len = 8 * @as(usize, @intCast(lay.len64)) }, 0, std.mem.sliceAsBytes(sv[0]), r.stream.handle);
    try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = r.addressOf("w.ds.i32") orelse return error.Unbound, .len = 4 * @as(usize, @intCast(lay.end32)) }, 0, std.mem.sliceAsBytes(sv[1][0..@intCast(lay.end32)]), r.stream.handle);
    try d.stageFullParams(fparams);
    x.stats.passes += 1;
    x.stats.slots += ms.len;
    x.cur_at = at;
    x.cur_width = n;
    const alg: u8 = fullAlg(d, fparams);
    const key_alg: u8 = alg | (if (compact) @as(u8, 0x8) else 0);
    x.cur_emit_j = ej;
    x.cur_logit_width = if (compact) ej else n;
    x.cur_compact = compact;
    x.cur_full = true;
    x.cur_full_alg = alg;
    x.cur_pos_off = @intCast(lay.positions);
    r.glue = .{ .ctx = x, .run = glueFn };
    const extra = [_]u64{ if (x.send) |b| b.ptr else 0, if (x.send) |b| b.len else 0 };
    x.cur_k = ms.len;
    const key = passKey(key_alg, n, ej, ms.len, at);
    d.stats.full_passes += 1;
    if (compact) d.stats.full_compact_passes += 1;
    try d.issue(key, dsd.fingerprint(r, d, &extra), .{ .ctx = x, .run = groupBody });
    if (x.capture_first and d.active == .graphs and d.cache.has(key)) x.markSeen(key);
}

/// A pass's graph key: alg:4 | width:4 | emit_j:4 | k:8 | at:12.
pub fn passKey(alg: u8, width: u32, emit_j: u32, k: usize, at: usize) u32 {
    return @intCast((@as(u32, alg & 0xF) << 28) | ((width & 0xF) << 24) | ((emit_j & 0xF) << 20) | ((@as(u32, @intCast(k)) & 0xFF) << 12) | (@as(u32, @intCast(at)) & 0xFFF));
}

pub fn wasSeen(x: *const SlotPass, key: u32) bool {
    return std.mem.indexOfScalar(u32, x.seen[0..x.nseen], key) != null;
}

pub fn markSeen(x: *SlotPass, key: u32) void {
    if (x.wasSeen(key) or x.nseen == x.seen.len) return;
    x.seen[x.nseen] = key;
    x.nseen += 1;
}

pub fn groupBody(ctx: *anyopaque, stream: cuda.Stream) anyerror!void {
    const x: *SlotPass = @ptrCast(@alignCast(ctx));
    _ = stream;
    const pg = if (x.cur_compact and x.compact_w3j2 != null)
        x.compact_w3j2.?[x.cur_k - 1]
    else if (x.cur_width < x.programs_by_w.len and x.programs_by_w[x.cur_width] != null)
        x.programs_by_w[x.cur_width].?[x.cur_k - 1]
    else
        x.programs[x.cur_k - 1];
    const r = x.f.runner;
    const old_rows = r.rows;
    defer r.rows = old_rows;
    r.rows = @intCast(x.cur_k * x.cur_width);
    try r.window(pg);
}

// glue ---------------------------------------------------------------------------------------------------------

pub fn device(x: *SlotPass, slot: *?cuda.DeviceBuffer, bytes: usize) !u64 {
    return @import("grow_device.zig").grow(slot, x.f.runner.d, bytes);
}

pub fn numel(t: calls.Tensor) usize {
    var n: usize = 1;
    for (t.shape) |d| n *= @intCast(d);
    return n;
}

/// dspark_gpu.zig's glue steps at the pass's rows (`R`: every slot's).
pub fn glueFn(ctx: *anyopaque, r: *run.Runner, c: *const calls.Call) anyerror!void {
    const x: *SlotPass = @ptrCast(@alignCast(ctx));
    const step = c.name["glue.".len..];
    const s = r.stream.handle;
    const k = r.kernels.others(r.stream);
    const comm = x.f.comm;
    const D: usize = x.f.cfg.hidden;
    const Wd: usize = comm.world();
    if (std.mem.eql(u8, step, "ds_embed")) {
        const n: usize = numel(c.args[2].arg.t);
        const vocab_part = try @import("partition.zig").share(x.f.cfg.vocab, comm.rank(), Wd);
        const V: usize = vocab_part.len;
        const embed = r.weights.get("embed") orelse return error.MissingWeight;
        const rws = try x.device(&x.send, 2 * n * D);
        try k.embedSend(try r.tensorAddr(c.args[2].arg.t), n, embed.ptr, @intCast(vocab_part.lo), V, D, rws);
        const recv = try r.tensorAddr(c.args[1].arg.t);
        try comm.allGather(rws, recv, n * D, .bf16, s);
        return k.embedSum(recv, Wd, n, D, try r.tensorAddr(c.args[0].arg.t));
    }
    if (std.mem.eql(u8, step, "exchange")) {
        const part = c.args[0].arg.t;
        return comm.allGather(try r.tensorAddr(part), try r.tensorAddr(c.args[1].arg.t), numel(part), .bf16, s);
    }
    if (std.mem.eql(u8, step, "exchange_f32")) {
        const part = c.args[0].arg.t;
        const n = numel(part);
        const half = try x.device(&x.send, 2 * n);
        try k.castBf16(try r.tensorAddr(part), half, n);
        return comm.allGather(half, try r.tensorAddr(c.args[1].arg.t), n, .bf16, s);
    }
    if (std.mem.eql(u8, step, "widen"))
        return k.widenF32(try r.tensorAddr(c.args[0].arg.t), try r.tensorAddr(c.args[1].arg.t), numel(c.args[0].arg.t));
    if (std.mem.eql(u8, step, "ds_compact_final")) {
        const S: usize = x.cur_k;
        const W: usize = x.cur_width;
        const J: usize = x.cur_emit_j;
        try k.dsCompactFinal(
            try r.tensorAddr(c.args[0].arg.t), try r.tensorAddr(c.args[1].arg.t),
            try r.tensorAddr(c.args[2].arg.t), try r.tensorAddr(c.args[3].arg.t),
            try r.tensorAddr(c.args[4].arg.t), try r.tensorAddr(c.args[5].arg.t),
            try r.tensorAddr(c.args[6].arg.t), try r.tensorAddr(c.args[7].arg.t),
            try r.tensorAddr(c.args[8].arg.t), try r.tensorAddr(c.args[9].arg.t),
            S, W, J, D,
        );
        r.rows = @intCast(S * J);
        return;
    }
    if (std.mem.eql(u8, step, "ds_out")) {
        if (x.dev) |dv| if (dv.on()) {
            x.last_logits = try r.tensorAddr(c.args[0].arg.t);
            x.last_v = @intCast(c.args[0].arg.t.shape[1]);
            if (x.cur_full) {
                return dv.launchFull(r, c.args[0].arg.t, c.args[1].arg.t, x.cur_k, x.cur_width, x.cur_logit_width, x.cur_emit_j, x.cur_full_alg, x.cur_pos_off, x.f.cfg.vocab, x.f.cfg.dspark_markov_rank);
            }
            return dv.launchWidth(r, c.args[0].arg.t, c.args[1].arg.t, @intCast(c.args[0].arg.t.shape[0]), x.cur_at, x.cur_width, x.f.cfg.vocab, x.f.cfg.dspark_markov_rank);
        };
        return x.hostStep(r, c.args[0].arg.t, c.args[1].arg.t);
    }
    return error.GlueNotBuilt;
}

/// The host step over the pass's rows: each rank's best k a row, lists gathered, head hidden for confidences.
pub fn hostStep(x: *SlotPass, r: *run.Runner, logits_t: calls.Tensor, hid_t: calls.Tensor) !void {
    const th = ph.start(x.f.phases, .@"draft.host");
    defer th.stop();
    const comm = x.f.comm;
    const R: usize = @intCast(logits_t.shape[0]);
    const V: usize = @intCast(logits_t.shape[1]);
    const D: usize = x.f.cfg.hidden;
    const k: usize = x.one.k;
    const Wd: usize = comm.world();
    const logits = x.logits[0 .. R * V];
    const hid16 = x.hid16[0 .. R * D];
    try r.stream.synchronize();
    try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = try r.tensorAddr(logits_t), .len = 4 * logits.len }, 0, std.mem.sliceAsBytes(logits));
    try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = try r.tensorAddr(hid_t), .len = 2 * hid16.len }, 0, std.mem.sliceAsBytes(hid16));
    for (hid16, x.hid[0 .. R * D]) |b, *h| h.* = dspark.bf16(b);
    const packed_ = x.packed_[0 .. R * 2 * k];
    const id0: u32 = (try @import("partition.zig").share(x.f.cfg.vocab, comm.rank(), Wd)).lo;
    for (0..R) |i| {
        const row = packed_[i * 2 * k ..][0 .. 2 * k];
        try dspark.candidates(x.gpa, logits[i * V ..][0..V], id0, x.ids, row[0..k]);
        for (x.ids, row[k..]) |id, *o| o.* = @bitCast(id);
    }
    const bytes = 4 * packed_.len;
    const src = try x.device(&x.send, bytes);
    const dst = try x.device(&x.gathered, bytes * Wd);
    try cuda.DeviceBuffer.uploadAsync(.{ .d = r.d, .ptr = src, .len = bytes }, 0, std.mem.sliceAsBytes(packed_), r.stream.handle);
    try comm.allGather(src, dst, packed_.len, .f32, r.stream.handle);
    try r.stream.synchronize();
    const all = x.all[0 .. packed_.len * Wd];
    try cuda.DeviceBuffer.download(.{ .d = r.d, .ptr = dst, .len = 4 * all.len }, 0, std.mem.sliceAsBytes(all));
    rows.ungather(all, Wd, R, k, x.cand, x.cval);
    try gpu.checkCandidates(x.cand[0 .. R * Wd * k], x.f.cfg.vocab); // the pass's rows (x.cand holds the most)
}
