//! TF_DSV41_PROMPT_PROF: where a prompt's time went, its Engram rows by origin, and the lines it logs.
const std = @import("std");
const host = @import("dsv41");
const forward = @import("forward.zig");

const Config = host.config.Config;
const tensorops = @import("exl3_proj").exl3_tensorops;
const tensorops_moe = @import("exl3_proj").exl3_tensorops_moe;
const ozaki = @import("exl3_proj").exl3_ozaki;
const ozaki_moe = @import("exl3_proj").exl3_ozaki_moe;
var reported: tensorops.Stats = .{};

pub const OzRef = struct {
    dense: ?*const ozaki.Pipelines = null,
    dense_small: ?*const ozaki.small.Pipelines = null,
    moe: ?*const ozaki_moe.Pipelines = null,
    moe_small: ?*const ozaki_moe.small.Pipelines = null,
};
var moe_reported: tensorops_moe.Stats = .{};

/// Where a prompt's time went: host fills, host encoding, host waits, GPU time, the Engram rows (TF_DSV41_PROMPT_PROF).
pub const Prof = struct {
    prep_ns: u64 = 0,
    enc_ns: u64 = 0,
    stall_ns: u64 = 0,
    gpu_s: f64 = 0,
    chunks: u32 = 0,
    /// the prompt's start, its first commit after it, and the first chunk's Engram reads queued (hashes included)
    t0: u64 = 0,
    first_ns: u64 = 0,
    issue_ns: u64 = 0,
    eng: [host.engram_host.max_layers]Eng = @splat(.{}),
    /// the decoder's cone: wall and GPU time
    dec_ns: u64 = 0,
    dec_gpu_s: f64 = 0,
    /// the decoder's commits to their GPU starts; the encoder's buffers' waits past their commits and predecessors
    dec_late_s: f64 = 0,
    enc_late_s: f64 = 0,
    oz_start: ozaki.Stats = .{},
    oz_moe_start: ozaki_moe.Stats = .{},
    oz_lossy_start: u32 = 0,
    oz_fixup_start: u32 = 0,
    oz_moe_lossy_start: u32 = 0,
    oz_moe_fixup_start: u32 = 0,

    pub fn ozOf(x3: anytype) OzRef {
        if (x3) |*q| return .{
            .dense = if (q.ozaki) |*o| o else null,
            .dense_small = q.ozakiSmall(),
            .moe = if (q.ozaki_moe) |*m| m else null,
            .moe_small = q.ozakiMoeSmall(),
        };
        return .{};
    }

    pub fn begin(oz_p: OzRef) Prof {
        return .{
            .t0 = now(),
            .oz_start = ozaki.stats(),
            .oz_moe_start = ozaki_moe.stats(),
            .oz_lossy_start = if (oz_p.dense) |o| o.lossyRows() else 0,
            .oz_fixup_start = if (oz_p.dense_small) |o| o.fixupRows() else 0,
            .oz_moe_lossy_start = if (oz_p.moe) |m| m.lossyRows() else 0,
            .oz_moe_fixup_start = if (oz_p.moe_small) |m| m.fixupSlots() else 0,
        };
    }

    pub fn report(f: *const Prof, c: *const Config, oz_p: OzRef, rows: usize, total_ns: u64) void {
        logLines(f, c, oz_p, rows, total_ns);
    }

    pub fn mergePrep(f: *Prof, o: *const Prof) void {
        f.prep_ns += o.prep_ns;
        for (&f.eng, o.eng) |*d, s| {
            d.ns += s.ns;
            d.wait_ns += s.wait_ns;
            d.lookups += s.lookups;
            d.hits += s.hits;
            d.waited += s.waited;
            d.misses += s.misses;
            d.decode_ns += s.decode_ns;
            d.settle_ns += s.settle_ns;
        }
    }
};

const Stats = host.engram_rows.Stats;

/// An Engram layer's rows over a prompt: host time, the reader's wait, lookups, and their unique rows by origin.
pub const Eng = struct {
    ns: u64 = 0,
    wait_ns: u64 = 0,
    lookups: u64 = 0,
    hits: u64 = 0,
    waited: u64 = 0,
    misses: u64 = 0,
    decode_ns: u64 = 0,
    settle_ns: u64 = 0,

    pub fn add(e: *Eng, ns: u64, s0: Stats, s1: Stats, lookups: u64) void {
        e.ns += ns;
        e.lookups += lookups;
        e.hits += s1.hits - s0.hits;
        e.misses += s1.misses - s0.misses;
        if (@hasField(Stats, "waited")) {
            e.waited += s1.waited - s0.waited;
            e.wait_ns += s1.wait_ns - s0.wait_ns;
        }
        if (@hasField(Stats, "decode_ns")) {
            e.decode_ns += s1.decode_ns - s0.decode_ns;
            e.settle_ns += s1.settle_ns - s0.settle_ns;
        }
    }
};

pub fn statsOf(lookup: ?forward.Lookup) Stats {
    const l = lookup orelse return .{};
    return if (l.stats) |s| s.* else .{};
}

pub fn now() u64 {
    var t: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &t);
    return @as(u64, @intCast(t.sec)) * std.time.ns_per_s + @as(u64, @intCast(t.nsec));
}

fn ms(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e6;
}

fn logLines(f: *const Prof, c: *const Config, oz_p: OzRef, rows: usize, total_ns: u64) void {
    const log = std.log.scoped(.dsv41);
    log.info("prompt {d} rows: {d:.0} ms, encoder {d} chunks: gpu {d:.0} ms, host fill {d:.0} ms, host encode {d:.0} ms, host wait {d:.0} ms, buffers started {d:.1} ms late", .{ rows, ms(total_ns), f.chunks, f.gpu_s * 1e3, ms(f.prep_ns), ms(f.enc_ns), ms(f.stall_ns), f.enc_late_s * 1e3 });
    log.info("prompt {d} rows: first commit at {d:.1} ms, Engram reads queued in {d:.1} ms; decoder {d:.0} ms, gpu {d:.0} ms, started {d:.1} ms after its commit", .{ rows, ms(f.first_ns), ms(f.issue_ns), ms(f.dec_ns), f.dec_gpu_s * 1e3, f.dec_late_s * 1e3 });
    if (tensorops.loaded()) {
        const got = tensorops.stats();
        const moe = tensorops_moe.stats();
        log.info("prompt {d} rows: exl3 tensorops launches {d}, exact fallbacks {d}; moe launches {d}, fallbacks {d} since the last report", .{ rows, got.tensorops -| reported.tensorops, got.fallback -| reported.fallback, moe.tensorops -| moe_reported.tensorops, moe.fallback -| moe_reported.fallback });
        reported = got;
        moe_reported = moe;
    }
    const oz = ozaki.stats();
    const dh = oz.hits -| f.oz_start.hits;
    const ds = oz.small_hits -| f.oz_start.small_hits;
    const df = oz.fallbacks -| f.oz_start.fallbacks;
    const dtc = oz.tail_calls -| f.oz_start.tail_calls;
    const dtr = oz.tail_row_ops -| f.oz_start.tail_row_ops;
    const dl = (if (oz_p.dense) |o| o.lossyRows() else 0) -| f.oz_lossy_start;
    const dfx = (if (oz_p.dense_small) |o| o.fixupRows() else 0) -| f.oz_fixup_start;
    const ozm = ozaki_moe.stats();
    const mh = ozm.hits -| f.oz_moe_start.hits;
    const ms_h = ozm.small_hits -| f.oz_moe_start.small_hits;
    const mf = ozm.fallbacks -| f.oz_moe_start.fallbacks;
    const ml = (if (oz_p.moe) |m| m.lossyRows() else 0) -| f.oz_moe_lossy_start;
    const mfx = (if (oz_p.moe_small) |m| m.fixupSlots() else 0) -| f.oz_moe_fixup_start;
    if (dh != 0 or ds != 0 or df != 0 or dtc != 0 or dl != 0 or dfx != 0 or mh != 0 or ms_h != 0 or mf != 0 or ml != 0 or mfx != 0) {
        log.info("prompt {d} rows: ozaki dense {d}, tail_calls {d} ({d} row-ops), small {d}, fallbacks {d}, lossy {d}, small_fixup {d}; moe b2 {d}, small {d}, fallbacks {d}, lossy {d}, small_fixup {d}", .{ rows, dh, dtc, dtr, ds, df, dl, dfx, mh, ms_h, mf, ml, mfx });
    }
    for (c.engram_layers.items(), 0..) |layer, li| {
        const e = f.eng[li];
        log.info("prompt Engram layer {d}: {d} lookups, unique rows {d} cached, {d} read ahead, {d} read late; host {d:.1} ms: waited {d:.1}, decoded {d:.1}, settled {d:.1}", .{ layer, e.lookups, e.hits, e.waited, e.misses, ms(e.ns), ms(e.wait_ns), ms(e.decode_ns), ms(e.settle_ns) });
    }
}
