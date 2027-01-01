//! Owned device tables and shared scratch buffers for routed FITQ MoE layers (fitq_moe.zig).
const std = @import("std");
const Driver = @import("driver.zig").Driver;
const Stream = @import("stream.zig").Stream;
const DeviceBuffer = @import("memory.zig").DeviceBuffer;
const host_wait = @import("host_wait.zig");
const host = @import("fitq_plan.zig");
const rules = @import("fitq_moe_rules.zig");
const moe = @import("fitq_moe.zig");

const ks_slots = 1024;

/// Owned device tables for one routed FITQ layer.
pub const Owned = struct {
    layer: moe.Layer,
    buf: DeviceBuffer,

    pub fn init(d: *const Driver, s: Stream, gpa: std.mem.Allocator, gu: []const host.Matrix, gu_signs: []const u64, dn: []const host.Matrix, dn_signs: []const u64) !Owned {
        var gk = try moe.kindShape(gu, gu_signs, true);
        var dk = try moe.kindShape(dn, dn_signs, false);
        if (gu.len != dn.len or gk.n % 2 != 0 or gk.n / 2 != dk.k or dk.n != gk.k or gk.n / 2 % 4 != 0 or dk.n % 4 != 0) return error.FitqShape;
        const e = gu.len;
        var mix: moe.Mix = .{ .gu = undefined, .ngu = 0, .dn = undefined, .ndn = 0, .gu_of = 0, .dn_of = 0 };
        const of = try gpa.alloc(u8, 2 * e);
        defer gpa.free(of);
        mix.ngu = try rules.codeGroups(gu, &mix.gu, of[0..e]);
        mix.ndn = try rules.codeGroups(dn, &mix.dn, of[e..]);
        const mixed = mix.ngu > 1 or mix.ndn > 1;
        const words = (dk.k + 31) / 32;
        const wbytes = 2 * e * @sizeOf(moe.W);
        const sbytes = if (dk.rot_in > 1) e * words * 4 else 0;
        const obytes = if (mixed) 2 * e else 0;
        var buf = try DeviceBuffer.alloc(d, wbytes + sbytes + obytes);
        errdefer buf.free();
        const ws = try gpa.alloc(moe.W, 2 * e);
        defer gpa.free(ws);
        for (ws[0..e], gu) |*w, m| w.* = try moe.weight(m);
        for (ws[e..], dn) |*w, m| w.* = try moe.weight(m);
        try buf.upload(0, std.mem.sliceAsBytes(ws));
        if (sbytes > 0) for (dn_signs, 0..) |sg, i| try buf.copyFrom(wbytes + i * words * 4, sg, words * 4, s.handle);
        if (mixed) try buf.upload(wbytes + sbytes, of);
        var waiter: host_wait.Waiter = .{};
        defer waiter.deinit();
        try waiter.synchronize(s);
        gk.signs = gu_signs[0];
        gk.w = buf.ptr;
        dk.w = buf.ptr + e * @sizeOf(moe.W);
        if (sbytes > 0) {
            dk.signs = buf.ptr + wbytes;
            dk.sstride = words;
        }
        if (mixed) {
            mix.gu_of = buf.ptr + wbytes + sbytes;
            mix.dn_of = mix.gu_of + e;
        }
        const pp = rules.layerPromptPairs(gu, dn, dk.n, dk.k);
        const qp = rules.layerQuarterPairs(gu, dn, dk.n, dk.k);
        return .{ .layer = .{
            .experts = @intCast(e),
            .gu = gk,
            .dn = dk,
            .width = dk.k,
            .dims = dk.n,
            .mix = if (mixed) mix else null,
            .prompt_pairs = pp,
            .item_from = if (pp != 0) rules.itemRowsAt(dk.n, dk.k) else rules.item_rows,
            .verify_upto = rules.layerVerifyRows(gu, dn, dk.n),
            .quarter_from = qp[0],
            .quarter_upto = qp[1],
        }, .buf = buf };
    }

    pub fn free(o: *Owned) void {
        o.buf.free();
    }
};

/// Shared device scratch for routed FITQ layers up to `cap` token rows.
pub const Work = struct {
    buf: DeviceBuffer,
    cap: u32,
    slots: u32,
    experts: u32,
    width: u32,
    dims: u32,
    off: [18]usize,
    nseg: u32 = 0,

    pub const Part = enum(u5) { xin, amax_in, sum_in, hgu, act, xdn, amax_dn, sum_dn, hdn, tok, sidx, segs_gu, segs_dn, ks_acc, ks_cnt, mix, mix_segs_gu, mix_segs_dn };

    pub fn init(d: *const Driver, cap: u32, slots: u32, experts: u32, width: u32, dims: u32) !Work {
        if (cap == 0 or slots == 0 or experts == 0 or width % 16 != 0 or dims % 16 != 0) return error.FitqShape;
        const pairs: usize = @as(usize, cap) * slots;
        const nseg = rules.items(cap, slots, experts);
        const lens = [18]usize{
            @as(usize, cap) * host.rowPitch(dims),
            cap * 4,
            cap * 4,
            pairs * 2 * width * 2,
            pairs * width * 2,
            pairs * host.rowPitch(width),
            pairs * 4,
            pairs * 4,
            pairs * dims * 2,
            pairs * 4,
            pairs * 4,
            nseg * @sizeOf(host.Seg),
            nseg * @sizeOf(host.Seg),
            ks_slots * host.decode_rows * 128 * 4,
            ks_slots * 4,
            rules.mixBytes(nseg),
            rules.mix_max * nseg * @sizeOf(host.Seg),
            rules.mix_max * nseg * @sizeOf(host.Seg),
        };
        var w: Work = .{ .buf = undefined, .cap = cap, .slots = slots, .experts = experts, .width = width, .dims = dims, .off = undefined, .nseg = @intCast(nseg) };
        var pos: usize = 256;
        for (lens, &w.off) |len, *o| {
            o.* = pos;
            pos = std.mem.alignForward(usize, pos + len, 256);
        }
        w.buf = try DeviceBuffer.alloc(d, pos);
        errdefer w.buf.free();
        const ks_cnt: DeviceBuffer = .{ .d = d, .ptr = w.at(.ks_cnt), .len = ks_slots * 4, .borrowed = true };
        try ks_cnt.fill8(0, null);
        return w;
    }

    pub fn free(w: *Work) void {
        w.buf.free();
    }

    pub fn at(w: *const Work, p: Part) u64 {
        return w.buf.ptr + w.off[@backingInt(p)];
    }

    pub fn mixItems(w: *const Work, down: bool, g: usize) u64 {
        const slot: u64 = @as(u64, @intFromBool(down)) * rules.mix_max + @as(u64, @intCast(g));
        return w.at(.mix) + slot * @as(u64, w.nseg) * 12;
    }

    pub fn mixCounts(w: *const Work, down: bool, g: usize) u64 {
        const slot: u64 = @as(u64, @intFromBool(down)) * rules.mix_max + @as(u64, @intCast(g));
        return w.at(.mix) + 2 * rules.mix_max * @as(u64, w.nseg) * 12 + slot * 8;
    }

    /// Packed 4B-per-item buffers for `tf_fitq_moe_mix_plan` (carved inside existing `Part.mix`).
    pub fn mixPlanItems(w: *const Work, down: bool) u64 {
        const side_slot: u64 = @as(u64, @intFromBool(down)) * rules.mix_max;
        return w.at(.mix) + side_slot * @as(u64, w.nseg) * 4;
    }

    pub fn mixPlanCounts(w: *const Work, down: bool) u64 {
        const side_slot: u64 = @as(u64, @intFromBool(down)) * rules.mix_max;
        return w.at(.mix) + 2 * rules.mix_max * @as(u64, w.nseg) * 4 + side_slot * 4;
    }

    pub fn mixSegs(w: *const Work, down: bool, g: usize) u64 {
        const base = w.at(if (down) .mix_segs_dn else .mix_segs_gu);
        return base + @as(u64, @intCast(g)) * @as(u64, w.nseg) * @sizeOf(host.Seg);
    }
};
