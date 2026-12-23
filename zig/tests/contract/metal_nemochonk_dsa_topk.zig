//! Synchronized 5-stage parallel radix top-k replacement contract for NemoChonk DSA on Metal.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const sources = @import("nemochonk_metal");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;

const topk_k: usize = 2048;

const DsaRow = extern struct { slot: u32, pos: u32 };
const DsaArgs = extern struct {
    rows: u32,
    slot_keys: u32,
    topk: u32 = topk_k,
    use_sparse: u32 = 1,
    splits: u32 = 1,
    qkv_stride: u32 = 4736,
    has_ix: u32 = 1,
    row_base: u32 = 0,
    scores_stride: u32 = 0,
    n_heads: u32 = 16,
    ix_heads: u32 = 4,
    ix_w_scale: f32 = 0.04419417382415922,
};
const DsaTopkPartArgs = extern struct {
    rows: u32,
    slot_keys: u32,
    topk: u32,
    row_base: u32 = 0,
    scores_stride: u32 = 0,
    parts: u32,
    pass: u32 = 0,
    _pad: u32 = 0,
};

fn nextRng(st: *u64) u64 {
    st.* = st.* *% 6364136223846793005 +% 1442695040888963407;
    return st.*;
}

fn replaceOnce(a: std.mem.Allocator, text: []const u8, sym: []const u8, old: []const u8, new: []const u8) ![]u8 {
    const from = std.mem.indexOf(u8, text, sym) orelse return error.ControlNotPlanted;
    const to = std.mem.indexOfPos(u8, text, from, "\n}\n") orelse return error.ControlNotPlanted;
    if (std.mem.count(u8, text[from..to], old) != 1) return error.ControlNotPlanted;
    const at = std.mem.indexOfPos(u8, text, from, old).?;
    return std.mem.concat(a, u8, &.{ text[0..at], new, text[at + old.len ..] });
}

fn flatDepth(_: c.Shape) usize {
    return 1;
}

pub const TopkCtl = enum { none, nan_broken, drop_pass3, write_past };

pub const TopkProbe = struct {
    a: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    rig: rig_.Rig,
    ctl: TopkCtl,
    p_init: mtl.Pipeline,
    p_hist: mtl.Pipeline,
    p_pick: mtl.Pipeline,
    p_count: mtl.Pipeline,
    p_emit: mtl.Pipeline,
    p_base: mtl.Pipeline,
    shape: c.Shape = .{ .rows = 4, .n = topk_k, .k = 16384 },
    stride: u32 = 16384,
    parts: u32 = 16,
    scores_host: []f32 = &.{},
    mrows_host: []DsaRow = &.{},
    sc_ref: rig_.Ref = undefined,
    mr_ref: rig_.Ref = undefined,
    hist_ref: rig_.Ref = undefined,
    st_ref: rig_.Ref = undefined,
    bc_ref: rig_.Ref = undefined,
    out_ref: rig_.Ref = undefined,
    ref_out_ref: rig_.Ref = undefined,

    pub fn label(ctl: TopkCtl) []const u8 {
        return switch (ctl) {
            .none => "metal nemochonk dsa long topk_par nc_dsa_topk_emit",
            .nan_broken => "metal nemochonk dsa long topk_par control: NaN outranks +Inf",
            .drop_pass3 => "metal nemochonk dsa long topk_par control: drops final radix pass",
            .write_past => "metal nemochonk dsa long topk_par control: writes past output",
        };
    }

    fn ctlGate(ctl: TopkCtl) ?g.Gate {
        return switch (ctl) {
            .none => null,
            .nan_broken => .nonfinite,
            .drop_pass3 => .shapes,
            .write_past => .repeat,
        };
    }

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, ctl: TopkCtl) !TopkProbe {
        const text = switch (ctl) {
            .none => try a.dupe(u8, sources.dsa_long),
            .nan_broken => try replaceOnce(a, sources.dsa_long, "inline uint nc_long_f32_ord(", "if (isnan(v)) return 0u;", ""),
            .drop_pass3 => try replaceOnce(
                a,
                sources.dsa_long,
                "void nc_dsa_topk_pick(",
                "if (a.topk == 0u || a.pass >= 4u) return;",
                "if (a.topk == 0u || a.pass >= 3u) return;",
            ),
            .write_past => try replaceOnce(
                a,
                sources.dsa_long,
                "void nc_dsa_topk_emit(",
                "out_pos += tk_total;",
                "out_pos += tk_total; if (p == 0u && r_loc == 0u && tid == 0u) topk_idx[ulong(a.rows) * a.topk] = 0u;",
            ),
        };
        defer a.free(text);
        const lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        defer lib.deinit();
        return .{
            .a = a,
            .arena = .init(a),
            .rig = .{ .a = a, .device = device, .queue = queue },
            .ctl = ctl,
            .p_init = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_init", false),
            .p_hist = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_hist", false),
            .p_pick = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_pick", false),
            .p_count = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_count", false),
            .p_emit = try mtl.Pipeline.init(device, lib, "nc_dsa_topk_emit", false),
            .p_base = try rig_.pipeline(device, sources.dsa, "nc_dsa_ix_topk"),
        };
    }

    pub fn deinit(self: *TopkProbe) void {
        self.p_init.deinit();
        self.p_hist.deinit();
        self.p_pick.deinit();
        self.p_count.deinit();
        self.p_emit.deinit();
        self.p_base.deinit();
        self.rig.deinit();
        self.arena.deinit();
    }

    const vt = g.hooks(TopkProbe);

    const served_shapes = [_]c.Shape{
        .{ .rows = 5, .n = topk_k, .k = 16387 },
        .{ .rows = 1, .n = topk_k, .k = 512 },
        .{ .rows = 1, .n = topk_k, .k = 2048 },
        .{ .rows = 1, .n = topk_k, .k = 8193 },
        .{ .rows = 4, .n = topk_k, .k = 8195 },
        .{ .rows = 8, .n = topk_k, .k = 16384 },
        .{ .rows = 16, .n = topk_k, .k = 32769 },
    };

    pub fn kernel(self: *TopkProbe) g.Kernel {
        return .{ .ctx = self, .vt = &vt, .control = ctlGate(self.ctl), .spec = .{
            .name = label(self.ctl),
            .accum = .none,
            .depth = flatDepth,
            .out = .raw,
            .replaces = "nc_dsa_ix_topk",
            .nan = .{ .stated = "NaN maps to 0u below -Inf; ascending index tie-breaking matches nc_dsa_ix_topk byte for byte" },
            .served = &served_shapes,
        } };
    }

    pub fn count(self: *TopkProbe) usize {
        return self.shape.rows * topk_k * 4;
    }

    pub fn prepare(self: *TopkProbe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k == 0) return false;
        self.rig.reset();
        _ = self.arena.reset(.retain_capacity);
        self.shape = shape;
        self.stride = @intCast((shape.k + 15) & ~@as(usize, 15));
        self.parts = @min(@as(u32, 80), @max(@as(u32, 16), @as(u32, @intCast((shape.k + 1023) / 1024))));
        const a = self.arena.allocator();
        self.scores_host = try a.alloc(f32, shape.rows * self.stride);
        @memset(self.scores_host, 0);
        var st = seed ^ 0xCAFE_BABE_900D_F00D;
        for (0..shape.rows) |r| {
            const row = self.scores_host[r * self.stride ..][0..shape.k];
            if (fill == .nonfinite) {
                for (row, 0..) |*v, j| {
                    v.* = if (j % 17 == 0) std.math.nan(f32) else if (j % 19 == 0) -std.math.nan(f32) else if (j == 3) std.math.inf(f32) else if (j == 5) -std.math.inf(f32) else if (j == 7) -0.0 else if (j == 9) 0.0 else @as(f32, @floatFromInt(@as(i32, @intCast(nextRng(&st) % 4096)) - 2048)) * 0.25;
                }
            } else if (r == 1) {
                // Adversarial 22-bit prefix collision: every key shares top 22 bits, low 10 bits break order.
                const base_bits: u32 = @bitCast(@as(f32, 1.0));
                for (row, 0..) |*v, j| v.* = @bitCast(base_bits | @as(u32, @intCast((j * 37 + r * 13) & 0x3FF)));
            } else if (r == 2) {
                // Adversarial heavy ties: thousands of exact boundary ties across partitions.
                for (row, 0..) |*v, j| v.* = if (j % 7 == 0) 5.0 else if (j % 3 == 0) 2.0 else -1.0;
            } else {
                for (row) |*v| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(nextRng(&st) % 65536)) - 32768)) * 0.001;
            }
        }
        self.mrows_host = try a.alloc(DsaRow, shape.rows);
        for (self.mrows_host, 0..) |*mr, r| {
            const pos: u32 = if (r == 3 and shape.k > topk_k) @intCast(topk_k - 17) else @intCast(shape.k - 1);
            mr.* = .{ .slot = 0, .pos = pos };
        }
        self.sc_ref = try self.rig.input(std.mem.sliceAsBytes(self.scores_host));
        self.mr_ref = try self.rig.input(std.mem.sliceAsBytes(self.mrows_host));
        self.hist_ref = try self.rig.scratch(shape.rows * 256 * 4);
        self.st_ref = try self.rig.scratch(shape.rows * 10 * 4);
        self.bc_ref = try self.rig.scratch(shape.rows * self.parts * 8);
        self.out_ref = try self.rig.output(self.count());
        self.ref_out_ref = try self.rig.scratch(self.count());
        @memset(self.rig.bytes(self.out_ref, self.count()), 0);
        @memset(self.rig.bytes(self.ref_out_ref, self.count()), 0);
        return true;
    }

    pub fn run(self: *TopkProbe) !void {
        @memset(self.rig.bytes(self.out_ref, self.count()), 0);
        var pa = DsaTopkPartArgs{
            .rows = @intCast(self.shape.rows),
            .slot_keys = self.stride,
            .topk = topk_k,
            .scores_stride = self.stride,
            .parts = self.parts,
        };
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = self.rig.queue.commandBuffer();
        const e = cb.compute(.concurrent);
        e.setPipeline(self.p_init);
        e.setBuffer(self.hist_ref.buf, self.hist_ref.off, 0);
        e.setBuffer(self.st_ref.buf, self.st_ref.off, 1);
        e.setValue(pa, 2);
        e.dispatchGroups(mtl.Size.of(pa.rows, 1, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        for (0..4) |pi| {
            pa.pass = @intCast(pi);
            e.setPipeline(self.p_hist);
            e.setBuffer(self.sc_ref.buf, self.sc_ref.off, 0);
            e.setBuffer(self.mr_ref.buf, self.mr_ref.off, 1);
            e.setBuffer(self.st_ref.buf, self.st_ref.off, 2);
            e.setBuffer(self.hist_ref.buf, self.hist_ref.off, 3);
            e.setValue(pa, 4);
            e.dispatchGroups(mtl.Size.of(self.parts, pa.rows, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
            e.setPipeline(self.p_pick);
            e.setBuffer(self.hist_ref.buf, self.hist_ref.off, 0);
            e.setBuffer(self.mr_ref.buf, self.mr_ref.off, 1);
            e.setBuffer(self.st_ref.buf, self.st_ref.off, 2);
            e.setValue(pa, 3);
            e.dispatchGroups(mtl.Size.of(pa.rows, 1, 1), mtl.Size.of(256, 1, 1));
            e.barrier();
        }
        e.setPipeline(self.p_count);
        e.setBuffer(self.sc_ref.buf, self.sc_ref.off, 0);
        e.setBuffer(self.mr_ref.buf, self.mr_ref.off, 1);
        e.setBuffer(self.st_ref.buf, self.st_ref.off, 2);
        e.setBuffer(self.bc_ref.buf, self.bc_ref.off, 3);
        e.setValue(pa, 4);
        e.dispatchGroups(mtl.Size.of(self.parts, pa.rows, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(self.p_emit);
        e.setBuffer(self.sc_ref.buf, self.sc_ref.off, 0);
        e.setBuffer(self.mr_ref.buf, self.mr_ref.off, 1);
        e.setBuffer(self.st_ref.buf, self.st_ref.off, 2);
        e.setBuffer(self.bc_ref.buf, self.bc_ref.off, 3);
        e.setBuffer(self.out_ref.buf, self.out_ref.off, 4);
        e.setValue(pa, 5);
        e.dispatchGroups(mtl.Size.of(self.parts, pa.rows, 1), mtl.Size.of(256, 1, 1));
        e.end();
        cb.commit();
        cb.wait();
        if (cb.failure()) |_| return error.GpuFailed;
    }

    pub fn replaced(self: *TopkProbe) ![]const u8 {
        @memset(self.rig.bytes(self.ref_out_ref, self.count()), 0);
        const da = DsaArgs{ .rows = @intCast(self.shape.rows), .slot_keys = self.stride, .scores_stride = self.stride };
        const pass = self.rig.begin();
        pass.e.setPipeline(self.p_base);
        pass.e.setBuffer(self.sc_ref.buf, self.sc_ref.off, 0);
        pass.e.setBuffer(self.mr_ref.buf, self.mr_ref.off, 1);
        pass.e.setBuffer(self.ref_out_ref.buf, self.ref_out_ref.off, 2);
        pass.e.setValue(da, 3);
        pass.e.dispatchGroups(mtl.Size.of(da.rows, 1, 1), mtl.Size.of(256, 1, 1));
        try self.rig.finish(pass);
        return self.rig.bytes(self.ref_out_ref, self.count());
    }

    pub fn check(self: *TopkProbe, at: g.Gate) !?[]const u8 {
        if (at != .nonfinite) return null;
        const got = try self.rig.outputBytes();
        const want = try self.replaced();
        if (!std.mem.eql(u8, got, want)) return "non-finite top-k indices differ from nc_dsa_ix_topk";
        const got_u32 = std.mem.bytesAsSlice(u32, got);
        for (0..self.shape.rows) |r| {
            const c_end: usize = self.mrows_host[r].pos + 1;
            if (c_end <= topk_k) continue;
            const row = self.scores_host[r * self.stride ..][0..c_end];
            for (got_u32[r * topk_k ..][0..topk_k]) |idx| {
                if (idx >= c_end or std.math.isNan(row[idx])) return "NaN score was selected into top-k";
            }
        }
        return null;
    }

    pub fn reference(_: *TopkProbe, _: []f64, _: []f64) !void {}
};
