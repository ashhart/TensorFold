//! Qwen4-35B hyper-connections for two- to four-row Q8 windows; prompt, single-row decode and weights stay unchanged.
const std = @import("std");
const mtl = @import("metal");
const fz = @import("replay.zig");
const base = @import("rows_hc.zig");
const Buf = fz.Buf;
const Run = fz.Run;

pub const Layout = struct { d: usize, outputs: usize, u: usize, split: usize, source: []const u8 };
const kernels = [_]Layout{
    .{ .d = 1, .outputs = 4, .u = 1, .split = 1, .source = @embedFile("q8_hc_0.metal") },
    .{ .d = 2, .outputs = 4, .u = 2, .split = 1, .source = @embedFile("q8_hc_1.metal") },
};
const Pipes = struct { down: mtl.Pipeline, up: mtl.Pipeline };

// Width three only; cache immutable Q8 codes per model while original weights stay intact for prefill and auditing.
const Focus = struct {
    const Key = struct { d: usize, u: usize, doff: usize, uoff: usize };
    const Pair = struct { down: Buf, up: Buf };
    const down_size = 8192 * 260;
    const up_size = 8192 * 256;
    enabled: bool = false,
    tiles: std.AutoHashMapUnmanaged(Key, Pair) = .empty,
    pipes: ?Pipes = null,
    pack: ?mtl.Pipeline = null,
    created: usize = 0,
    uses: usize = 0,

    pub fn select(q: *Focus, r: *Run, on: bool) !void {
        q.enabled = on;
        q.created = 0;
        q.uses = 0;
        if (!on or q.pipes != null) return;
        const lib = try mtl.Library.fromSource(r.device, @embedFile("q8_focus.metal"), mtl.CompileOptions.mlx());
        defer lib.deinit();
        const pack = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "focus_pack", false));
        const down = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "qa_hc_down_act", false));
        const up = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "qa_hc_up_act", false));
        q.pipes = .{ .down = down, .up = up };
        q.pack = pack;
    }

    fn layout(q: *Focus, r: *Run, h: base.Weights) !Pair {
        const key = Key{ .d = @intFromPtr(h.dw.b.id), .u = @intFromPtr(h.uw.b.id), .doff = h.dw.off, .uoff = h.uw.off };
        if (q.tiles.get(key)) |hit| return hit;
        if (h.dw.off != 0 or h.uw.off != 0 or h.dw.b.length() != down_size or h.uw.b.length() != up_size or q.tiles.count() >= 80) return error.BadFocusLayout;
        const tile = Pair{ .down = .{ .b = try r.buffer(down_size) }, .up = .{ .b = try r.buffer(up_size) } };
        r.enc.setPipeline(q.pack.?);
        for ([_]Buf{ h.dw, h.uw, tile.down, tile.up }, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
        r.enc.dispatchThreads(mtl.Size.of(down_size / 8, 1, 1), mtl.Size.of(128, 1, 1));
        try q.tiles.put(r.arena, key, tile);
        q.created += 1;
        return tile;
    }

    fn report(q: *Focus, seq: u32) void {
        std.log.info("Q8_FOCUS {d} {d} {d} {d} {d}", .{ seq, @intFromBool(q.enabled), q.uses, q.created, @as(usize, q.tiles.count()) * (down_size + up_size) });
        q.enabled = false;
    }
};

pub const Mix = struct {
    focus: Focus = .{},
    pipe: [kernels.len]?Pipes = @splat(null),
    compare: ?mtl.Pipeline = null,
    ref: [3]Buf = undefined,
    stats: Buf = undefined,
    mode: usize = 0,
    audit: bool = false,
    layers: usize = 0,
    rows: usize = 0,
    calls: [kernels.len]usize = @splat(0),

    fn id(mode: usize, n: usize) usize {
        if (mode == kernels.len + 1) return if (n >= 8) 1 else 0;
        return mode - 1;
    }

    fn prepare(q: *Mix, r: *Run, i: usize) !void {
        if (q.pipe[i] != null) return;
        const lib = try mtl.Library.fromSource(r.device, kernels[i].source, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const down = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "qa_hc_down_act", false));
        const up = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "qa_hc_up_act", false));
        q.pipe[i] = .{ .down = down, .up = up };
    }

    pub fn select(q: *Mix, r: *Run, mode: usize, audit: bool) !void {
        if (mode > kernels.len + 1 or (audit and mode == 0)) return error.BadMixMode;
        if (mode != 0) {
            if (r.shape.hidden != 2048 or r.shape.layers != 40 or r.tp != null or !r.serial or r.fsr != null or r.device.tensorUnits()) return error.BadMixPlatform;
            for (2..33) |n| try q.prepare(r, id(mode, n));
            if (audit) {
                if (q.compare == null) {
                    const lib = try mtl.Library.fromSource(r.device, @embedFile("q8_hc_check.metal"), mtl.CompileOptions.mlx());
                    defer lib.deinit();
                    q.compare = try r.ownResource(try mtl.Pipeline.init(r.device, lib, "q8_hc_compare", false));
                    q.stats = .{ .b = try r.buffer(8) };
                    q.ref = .{ .{ .b = try r.buffer(64 * 8 * 260 * 4) }, .{ .b = try r.buffer(64 * 4 * 2) }, .{ .b = try r.buffer(64 * 2048 * 2) } };
                }
                @memset(q.stats.b.slice(u32, 2), 0);
            }
        }
        q.mode = mode;
        q.audit = audit;
        q.rows = 0;
        q.layers = 0;
        q.calls = @splat(0);
    }

    pub fn eligible(q: *const Mix, r: *Run, role: []const u8, h: base.Weights, n: usize) bool {
        if (q.mode == 0 or n < 2 or n > 64 or r.limit != null or !r.serial) return false;
        if (!std.mem.eql(u8, role, "qa_hc_down@ahc") and !std.mem.eql(u8, role, "qa_hc_down@mhc")) return false;
        const ws = h.w orelse return false;
        for (ws) |width| if (width[0] != 8 or width[1] != 64) return false;
        return h.dw.b.length() == 8192 * 260 and h.uw.b.length() == 8192 * 256;
    }

    pub fn encode(q: *Mix, r: *Run, h: base.Weights, hn: Buf, ssp: Buf, eps: Buf, rows_buf: Buf, n: usize, part: Buf, mixed: Buf, inj: Buf) !void {
        const i = id(q.mode, n);
        const shape = kernels[i];
        const active = q.focus.enabled and n >= 2 and n <= 4 and i == 0;
        const p = if (active) q.focus.pipes.? else q.pipe[i].?;
        const weights = if (active) try q.focus.layout(r, h) else Focus.Pair{ .down = h.dw, .up = h.uw };
        if (active) q.focus.uses += 1;
        r.enc.setPipeline(p.down);
        for ([_]Buf{ hn, ssp, h.scale, weights.down, h.ds, h.db, eps, rows_buf, part, inj }, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
        r.enc.dispatchGroups(mtl.Size.of((260 + shape.outputs - 1) / shape.outputs, (n + shape.d - 1) / shape.d, 1), mtl.Size.of(256, 1, 1));
        r.enc.setPipeline(p.up);
        for ([_]Buf{ hn, ssp, h.scale, part, weights.up, h.us, h.ub, eps, rows_buf, mixed }, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
        r.enc.dispatchGroups(mtl.Size.of(128 * shape.split, (n + shape.u - 1) / shape.u, 1), mtl.Size.of(64, 1, 1));
        if (q.audit) {
            r.enc.setPipeline(q.compare.?);
            for ([_]Buf{ q.ref[0], q.ref[1], q.ref[2], part, inj, mixed, rows_buf, q.stats }, 0..) |b, j| r.enc.setBuffer(b.b, b.off, j);
            r.enc.dispatchThreads(mtl.Size.of(n * 1282, 1, 1), mtl.Size.of(128, 1, 1));
        }
        q.layers += 1;
        q.rows += n;
        q.calls[i] += 1;
    }

    pub fn report(q: *Mix, seq: u32) void {
        q.focus.report(seq);
        const t = if (q.audit) q.stats.b.slice(u32, 2) else &[_]u32{ 0, 0 };
        std.log.info("Q8_HC {d} {d} {d} {d} {d} {d} {any}", .{ seq, q.mode, q.layers, q.rows, t[0], t[1], q.calls });
        q.mode = 0;
        q.audit = false;
    }
};
