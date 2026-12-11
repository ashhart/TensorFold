//! GPU-resident MTP MoE and single-CB Layer-39 hybrid assist for Qwen4 DFlash2.
const std = @import("std");
const host = @import("mtp_host.zig");
const metal_bf16 = @import("metal_bf16.zig");

pub fn GpuMoe(comptime G: type) type {
    const ok = (G.kind == .metal) and @hasDecl(G, "Metal") and @hasDecl(G.Metal, "Buffer") and @hasDecl(G.Metal.Buffer, "gpuAddress");
    if (!ok) {
        return struct {
            pub fn init(_: std.mem.Allocator, _: anytype, _: anytype) ?@This() {
                return null;
            }
            pub fn deinit(_: *@This(), _: std.mem.Allocator, _: anytype) void {}
            pub fn encode(_: *const @This(), _: anytype, _: anytype, x: anytype) !?@TypeOf(x) {
                return null;
            }
        };
    }
    const M = G.Metal;
    const B = G.Storage;
    const has_res = @hasDecl(M, "objc") and @hasDecl(M, "ResourceUsage") and @hasDecl(M.ComputeEncoder, "useResources");
    return struct {
        const Self = @This();
        desc_buf: B.Buffer,
        res_ids: if (has_res) []M.objc.Id else void,

        pub fn init(a: std.mem.Allocator, b: *B, experts: anytype) ?Self {
            if (experts.len == 0) return null;
            for (experts) |ex| {
                if (ex.gate.params.format != .bf16 or ex.up.params.format != .bf16 or ex.down.params.format != .bf16) return null;
                if (ex.gate.exl3_halves != 0 or ex.up.exl3_halves != 0 or ex.down.exl3_halves != 0) return null;
            }
            const descs = a.alloc(metal_bf16.MtpExpertDesc, experts.len) catch return null;
            defer a.free(descs);
            for (experts, descs) |ex, *dst| {
                dst.* = .{
                    .gate = ex.gate.weight.gpuAddress(),
                    .up = ex.up.weight.gpuAddress(),
                    .down = ex.down.weight.gpuAddress(),
                };
            }
            const desc_buf = b.upload(std.mem.sliceAsBytes(descs)) catch return null;
            errdefer b.release(desc_buf);
            if (comptime has_res) {
                const ids = a.alloc(M.objc.Id, experts.len * 3) catch return null;
                for (experts, 0..) |ex, i| {
                    ids[i * 3] = ex.gate.weight.id;
                    ids[i * 3 + 1] = ex.up.weight.id;
                    ids[i * 3 + 2] = ex.down.weight.id;
                }
                return .{ .desc_buf = desc_buf, .res_ids = ids };
            }
            return .{ .desc_buf = desc_buf, .res_ids = {} };
        }

        pub fn deinit(gm: *Self, a: std.mem.Allocator, b: *B) void {
            b.release(gm.desc_buf);
            if (comptime has_res) a.free(gm.res_ids);
        }

        pub fn encode(gm: *const Self, d: anytype, o: anytype, x: anytype) !?@TypeOf(x) {
            const fast = if (d.e.gpu.bf16) |*f| f else return null;
            const c = &d.c;
            const l = d.head.layer;
            const y = try d.arena().take(x.rows, c.hidden, .bf16);
            const last = try x.row(x.rows - 1);
            const logits = try o.project(l.router.?, last);
            const gate = try o.project(l.shared_router.?, last);
            const dense = l.dense.?;
            const shared = try o.project(dense.down, try o.swiglu(try o.project(dense.gate, last), try o.project(dense.up, last)));
            const picks = try d.arena().take(1, c.top_k, .i32);
            const weights = try d.arena().take(1, c.top_k, .f32);
            const acts = try d.arena().take(c.top_k, c.intermediate, .bf16);
            const y_last = try y.row(x.rows - 1);
            const enc = try d.e.gpu.encoder();
            if (comptime has_res) enc.useResources(gm.res_ids, M.ResourceUsage.read);
            fast.encodeMtpMoe(
                enc,
                last.buffer,
                last.offset,
                logits.buffer,
                logits.offset,
                shared.buffer,
                shared.offset,
                gate.buffer,
                gate.offset,
                gm.desc_buf,
                picks.buffer,
                picks.offset,
                weights.buffer,
                weights.offset,
                acts.buffer,
                acts.offset,
                y_last.buffer,
                y_last.offset,
                c.hidden,
                c.intermediate,
                c.experts,
                c.top_k,
            );
            return y;
        }
    };
}

pub fn InFrame(comptime B: type, comptime Slot: type, comptime Lane: type) type {
    return struct {
        const Self = @This();
        lane: *Lane = undefined,
        slot: *Slot = undefined,
        start: u64 = 0,
        ring_base: u64 = 0,
        rows_buf: [16]u32 = undefined,
        rows_len: usize = 0,
        use_rows: bool = false,
        follow_buf: [16]u32 = undefined,
        follow_len: usize = 0,
        mtp_start: usize = 0,
        armed: bool = false,
        begun: bool = false,
        xe_buf: ?B.Buffer = null,
        ones_buf: ?B.Buffer = null,

        pub fn deinit(s: *Self, b: *B) void {
            if (s.xe_buf) |buf| b.release(buf);
            if (s.ones_buf) |buf| b.release(buf);
            s.xe_buf = null;
            s.ones_buf = null;
        }
    };
}

pub fn hybridAbsorb(d: anytype, item: anytype) !void {
    if (!item.stream.drafts) return;
    const x = d.findLane(item.stream) catch return;
    const n: usize = if (item.rows) |rs| rs.len else item.features.rows;
    if (n == 0 or item.follow.len < n) return;
    if (item.start < x.lane.shift) return;
    const pend = &x.lane.pend;
    if (item.rows) |rs| {
        if (pend.rows > 0) try d.flushLane(x.lane, x.slot);
        if (!item.propose) {
            const kept: usize = @min(@as(usize, @intCast(item.start - x.lane.shift)), x.lane.state.pos);
            try x.lane.state.rewind(kept);
            x.lane.shift = item.start + n - kept;
            x.lane.absorbed = false;
            return;
        }
        const start_pos: usize = @intCast(item.start - x.lane.shift);
        if (start_pos > x.lane.state.pos) return;
        try d.runPass(x.lane, .{ .ring_rows = .{ .slot = x.slot, .start = @intCast(item.start), .rows = rs } }, item.follow[0..n], start_pos, true);
        return;
    }
    const batched = d.absorb_rows > d.e.o.window and item.prompt and item.propose and n <= d.e.o.window;
    if (pend.rows > 0 and (!batched or item.start != pend.at + pend.rows or pend.rows + n > d.absorb_rows)) try d.flushLane(x.lane, x.slot);
    if (batched) {
        if (pend.rows == 0) pend.at = item.start;
        @memcpy(pend.follow[pend.rows..][0..n], item.follow[0..n]);
        pend.rows += n;
        if (pend.rows == d.absorb_rows or item.start + n + 1 >= item.stream.prompt_len) try d.flushLane(x.lane, x.slot);
        return;
    }
    if (!item.propose) {
        const kept: usize = @min(@as(usize, @intCast(item.start - x.lane.shift)), x.lane.state.pos);
        try x.lane.state.rewind(kept);
        x.lane.shift = item.start + n - kept;
        x.lane.absorbed = false;
        return;
    }
    const most = if (item.prompt and item.propose) d.absorb_rows else d.e.o.window;
    var at: usize = 0;
    while (at < n) {
        const take = @min(n - at, most);
        const start_pos: usize = @intCast(item.start + at - x.lane.shift);
        if (start_pos > x.lane.state.pos) return;
        if (item.prompt) d.prompt_passes += 1;
        const is_last = (at + take == n);
        try d.runPass(x.lane, .{ .ring = .{ .slot = x.slot, .start = @intCast(item.start + at) } }, item.follow[at..][0..take], start_pos, is_last);
        at += take;
    }
}

pub fn armStep1(
    d: anytype,
    s: anytype,
    logical_start: u64,
    ring_base: u64,
    rows_opt: ?[]const u32,
    follow: []const u32,
) !bool {
    d.in_frame.armed = false;
    d.in_frame.begun = false;
    if (d.gpu_moe == null or d.scratch == null) return false;
    const x = d.findLane(s) catch return false;
    const lane = x.lane;
    if (lane.pend.rows > 0) try d.flushLane(lane, x.slot);
    if (logical_start < lane.shift or x.slot.final_rows == null) return false;
    const mtp_start: usize = @intCast(logical_start - lane.shift);
    if (mtp_start > lane.state.pos) return false;
    const n = follow.len;
    if (n == 0 or n > 16 or mtp_start + n > lane.state.layout.capacity) return false;
    if (rows_opt) |rs| {
        if (rs.len != n or rs.len > 16) return false;
        @memcpy(d.in_frame.rows_buf[0..rs.len], rs);
        d.in_frame.rows_len = rs.len;
        d.in_frame.use_rows = true;
    } else {
        d.in_frame.rows_len = 0;
        d.in_frame.use_rows = false;
    }
    const c = &d.c;
    if (d.in_frame.xe_buf == null) {
        d.in_frame.xe_buf = try d.e.backend.allocate(16 * c.hidden * 2);
    }
    if (d.in_frame.ones_buf == null) {
        const unit = try d.a.alloc(u16, 16 * c.streams);
        defer d.a.free(unit);
        @memset(unit, host.bf16(1));
        d.in_frame.ones_buf = try d.e.backend.upload(std.mem.sliceAsBytes(unit));
    }
    const rows = try d.a.alloc(u16, n * c.hidden);
    defer d.a.free(rows);
    const raw = try d.a.alloc(u16, c.hidden);
    defer d.a.free(raw);
    for (follow, 0..) |token, r| {
        try d.e.model.weights.lookup(d.e.model.embedding, token, raw, &d.problem);
        host.norm(raw, d.head.embedding_norm, c.eps, rows[r * c.hidden ..][0..c.hidden]);
    }
    try d.e.backend.write(d.in_frame.xe_buf.?, 0, std.mem.sliceAsBytes(rows));
    @memcpy(d.in_frame.follow_buf[0..n], follow);
    d.in_frame.follow_len = n;
    d.in_frame.lane = lane;
    d.in_frame.slot = x.slot;
    d.in_frame.start = logical_start;
    d.in_frame.ring_base = ring_base;
    d.in_frame.mtp_start = mtp_start;
    d.in_frame.armed = true;
    return true;
}

pub fn encodeStep1InFrame(d: anytype, dst_buf: anytype, dst_off: usize) !void {
    if (!d.in_frame.armed) return error.Qwen4DraftRowGap;
    const lane = d.in_frame.lane;
    const n = d.in_frame.follow_len;
    const follow = d.in_frame.follow_buf[0..n];
    try lane.state.rewind(d.in_frame.mtp_start);
    try lane.state.begin(n);
    d.in_frame.begun = true;
    const c = &d.c;
    const xe: @TypeOf(d.ops().hidden.?) = .{ .buffer = d.in_frame.xe_buf.?, .offset = 0, .rows = n, .width = c.hidden, .kind = .bf16 };
    const ones: @TypeOf(xe) = .{ .buffer = d.in_frame.ones_buf.?, .offset = 0, .rows = n, .width = c.streams, .kind = .bf16 };
    try d.encodeInFramePass(
        lane,
        if (d.in_frame.use_rows)
            .{ .ring_rows = .{ .slot = d.in_frame.slot, .start = @intCast(d.in_frame.ring_base), .rows = d.in_frame.rows_buf[0..d.in_frame.rows_len] } }
        else
            .{ .ring = .{ .slot = d.in_frame.slot, .start = @intCast(d.in_frame.start) } },
        xe,
        ones,
        follow,
    );
    try d.arena().rewind(0);
    var o = d.ops();
    const h_last: @TypeOf(xe) = .{ .buffer = lane.last, .offset = 0, .rows = 1, .width = c.wide(), .kind = .bf16 };
    const mixed = try readoutMixed(&o, h_last, c);
    try d.e.backend.copy(dst_buf, dst_off, mixed.buffer, mixed.offset, c.hidden * 2);
}

pub fn commitStep1InFrame(d: anytype) !void {
    if (d.in_frame.begun) {
        try d.in_frame.lane.state.keep(d.in_frame.follow_len);
        d.in_frame.lane.absorbed = true;
    }
    d.in_frame.armed = false;
    d.in_frame.begun = false;
}

pub fn abortStep1InFrame(d: anytype) void {
    if (d.in_frame.begun) {
        d.in_frame.lane.state.poison();
        d.in_frame.lane.absorbed = false;
    }
    d.in_frame.armed = false;
    d.in_frame.begun = false;
}

pub fn readoutMixed(o: anytype, h_last: anytype, c: anytype) !@TypeOf(h_last) {
    if (try o.hyper(0, .readout, h_last, false)) |res| return res.mixed;
    const normed = try o.hcNorm(0, .readout, h_last, c.hidden, c.eps);
    const down = try o.hcProject(0, .readout, .down, normed);
    const low = try o.hcActivate(down, c.streams);
    const up = try o.hcProject(0, .readout, .up, low);
    return o.hcMix(up, normed, c.streams);
}

pub fn readoutTopk(d: anytype, s: anytype, head_enc: anytype, head_read: anytype, head_ctx: *anyopaque, kk: u32, out_ids: []u32, out_vals: []f32) !bool {
    const x = d.findLane(s) catch return false;
    const lane = x.lane;
    if (lane.pend.rows > 0) try d.flushLane(lane, x.slot);
    if (!lane.absorbed) return false;
    try d.e.gpu.begin();
    errdefer d.e.gpu.discard();
    const c = &d.c;
    try d.arena().rewind(0);
    var o = d.ops();
    const h_last: @TypeOf(o.hidden.?) = .{ .buffer = lane.last, .offset = 0, .rows = 1, .width = c.wide(), .kind = .bf16 };
    const mixed = try readoutMixed(&o, h_last, c);
    try head_enc(head_ctx, mixed, kk);
    try d.e.gpu.submit();
    try d.e.backend.drain();
    try head_read(head_ctx, 1, kk, out_ids, out_vals);
    return true;
}

pub fn step1Topk(d: anytype, s: anytype, logical_start: u64, ring_base: u64, rows_opt: ?[]const u32, follow: []const u32, head_enc: anytype, head_read: anytype, head_ctx: *anyopaque, kk: u32, out_ids: []u32, out_vals: []f32) !bool {
    const x = d.findLane(s) catch return false;
    const lane = x.lane;
    if (lane.pend.rows > 0) try d.flushLane(lane, x.slot);
    if (logical_start < lane.shift or x.slot.final_rows == null) return false;
    const mtp_start: usize = @intCast(logical_start - lane.shift);
    if (mtp_start > lane.state.pos or follow.len == 0 or mtp_start + follow.len > lane.state.layout.capacity) return false;
    const src = if (rows_opt) |rs|
        @TypeOf(d.makeRingSource(x.slot, 0)){ .ring_rows = .{ .slot = x.slot, .start = @intCast(ring_base), .rows = rs } }
    else
        d.makeRingSource(x.slot, @intCast(logical_start));
    try d.runPass(lane, src, follow, mtp_start, true);
    return readoutTopk(d, s, head_enc, head_read, head_ctx, kk, out_ids, out_vals);
}
