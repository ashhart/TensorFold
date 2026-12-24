//! Contract suite for Qwen4 C=32/64 route+bucket, 1x-W dense EXL3 NAX, and batched PLE + controls.
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const sources = @import("kernel_sources");
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const Mode = enum { production, bad };

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const route_shapes = [_]spec.Shape{
    .{ .rows = 8, .n = 8, .k = 256 },
    .{ .rows = 32, .n = 8, .k = 256 },
    .{ .rows = 64, .n = 8, .k = 256 },
    .{ .rows = 8, .n = 10, .k = 512 },
    .{ .rows = 32, .n = 10, .k = 512 },
    .{ .rows = 51, .n = 10, .k = 512 },
};

const RouteBucketCase = struct {
    const Args = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, has_shared: u32 };
    const NaxArgs = extern struct { rows: u32, hidden: u32, num_experts: u32, top_k: u32, moe_inter: u32, use_buckets: u32 };
    a: std.mem.Allocator,
    rig: rig.Rig,
    rb_pipe: mtl.Pipeline,
    route_ref: mtl.Pipeline,
    bkt_ref: mtl.Pipeline,
    mode: Mode,
    shape: spec.Shape = route_shapes[0],
    want_w: std.ArrayList(u16) = .empty,
    logits_r: rig.Ref = undefined,
    picks_b: rig.Ref = undefined,
    weights_b: rig.Ref = undefined,
    bkts_b: rig.Ref = undefined,
    bp_b: rig.Ref = undefined,
    bc_b: rig.Ref = undefined,
    p2s_b: rig.Ref = undefined,
    picks_r: rig.Ref = undefined,
    weights_r: rig.Ref = undefined,
    bkts_r: rig.Ref = undefined,
    bp_r: rig.Ref = undefined,
    bc_r: rig.Ref = undefined,
    p2s_r: rig.Ref = undefined,

    fn deinit(c: *RouteBucketCase) void {
        c.want_w.deinit(c.a);
        c.rig.deinit();
        c.bkt_ref.deinit();
        c.route_ref.deinit();
        c.rb_pipe.deinit();
    }

    pub fn prepare(c: *RouteBucketCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const ne = s.k;
        const top_k = s.n;
        const pairs = rows * top_k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const logits = try c.a.alloc(u16, rows * ne);
        defer c.a.free(logits);
        for (logits) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 3.0);
        if (fill == .nonfinite) logits[3] = spec.toBf16(std.math.nan(f32));
        c.logits_r = try c.rig.input(std.mem.sliceAsBytes(logits));
        c.picks_b = try c.rig.scratch(pairs * 4);
        c.weights_b = try c.rig.output(pairs * 2);
        c.bkts_b = try c.rig.scratch(pairs * 16 + 16);
        c.bp_b = try c.rig.scratch(pairs * 4 + 16);
        c.bc_b = try c.rig.scratch(16);
        c.p2s_b = try c.rig.scratch(pairs * 4 + 16);
        @memset(c.rig.bytes(c.p2s_b, pairs * 4), 0xff);
        c.picks_r = try c.rig.scratch(pairs * 4);
        c.weights_r = try c.rig.scratch(pairs * 2);
        c.bkts_r = try c.rig.scratch(pairs * 16 + 16);
        c.bp_r = try c.rig.scratch(pairs * 4 + 16);
        c.bc_r = try c.rig.scratch(16);
        c.p2s_r = try c.rig.scratch(pairs * 4 + 16);
        return true;
    }

    pub fn run(c: *RouteBucketCase) !void {
        const rows = c.shape.rows;
        const ne = c.shape.k;
        const top_k = c.shape.n;
        const pairs = rows * top_k;
        const args: Args = .{ .rows = @intCast(rows), .hidden = 128, .num_experts = @intCast(ne), .top_k = @intCast(top_k), .moe_inter = 128, .has_shared = 1 };
        const nargs: NaxArgs = .{ .rows = @intCast(rows), .hidden = 128, .num_experts = @intCast(ne), .top_k = @intCast(top_k), .moe_inter = 128, .use_buckets = 1 };
        const pass = c.rig.begin();
        pass.e.setPipeline(c.rb_pipe);
        pass.e.setBuffer(c.logits_r.buf, c.logits_r.off, 0);
        pass.e.setBuffer(c.picks_b.buf, c.picks_b.off, 1);
        pass.e.setBuffer(c.weights_b.buf, c.weights_b.off, 2);
        pass.e.setBuffer(c.bkts_b.buf, c.bkts_b.off, 3);
        pass.e.setBuffer(c.bp_b.buf, c.bp_b.off, 4);
        pass.e.setBuffer(c.bc_b.buf, c.bc_b.off, 5);
        pass.e.setBuffer(c.p2s_b.buf, c.p2s_b.off, 6);
        pass.e.setBytes(std.mem.asBytes(&nargs), 7);
        pass.e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        pass.e.barrier();
        pass.e.setPipeline(c.route_ref);
        pass.e.setBuffer(c.logits_r.buf, c.logits_r.off, 0);
        pass.e.setBuffer(c.picks_r.buf, c.picks_r.off, 1);
        pass.e.setBuffer(c.weights_r.buf, c.weights_r.off, 2);
        pass.e.setBytes(std.mem.asBytes(&args), 3);
        pass.e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(32, 1, 1));
        pass.e.barrier();
        pass.e.setPipeline(c.bkt_ref);
        pass.e.setBuffer(c.picks_r.buf, c.picks_r.off, 0);
        pass.e.setBuffer(c.bkts_r.buf, c.bkts_r.off, 1);
        pass.e.setBuffer(c.bp_r.buf, c.bp_r.off, 2);
        pass.e.setBuffer(c.bc_r.buf, c.bc_r.off, 3);
        pass.e.setBuffer(c.p2s_r.buf, c.p2s_r.off, 4);
        pass.e.setBytes(std.mem.asBytes(&nargs), 5);
        pass.e.dispatchGroups(mtl.Size.of(1, 1, 1), mtl.Size.of(256, 1, 1));
        try c.rig.finish(pass);
        if (!std.mem.eql(u8, c.rig.bytes(c.picks_b, pairs * 4), c.rig.bytes(c.picks_r, pairs * 4)))
            return error.Qwen4RouteBucketPicksMismatch;
        const bc_b = std.mem.bytesToValue(u32, c.rig.bytes(c.bc_b, 4)[0..4]);
        const bc_r = std.mem.bytesToValue(u32, c.rig.bytes(c.bc_r, 4)[0..4]);
        if (bc_b != bc_r) return error.Qwen4RouteBucketCountMismatch;
        if (!std.mem.eql(u8, c.rig.bytes(c.bkts_b, bc_b * 16), c.rig.bytes(c.bkts_r, bc_r * 16)))
            return error.Qwen4RouteBucketMetaMismatch;
        const bp_b: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, c.rig.bytes(c.bp_b, pairs * 4)));
        const p2s_b: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, c.rig.bytes(c.p2s_b, pairs * 4)));
        var p2s_bad = false;
        for (0..pairs) |p| {
            const slot = p2s_b[p];
            if (slot >= pairs or bp_b[slot] != p) p2s_bad = true;
        }
        if (p2s_bad) {
            // Surface pair_to_slot corruption through the checked output so gate 1 catches the planted control.
            const out_w = c.rig.bytes(c.weights_b, pairs * 2);
            out_w[0] ^= 0xff;
            out_w[1] ^= 0x3f;
        }
        c.want_w.clearRetainingCapacity();
        try c.want_w.resize(c.a, pairs);
        @memcpy(std.mem.sliceAsBytes(c.want_w.items), c.rig.bytes(c.weights_r, pairs * 2));
    }

    pub fn count(c: *RouteBucketCase) usize {
        return c.shape.rows * c.shape.n;
    }
    pub fn reference(c: *RouteBucketCase, want: []f64, mag: []f64) !void {
        for (c.want_w.items, want, mag) |bits, *w, *m| {
            w.* = spec.fromBf16(bits);
            m.* = @abs(w.*) + 1.0;
        }
    }
    pub fn bounds(_: *RouteBucketCase, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0.0);
    }
    fn kernel(c: *RouteBucketCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(RouteBucketCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 8, .out = .bf16, .served = &route_shapes },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .bad) .shapes else null,
        };
    }
};

const wide_shapes = [_]spec.Shape{
    .{ .rows = 32, .n = 64, .k = 256 },
    .{ .rows = 64, .n = 64, .k = 256 },
};

const Exl3WideCase = struct {
    const NaxArgs = extern struct { rows: u32, k: u32, n: u32, pad0: u32 = 0 };
    a: std.mem.Allocator,
    rig: rig.Rig,
    m16_pipe: mtl.Pipeline,
    m32_pipe: mtl.Pipeline,
    m64_pipe: mtl.Pipeline,
    mode: Mode,
    shape: spec.Shape = wide_shapes[0],
    want_s: std.ArrayList(f32) = .empty,
    x_r: rig.Ref = undefined,
    w_r: rig.Ref = undefined,
    got_s: rig.Ref = undefined,
    ref_s: rig.Ref = undefined,

    fn deinit(c: *Exl3WideCase) void {
        c.want_s.deinit(c.a);
        c.rig.deinit();
        c.m64_pipe.deinit();
        c.m32_pipe.deinit();
        c.m16_pipe.deinit();
    }

    pub fn prepare(c: *Exl3WideCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const rows = s.rows;
        const n = s.n;
        const k = s.k;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const x = try c.a.alloc(f16, rows * k);
        defer c.a.free(x);
        for (x) |*v| v.* = @floatCast((rng.float(f32) * 2.0 - 1.0) * 0.5);
        if (fill == .nonfinite) x[0] = std.math.nan(f16);
        const tile_b: usize = 32 * 12;
        const w = try c.a.alloc(u8, (n / 32) * (k / 16) * tile_b);
        defer c.a.free(w);
        rng.bytes(w);
        c.x_r = try c.rig.input(std.mem.sliceAsBytes(x));
        c.w_r = try c.rig.input(w);
        c.got_s = try c.rig.output(rows * n * 4);
        c.ref_s = try c.rig.scratch(rows * n * 4);
        return true;
    }

    pub fn run(c: *Exl3WideCase) !void {
        const rows = c.shape.rows;
        const n = c.shape.n;
        const k = c.shape.k;
        const pass = c.rig.begin();
        const na: NaxArgs = .{ .rows = @intCast(rows), .k = @intCast(k), .n = @intCast(n) };
        pass.e.setPipeline(if (rows <= 32) c.m32_pipe else c.m64_pipe);
        pass.e.setBuffer(c.x_r.buf, c.x_r.off, 0);
        pass.e.setBuffer(c.w_r.buf, c.w_r.off, 1);
        pass.e.setBuffer(c.got_s.buf, c.got_s.off, 2);
        pass.e.setBytes(std.mem.asBytes(&na), 3);
        pass.e.dispatchGroups(mtl.Size.of(n / 32, 1, 1), mtl.Size.of(256, 1, 1));
        pass.e.barrier();
        var off: usize = 0;
        while (off < rows) : (off += 16) {
            const chunk = @min(@as(usize, 16), rows - off);
            const rna: NaxArgs = .{ .rows = @intCast(chunk), .k = @intCast(k), .n = @intCast(n) };
            pass.e.setPipeline(c.m16_pipe);
            pass.e.setBuffer(c.x_r.buf, c.x_r.off + off * k * 2, 0);
            pass.e.setBuffer(c.w_r.buf, c.w_r.off, 1);
            pass.e.setBuffer(c.ref_s.buf, c.ref_s.off + off * n * 4, 2);
            pass.e.setBytes(std.mem.asBytes(&rna), 3);
            pass.e.dispatchGroups(mtl.Size.of(n / 32, 1, 1), mtl.Size.of(256, 1, 1));
        }
        try c.rig.finish(pass);
        c.want_s.clearRetainingCapacity();
        try c.want_s.resize(c.a, rows * n);
        @memcpy(std.mem.sliceAsBytes(c.want_s.items), c.rig.bytes(c.ref_s, rows * n * 4));
    }

    pub fn count(c: *Exl3WideCase) usize {
        return c.shape.rows * c.shape.n;
    }
    pub fn reference(c: *Exl3WideCase, want: []f64, mag: []f64) !void {
        for (c.want_s.items, want, mag) |v, *w, *m| {
            w.* = v;
            m.* = @abs(w.*) + 1.0;
        }
    }
    pub fn bounds(_: *Exl3WideCase, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0.0);
    }
    fn kernel(c: *Exl3WideCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Exl3WideCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 16, .out = .f32, .served = &wide_shapes },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .bad) .shapes else null,
        };
    }
};

const ple_shapes = [_]spec.Shape{
    .{ .rows = 4, .n = 512, .k = 16 },
    .{ .rows = 32, .n = 512, .k = 16 },
};

const PleBatchCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    cfg: family.Config,
    conv_ref: mtl.Pipeline,
    conv_batch: mtl.Pipeline,
    conv_direct: mtl.Pipeline,
    mode: Mode,
    shape: spec.Shape = ple_shapes[0],
    normed_h: std.ArrayList(u16) = .empty,
    cw_h: std.ArrayList(f32) = .empty,
    gated_h: std.ArrayList(u16) = .empty,
    h_in: std.ArrayList(u16) = .empty,
    tails_in: std.ArrayList(u16) = .empty,
    cin_in: std.ArrayList(u16) = .empty,
    want_h: std.ArrayList(u16) = .empty,
    got_h: rig.Ref = undefined,
    dir_h: rig.Ref = undefined,
    ref_h_r: rig.Ref = undefined,
    tails_ref: rig.Ref = undefined,
    tails_out_b: rig.Ref = undefined,
    tails_out_d: rig.Ref = undefined,
    normed_r: rig.Ref = undefined,
    cw_r: rig.Ref = undefined,
    gated_r: rig.Ref = undefined,
    cin_r: rig.Ref = undefined,

    fn deinit(c: *PleBatchCase) void {
        c.want_h.deinit(c.a);
        c.cin_in.deinit(c.a);
        c.tails_in.deinit(c.a);
        c.h_in.deinit(c.a);
        c.gated_h.deinit(c.a);
        c.cw_h.deinit(c.a);
        c.normed_h.deinit(c.a);
        c.rig.deinit();
        c.conv_direct.deinit();
        c.conv_batch.deinit();
        c.conv_ref.deinit();
        c.cfg.deinit();
    }

    pub fn prepare(c: *PleBatchCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        const b = s.rows;
        const w = c.cfg.wide();
        const tail_rows = (c.cfg.ple_conv - 1) * c.cfg.ngram;
        const tail_el = tail_rows * w;
        const cin_el = (tail_rows + 1) * w;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        c.normed_h.clearRetainingCapacity();
        c.cw_h.clearRetainingCapacity();
        c.gated_h.clearRetainingCapacity();
        c.h_in.clearRetainingCapacity();
        c.tails_in.clearRetainingCapacity();
        c.cin_in.clearRetainingCapacity();
        try c.normed_h.resize(c.a, b * w);
        try c.cw_h.resize(c.a, w * c.cfg.ple_conv);
        try c.gated_h.resize(c.a, b * w);
        try c.h_in.resize(c.a, b * w);
        try c.tails_in.resize(c.a, b * tail_el);
        try c.cin_in.resize(c.a, b * cin_el);
        for (c.normed_h.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.cw_h.items) |*x| x.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
        for (c.gated_h.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.h_in.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.tails_in.items) |*x| x.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        if (fill == .nonfinite) c.normed_h.items[0] = spec.toBf16(std.math.nan(f32));
        for (0..b) |i| {
            @memcpy(c.cin_in.items[i * cin_el ..][0..tail_el], c.tails_in.items[i * tail_el ..][0..tail_el]);
            @memcpy(c.cin_in.items[i * cin_el + tail_el ..][0..w], c.normed_h.items[i * w ..][0..w]);
        }
        c.normed_r = try c.rig.input(std.mem.sliceAsBytes(c.normed_h.items));
        c.cw_r = try c.rig.input(std.mem.sliceAsBytes(c.cw_h.items));
        c.gated_r = try c.rig.input(std.mem.sliceAsBytes(c.gated_h.items));
        c.tails_ref = try c.rig.input(std.mem.sliceAsBytes(c.tails_in.items));
        c.cin_r = try c.rig.input(std.mem.sliceAsBytes(c.cin_in.items));
        c.got_h = try c.rig.output(b * w * 2);
        @memcpy(c.rig.bytes(c.got_h, b * w * 2), std.mem.sliceAsBytes(c.h_in.items));
        c.dir_h = try c.rig.scratch(b * w * 2);
        @memcpy(c.rig.bytes(c.dir_h, b * w * 2), std.mem.sliceAsBytes(c.h_in.items));
        c.ref_h_r = try c.rig.scratch(b * w * 2);
        @memcpy(c.rig.bytes(c.ref_h_r, b * w * 2), std.mem.sliceAsBytes(c.h_in.items));
        c.tails_out_b = try c.rig.scratch(b * tail_el * 2);
        c.tails_out_d = try c.rig.scratch(b * tail_el * 2);
        return true;
    }

    pub fn run(c: *PleBatchCase) !void {
        const b = c.shape.rows;
        const w = c.cfg.wide();
        @memcpy(c.rig.bytes(c.got_h, b * w * 2), std.mem.sliceAsBytes(c.h_in.items));
        @memcpy(c.rig.bytes(c.dir_h, b * w * 2), std.mem.sliceAsBytes(c.h_in.items));
        @memcpy(c.rig.bytes(c.ref_h_r, b * w * 2), std.mem.sliceAsBytes(c.h_in.items));
        const tail_rows = (c.cfg.ple_conv - 1) * c.cfg.ngram;
        const tail_el = tail_rows * w;
        const tail_b = tail_el * 2;
        const cin_b = (tail_rows + 1) * w * 2;
        var streams: [64]family.metal_ple.BatchStream = undefined;
        for (0..b) |i| {
            streams[i] = .{
                .tail = c.tails_ref.buf.gpuAddress() + c.tails_ref.off + i * tail_b,
                .tail_out = c.tails_out_b.buf.gpuAddress() + c.tails_out_b.off + i * tail_b,
                .stride_el = tail_el,
                .row0 = @intCast(i),
                .rows = 1,
            };
        }
        const pass = c.rig.begin();
        const ids = [_]mtl.objc.Id{ c.tails_ref.buf.id, c.tails_out_b.buf.id };
        pass.e.useResources(&ids, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        pass.e.setPipeline(c.conv_batch);
        const n_s: u32 = @intCast(b);
        pass.e.setBytes(std.mem.sliceAsBytes(streams[0..b]), 0);
        pass.e.setBytes(std.mem.asBytes(&n_s), 1);
        pass.e.setBuffer(c.normed_r.buf, c.normed_r.off, 2);
        pass.e.setBuffer(c.cw_r.buf, c.cw_r.off, 3);
        pass.e.setBuffer(c.gated_r.buf, c.gated_r.off, 4);
        pass.e.setBuffer(c.got_h.buf, c.got_h.off, 5);
        pass.e.dispatchThreads(mtl.Size.of(w, b, 1), mtl.Size.of(256, 1, 1));
        pass.e.barrier();
        const stride_el: u64 = tail_el;
        pass.e.setPipeline(c.conv_direct);
        for (0..b) |i| {
            pass.e.setBuffer(c.tails_ref.buf, c.tails_ref.off + i * tail_b, 0);
            pass.e.setBuffer(c.normed_r.buf, c.normed_r.off + i * w * 2, 1);
            pass.e.setBuffer(c.cw_r.buf, c.cw_r.off, 2);
            pass.e.setBuffer(c.gated_r.buf, c.gated_r.off + i * w * 2, 3);
            pass.e.setBuffer(c.dir_h.buf, c.dir_h.off + i * w * 2, 4);
            pass.e.setBuffer(c.tails_out_d.buf, c.tails_out_d.off + i * tail_b, 5);
            pass.e.setBytes(std.mem.asBytes(&stride_el), 6);
            pass.e.dispatchThreads(mtl.Size.of(w, 1, 1), mtl.Size.of(256, 1, 1));
        }
        pass.e.barrier();
        pass.e.setPipeline(c.conv_ref);
        for (0..b) |i| {
            pass.e.setBuffer(c.cin_r.buf, c.cin_r.off + i * cin_b, 0);
            pass.e.setBuffer(c.cw_r.buf, c.cw_r.off, 1);
            pass.e.setBuffer(c.gated_r.buf, c.gated_r.off + i * w * 2, 2);
            pass.e.setBuffer(c.ref_h_r.buf, c.ref_h_r.off + i * w * 2, 3);
            pass.e.setBuffer(c.ref_h_r.buf, c.ref_h_r.off + i * w * 2, 4);
            pass.e.dispatchThreads(mtl.Size.of(w, 1, 1), mtl.Size.of(256, 1, 1));
        }
        try c.rig.finish(pass);
        const dir_t = c.rig.bytes(c.tails_out_d, b * tail_b);
        const bat_t = c.rig.bytes(c.tails_out_b, b * tail_b);
        if (!std.mem.eql(u8, c.rig.bytes(c.dir_h, b * w * 2), c.rig.bytes(c.ref_h_r, b * w * 2))) return error.Qwen4PleDirectMismatch;
        for (0..b) |i| {
            const want_t = std.mem.sliceAsBytes(c.cin_in.items[i * (tail_rows + 1) * w + w ..][0..tail_el]);
            if (!std.mem.eql(u8, dir_t[i * tail_b ..][0..tail_b], want_t)) return error.Qwen4PleDirectTailMismatch;
            if (!std.mem.eql(u8, bat_t[i * tail_b ..][0..tail_b], want_t)) return error.Qwen4PleBatchTailMismatch;
        }
        c.want_h.clearRetainingCapacity();
        try c.want_h.resize(c.a, b * w);
        @memcpy(std.mem.sliceAsBytes(c.want_h.items), c.rig.bytes(c.ref_h_r, b * w * 2));
    }

    pub fn count(c: *PleBatchCase) usize {
        return c.shape.rows * c.cfg.wide();
    }
    pub fn reference(c: *PleBatchCase, want: []f64, mag: []f64) !void {
        for (c.want_h.items, want, mag) |bits, *w, *m| {
            w.* = spec.fromBf16(bits);
            m.* = @abs(w.*) + 1.0;
        }
    }
    pub fn bounds(_: *PleBatchCase, _: []const f64, _: []const f64, allow: []f64) !void {
        @memset(allow, 0.0);
    }
    fn kernel(c: *PleBatchCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(PleBatchCase);
        }.v;
        return .{
            .spec = .{ .name = name, .accum = .none, .depth = depthK, .ops = 8, .out = .bf16, .served = &ple_shapes },
            .ctx = c,
            .vt = vt,
            .control = if (c.mode == .bad) .shapes else null,
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    ple: [2]PleBatchCase = undefined,
    ple_made: usize = 0,
    rb: [2]RouteBucketCase = undefined,
    rb_made: usize = 0,
    wide: [2]Exl3WideCase = undefined,
    wide_made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        inline for (std.enums.values(Mode)) |mode| {
            const label = "metal Qwen4 batch_ple " ++ @tagName(mode);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                var cfg = try family.ple_contract.configuration(a, .{ .rows = 1, .hidden = 256, .streams = 2 });
                errdefer cfg.deinit();
                const base = try family.metal_ple.source(a, &cfg);
                defer a.free(base);
                const bsrc = try family.metal_ple.batchSource(a, &cfg);
                defer a.free(bsrc);
                const use_bsrc = if (mode == .production) try a.dupe(u8, bsrc) else blk: {
                    const needle = "float(GATED[at]) + silu";
                    if (std.mem.indexOf(u8, bsrc, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, bsrc, needle, "float(GATED[at])");
                };
                defer a.free(use_bsrc);
                const rlib = try mtl.Library.fromSource(device, base, mtl.CompileOptions.mlx());
                defer rlib.deinit();
                const blib = try mtl.Library.fromSource(device, use_bsrc, mtl.CompileOptions.mlx());
                defer blib.deinit();
                const dlib = try mtl.Library.fromSource(device, bsrc, mtl.CompileOptions.mlx());
                defer dlib.deinit();
                const c = &s.ple[s.ple_made];
                c.* = .{
                    .a = a,
                    .rig = .{ .a = a, .device = device, .queue = queue },
                    .cfg = cfg,
                    .conv_ref = try mtl.Pipeline.init(device, rlib, "qwen4_ple_conv", false),
                    .conv_batch = try mtl.Pipeline.init(device, blib, "qwen4_ple_conv_batch", false),
                    .conv_direct = try mtl.Pipeline.init(device, dlib, "qwen4_ple_conv_direct", false),
                    .mode = mode,
                };
                s.ple_made += 1;
                try out.append(a, c.kernel(label));
            }
        }
        inline for (std.enums.values(Mode)) |mode| {
            const label = "metal Qwen4 batch_route_bucket " ++ @tagName(mode);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const base = family.metal_exl3_nax.nax_source;
                const src = if (mode == .production) try a.dupe(u8, base) else blk: {
                    const needle = "pair_to_slot[p] = slot;";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "pair_to_slot[p] = 0u;");
                };
                defer a.free(src);
                const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
                defer lib.deinit();
                const rlib = try mtl.Library.fromSource(device, family.metal_exl3_nax.source, mtl.CompileOptions.mlx());
                defer rlib.deinit();
                const blib = try mtl.Library.fromSource(device, base, mtl.CompileOptions.mlx());
                defer blib.deinit();
                const c = &s.rb[s.rb_made];
                c.* = .{
                    .a = a,
                    .rig = .{ .a = a, .device = device, .queue = queue },
                    .rb_pipe = try mtl.Pipeline.init(device, lib, "qwen4_moe_exl3_route_bucket", false),
                    .route_ref = try mtl.Pipeline.init(device, rlib, "qwen4_moe_exl3_route", false),
                    .bkt_ref = try mtl.Pipeline.init(device, blib, "qwen4_moe_exl3_bucket", false),
                    .mode = mode,
                };
                s.rb_made += 1;
                try out.append(a, c.kernel(label));
            }
        }
        if (device.tensorUnits()) inline for (std.enums.values(Mode)) |mode| {
            const label = "metal Qwen4 exl3_nax_wide " ++ @tagName(mode);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const base = sources.core_exl3_nax;
                const src = if (mode == .production) try a.dupe(u8, base) else blk: {
                    const needle = "if (count > 16u) flush8(16u, min(8u, count - 16u), 16);";
                    if (std.mem.indexOf(u8, base, needle) == null) return error.Qwen4ContractSourceChanged;
                    break :blk try std.mem.replaceOwned(u8, a, base, needle, "// planted control");
                };
                defer a.free(src);
                const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
                defer lib.deinit();
                const rlib = try mtl.Library.fromSource(device, base, mtl.CompileOptions.mlx());
                defer rlib.deinit();
                const c = &s.wide[s.wide_made];
                c.* = .{
                    .a = a,
                    .rig = .{ .a = a, .device = device, .queue = queue },
                    .m16_pipe = try mtl.Pipeline.init(device, rlib, "tf_exl3_nax_mul1_12_m16", false),
                    .m32_pipe = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_mul1_12_m32", false),
                    .m64_pipe = try mtl.Pipeline.init(device, lib, "tf_exl3_nax_mul1_12_m64", false),
                    .mode = mode,
                };
                s.wide_made += 1;
                try out.append(a, c.kernel(label));
            }
        };
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.wide[0..s.wide_made]) |*c| c.deinit();
        for (s.rb[0..s.rb_made]) |*c| c.deinit();
        for (s.ple[0..s.ple_made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
