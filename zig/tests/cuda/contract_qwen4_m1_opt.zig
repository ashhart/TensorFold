//! Qwen4 0-ULP M=1 GDN, fused HC norm/writeback-norm, embed broadcast, and argmax kernels under the contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("qwen4").family;
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Hc = family.cuda_hc.Kernels(cuda);
const Pw = core.hc_pointwise_cuda_adapter(core.hc_pointwise, cuda).Kernels;
const Gdn = family.cuda_gdn.Kernels(cuda);
const HcOpt = family.cuda_hc_opt.HcOpt(cuda);

const dims = 2048;
const streams = 4;
const wide = dims * streams;

const hc_shapes = [_]c.Shape{
    .{ .rows = 1, .n = wide, .k = 1 },
    .{ .rows = 4, .n = wide, .k = 1 },
    .{ .rows = 16, .n = wide, .k = 1 },
};
const gdn_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 16, .k = 32 },
    .{ .rows = 1, .n = 16, .k = 48 },
};
const argmax_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 1024, .k = 1 },
    .{ .rows = 1, .n = 248320, .k = 1 },
    .{ .rows = 1, .n = 248327, .k = 1 },
};

pub const Kind = enum { hc_norm, hc_wb_norm, hc_wb_norm_fast, embed_bcast, argmax, gdn_m1 };
pub const Entry = struct {
    name: []const u8,
    kind: Kind,
    control: bool = false,
    round_mid: bool = false,
    gate: family.cuda_gdn.Gate = .silu,
    shapes: []const c.Shape,
};

pub const entries = [_]Entry{
    .{ .name = "qwen4_hc tf_qwen4_hc_norm_2048_4", .kind = .hc_norm, .shapes = &hc_shapes },
    .{ .name = "control: tf_qwen4_hc_norm_2048_4 wrong eps", .kind = .hc_norm, .control = true, .shapes = &hc_shapes },
    .{ .name = "qwen4_hc tf_qwen4_hc_writeback_norm_2048_4 (round_mid=0)", .kind = .hc_wb_norm, .round_mid = false, .shapes = &hc_shapes },
    .{ .name = "qwen4_hc tf_qwen4_hc_writeback_norm_2048_4 (round_mid=1)", .kind = .hc_wb_norm, .round_mid = true, .shapes = &hc_shapes },
    .{ .name = "control: tf_qwen4_hc_writeback_norm_2048_4 wrong eps", .kind = .hc_wb_norm, .control = true, .round_mid = true, .shapes = &hc_shapes },
    .{ .name = "qwen4_hc tf_qwen4_hc_writeback_norm_2048_4_fast (round_mid=0)", .kind = .hc_wb_norm_fast, .round_mid = false, .shapes = &hc_shapes },
    .{ .name = "qwen4_hc tf_qwen4_hc_writeback_norm_2048_4_fast (round_mid=1)", .kind = .hc_wb_norm_fast, .round_mid = true, .shapes = &hc_shapes },
    .{ .name = "control: tf_qwen4_hc_writeback_norm_2048_4_fast wrong eps", .kind = .hc_wb_norm_fast, .control = true, .round_mid = true, .shapes = &hc_shapes },
    .{ .name = "qwen4_hc tf_qwen4_embed_broadcast", .kind = .embed_bcast, .shapes = &hc_shapes },
    .{ .name = "control: tf_qwen4_embed_broadcast drops last row", .kind = .embed_bcast, .control = true, .shapes = &hc_shapes },
    .{ .name = "qwen4_hc tf_qwen4_argmax_bf16", .kind = .argmax, .shapes = &argmax_shapes },
    .{ .name = "control: tf_qwen4_argmax_bf16 drops tail column", .kind = .argmax, .control = true, .shapes = &argmax_shapes },
    .{ .name = "qwen4_gdn qwen4_gdn_m1 (silu)", .kind = .gdn_m1, .gate = .silu, .shapes = &gdn_shapes },
    .{ .name = "qwen4_gdn qwen4_gdn_m1 (sigmoid)", .kind = .gdn_m1, .gate = .sigmoid, .shapes = &gdn_shapes },
    .{ .name = "control: qwen4_gdn_m1 drops last V block", .kind = .gdn_m1, .control = true, .gate = .silu, .shapes = &gdn_shapes },
};

fn noSums(_: c.Shape) usize {
    return 0;
}

pub fn spec(e: Entry) c.Spec {
    return .{
        .name = e.name,
        .accum = .none,
        .depth = noSums,
        .out = .raw,
        .nan = .{ .stated = "every output byte equal to the launches it replaces, planted non-finite rows included" },
        .replaces = switch (e.kind) {
            .hc_norm => "fn_hc_writeback0 then fn_hc_normalize_cols",
            .hc_wb_norm, .hc_wb_norm_fast => "qwen4_hc_branch then fn_hc_writeback0 then fn_hc_normalize_cols",
            .embed_bcast => "four stream device copies of [rows, 2048] bf16",
            .argmax => "tf_argmax_rows_i32_kernel",
            .gdn_m1 => "qwen4_gdn_chain at rows=1",
        },
        .served = e.shapes,
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    entry: Entry,
    hc: *const Hc,
    pw: *const Pw,
    opt: *HcOpt,
    gdn: *Gdn,
    pick: cuda.Function,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    a_ptr: u64 = 0,
    a_len: usize = 0,
    b_ptr: u64 = 0,
    b_len: usize = 0,
    c_ptr: u64 = 0,
    c_len: usize = 0,
    d_ptr: u64 = 0,
    d_len: usize = 0,
    s_ptr: u64 = 0,
    s_len: usize = 0,
    out_ptr: u64 = 0,
    out_len: usize = 0,
    base_ptr: u64 = 0,
    gdn_in: [7]core.weight_only.Range = undefined,
    gdn_z: family.cuda_gdn.Sizes = undefined,
    seen: std.ArrayList(u8) = .empty,
    msg: [160]u8 = undefined,

    pub fn deinit(self: *Case) void {
        self.seen.deinit(self.rig.gpu.gpa);
        self.rig.deinit();
    }

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.control) .shapes else null };
    }

    fn buf(self: *const Case, ptr: u64, len: usize) cuda.DeviceBuffer {
        return .{ .d = self.rig.gpu.d, .ptr = ptr, .len = len };
    }

    fn fillBf16(r: std.Random, slice: []u16, lo: f32, hi: f32) void {
        for (slice) |*v| v.* = c.toBf16(lo + r.float(f32) * (hi - lo));
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x4d314f50);
        const r = prng.random();
        switch (self.entry.kind) {
            .hc_norm => {
                if (shape.rows == 0 or shape.rows > 16 or shape.n != wide) return false;
                const m = shape.rows;
                const h = try a.alloc(u16, m * wide);
                defer a.free(h);
                fillBf16(r, h, -2.0, 2.0);
                if (fill == .nonfinite) for (0..m) |row| {
                    h[row * wide + (row % streams) * dims + 5] = switch (row % 4) {
                        0 => 0x7fc1,
                        1 => 0x7f80,
                        2 => 0xff80,
                        else => 0x8000,
                    };
                };
                const sc = try a.alloc(f32, wide);
                defer a.free(sc);
                for (sc) |*v| v.* = 0.5 + r.float(f32);
                self.a_len = h.len * 2;
                self.a_ptr = try self.rig.input(std.mem.sliceAsBytes(h));
                self.b_len = sc.len * 4;
                self.b_ptr = try self.rig.input(std.mem.sliceAsBytes(sc));
                self.s_len = m * (wide / 256) * 4;
                self.s_ptr = try self.rig.scratch(self.s_len);
                self.out_len = m * wide * 2;
                self.out_ptr = try self.rig.output(self.out_len);
                self.base_ptr = try self.rig.scratch(self.out_len);
                return true;
            },
            .hc_wb_norm, .hc_wb_norm_fast => {
                if (shape.rows == 0 or shape.rows > 16 or shape.n != wide) return false;
                const m = shape.rows;
                const h = try a.alloc(u16, m * wide);
                defer a.free(h);
                const br = try a.alloc(u16, m * dims);
                defer a.free(br);
                const inj = try a.alloc(u16, m * streams);
                defer a.free(inj);
                const sc = try a.alloc(f32, wide);
                defer a.free(sc);
                fillBf16(r, h, -2.0, 2.0);
                fillBf16(r, br, -1.5, 1.5);
                fillBf16(r, inj, -1.0, 1.0);
                for (sc) |*v| v.* = 0.5 + r.float(f32);
                if (fill == .nonfinite) for (0..m) |row| {
                    h[row * wide + (row % streams) * dims + 7] = switch (row % 4) {
                        0 => 0x7fc1,
                        1 => 0x7f80,
                        2 => 0xff80,
                        else => 0x8000,
                    };
                };
                self.a_len = h.len * 2;
                self.a_ptr = try self.rig.input(std.mem.sliceAsBytes(h));
                self.b_len = br.len * 2;
                self.b_ptr = try self.rig.input(std.mem.sliceAsBytes(br));
                self.c_len = inj.len * 2;
                self.c_ptr = try self.rig.input(std.mem.sliceAsBytes(inj));
                self.d_len = sc.len * 4;
                self.d_ptr = try self.rig.input(std.mem.sliceAsBytes(sc));
                self.s_len = m * (wide / 256) * 4;
                self.s_ptr = try self.rig.scratch(self.s_len);
                // Output packs updated H followed by normalized NORM so both are verified byte-for-byte.
                self.out_len = m * wide * 4;
                self.out_ptr = try self.rig.output(self.out_len);
                self.base_ptr = try self.rig.scratch(self.out_len);
                return true;
            },
            .embed_bcast => {
                if (shape.rows == 0 or shape.rows > 16 or shape.n != wide) return false;
                const m = shape.rows;
                const src = try a.alloc(u16, m * dims);
                defer a.free(src);
                fillBf16(r, src, -4.0, 4.0);
                if (fill == .nonfinite) src[0] = 0x7fc1;
                self.a_len = src.len * 2;
                self.a_ptr = try self.rig.input(std.mem.sliceAsBytes(src));
                self.out_len = m * wide * 2;
                self.out_ptr = try self.rig.output(self.out_len);
                self.base_ptr = try self.rig.scratch(self.out_len);
                return true;
            },
            .argmax => {
                if (shape.rows == 0 or (shape.rows != 1 and (fill != .nonfinite or shape.rows > 8 or shape.n % 8 != 0)) or shape.n == 0) return false;
                const m = shape.rows;
                const v = shape.n;
                const logits = try a.alloc(u16, m * v);
                defer a.free(logits);
                fillBf16(r, logits, -8.0, 8.0);
                // Plant a tie and (on nonfinite) NaN/+Inf/-Inf rows so exact tie/NaN order is verified.
                const hi = c.toBf16(9.5);
                for (0..m) |row_i| {
                    const row = logits[row_i * v .. (row_i + 1) * v];
                    row[v / 3] = hi;
                    row[v - 1] = if (self.entry.control) c.toBf16(12.0) else hi;
                    if (fill == .nonfinite) switch (row_i % 5) {
                        1 => row[v - 1] = 0x7fc1,
                        2 => row[v / 2] = 0x7f80,
                        3 => @memset(row, 0xff80),
                        4 => {
                            row[0] = 0x7fc1;
                            row[v - 1] = 0x7f80;
                        },
                        else => {},
                    };
                }
                self.a_len = logits.len * 2;
                self.a_ptr = try self.rig.input(std.mem.sliceAsBytes(logits));
                self.out_len = m * 4;
                self.out_ptr = try self.rig.output(self.out_len);
                self.base_ptr = try self.rig.scratch(self.out_len);
                return true;
            },
            .gdn_m1 => {
                if (shape.rows == 0 or (shape.rows != 1 and (fill != .nonfinite or shape.rows > 8)) or shape.n == 0 or shape.k == 0 or shape.k % shape.n != 0) return false;
                const p: family.cuda_gdn.Params = .{ .rows = 1, .keys = shape.n, .values = shape.k, .eps = 1e-6, .gate = self.entry.gate, .weight_flags = 11 };
                const z = try family.cuda_gdn.sizes(p);
                self.gdn_z = z;
                const lens = [_]usize{ z.projection, z.conv_state, z.conv_weight, z.state, z.scalar, z.scalar, z.norm };
                for (lens, 0..) |len, i| {
                    const bytes = try a.alignedAlloc(u8, .@"4", len);
                    defer a.free(bytes);
                    if (i == 0 or i == 1 or i == 2) {
                        fillBf16(r, std.mem.bytesAsSlice(u16, bytes), -0.5, 0.5);
                        if (fill == .nonfinite and i == 0) {
                            const ps = std.mem.bytesAsSlice(u16, bytes);
                            ps[3] = 0x7fc1;
                            ps[131] = 0x7f80;
                            ps[259] = 0xff80;
                            ps[387] = 0x8000;
                        }
                    } else {
                        for (std.mem.bytesAsSlice(f32, bytes)) |*x| x.* = if (i == 4) -1.0 - r.float(f32) else (r.float(f32) - 0.5) * 0.5;
                    }
                    self.gdn_in[i] = .{ .address = @intCast(try self.rig.input(bytes)), .len = len };
                }
                self.out_len = z.output + z.sums + z.state;
                self.out_ptr = try self.rig.output(self.out_len);
                self.base_ptr = try self.rig.scratch(self.out_len);
                return true;
            },
        }
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s;
        switch (self.entry.kind) {
            .hc_norm => {
                const m = self.shape.rows;
                var a: cuda.Args = .{};
                a.add(self.a_ptr);
                a.add(self.b_ptr);
                a.add(self.out_ptr);
                a.add(if (self.entry.control) @as(f32, 1e-2) else @as(f32, 1e-6));
                try cuda.launch.launch(self.opt.hc_norm.?, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, s, &a);
            },
            .hc_wb_norm, .hc_wb_norm_fast => {
                const m = self.shape.rows;
                const h_bytes = m * wide * 2;
                try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(self.out_ptr, self.a_ptr, h_bytes, s.handle), "wb copy");
                var a: cuda.Args = .{};
                a.add(self.out_ptr);
                a.add(self.b_ptr);
                a.add(self.c_ptr);
                a.add(self.d_ptr);
                a.add(self.out_ptr + h_bytes);
                a.add(@as(c_int, @intFromBool(self.entry.round_mid)));
                a.add(if (self.entry.control) @as(f32, 1e-2) else @as(f32, 1e-6));
                if (self.entry.kind == .hc_wb_norm_fast) {
                    try cuda.launch.launch(self.opt.hc_wb_norm_fast.?, .{ .grid = .{ .x = 4, .y = @intCast(m) }, .block = .{ .x = 256 } }, s, &a);
                } else {
                    try cuda.launch.launch(self.opt.hc_wb_norm.?, .{ .grid = .{ .x = @intCast(m) }, .block = .{ .x = 256 } }, s, &a);
                }
            },
            .embed_bcast => {
                const m = self.shape.rows;
                if (self.entry.control) {
                    try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemsetD8Async(self.out_ptr, 0, self.out_len, s.handle), "embed ctl zero");
                    if (m > 1) _ = try self.opt.launchEmbedBroadcast(s, self.a_ptr, self.out_ptr, m - 1);
                } else {
                    if (!try self.opt.launchEmbedBroadcast(s, self.a_ptr, self.out_ptr, m)) return error.Qwen4HcGeometry;
                }
            },
            .argmax => {
                const v = if (self.entry.control) self.shape.n - 1 else self.shape.n;
                for (0..self.shape.rows) |row_i| {
                    const in_ptr = self.a_ptr + row_i * self.shape.n * 2;
                    const out_ptr = self.out_ptr + row_i * 4;
                    if (!try self.opt.launchArgmax(self.rig.gpu.d, s, in_ptr, v, out_ptr)) return error.Qwen4HcGeometry;
                }
            },
            .gdn_m1 => {
                const p: family.cuda_gdn.Params = .{ .rows = 1, .keys = self.shape.n, .values = self.shape.k, .eps = 1e-6, .gate = self.entry.gate, .weight_flags = 11 };
                const z = self.gdn_z;
                var ranges: [10]core.weight_only.Range = undefined;
                @memcpy(ranges[0..7], &self.gdn_in);
                ranges[7] = .{ .address = @intCast(self.out_ptr), .len = z.output };
                ranges[8] = .{ .address = @intCast(self.out_ptr + z.output), .len = z.sums };
                ranges[9] = .{ .address = @intCast(self.out_ptr + z.output + z.sums), .len = z.state };
                try self.gdn.encodeM1(s, p, ranges, self.entry.control);
            },
        }
        try s.synchronize();
    }

    fn baseline(self: *Case) ![]const u8 {
        const s = self.rig.s;
        switch (self.entry.kind) {
            .hc_norm => {
                const m = self.shape.rows;
                const bh = self.buf(self.a_ptr, self.a_len);
                const bs = self.buf(self.s_ptr, self.s_len);
                const bsc = self.buf(self.b_ptr, self.b_len);
                const bo = self.buf(self.base_ptr, self.out_len);
                const p: family.hc_layout.Call = .{ .rows = m, .eps = 1e-6 };
                try self.hc.encode(s, .sum, p, &.{ .{ .buffer = &bh, .len = bh.len }, .{ .buffer = &bs, .len = bs.len } });
                try self.hc.encode(s, .norm, p, &.{ .{ .buffer = &bh, .len = bh.len }, .{ .buffer = &bs, .len = bs.len }, .{ .buffer = &bsc, .len = bsc.len }, .{ .buffer = &bo, .len = bo.len } });
            },
            .hc_wb_norm, .hc_wb_norm_fast => {
                const m = self.shape.rows;
                const h_bytes = m * wide * 2;
                const bh_in = self.buf(self.a_ptr, self.a_len);
                const bbr = self.buf(self.b_ptr, self.b_len);
                const binj = self.buf(self.c_ptr, self.c_len);
                const bsc = self.buf(self.d_ptr, self.d_len);
                const bs = self.buf(self.s_ptr, self.s_len);
                const bh_out = self.buf(self.base_ptr, h_bytes);
                const bnorm = self.buf(self.base_ptr + h_bytes, h_bytes);
                try self.pw.encode(s, .{ .rows = @intCast(m), .hidden = dims, .streams = streams, .op = .branch, .round_mid = if (self.entry.round_mid) .hf else .native }, .{ .{ .buffer = &bh_in, .len = bh_in.len }, .{ .buffer = &bbr, .len = bbr.len }, .{ .buffer = &binj, .len = binj.len }, .{ .buffer = &bh_out, .len = bh_out.len } });
                const p: family.hc_layout.Call = .{ .rows = m, .eps = 1e-6 };
                try self.hc.encode(s, .sum, p, &.{ .{ .buffer = &bh_out, .len = bh_out.len }, .{ .buffer = &bs, .len = bs.len } });
                try self.hc.encode(s, .norm, p, &.{ .{ .buffer = &bh_out, .len = bh_out.len }, .{ .buffer = &bs, .len = bs.len }, .{ .buffer = &bsc, .len = bsc.len }, .{ .buffer = &bnorm, .len = bnorm.len } });
            },
            .embed_bcast => {
                const m = self.shape.rows;
                const row_b = dims * 2;
                for (0..m) |r_i| for (0..streams) |st| {
                    try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(self.base_ptr + (r_i * streams + st) * row_b, self.a_ptr + r_i * row_b, row_b, s.handle), "embed base");
                };
            },
            .argmax => {
                var a: cuda.Args = .{};
                a.add(self.a_ptr);
                a.add(self.base_ptr);
                a.add(@as(i64, @intCast(self.shape.rows)));
                a.add(@as(i64, @intCast(self.shape.n)));
                a.add(@as(i64, @intCast(self.shape.n)));
                a.add(@as(i32, 0));
                try cuda.launch.launch(self.pick, .{ .grid = .{ .x = @intCast(self.shape.rows) }, .block = .{ .x = 256 } }, s, &a);
            },
            .gdn_m1 => {
                const p: family.cuda_gdn.Params = .{ .rows = 1, .keys = self.shape.n, .values = self.shape.k, .eps = 1e-6, .gate = self.entry.gate, .weight_flags = 11 };
                const z = self.gdn_z;
                var ranges: [10]core.weight_only.Range = undefined;
                @memcpy(ranges[0..7], &self.gdn_in);
                ranges[7] = .{ .address = @intCast(self.base_ptr), .len = z.output };
                ranges[8] = .{ .address = @intCast(self.base_ptr + z.output), .len = z.sums };
                ranges[9] = .{ .address = @intCast(self.base_ptr + z.output + z.sums), .len = z.state };
                try self.gdn.testEncode(s, p, ranges, .production, 0);
            },
        }
        try s.synchronize();
        return self.rig.bytes(self.base_ptr, self.out_len);
    }

    pub fn replaced(self: *Case) ![]const u8 {
        return self.baseline();
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.baseline();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "bytes differ from replaced launch at byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
    }

    pub fn count(self: *Case) usize {
        return self.out_len;
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

pub const Suite = struct {
    hc: Hc,
    opt: HcOpt,
    gdn: Gdn,
    cases: [entries.len]Case = undefined,
    stream: cuda.Stream,

    pub fn create(a: std.mem.Allocator, gpu: tc.Gpu, stream: cuda.Stream, hc_mod: *const cuda.Module, pw: *const Pw, pick: cuda.Function, out: *std.ArrayList(g.Kernel)) !*Suite {
        const self = try a.create(Suite);
        errdefer a.destroy(self);
        var hc = try Hc.load(gpu.d, cuda.kernels.flashnext_hc, .{ .hidden = dims, .streams = streams });
        errdefer hc.close(stream) catch {};
        var gdn_k = try Gdn.load(gpu.d, cuda.kernels.qwen4_gdn);
        errdefer gdn_k.close(stream) catch {};
        var opt = HcOpt.init(hc_mod);
        errdefer opt.deinit();
        if (opt.hc_norm == null or opt.hc_wb_norm == null or opt.hc_wb_norm_fast == null or opt.embed_bcast == null or opt.argmax_part == null or opt.argmax_final == null) return error.Qwen4HcThreads;
        if (gdn_k.m1 == null) return error.Qwen4GdnControls;
        self.* = .{ .hc = hc, .opt = opt, .gdn = gdn_k, .stream = stream };
        for (&self.cases, entries) |*case, e| {
            case.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .entry = e, .hc = &self.hc, .pw = pw, .opt = &self.opt, .gdn = &self.gdn, .pick = pick };
            try out.append(a, case.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Suite, a: std.mem.Allocator) void {
        self.stream.synchronize() catch return;
        for (&self.cases) |*case| case.deinit();
        self.opt.deinit();
        self.gdn.close(self.stream) catch {};
        self.hc.close(self.stream) catch {};
        a.destroy(self);
    }
};
