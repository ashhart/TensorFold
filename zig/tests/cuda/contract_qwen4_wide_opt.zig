//! Qwen4 0-ULP wide GDN, fused M=1 conv-save, and vectorized HC pointwise kernels under the contract.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("qwen4").family;
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Pw = core.hc_pointwise_cuda_adapter(core.hc_pointwise, cuda).Kernels;
const Gdn = family.cuda_gdn.Kernels(cuda);
const GdnWide = family.cuda_gdn_wide;
const HcOpt = family.cuda_hc_opt.HcOpt(cuda);

const dims = 2048;
const streams = 4;

const pw_shapes = [_]c.Shape{
    .{ .rows = 1, .n = dims, .k = 1 },
    .{ .rows = 4, .n = dims, .k = 1 },
    .{ .rows = 16, .n = dims, .k = 1 },
};
const m1_save_shapes = [_]c.Shape{
    .{ .rows = 1, .n = 16, .k = 32 },
    .{ .rows = 1, .n = 16, .k = 48 },
};
const wide_gdn_shapes = [_]c.Shape{
    .{ .rows = 8, .n = 16, .k = 32 },
    .{ .rows = 12, .n = 16, .k = 32 },
    .{ .rows = 16, .n = 16, .k = 32 },
};

pub const Kind = enum { pw_vec, gdn_m1_save, gdn_prepare, gdn_recur, gdn_recur_fast, gdn_finish };
pub const Entry = struct {
    name: []const u8,
    kind: Kind,
    control: bool = false,
    op: core.hc_pointwise.Op = .branch,
    in_place: bool = false,
    strided_gate: bool = false,
    round_mid: bool = false,
    gate: family.cuda_gdn.Gate = .silu,
    shapes: []const c.Shape,
};

pub const entries = [_]Entry{
    .{ .name = "qwen4_hc tf_qwen4_hc_pointwise_vec (branch, round_mid=0)", .kind = .pw_vec, .op = .branch, .round_mid = false, .shapes = &pw_shapes },
    .{ .name = "qwen4_hc tf_qwen4_hc_pointwise_vec (branch, round_mid=1)", .kind = .pw_vec, .op = .branch, .round_mid = true, .shapes = &pw_shapes },
    .{ .name = "qwen4_hc tf_qwen4_hc_pointwise_vec (branch, in-place, round_mid=1)", .kind = .pw_vec, .op = .branch, .in_place = true, .round_mid = true, .shapes = &pw_shapes },
    .{ .name = "qwen4_hc tf_qwen4_hc_pointwise_vec (output_gate, round_mid=0)", .kind = .pw_vec, .op = .output_gate, .round_mid = false, .shapes = &pw_shapes },
    .{ .name = "qwen4_hc tf_qwen4_hc_pointwise_vec (output_gate, strided, round_mid=1)", .kind = .pw_vec, .op = .output_gate, .strided_gate = true, .round_mid = true, .shapes = &pw_shapes },
    .{ .name = "control: tf_qwen4_hc_pointwise_vec wrong round_mid", .kind = .pw_vec, .control = true, .op = .branch, .round_mid = true, .shapes = &pw_shapes },
    .{ .name = "qwen4_gdn qwen4_gdn_m1_step_save (silu)", .kind = .gdn_m1_save, .gate = .silu, .shapes = &m1_save_shapes },
    .{ .name = "qwen4_gdn qwen4_gdn_m1_step_save (sigmoid)", .kind = .gdn_m1_save, .gate = .sigmoid, .shapes = &m1_save_shapes },
    .{ .name = "control: qwen4_gdn_m1_step_save skips conv save", .kind = .gdn_m1_save, .control = true, .gate = .silu, .shapes = &m1_save_shapes },
    .{ .name = "qwen4_gdn qwen4_gdn_prepare", .kind = .gdn_prepare, .gate = .silu, .shapes = &wide_gdn_shapes },
    .{ .name = "control: qwen4_gdn_prepare wrong weight_flags", .kind = .gdn_prepare, .control = true, .gate = .silu, .shapes = &wide_gdn_shapes },
    .{ .name = "qwen4_gdn qwen4_gdn_recur", .kind = .gdn_recur, .gate = .silu, .shapes = &wide_gdn_shapes },
    .{ .name = "control: qwen4_gdn_recur drops last warp", .kind = .gdn_recur, .control = true, .gate = .silu, .shapes = &wide_gdn_shapes },
    .{ .name = "qwen4_gdn qwen4_gdn_recur_fast (silu)", .kind = .gdn_recur_fast, .gate = .silu, .shapes = &wide_gdn_shapes },
    .{ .name = "qwen4_gdn qwen4_gdn_recur_fast (sigmoid)", .kind = .gdn_recur_fast, .gate = .sigmoid, .shapes = &wide_gdn_shapes },
    .{ .name = "control: qwen4_gdn_recur_fast drops last block", .kind = .gdn_recur_fast, .control = true, .gate = .silu, .shapes = &wide_gdn_shapes },
    .{ .name = "qwen4_gdn qwen4_gdn_finish", .kind = .gdn_finish, .gate = .silu, .shapes = &wide_gdn_shapes },
    .{ .name = "control: qwen4_gdn_finish wrong eps", .kind = .gdn_finish, .control = true, .gate = .silu, .shapes = &wide_gdn_shapes },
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
            .pw_vec => "qwen4_hc_pointwise",
            .gdn_m1_save => "qwen4_gdn_chain + saveConvMode at rows=1",
            .gdn_prepare, .gdn_recur, .gdn_recur_fast, .gdn_finish => "qwen4_gdn_chain(last_only=true)",
        },
        .served = e.shapes,
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    entry: Entry,
    pw: *const Pw,
    opt: *const HcOpt,
    gdn: *Gdn,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    a_ptr: u64 = 0,
    a_len: usize = 0,
    b_ptr: u64 = 0,
    b_len: usize = 0,
    c_ptr: u64 = 0,
    c_len: usize = 0,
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

    fn prepareGdnInputs(self: *Case, p: family.cuda_gdn.Params, fill: g.Fill, r: std.Random) !void {
        const a = self.rig.gpu.gpa;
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
    }

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x57494445);
        const r = prng.random();
        switch (self.entry.kind) {
            .pw_vec => {
                if (shape.rows == 0 or shape.rows > 16 or shape.n == 0 or (shape.n & 7) != 0) return false;
                const m = shape.rows;
                const h = shape.n;
                const st: usize = if (self.entry.op == .branch) streams else 1;
                const g_dim: usize = if (self.entry.strided_gate) 256 else 0;
                const g_stride: usize = if (self.entry.strided_gate) h * 2 else 0;
                if (g_dim > 0 and h % g_dim != 0) return false;
                const x = try a.alloc(u16, m * st * h);
                defer a.free(x);
                const br_len = if (g_stride > 0) (m - 1) * g_stride + h * 2 else m * h;
                const br = try a.alloc(u16, br_len);
                defer a.free(br);
                const gate = try a.alloc(u16, if (self.entry.op == .branch) m * st else 1);
                defer a.free(gate);
                fillBf16(r, x, -2.0, 2.0);
                fillBf16(r, br, -1.5, 1.5);
                fillBf16(r, gate, -1.0, 1.0);
                if (fill == .nonfinite) for (0..m) |row| {
                    x[row * st * h + 5] = switch (row % 4) {
                        0 => 0x7fc1,
                        1 => 0x7f80,
                        2 => 0xff80,
                        else => 0x8000,
                    };
                };
                self.a_len = x.len * 2;
                self.a_ptr = try self.rig.input(std.mem.sliceAsBytes(x));
                self.b_len = br.len * 2;
                self.b_ptr = try self.rig.input(std.mem.sliceAsBytes(br));
                self.c_len = gate.len * 2;
                self.c_ptr = try self.rig.input(std.mem.sliceAsBytes(gate));
                self.out_len = self.a_len;
                self.out_ptr = try self.rig.output(self.out_len);
                self.base_ptr = try self.rig.scratch(self.out_len);
                return true;
            },
            .gdn_m1_save => {
                if (shape.rows == 0 or (shape.rows != 1 and (fill != .nonfinite or shape.rows > 8)) or shape.n == 0 or shape.k == 0 or shape.k % shape.n != 0) return false;
                const p: family.cuda_gdn.Params = .{ .rows = 1, .keys = shape.n, .values = shape.k, .eps = 1e-6, .gate = self.entry.gate, .weight_flags = 11 };
                try self.prepareGdnInputs(p, fill, r);
                const z = self.gdn_z;
                self.out_len = z.output + z.sums + z.state + z.conv_state;
                self.out_ptr = try self.rig.output(self.out_len);
                self.base_ptr = try self.rig.scratch(self.out_len);
                return true;
            },
            .gdn_prepare, .gdn_recur, .gdn_recur_fast, .gdn_finish => {
                if (shape.rows == 0 or shape.rows > 32 or shape.n != 16 or shape.k != 32) return false;
                const p: family.cuda_gdn.Params = .{ .rows = shape.rows, .keys = 16, .values = 32, .eps = 1e-6, .gate = self.entry.gate, .weight_flags = 11 };
                try self.prepareGdnInputs(p, fill, r);
                const z = self.gdn_z;
                self.s_len = shape.rows * GdnWide.words * 4;
                self.s_ptr = try self.rig.scratch(self.s_len);
                self.out_len = z.output + z.sums + z.state;
                self.out_ptr = try self.rig.output(self.out_len);
                self.base_ptr = try self.rig.scratch(self.out_len);
                return true;
            },
        }
    }

    fn runWide(self: *Case, use_fast: bool) !void {
        const s = self.rig.s;
        const w = self.gdn.wide orelse return error.Qwen4GdnControls;
        const n = self.shape.rows;
        const z = self.gdn_z;
        const out_y = self.out_ptr;
        const out_xs = self.out_ptr + z.output;
        const out_st = self.out_ptr + z.output + z.sums;
        const flags: c_int = if (self.entry.kind == .gdn_prepare and self.entry.control) 3 else 11;

        if (self.entry.control and (self.entry.kind == .gdn_recur or self.entry.kind == .gdn_recur_fast)) {
            try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemsetD8Async(self.out_ptr, 0, self.out_len, s.handle), "wide ctl zero");
        }

        var args: cuda.Args = .{};
        for ([_]usize{ 0, 1, 2, 4, 5 }) |i| args.add(@as(u64, self.gdn_in[i].address));
        args.add(self.s_ptr);
        args.add(@as(c_int, @intCast(n)));
        args.add(flags);
        args.add(@as(c_int, 0));
        const qkv_jobs = ((n + 7) / 8) * 64;
        try cuda.launch.launch(w.prepare, .{ .grid = .{ .x = @intCast((qkv_jobs + n + 3) / 4) }, .block = .{ .x = 128 } }, s, &args);

        args = .{};
        args.add(self.s_ptr);
        args.add(@as(u64, self.gdn_in[3].address));
        args.add(out_st);
        args.add(out_y);
        args.add(@as(c_int, @intCast(n)));
        if (use_fast) {
            const rf = w.recur_fast orelse return error.Qwen4GdnControls;
            const gx: u32 = if (self.entry.kind == .gdn_recur_fast and self.entry.control) 1023 else 1024;
            try cuda.launch.launch(rf, .{ .grid = .{ .x = gx }, .block = .{ .x = 128 } }, s, &args);
        } else {
            const gx: u32 = if (self.entry.kind == .gdn_recur and self.entry.control) 511 else 512;
            try cuda.launch.launch(w.recur, .{ .grid = .{ .x = gx }, .block = .{ .x = 64 } }, s, &args);
        }

        args = .{};
        args.add(@as(u64, self.gdn_in[0].address));
        args.add(@as(u64, self.gdn_in[6].address));
        args.add(out_y);
        args.add(out_xs);
        args.add(if (self.entry.kind == .gdn_finish and self.entry.control) @as(f32, 1e-2) else @as(f32, 1e-6));
        args.add(@as(c_int, @intCast(n)));
        args.add(@as(c_int, @backingInt(self.entry.gate)));
        args.add(@as(c_int, 11));
        args.add(@as(c_int, 0));
        try cuda.launch.launch(w.finish, .{ .grid = .{ .x = @intCast(n * 32) }, .block = .{ .x = 128 } }, s, &args);
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s;
        switch (self.entry.kind) {
            .pw_vec => {
                const vf = self.opt.hc_pw_vec orelse return error.Qwen4HcThreads;
                const m = self.shape.rows;
                const h = self.shape.n;
                const st: usize = if (self.entry.op == .branch) streams else 1;
                const g_dim: c_int = if (self.entry.strided_gate) 256 else 0;
                const g_stride: c_int = if (self.entry.strided_gate) @intCast(h * 2) else 0;
                const rm: c_int = if (self.entry.control) 0 else @intFromBool(self.entry.round_mid);
                const x_ptr = if (self.entry.in_place) blk: {
                    try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(self.out_ptr, self.a_ptr, self.a_len, s.handle), "pw_vec inplace copy");
                    break :blk self.out_ptr;
                } else self.a_ptr;
                var va: cuda.Args = .{};
                inline for (.{ x_ptr, self.b_ptr, self.c_ptr, self.out_ptr }) |ptr| va.add(ptr);
                inline for (.{ @as(c_int, @intCast(m)), @as(c_int, @intCast(h)), @as(c_int, @intCast(st)), @as(c_int, @backingInt(self.entry.op)), rm, g_stride, g_dim }) |v| va.add(v);
                const gx: u32 = @intCast(((h >> 3) + 255) / 256);
                const gy: u32 = @intCast(if (self.entry.op == .branch) m * st else m);
                try cuda.launch.launch(vf, .{ .grid = .{ .x = gx, .y = gy }, .block = .{ .x = 256 } }, s, &va);
            },
            .gdn_m1_save => {
                const p: family.cuda_gdn.Params = .{ .rows = 1, .keys = self.shape.n, .values = self.shape.k, .eps = 1e-6, .gate = self.entry.gate, .weight_flags = 11 };
                const z = self.gdn_z;
                var ranges: [10]core.weight_only.Range = undefined;
                @memcpy(ranges[0..7], &self.gdn_in);
                ranges[7] = .{ .address = @intCast(self.out_ptr), .len = z.output };
                ranges[8] = .{ .address = @intCast(self.out_ptr + z.output), .len = z.sums };
                ranges[9] = .{ .address = @intCast(self.out_ptr + z.output + z.sums), .len = z.state };
                const conv_ptr = self.out_ptr + z.output + z.sums + z.state;
                const conv_dest: core.weight_only.Range = .{ .address = @intCast(conv_ptr), .len = z.conv_state };
                if (self.entry.control) {
                    try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemsetD8Async(conv_ptr, 0, z.conv_state, s.handle), "m1 save ctl zero");
                    try self.gdn.encodeM1(s, p, ranges, false);
                } else {
                    if (!try self.gdn.encodeM1Save(s, p, ranges, conv_dest)) return error.Qwen4GdnControls;
                }
            },
            .gdn_prepare, .gdn_recur => try self.runWide(false),
            .gdn_recur_fast, .gdn_finish => try self.runWide(true),
        }
        try s.synchronize();
    }

    fn baseline(self: *Case) ![]const u8 {
        const s = self.rig.s;
        switch (self.entry.kind) {
            .pw_vec => {
                const bx = self.buf(self.a_ptr, self.a_len);
                const bb = self.buf(self.b_ptr, self.b_len);
                const bg = self.buf(self.c_ptr, self.c_len);
                const bo = self.buf(self.base_ptr, self.out_len);
                const st: c_int = if (self.entry.op == .branch) streams else 1;
                const g_dim: c_int = if (self.entry.strided_gate) 256 else 0;
                const g_stride: c_int = if (self.entry.strided_gate) @intCast(self.shape.n * 2) else 0;
                try self.pw.encode(s, .{
                    .rows = @intCast(self.shape.rows),
                    .hidden = @intCast(self.shape.n),
                    .streams = st,
                    .op = self.entry.op,
                    .round_mid = if (self.entry.round_mid) .hf else .native,
                    .gate_stride = g_stride,
                    .gate_dim = g_dim,
                }, .{
                    .{ .buffer = &bx, .len = bx.len },
                    .{ .buffer = &bb, .len = bb.len },
                    .{ .buffer = &bg, .len = bg.len },
                    .{ .buffer = &bo, .len = bo.len },
                });
            },
            .gdn_m1_save => {
                const p: family.cuda_gdn.Params = .{ .rows = 1, .keys = self.shape.n, .values = self.shape.k, .eps = 1e-6, .gate = self.entry.gate, .weight_flags = 11 };
                const z = self.gdn_z;
                var ranges: [10]core.weight_only.Range = undefined;
                @memcpy(ranges[0..7], &self.gdn_in);
                ranges[7] = .{ .address = @intCast(self.base_ptr), .len = z.output };
                ranges[8] = .{ .address = @intCast(self.base_ptr + z.output), .len = z.sums };
                ranges[9] = .{ .address = @intCast(self.base_ptr + z.output + z.sums), .len = z.state };
                try self.gdn.testEncode(s, p, ranges, .production, 0);
                const width = z.conv_state / 3;
                const dst = self.base_ptr + z.output + z.sums + z.state;
                try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(dst, self.gdn_in[1].address + width, width, s.handle), "conv tap0");
                try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(dst + width, self.gdn_in[1].address + 2 * width, width, s.handle), "conv tap1");
                try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(dst + 2 * width, self.gdn_in[0].address, width, s.handle), "conv tap2");
            },
            .gdn_prepare, .gdn_recur, .gdn_recur_fast, .gdn_finish => {
                const p: family.cuda_gdn.Params = .{ .rows = self.shape.rows, .keys = 16, .values = 32, .eps = 1e-6, .gate = self.entry.gate, .weight_flags = 11 };
                const z = self.gdn_z;
                var ranges: [10]core.weight_only.Range = undefined;
                @memcpy(ranges[0..7], &self.gdn_in);
                ranges[7] = .{ .address = @intCast(self.base_ptr), .len = z.output };
                ranges[8] = .{ .address = @intCast(self.base_ptr + z.output), .len = z.sums };
                ranges[9] = .{ .address = @intCast(self.base_ptr + z.output + z.sums), .len = z.state };
                try self.gdn.testEncodeLastOnly(s, p, ranges);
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
    opt: HcOpt,
    gdn: Gdn,
    cases: [entries.len]Case = undefined,
    stream: cuda.Stream,

    pub fn create(a: std.mem.Allocator, gpu: tc.Gpu, stream: cuda.Stream, hc_mod: *const cuda.Module, pw: *const Pw, out: *std.ArrayList(g.Kernel)) !*Suite {
        const self = try a.create(Suite);
        errdefer a.destroy(self);
        var gdn_k = try Gdn.load(gpu.d, cuda.kernels.qwen4_gdn);
        errdefer gdn_k.close(stream) catch {};
        var opt = HcOpt.init(hc_mod);
        errdefer opt.deinit();
        if (opt.hc_pw_vec == null) return error.Qwen4HcThreads;
        if (gdn_k.m1 == null or gdn_k.m1.?.step_save == null or gdn_k.wide == null or gdn_k.wide.?.recur_fast == null) return error.Qwen4GdnControls;
        self.* = .{ .opt = opt, .gdn = gdn_k, .stream = stream };
        for (&self.cases, entries) |*case, e| {
            case.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .entry = e, .pw = pw, .opt = &self.opt, .gdn = &self.gdn };
            try out.append(a, case.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Suite, a: std.mem.Allocator) void {
        self.stream.synchronize() catch return;
        for (&self.cases) |*case| case.deinit();
        self.opt.deinit();
        self.gdn.close(self.stream) catch {};
        a.destroy(self);
    }
};
