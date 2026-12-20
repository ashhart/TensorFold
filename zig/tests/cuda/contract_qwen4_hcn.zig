//! Qwen4 k=256 HCN fused kernels under the contract: each bit-equal to the launches it replaces, with controls.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("qwen4").family;
const tc = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const g = core.contract.gates;
const Proj = core.weight_only_cuda_adapter(core.weight_only, cuda).Kernels;
const Act = core.hc_activation_cuda_adapter(core.hc_activation, cuda).Kernels;
const Hc = family.cuda_hc.Kernels(cuda);

const dims = 2048;
const streams = 4;
const wide = dims * streams;
const low = 256;
const served = [_]c.Shape{
    .{ .rows = 1, .n = dims, .k = low },
    .{ .rows = 15, .n = dims, .k = low },
    .{ .rows = 16, .n = dims, .k = low },
    .{ .rows = 17, .n = dims, .k = low },
    .{ .rows = 128, .n = dims, .k = low },
};

pub const Kind = enum { downact, down_inject, upmix };
pub const Entry = struct { name: []const u8, kind: Kind, format: core.weight_only.Format, control: bool = false, symbol: ?[:0]const u8 = null, shapes: []const c.Shape = &served };

const fixed = [_]Entry{
    .{ .name = "qwen4_hc tf_qwen4_hcn_downact_k256 (bf16)", .kind = .downact, .format = .bf16 },
    .{ .name = "qwen4_hc tf_qwen4_hcn_downact_k256 (mlx8)", .kind = .downact, .format = .mlx8 },
    .{ .name = "qwen4_hc tf_qwen4_hcn_down_inject_k256 (bf16)", .kind = .down_inject, .format = .bf16 },
    .{ .name = "qwen4_hc tf_qwen4_hcn_down_inject_k256 (mlx8)", .kind = .down_inject, .format = .mlx8 },
    .{ .name = "qwen4_projection tf_qwen4_hcn_upmix_k256 (bf16)", .kind = .upmix, .format = .bf16 },
    .{ .name = "qwen4_projection tf_qwen4_hcn_upmix_k256 (mlx8)", .kind = .upmix, .format = .mlx8 },
    .{ .name = "control: tf_qwen4_hcn_downact_k256_bad_sums rounding BF16 weight partials", .kind = .downact, .format = .bf16, .control = true },
    .{ .name = "control: tf_qwen4_hcn_downact_k256_bad_sums rounding group partials to bf16", .kind = .downact, .format = .mlx8, .control = true },
    .{ .name = "control: tf_qwen4_hcn_down_inject_k256_bad_sums rounding group partials to bf16", .kind = .down_inject, .format = .mlx8, .control = true },
    .{ .name = "control: tf_qwen4_hcn_upmix_k256_raw gating up rows before bf16 rounding", .kind = .upmix, .format = .mlx8, .control = true },
};

// A full tile and its shortest partial last row group, for every shape dispatch selects.
pub const entries = fixed ++ blk: {
    @setEvalBranchQuota(5000);
    var tiles: [40]Entry = undefined;
    var i: usize = 0;
    for (.{ core.weight_only.Format.bf16, core.weight_only.Format.f16 }) |format| {
        for (.{ Kind.downact, Kind.upmix }) |kind| {
            const op = if (kind == .downact) "downinj" else "upmix";
            for (.{ 1, 2, 4, 8, 16 }) |m| {
                const symbol = std.fmt.comptimePrint("tf_qwen4_hcn_{s}_{s}_m{d}", .{ op, @tagName(format), m });
                const full: c.Shape = .{ .rows = m, .n = dims, .k = low };
                const partial: c.Shape = .{ .rows = m / 2 + 1, .n = dims, .k = low };
                for (.{ false, true }) |control| {
                    tiles[i] = .{
                        .name = if (control) "control: " ++ symbol ++ " missing output" else "qwen4_projection " ++ symbol,
                        .kind = kind,
                        .format = format,
                        .symbol = symbol,
                        .control = control,
                        .shapes = if (m <= 2) &.{full} else &.{ full, partial },
                    };
                    i += 1;
                }
            }
        }
    }
    break :blk tiles;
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
            .downact => "tf_qwen4_projection then qwen4_hc_activation",
            .down_inject => "tf_qwen4_projection(down/inject) then qwen4_hc_activation(0/1)",
            .upmix => "tf_qwen4_projection then fn_hc_dense_mix8",
        },
        .served = e.shapes,
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    entry: Entry,
    proj: *const Proj,
    act: *const Act,
    hc: *const Hc,
    func: cuda.Function,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    x_ptr: u64 = 0,
    x_len: usize = 0,
    norm_ptr: u64 = 0,
    norm_len: usize = 0,
    w_ptr: u64 = 0,
    w_len: usize = 0,
    s_ptr: u64 = 0,
    s_len: usize = 0,
    b_ptr: u64 = 0,
    b_len: usize = 0,
    wi_ptr: u64 = 0,
    wi_len: usize = 0,
    si_ptr: u64 = 0,
    si_len: usize = 0,
    bi_ptr: u64 = 0,
    bi_len: usize = 0,
    mid_ptr: u64 = 0,
    mid_len: usize = 0,
    sums_ptr: u64 = 0,
    sums_len: usize = 0,
    out_ptr: u64 = 0,
    out_len: usize = 0,
    base_ptr: u64 = 0,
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

    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        self.rig.reset();
        self.shape = shape;
        const m = shape.rows;
        if (m == 0 or m > 128 or shape.n != dims or shape.k != low) return false;
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x71346863);
        const r = prng.random();
        const n_out: usize = if (self.entry.kind == .upmix) wide else low;
        const k_in: usize = if (self.entry.kind == .upmix) low else wide;
        const groups = k_in / 64;
        const scales = try a.alloc(u16, n_out * groups);
        defer a.free(scales);
        const biases = try a.alloc(u16, n_out * groups);
        defer a.free(biases);
        for (scales, biases) |*s, *b| {
            s.* = c.toBf16(r.float(f32) / 256.0);
            b.* = c.toBf16(-r.float(f32) / 2.0);
        }
        self.s_len = scales.len * 2;
        self.s_ptr = try self.rig.input(std.mem.sliceAsBytes(scales));
        self.b_len = biases.len * 2;
        self.b_ptr = try self.rig.input(std.mem.sliceAsBytes(biases));
        if (self.entry.format != .mlx8) {
            const wt = try a.alloc(u16, n_out * k_in);
            defer a.free(wt);
            for (wt) |*v| {
                const f = r.float(f32) - 0.5;
                v.* = if (self.entry.format == .bf16) c.toBf16(f) else @bitCast(@as(f16, @floatCast(f)));
            }
            self.w_len = wt.len * 2;
            if (self.entry.symbol == null and self.entry.kind == .downact and (m == 15 or m == 17)) {
                // Weight bytes can start at an odd address. Also test a halfword that is not vector aligned.
                const offset: usize = if (m == 15) 1 else 2;
                const bytes = try a.alloc(u8, self.w_len + offset);
                defer a.free(bytes);
                @memset(bytes[0..offset], 0);
                @memcpy(bytes[offset..], std.mem.sliceAsBytes(wt));
                self.w_ptr = (try self.rig.input(bytes)) + offset;
            } else self.w_ptr = try self.rig.input(std.mem.sliceAsBytes(wt));
        } else {
            const wt = try a.alloc(u8, n_out * k_in);
            defer a.free(wt);
            r.bytes(wt);
            self.w_len = wt.len;
            self.w_ptr = try self.rig.input(wt);
        }
        const normed = try a.alloc(u16, m * wide);
        defer a.free(normed);
        for (normed) |*v| v.* = c.toBf16(r.float(f32) * 4.0 - 2.0);
        if (fill == .nonfinite) for (0..m) |row| {
            normed[row * wide + (row % streams) * dims + 3] = switch (row % 4) {
                0 => 0x7fc1,
                1 => 0x7f80,
                2 => 0xff80,
                else => 0x8000,
            };
        };
        self.norm_len = normed.len * 2;
        self.norm_ptr = try self.rig.input(std.mem.sliceAsBytes(normed));
        if (self.entry.kind == .down_inject) {
            const ig = wide / 64;
            const si = try a.alloc(u16, streams * ig);
            defer a.free(si);
            const bi = try a.alloc(u16, streams * ig);
            defer a.free(bi);
            for (si, bi) |*s, *b| {
                s.* = c.toBf16(r.float(f32) / 256.0);
                b.* = c.toBf16(-r.float(f32) / 2.0);
            }
            self.si_len = si.len * 2;
            self.si_ptr = try self.rig.input(std.mem.sliceAsBytes(si));
            self.bi_len = bi.len * 2;
            self.bi_ptr = try self.rig.input(std.mem.sliceAsBytes(bi));
            if (self.entry.format == .bf16) {
                const wi = try a.alloc(u16, streams * wide);
                defer a.free(wi);
                for (wi) |*v| v.* = c.toBf16(r.float(f32) - 0.5);
                self.wi_len = wi.len * 2;
                self.wi_ptr = try self.rig.input(std.mem.sliceAsBytes(wi));
            } else {
                const wi = try a.alloc(u8, streams * wide);
                defer a.free(wi);
                r.bytes(wi);
                self.wi_len = wi.len;
                self.wi_ptr = try self.rig.input(wi);
            }
        }
        if (self.entry.kind == .downact or self.entry.kind == .down_inject) {
            self.x_ptr = self.norm_ptr;
            self.x_len = self.norm_len;
            self.mid_len = m * low * 2;
            self.mid_ptr = try self.rig.scratch(self.mid_len);
            self.out_len = m * (if (self.entry.symbol != null or self.entry.kind == .down_inject) @as(usize, low + streams) else low) * 2;
        } else {
            const x_low = try a.alloc(u16, m * low);
            defer a.free(x_low);
            for (x_low) |*v| v.* = c.toBf16(r.float(f32) * 4.0 - 2.0);
            if (fill == .nonfinite) for (0..m) |row| {
                x_low[row * low + (row % low)] = switch (row % 4) {
                    0 => 0x7fc1,
                    1 => 0x7f80,
                    2 => 0xff80,
                    else => 0x8000,
                };
            };
            self.x_len = x_low.len * 2;
            self.x_ptr = try self.rig.input(std.mem.sliceAsBytes(x_low));
            self.mid_len = m * wide * 2;
            self.mid_ptr = try self.rig.scratch(self.mid_len);
            self.sums_len = m * (dims / 32) * 4;
            self.sums_ptr = try self.rig.scratch(self.sums_len);
            self.out_len = m * dims * 2;
        }
        self.out_ptr = try self.rig.output(self.out_len);
        self.base_ptr = try self.rig.scratch(self.out_len);
        return true;
    }

    pub fn run(self: *Case) !void {
        const m = self.shape.rows;
        const mlx8: c_int = @intFromBool(self.entry.format == .mlx8);
        if (self.entry.symbol != null) {
            const down = self.entry.kind == .downact;
            const blocks: u32 = if (down) 260 else 1024;
            const grid = blocks - @as(u32, @intFromBool(self.entry.control));
            // The nonfinite gate feeds at least five rows, even to a one-row kernel.
            const tile = self.entry.shapes[0].rows;
            var start: usize = 0;
            while (start < m) : (start += tile) {
                var args: cuda.Args = .{};
                args.add(self.x_ptr + start * (if (down) @as(usize, wide) else low) * 2);
                args.add(self.w_ptr);
                if (down) {
                    args.add(self.out_ptr + start * low * 2);
                    args.add(self.w_ptr + (low - streams) * wide * 2);
                    args.add(self.out_ptr + (m * low + start * streams) * 2);
                } else {
                    args.add(self.norm_ptr + start * wide * 2);
                    args.add(self.out_ptr + start * dims * 2);
                }
                args.add(@as(c_int, @intCast(@min(tile, m - start))));
                try cuda.launch.launch(self.func, .{ .grid = .{ .x = grid }, .block = .{ .x = if (down) 32 else 128 } }, self.rig.s, &args);
            }
            return self.rig.s.synchronize();
        }
        var args: cuda.Args = .{};
        args.add(self.x_ptr);
        args.add(self.w_ptr);
        args.add(self.s_ptr);
        args.add(self.b_ptr);
        if (self.entry.kind == .downact) {
            args.add(self.out_ptr);
            args.add(mlx8);
            try cuda.launch.launch(self.func, .{ .grid = .{ .x = 256, .y = @intCast(m) }, .block = .{ .x = 256 } }, self.rig.s, &args);
        } else if (self.entry.kind == .down_inject) {
            args.add(self.wi_ptr);
            args.add(self.si_ptr);
            args.add(self.bi_ptr);
            args.add(self.out_ptr);
            args.add(self.out_ptr + m * low * 2);
            args.add(mlx8);
            args.add(mlx8);
            try cuda.launch.launch(self.func, .{ .grid = .{ .x = 260, .y = @intCast(m) }, .block = .{ .x = 256 } }, self.rig.s, &args);
        } else {
            args.add(self.norm_ptr);
            args.add(self.out_ptr);
            args.add(mlx8);
            try cuda.launch.launch(self.func, .{ .grid = .{ .x = 1024, .y = @intCast(m) }, .block = .{ .x = 256 } }, self.rig.s, &args);
        }
        try self.rig.s.synchronize();
    }

    fn buf(self: *const Case, ptr: u64, len: usize) cuda.DeviceBuffer {
        return .{ .d = self.rig.gpu.d, .ptr = ptr, .len = len };
    }

    fn baseline(self: *Case) ![]const u8 {
        const m = self.shape.rows;
        const ff = try self.rig.gpu.gpa.alloc(u8, self.out_len);
        defer self.rig.gpu.gpa.free(ff);
        @memset(ff, 0xff);
        try self.buf(self.base_ptr, self.out_len).upload(0, ff);
        const bx = self.buf(self.x_ptr, self.x_len);
        const bw = self.buf(self.w_ptr, self.w_len);
        const bs = self.buf(self.s_ptr, self.s_len);
        const bb = self.buf(self.b_ptr, self.b_len);
        const bmid = self.buf(self.mid_ptr, self.mid_len);
        const bout = self.buf(self.base_ptr, self.out_len);
        if (self.entry.kind == .downact or self.entry.kind == .down_inject) {
            const p: core.weight_only.Params = .{ .rows = @intCast(m), .n = low, .k = wide, .group = 64, .format = self.entry.format, .scale_kind = .bf16, .global_scale = 1 };
            try self.proj.encode(self.rig.s, p, .{ .buffer = &bx, .len = bx.len }, .{ .buffer = &bw, .len = bw.len }, .{ .buffer = &bs, .len = bs.len }, .{ .buffer = &bb, .len = bb.len }, .{ .buffer = &bmid, .len = bmid.len });
            try self.act.encode(self.rig.s, .{ .rows = @intCast(m), .cols = low, .streams = streams, .injection = 0 }, .{ .buffer = &bmid, .len = bmid.len }, .{ .buffer = &bout, .len = m * low * 2 });
            if (self.entry.symbol != null) {
                // Inject with distinct weights from the final four columns of the down projection.
                var inj = p;
                inj.n = streams;
                const part = streams * wide * 2;
                try self.proj.encode(self.rig.s, inj, .{ .buffer = &bx, .len = bx.len }, .{ .buffer = &bw, .offset = bw.len - part, .len = part }, .{ .buffer = &bs, .len = bs.len }, .{ .buffer = &bb, .len = bb.len }, .{ .buffer = &bmid, .len = bmid.len });
                try self.act.encode(self.rig.s, .{ .rows = @intCast(m), .cols = streams, .streams = streams, .injection = 1 }, .{ .buffer = &bmid, .len = bmid.len }, .{ .buffer = &bout, .offset = m * low * 2, .len = m * streams * 2 });
            } else if (self.entry.kind == .down_inject) {
                const pi: core.weight_only.Params = .{ .rows = @intCast(m), .n = streams, .k = wide, .group = 64, .format = self.entry.format, .scale_kind = .bf16, .global_scale = 1 };
                const bwi = self.buf(self.wi_ptr, self.wi_len);
                const bsi = self.buf(self.si_ptr, self.si_len);
                const bbi = self.buf(self.bi_ptr, self.bi_len);
                const im = m * streams * 2;
                try self.proj.encode(self.rig.s, pi, .{ .buffer = &bx, .len = bx.len }, .{ .buffer = &bwi, .len = bwi.len }, .{ .buffer = &bsi, .len = bsi.len }, .{ .buffer = &bbi, .len = bbi.len }, .{ .buffer = &bmid, .len = im });
                try self.act.encode(self.rig.s, .{ .rows = @intCast(m), .cols = streams, .streams = streams, .injection = 1 }, .{ .buffer = &bmid, .len = im }, .{ .buffer = &bout, .offset = m * low * 2, .len = im });
            }
        } else {
            const p: core.weight_only.Params = .{ .rows = @intCast(m), .n = wide, .k = low, .group = 64, .format = self.entry.format, .scale_kind = .bf16, .global_scale = 1 };
            try self.proj.encode(self.rig.s, p, .{ .buffer = &bx, .len = bx.len }, .{ .buffer = &bw, .len = bw.len }, .{ .buffer = &bs, .len = bs.len }, .{ .buffer = &bb, .len = bb.len }, .{ .buffer = &bmid, .len = bmid.len });
            const bnorm = self.buf(self.norm_ptr, self.norm_len);
            const bsums = self.buf(self.sums_ptr, self.sums_len);
            try self.hc.encode(self.rig.s, .mix, .{ .rows = m }, &.{ .{ .buffer = &bmid, .len = bmid.len }, .{ .buffer = &bnorm, .len = bnorm.len }, .{ .buffer = &bout, .len = bout.len }, .{ .buffer = &bsums, .len = bsums.len } });
        }
        try self.rig.s.synchronize();
        return self.rig.bytes(self.base_ptr, self.out_len);
    }

    pub fn replaced(self: *Case) ![]const u8 {
        return self.baseline();
    }

    pub fn check(self: *Case, gate: g.Gate) !?[]const u8 {
        _ = gate;
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.baseline();
        if (std.mem.eql(u8, self.seen.items, want)) return null;
        return try std.fmt.bufPrint(&self.msg, "bytes differ from the replaced launches' from byte {d}", .{std.mem.indexOfDiff(u8, self.seen.items, want).?});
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
    cases: [entries.len]Case = undefined,
    stream: cuda.Stream,

    pub fn create(a: std.mem.Allocator, gpu: tc.Gpu, stream: cuda.Stream, proj: *const Proj, act: *const Act, out: *std.ArrayList(g.Kernel)) !*Suite {
        const self = try a.create(Suite);
        errdefer a.destroy(self);
        var hc = try Hc.load(gpu.d, cuda.kernels.flashnext_hc, .{ .hidden = dims, .streams = streams });
        errdefer hc.close(stream) catch {};
        self.* = .{ .hc = hc, .stream = stream };
        const down_ok = try act.module.function("tf_qwen4_hcn_downact_k256");
        const down_bad = try act.module.function("tf_qwen4_hcn_downact_k256_bad_sums");
        const di_ok = try act.module.function("tf_qwen4_hcn_down_inject_k256");
        const di_bad = try act.module.function("tf_qwen4_hcn_down_inject_k256_bad_sums");
        const up_ok = try proj.module.function("tf_qwen4_hcn_upmix_k256");
        const up_bad = try proj.module.function("tf_qwen4_hcn_upmix_k256_raw");
        for (&self.cases, entries) |*case, e| {
            case.* = .{
                .rig = .{ .gpu = gpu, .s = stream },
                .entry = e,
                .proj = proj,
                .act = act,
                .hc = &self.hc,
                .func = if (e.symbol) |symbol| try proj.module.function(symbol) else switch (e.kind) {
                    .downact => if (e.control) down_bad else down_ok,
                    .down_inject => if (e.control) di_bad else di_ok,
                    .upmix => if (e.control) up_bad else up_ok,
                },
            };
            try out.append(a, case.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Suite, a: std.mem.Allocator) void {
        self.stream.synchronize() catch return;
        for (&self.cases) |*case| case.deinit();
        self.hc.close(self.stream) catch return;
        a.destroy(self);
    }
};
