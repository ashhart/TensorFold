//! tf_q4wide_hc_norm under the contract: the prompt's branch writeback and next MLP norm in one launch.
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
const Rounding = core.hc_pointwise.Rounding;

const dims = 2048;
const streams = 4;
const wide = dims * streams;
const served = [_]c.Shape{
    .{ .rows = 17, .n = wide, .k = 1 },
    .{ .rows = 128, .n = wide, .k = 1 },
    .{ .rows = 129, .n = wide, .k = 1 },
    .{ .rows = 1000, .n = wide, .k = 1 },
    .{ .rows = 2048, .n = wide, .k = 1 },
};

pub const Fault = enum { none, eps, last_row };
pub const Entry = struct { name: []const u8, mid: Rounding, fault: Fault = .none };
pub const entries = [_]Entry{
    .{ .name = "q4wide_dense tf_q4wide_hc_norm (native rounding)", .mid = .native },
    .{ .name = "q4wide_dense tf_q4wide_hc_norm (hf rounding)", .mid = .hf },
    .{ .name = "control: tf_q4wide_hc_norm with eps 1e-2", .mid = .hf, .fault = .eps },
    .{ .name = "control: tf_q4wide_hc_norm skips the last row", .mid = .native, .fault = .last_row },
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
        .nan = .{ .stated = "the written residual and the normalized rows bit-equal to the launches they replace" },
        .replaces = "qwen4_hc_pointwise branch then fn_hc_writeback0 then fn_hc_normalize_cols",
        .served = &served,
    };
}

pub const Case = struct {
    rig: rig_.Rig,
    entry: Entry,
    set: *const Set,
    rows: usize = 0,
    h: u64 = 0,
    branch: u64 = 0,
    inj: u64 = 0,
    scale: u64 = 0,
    sums: u64 = 0,
    out: u64 = 0,
    base: u64 = 0,
    len: usize = 0,
    seen: std.ArrayList(u8) = .empty,
    msg: [96]u8 = undefined,

    const vt = g.hooks(Case);

    pub fn kernel(self: *Case) g.Kernel {
        return .{ .spec = spec(self.entry), .ctx = self, .vt = &vt, .control = if (self.entry.fault != .none) .shapes else null };
    }

    fn buf(self: *const Case, ptr: u64, len: usize) cuda.DeviceBuffer {
        return .{ .d = self.rig.gpu.d, .ptr = ptr, .len = len };
    }

    fn fill(r: std.Random, slice: []u16, lo: f32, hi: f32) void {
        for (slice) |*v| v.* = c.toBf16(lo + r.float(f32) * (hi - lo));
    }

    pub fn prepare(self: *Case, shape: c.Shape, mode: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 8192 or shape.n != wide) return false;
        self.rig.reset();
        const a = self.rig.gpu.gpa;
        var prng = std.Random.DefaultPrng.init(seed ^ 0x71346863);
        const r = prng.random();
        const m = shape.rows;
        self.rows = m;
        const h = try a.alloc(u16, m * wide);
        defer a.free(h);
        const br = try a.alloc(u16, m * dims);
        defer a.free(br);
        const inj = try a.alloc(u16, m * streams);
        defer a.free(inj);
        const sc = try a.alloc(f32, wide);
        defer a.free(sc);
        fill(r, h, -2.0, 2.0);
        fill(r, br, -1.5, 1.5);
        fill(r, inj, -1.0, 1.0);
        for (sc) |*v| v.* = 0.5 + r.float(f32);
        if (mode == .nonfinite) for (0..m) |row| {
            h[row * wide + (row % streams) * dims + 7] = ([_]u16{ 0x7fc1, 0x7f80, 0xff80, 0x8000 })[row % 4];
        };
        self.h = try self.rig.input(std.mem.sliceAsBytes(h));
        self.branch = try self.rig.input(std.mem.sliceAsBytes(br));
        self.inj = try self.rig.input(std.mem.sliceAsBytes(inj));
        self.scale = try self.rig.input(std.mem.sliceAsBytes(sc));
        self.sums = try self.rig.scratch(m * (wide / 256) * 4);
        // The written residual, then the normalized rows, so both are compared byte for byte.
        self.len = m * wide * 4;
        self.out = try self.rig.output(self.len);
        self.base = try self.rig.scratch(self.len);
        return true;
    }

    pub fn run(self: *Case) !void {
        const s = self.rig.s;
        const bytes = self.rows * wide * 2;
        try self.rig.gpu.d.check(self.rig.gpu.d.api.cuMemcpyDtoDAsync_v2(self.out, self.h, bytes, s.handle), "hc copy");
        var a: cuda.Args = .{};
        inline for (.{ "out", "branch", "inj", "scale" }) |f| a.add(@field(self, f));
        a.add(self.out + bytes);
        a.add(if (self.entry.fault == .eps) @as(f32, 1e-2) else @as(f32, 1e-6));
        a.add(@as(c_int, @backingInt(self.entry.mid)));
        const rows: u32 = @intCast(self.rows - @intFromBool(self.entry.fault == .last_row));
        try cuda.launch.launch(self.set.fused, .{ .grid = .{ .x = rows, .y = streams }, .block = .{ .x = 256 } }, s, &a);
        try s.synchronize();
    }

    /// The prompt path's launches: the branch writeback, then sums and norm, each in 128-row tiles.
    fn baseline(self: *Case) ![]const u8 {
        const s = self.rig.s;
        const m = self.rows;
        const bytes = m * wide * 2;
        var first: usize = 0;
        while (first < m) : (first += 128) {
            const n: usize = @min(128, m - first);
            const hin = self.buf(self.h + first * wide * 2, n * wide * 2);
            const br = self.buf(self.branch + first * dims * 2, n * dims * 2);
            const inj = self.buf(self.inj + first * streams * 2, n * streams * 2);
            const hout = self.buf(self.base + first * wide * 2, n * wide * 2);
            const p: core.hc_pointwise.Params = .{ .rows = @intCast(n), .hidden = dims, .streams = streams, .op = .branch, .round_mid = self.entry.mid };
            try self.set.pw.encode(s, p, .{ .{ .buffer = &hin, .len = hin.len }, .{ .buffer = &br, .len = br.len }, .{ .buffer = &inj, .len = inj.len }, .{ .buffer = &hout, .len = hout.len } });
        }
        const sc = self.buf(self.scale, wide * 4);
        first = 0;
        while (first < m) : (first += 128) {
            const n: usize = @min(128, m - first);
            const x = self.buf(self.base + first * wide * 2, n * wide * 2);
            const sums = self.buf(self.sums + first * (wide / 256) * 4, n * (wide / 256) * 4);
            const y = self.buf(self.base + bytes + first * wide * 2, n * wide * 2);
            const call: family.hc_layout.Call = .{ .rows = n, .eps = 1e-6 };
            try self.set.hc.encode(s, .sum, call, &.{ .{ .buffer = &x, .len = x.len }, .{ .buffer = &sums, .len = sums.len } });
            try self.set.hc.encode(s, .norm, call, &.{ .{ .buffer = &x, .len = x.len }, .{ .buffer = &sums, .len = sums.len }, .{ .buffer = &sc, .len = sc.len }, .{ .buffer = &y, .len = y.len } });
        }
        try s.synchronize();
        return self.rig.bytes(self.base, self.len);
    }

    pub fn replaced(self: *Case) ![]const u8 {
        return self.baseline();
    }

    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        self.seen.clearRetainingCapacity();
        try self.seen.appendSlice(self.rig.gpu.gpa, try self.rig.outputBytes());
        const want = try self.baseline();
        const at = std.mem.indexOfDiff(u8, self.seen.items, want) orelse return null;
        return try std.fmt.bufPrint(&self.msg, "bytes differ from the replaced launches at byte {d}", .{at});
    }

    pub fn count(self: *Case) usize {
        return self.len;
    }

    pub fn reference(_: *Case, _: []f64, _: []f64) !void {
        return error.NoFloat64Reference;
    }
};

pub const Set = struct {
    hc: Hc,
    pw: Pw,
    mod: cuda.Module,
    fused: cuda.Function,
    stream: cuda.Stream,
    cases: [entries.len]Case = undefined,

    /// Null off sm_121, where the prompt never loads tf_q4wide_hc_norm and keeps the separate launches.
    pub fn create(gpu: tc.Gpu, stream: cuda.Stream, image: []const u8, kernels: *std.ArrayList(g.Kernel)) !?*Set {
        if (try gpu.ctx.capability() != 121) return null;
        const a = gpu.gpa;
        var mod = try cuda.Module.load(gpu.d, image);
        errdefer mod.unload();
        const fused = try mod.function("tf_q4wide_hc_norm");
        const self = try a.create(Set);
        errdefer a.destroy(self);
        var hc = try Hc.load(gpu.d, cuda.kernels.flashnext_hc, .{ .hidden = dims, .streams = streams });
        errdefer hc.close(stream) catch {};
        var pw = try Pw.load(gpu.d, cuda.kernels.qwen4_hc, false);
        errdefer pw.module.unload();
        self.* = .{ .hc = hc, .pw = pw, .mod = mod, .fused = fused, .stream = stream };
        for (&self.cases, entries) |*case, e| {
            case.* = .{ .rig = .{ .gpu = gpu, .s = stream }, .entry = e, .set = self };
            try kernels.append(a, case.kernel());
        }
        return self;
    }

    pub fn destroy(self: *Set) void {
        const a = self.cases[0].rig.gpu.gpa;
        self.stream.synchronize() catch {};
        for (&self.cases) |*case| {
            case.seen.deinit(a);
            case.rig.deinit();
        }
        self.pw.module.unload();
        self.hc.close(self.stream) catch {};
        self.mod.unload();
        a.destroy(self);
    }
};
