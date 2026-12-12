//! Exact prefill replacements, their real CUDA symbols, intermediate permutations and planted gate controls.
const std = @import("std");
const C = @import("cuda");
const core = @import("core");
const wo = core.weight_only;
const common = core.weight_only_contract;
const api = core.weight_only_cuda_adapter(wo, C);
const c = core.contract.spec;
const g = core.contract.gates;
const rig = @import("contract_rig.zig");
const copies = @import("contract_qwen4_projection_copy.zig");
pub const symbols = api.f16_names ++ api.wide_names ++ api.wide4_names ++ api.split_names ++ [_][:0]const u8{"tf_qwen4_pack_columns"};
pub const indices = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21 };
fn format(index: usize) wo.Format {
    return if (index < 10 or index == 12 or index == 14 or index == 16 or index == 18 or index == 20) .f16 else .bf16;
}
fn depth(s: c.Shape) usize {
    return (s.k + 31) / 32 + 10;
}
pub fn shapes(index: usize) [3]c.Shape {
    const k: usize = if (index < 5) 512 else if (index < 10) 256 else 1024;
    return .{
        .{ .rows = 17, .n = if (index >= 19) 7 else 65, .k = k },
        .{ .rows = 128, .n = if (index < 5 or index >= 19) 256 else 8192, .k = if (index < 5 or index >= 19) 8192 else if (index < 10) 256 else 2048 },
        .{ .rows = 33, .n = if (index >= 19) 511 else 519, .k = if (index < 5) 1024 else if (index < 10) 768 else 8192 },
    };
}
pub const Case = struct {
    rig: rig.Rig,
    kernels: *const api.Kernels,
    index: usize,
    control: common.Control = .production,
    arena: ?std.heap.ArenaAllocator = null,
    fixture: common.Fixture = undefined,
    buffers: [5]C.DeviceBuffer = undefined,
    xp: u64 = 0,
    wp: u64 = 0,
    sums: u64 = 0,
    baseline: u64 = 0,
    shift: usize = 0,
    repetition: c_int = 0,
    stress: bool = false,
    served: [3]c.Shape = undefined,
    label: [160]u8 = undefined,
    pub fn deinit(self: *Case) void {
        self.rig.deinit();
        if (self.arena) |*a| a.deinit();
    }
    pub fn kernel(self: *Case) g.Kernel {
        self.served = shapes(self.index);
        const label = std.fmt.bufPrint(&self.label, "qwen4_projection {s} {t}", .{ symbols[self.index], self.control }) catch unreachable;
        return .{ .ctx = self, .vt = &vt, .control = switch (self.control) {
            .production => null,
            .nan => .nonfinite,
            .repeat => .repeat,
            .tail => .shapes,
            .sums => .sums,
        }, .spec = .{
            .name = label,
            .accum = .f32,
            .out = .bf16,
            .depth = depth,
            .nan = .{ .stated = "raw BF16 bytes equal the original projection, including NaN payloads and signed infinities" },
            .replaces = "tf_qwen4_projection",
            .tiles = .{ .{ .size = if (self.index < 10) (@as(usize, 1) << @intCast(self.index % 5)) else 32 }, .{ .size = 64 }, .{ .size = if (self.index < 5) 512 else if (self.index < 10) 256 else 64, .step = if (self.index < 5) 512 else if (self.index < 10) 256 else 64, .min = if (self.index < 5) 512 else if (self.index < 10) 256 else 64 } },
            .served = &self.served,
        } };
    }
    const vt = g.hooks(Case);
    fn view(self: *const Case, i: usize) api.View {
        return .{ .buffer = &self.buffers[i], .offset = if (i < 2) self.shift else 0, .len = self.buffers[i].len - (if (i < 2) self.shift else @as(usize, 0)) };
    }
    pub fn prepare(self: *Case, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        const step: usize = if (self.index < 5) 512 else if (self.index < 10) 256 else 64;
        if (shape.rows == 0 or shape.rows > 128 or shape.n == 0 or shape.n > 8193 or shape.k < step or shape.k > 8192 or shape.k % step != 0) return false;
        self.rig.reset();
        if (self.arena) |*a| a.deinit();
        self.arena = .init(self.rig.gpu.gpa);
        const a = self.arena.?.allocator();
        self.repetition = 0;
        self.stress = fill == .stress;
        self.fixture = try common.Fixture.init(a, .{ .rows = @intCast(shape.rows), .n = @intCast(shape.n), .k = @intCast(shape.k), .format = format(self.index), .group = 64, .scale_kind = .bf16 }, fill, seed);
        self.shift = if (self.index >= 11) 2 else 0;
        for ([_][]const u8{ std.mem.sliceAsBytes(self.fixture.x), self.fixture.weight, self.fixture.scales, self.fixture.biases }, 0..) |bytes, i| {
            const pad: usize = if (i < 2) self.shift else 0;
            const data = try a.alloc(u8, bytes.len + pad);
            @memset(data[0..pad], 0xa5);
            @memcpy(data[pad..], bytes);
            self.buffers[i] = .{ .d = self.rig.gpu.d, .ptr = try self.rig.input(data), .len = data.len };
        }
        const out = shape.rows * shape.n * 2;
        self.buffers[4] = .{ .d = self.rig.gpu.d, .ptr = try self.rig.output(out), .len = out };
        self.baseline = try self.rig.scratch(out);
        self.xp = try self.rig.scratch(shape.rows * shape.k * 2);
        self.wp = try self.rig.scratch(shape.n * shape.k * 2);
        self.sums = try self.rig.scratch(shape.rows * shape.n * (shape.k / 64) * 4);
        return true;
    }
    fn permute(self: *Case, from: u64, to: u64, rows: c_int, k: c_int) !void {
        var args: C.Args = .{};
        args.add(from);
        args.add(to);
        args.add(rows);
        args.add(k);
        try C.launch.launch(self.kernels.wide_fns[0], .{ .grid = .{ .x = @intCast((@as(usize, @intCast(rows)) * @as(usize, @intCast(k)) + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &args);
    }
    pub fn run(self: *Case) !void {
        const p = self.fixture.p;
        const rows: usize = @intCast(p.rows);
        const n: usize = @intCast(p.n);
        var args: C.Args = .{};
        if (self.index < 10) {
            for (self.buffers, 0..) |b, i| args.add(b.ptr + (if (i < 2) self.shift else @as(usize, 0)));
            args.add(p);
            args.add(@as(c_int, 0));
            const rm = @as(usize, 1) << @intCast(self.index % 5);
            const columns: usize = if (self.index < 5) 4 else 8;
            try C.launch.launch(self.kernels.f16_fns[self.index], .{ .grid = .{ .x = @intCast((n + columns - 1) / columns), .y = @intCast((rows + rm - 1) / rm) }, .block = .{ .x = 128 } }, self.rig.s, &args);
        } else {
            try self.permute(self.buffers[0].ptr + self.shift, self.xp, p.rows, p.k);
            const regrouped = self.index >= 15 and self.index < 19;
            if (regrouped) try self.permute(self.buffers[1].ptr + self.shift, self.wp, p.n, p.k);
            args.add(self.xp);
            args.add(if (regrouped) self.wp else self.buffers[1].ptr + self.shift);
            args.add(if (self.index >= 19) self.sums else self.buffers[4].ptr);
            args.add(p.rows);
            args.add(p.n);
            args.add(p.k);
            if (self.index < 15) {
                const rm: usize = if (self.index < 13) 32 else 24;
                try C.launch.launch(self.kernels.wide_fns[self.index - 10], .{ .grid = .{ .x = @intCast((rows + rm - 1) / rm), .y = @intCast((n + 63) / 64) }, .block = .{ .x = 128 } }, self.rig.s, &args);
            } else if (regrouped) {
                const rm: usize = if (self.index < 17) 16 else 8;
                try C.launch.launch(self.kernels.wide4_fns[self.index - 15], .{ .grid = .{ .x = @intCast((rows + rm - 1) / rm), .y = @intCast((n + 127) / 128) }, .block = .{ .x = 128 } }, self.rig.s, &args);
            } else {
                try C.launch.launch(self.kernels.split_fns[if (self.index == 20) 1 else 0], .{ .grid = .{ .x = @intCast((rows + 15) / 16), .y = @intCast((n + 63) / 64), .z = @intCast(@divExact(p.k, 64)) }, .block = .{ .x = 128 } }, self.rig.s, &args);
                var finish: C.Args = .{};
                finish.add(self.sums);
                finish.add(self.buffers[4].ptr);
                finish.add(@as(c_int, @intCast(rows * n)));
                finish.add(@as(c_int, @divExact(p.k, 64)));
                try C.launch.launch(self.kernels.split_fns[2], .{ .grid = .{ .x = @intCast((rows * n + 255) / 256) }, .block = .{ .x = 256 } }, self.rig.s, &finish);
            }
        }
        try self.rig.s.synchronize();
        if (self.control == .sums) {
            try self.kernels.testEncode(self.rig.s, p, self.view(0), self.view(1), self.view(2), self.view(3), self.view(4), .sums, 0);
        } else if (self.control != .production) {
            const at: usize = if (self.control == .tail) self.buffers[4].len - 2 else 0;
            var value = [_]u8{ 0, 0 };
            try self.buffers[4].download(at, &value);
            if (self.control == .nan) value = .{ 0, 0 } else value[0] ^= if (self.control == .repeat) @intCast(1 + @mod(self.repetition, 2)) else 1;
            try self.buffers[4].upload(at, &value);
        }
        self.repetition += 1;
        try self.rig.s.synchronize();
    }
    pub fn replaced(self: *Case) ![]const u8 {
        const p = self.fixture.p;
        const base: C.DeviceBuffer = .{ .d = self.rig.gpu.d, .ptr = self.baseline, .len = self.buffers[4].len };
        try self.kernels.testEncode(self.rig.s, p, self.view(0), self.view(1), self.view(2), self.view(3), .{ .buffer = &base, .len = base.len }, .production, 0);
        return self.rig.bytes(base.ptr, base.len);
    }
    fn permutation(self: *Case, original: []const u8, ptr: u64) !bool {
        const got = try self.rig.bytes(ptr, original.len);
        for (0..original.len / 2) |i| {
            const e = i & 63;
            const source = i - e + ((e >> 4) & 3) + 4 * (e & 15);
            if (!std.mem.eql(u8, original[2 * source ..][0..2], got[2 * i ..][0..2])) return false;
        }
        return true;
    }
    pub fn check(self: *Case, _: g.Gate) !?[]const u8 {
        const output = try self.rig.outputBytes();
        if (!std.mem.eql(u8, output, try self.replaced())) return "projection bytes differ from the original kernel";
        if (self.index >= 11 and !try self.permutation(std.mem.sliceAsBytes(self.fixture.x), self.xp)) return "permuted input bytes differ";
        if (self.index >= 15 and self.index < 19 and !try self.permutation(self.fixture.weight, self.wp)) return "packed weight bytes differ";
        return null;
    }
    pub fn count(self: *Case) usize {
        return @as(usize, @intCast(self.fixture.p.rows)) * @as(usize, @intCast(self.fixture.p.n));
    }
    pub fn reference(self: *Case, want: []f64, mag: []f64) !void {
        self.fixture.reference(want, mag);
    }
    pub fn bounds(self: *Case, want: []const f64, mag: []const f64, allow: []f64) !void {
        const p = self.fixture.p;
        const shape: c.Shape = .{ .rows = @intCast(p.rows), .n = @intCast(p.n), .k = @intCast(p.k) };
        for (want, mag, allow) |w, m, *bound| bound.* = (if (self.stress) c.boundExact(self.kernel().spec, w) else c.bound(self.kernel().spec, shape, w, m)) + @as(f64, @floatFromInt(shape.k)) * 4 * 0x1p-149;
    }
    pub fn simulate(self: *Case, acc: c.Accum, order: g.Order, out: []f64) !void {
        const p = self.fixture.p;
        const k: usize = @intCast(p.k);
        const n: usize = @intCast(p.n);
        const terms = try self.arena.?.allocator().alloc(f64, k);
        for (out, 0..) |*v, at| {
            for (terms, 0..) |*term, i| term.* = c.fromBf16(self.fixture.x[(at / n) * k + i]) * self.fixture.decoded(at % n, i).value;
            v.* = core.contract.rows.sumIn(acc, order, terms);
        }
    }
};
pub const count = indices.len * std.enums.values(common.Control).len;
pub const Set = struct {
    cases: [count]Case = undefined,
    copy_cases: [4]copies.Copy = undefined,
    initialized: usize = 0,
    copy_initialized: usize = 0,
    pub fn collect(self: *Set, a: std.mem.Allocator, gpu: @import("check.zig").Gpu, s: C.Stream, kernels: *const api.Kernels, out: *std.ArrayList(g.Kernel)) !void {
        if (kernels.f16_count != api.f16_names.len or !kernels.hasWide4() or !kernels.hasSplit()) return error.MissingProjectionContractSymbols;
        var i: usize = 0;
        for (indices) |index| for (std.enums.values(common.Control)) |control| {
            self.cases[i] = .{ .rig = .{ .gpu = gpu, .s = s }, .kernels = kernels, .index = index, .control = control };
            self.initialized = i + 1;
            try out.append(a, self.cases[i].kernel());
            i += 1;
        };
        for (&self.copy_cases, 0..) |*copy, j| {
            copy.* = .{ .rig = .{ .gpu = gpu, .s = s }, .f = if (j < 2) kernels.wide_fns[0] else try kernels.module.function("tf_qwen4_pack_columns"), .pack = j >= 2, .control = j % 2 == 1 };
            self.copy_initialized = j + 1;
            try out.append(a, copy.kernel());
        }
    }
    pub fn deinit(self: *Set) void {
        for (self.cases[0..self.initialized]) |*case| case.deinit();
        for (self.copy_cases[0..self.copy_initialized]) |*copy| copy.deinit();
    }
};
