//! Original and fused lexical contracts call the production CUDA owner and compare their outputs byte-for-byte.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const family = @import("qwen4").family;
const common = family.ple_contract;
const Api = family.cuda_ple.Kernels(cuda);
const check = @import("check.zig");

const Path = enum { original, prompt, fused };
const Backend = struct {
    pub const name = "cuda";
    pub const Rig = @import("contract_rig.zig").Rig;
    pub const served: []const core.contract.spec.Shape = &.{ .{ .rows = 1, .n = 256, .k = 2 }, .{ .rows = 16, .n = 256, .k = 2 }, .{ .rows = 1, .n = 5120, .k = 4 }, .{ .rows = 128, .n = 5120, .k = 4 } };
    a: std.mem.Allocator,
    storage: family.cuda_storage.Backend(cuda),
    image: []const u8,
    path: Path,
    c: ?family.Config = null,
    kernels: ?Api = null,
    // Keep the original 12-view harness. v[10] is its convolution scratch and v[11] is saved history.
    buffers: [12]cuda.DeviceBuffer = undefined,
    views: [12]Api.View = undefined,
    original: cuda.DeviceBuffer = undefined,
    control: common.Control = .production,
    part: common.Part = .output,
    wide_checked: bool = false,

    pub fn caseName(b: *const Backend) []const u8 {
        return if (b.path == .original) "cuda-original-qwen4_ple" else "cuda-fused-qwen4_ple";
    }

    pub fn deinit(b: *Backend) void {
        if (b.kernels) |*k| k.close(b.storage.stream) catch return;
        if (b.c) |*c| c.deinit();
    }

    pub fn bind(b: *Backend, r: *Rig, f: common.Fixture, control: common.Control) !void {
        if (b.c) |*c| if (c.hidden != f.p.hidden or c.streams != f.p.streams) {
            try b.kernels.?.close(b.storage.stream);
            b.kernels = null;
            c.deinit();
            b.c = null;
        };
        if (b.c == null) {
            b.c = try common.configuration(b.a, f.p);
            errdefer {
                b.c.?.deinit();
                b.c = null;
            }
            b.kernels = try Api.loadControls(r.gpu.d, b.image, &b.c.?, true);
        }
        b.control = control;
        b.part = f.part;
        for (f.inputs, [_]usize{ 0, 1, 2, 3, 4, 8, 9 }, 0..) |bytes, i, from| {
            const ptr = try r.input(bytes);
            if (from == 1) {
                b.original = .{ .d = r.gpu.d, .ptr = ptr, .len = bytes.len };
                continue;
            }
            b.buffers[i] = .{ .d = r.gpu.d, .ptr = ptr, .len = bytes.len };
        }
        const w = f.p.hidden * f.p.streams;
        const tail = (f.p.taps - 1) * f.p.dilation * w * 2;
        const selected = ([_]usize{ 5, 6, 1, 11 })[@backingInt(f.part)];
        const lengths = [_]usize{ f.p.rows * w * 2, f.p.rows * w * 2, f.p.rows * w * 2, f.p.rows * f.p.streams * 4, tail + f.p.rows * w * 2, f.p.rows * tail };
        for ([_]usize{ 1, 5, 6, 7, 10, 11 }, lengths) |i, n| b.buffers[i] = .{ .d = r.gpu.d, .ptr = if (i == selected) try r.output(n) else try r.scratch(n), .len = n };
        for (&b.buffers, &b.views) |*buffer, *view| view.* = .{ .buffer = buffer, .len = buffer.len };
    }

    fn launchPath(b: *Backend, path: Path, rows: usize, tail_stride: usize, control: common.Control, repeat: u32, last_only: bool) !void {
        // Each path and repeat starts with clean output payloads. In particular,
        // the fused launch must not inherit correct bytes from the original.
        for ([_]usize{ 5, 6, 7, 10, 11 }) |i| try b.buffers[i].fill8(0xff, b.storage.stream.handle);
        try b.storage.copy(b.buffers[1], 0, b.original, 0, b.original.len);
        if (path == .prompt) {
            try b.kernels.?.encodePrompt(&b.storage, rows, b.views, tail_stride);
        } else if (path == .original) {
            if (last_only) {
                try b.kernels.?.encodeLastOnly(&b.storage, rows, b.views, 0, true);
            } else try b.kernels.?.testEncode(&b.storage, rows, b.views, tail_stride, control, repeat);
        } else try b.kernels.?.testEncodeFused(&b.storage, rows, b.views, if (last_only) 0 else tail_stride, control, repeat, last_only);
    }

    fn selectedOutput(b: *const Backend, f: common.Fixture) struct { ptr: u64, len: usize } {
        const wide = f.p.hidden * f.p.streams;
        const at = ([_]usize{ 5, 6, 1, 11 })[@backingInt(f.part)];
        const len = if (f.part == .tail) f.p.rows * (f.p.taps - 1) * f.p.dilation * wide * 2 else f.p.rows * wide * 2;
        return .{ .ptr = b.buffers[at].ptr, .len = len };
    }

    fn checkWideLastOnly(b: *Backend, r: *Rig) !void {
        var arena = std.heap.ArenaAllocator.init(b.a);
        defer arena.deinit();
        const a = arena.allocator();
        const f = try common.Fixture.make(a, .{ .rows = 129, .hidden = 256, .streams = 2 }, .tail, .random, 0x11141);
        var rig: Rig = .{ .gpu = r.gpu, .s = r.s };
        defer rig.deinit();
        var twin: Backend = .{ .a = a, .storage = b.storage, .image = b.image, .path = .fused };
        defer twin.deinit();
        try twin.bind(&rig, f, .production);
        const tail = (f.p.taps - 1) * f.p.dilation * f.p.hidden * f.p.streams * 2;
        const slots = [_]usize{ 5, 6, 1, 11 };
        var oracle: [slots.len][]const u8 = undefined;
        try twin.launchPath(.original, f.p.rows, tail, .production, 0, true);
        try twin.storage.drain();
        for (slots, &oracle) |slot, *expected| {
            const n = if (slot == 11) tail else twin.buffers[slot].len;
            expected.* = try a.dupe(u8, try rig.bytes(twin.buffers[slot].ptr, n));
        }
        for ([_]Path{ .prompt, .fused }) |path| {
            try twin.launchPath(path, f.p.rows, tail, .production, 0, true);
            try twin.storage.drain();
            for (slots, oracle) |slot, expected| {
                if (!std.mem.eql(u8, expected, try rig.bytes(twin.buffers[slot].ptr, expected.len))) return error.Qwen4PleWideLastOnlyMismatch;
            }
            if (!try rig.intact()) return error.Qwen4PleWideGuard;
            const rest = try rig.bytes(twin.buffers[11].ptr + tail, twin.buffers[11].len - tail);
            for (rest) |byte| if (byte != 0xff) return error.Qwen4PleLastOnlyOverwritten;
        }
    }

    pub fn launch(b: *Backend, r: *Rig, f: common.Fixture, repeat: u32) !void {
        const tail = (f.p.taps - 1) * f.p.dilation * f.p.hidden * f.p.streams * 2;
        if (b.path == .fused and b.control == .production) {
            if (!b.wide_checked and f.part == .tail) {
                try b.checkWideLastOnly(r);
                b.wide_checked = true;
            }
            // Every fused production case independently runs the restored original path, saves device bytes,
            // runs the fused production path, and compares gated, normalized, residual and saved-history bytes.
            try b.launchPath(.original, f.p.rows, tail, .production, repeat, false);
            try b.storage.drain();
            const selected = b.selectedOutput(f);
            const baseline_view = try r.bytes(selected.ptr, selected.len);
            const baseline = try b.a.dupe(u8, baseline_view);
            defer b.a.free(baseline);

            // Last-only writes offset zero, and must equal the original full window's final frame.
            const final = if (f.part == .tail) baseline[baseline.len - tail ..] else baseline;
            for ([_]Path{ .original, .prompt, .fused }) |path| {
                try b.launchPath(path, f.p.rows, tail, .production, repeat, true);
                try b.storage.drain();
                if (!std.mem.eql(u8, final, try r.bytes(selected.ptr, final.len))) return error.Qwen4PleLastOnlyByteMismatch;
                if (f.part == .tail and selected.len > tail) {
                    const untouched = try r.bytes(selected.ptr + tail, selected.len - tail);
                    for (untouched) |byte| if (byte != 0xff) return error.Qwen4PleLastOnlyOverwritten;
                }
            }
            try b.launchPath(.fused, f.p.rows, tail, .production, repeat, false);
            try b.storage.drain();
            const actual = try r.bytes(selected.ptr, selected.len);
            if (!std.mem.eql(u8, baseline, actual)) return error.Qwen4PleProductionByteMismatch;
        } else {
            try b.launchPath(b.path, f.p.rows, tail, b.control, repeat, false);
            try b.storage.drain();
        }
    }
};

pub const Case = common.Case(core.contract, Backend);
pub const Suite = struct {
    cases: [36]Case = undefined,
    made: usize = 0,
    stream: cuda.Stream,

    pub fn create(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, out: *std.ArrayList(core.contract.gates.Kernel)) !*Suite {
        return createImage(a, gpu, stream, cuda.kernels.qwen4_ple, out);
    }

    pub fn createImage(a: std.mem.Allocator, gpu: check.Gpu, stream: cuda.Stream, image: []const u8, out: *std.ArrayList(core.contract.gates.Kernel)) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .stream = stream };
        errdefer s.destroy(a);
        for ([_]Path{ .original, .fused }) |path| for (std.enums.values(common.Part)) |part| {
            // Fused convolution controls target normalized, residual, and saved-history results. Gate controls
            // remain qualified through the original gate+convolution harness because the fused kernel shares it.
            if (path == .fused and part == .gated) {
                const case = &s.cases[s.made];
                case.* = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{ .a = a, .path = path, .image = image, .storage = .{ .driver = gpu.d, .stream = stream, .context = gpu.ctx } }, .part = part, .control = .production };
                s.made += 1;
                try out.append(a, case.kernel());
            } else for (std.enums.values(common.Control)) |control| {
                const case = &s.cases[s.made];
                case.* = .{ .a = a, .rig = .{ .gpu = gpu, .s = stream }, .backend = .{ .a = a, .path = path, .image = image, .storage = .{ .driver = gpu.d, .stream = stream, .context = gpu.ctx } }, .part = part, .control = control };
                s.made += 1;
                try out.append(a, case.kernel());
            }
        };
        return s;
    }

    pub fn destroy(s: *Suite, a: std.mem.Allocator) void {
        s.stream.synchronize() catch return;
        for (s.cases[0..s.made]) |*case| case.deinit();
        a.destroy(s);
    }
};
