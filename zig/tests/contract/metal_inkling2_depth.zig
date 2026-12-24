//! Parallel raw-state attention must match frozen main's FP32 chunk states and final BF16 bytes.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const parent = @import("metal_inkling2_attention.zig");
const rig_ = @import("rig.zig");
const host = @import("tensorfold").inkling2_metal_host.attention;
const plan = host.planning;
const c = contract.spec;
const g = contract.gates;
const Mutation = enum { none, drop_last, empty_fold };
const frozen = @embedFile("baselines/inkling2_depth_prompt_main.metal.txt");
const wide_shapes = [_]c.Shape{
    .{ .rows = 513, .n = 24 * 128, .k = 1025 },
    .{ .rows = 1023, .n = 24 * 128, .k = 16385 },
    .{ .rows = 1024, .n = 24 * 128, .k = 65536 },
};
const shapes = blk: {
    const keys = [_]usize{ 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096, 4097, 7167, 7168, 7169, 8191, 8192, 8193, 16383, 16384, 16385, 32768, 65536, 65537, 131071, 131072, 131073, 1048575, 1048576 };
    var result: [keys.len]c.Shape = undefined;
    for (keys, &result) |k, *s| s.* = .{ .rows = 1, .n = 24 * 128, .k = k };
    break :blk result;
};
fn depth(_: c.Shape) usize {
    return 0;
}
fn hr(r: rig_.Ref) host.Ref {
    return .{ .buf = r.buf, .off = r.off };
}
fn label(units: bool, wide: bool, empty: bool, m: Mutation) []const u8 {
    if (wide) return if (m == .none) "metal inkling2 prompt m5 wide depth" else "control: metal inkling2 prompt m5 wide depth dropping last raw state";
    const labels = comptime blk: {
        var result: [2][2][3][]const u8 = undefined;
        for (.{ "pre-m5", "m5" }, 0..) |chip, ci| for (.{ "finite", "empty raw state" }, 0..) |kind, ki| {
            for (.{ "", " dropping last raw state", " folding empty raw state" }, 0..) |fault, fi| {
                result[ci][ki][fi] = std.fmt.comptimePrint("{s}metal inkling2 prompt {s} depth {s}{s}", .{ if (fi == 0) "" else "control: ", chip, kind, fault });
            }
        };
        break :blk result;
    };
    return labels[@intFromBool(units)][@intFromBool(empty)][@backingInt(m)];
}

pub const Probe = struct {
    a: std.mem.Allocator,
    base: parent.Probe,
    rig: *rig_.Rig = undefined,
    frozen_lib: mtl.Library,
    control_lib: ?mtl.Library = null,
    raw: mtl.Pipeline,
    fold: mtl.Pipeline,
    units: bool,
    wide: bool,
    empty: bool,
    mutation: Mutation,
    po: rig_.Ref = undefined,
    pml: rig_.Ref = undefined,
    actual: std.ArrayList(u8) = .empty,
    expected: std.ArrayList(u8) = .empty,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, wide: bool, empty: bool, m: Mutation) !Probe {
        const units = device.tensorUnits();
        var base = try parent.Probe.init(a, device, queue, if (units) .prompt_m5_long else .prompt_pre_m5_long, .none);
        errdefer base.deinit();
        const old_text = try std.fmt.allocPrint(a, "{s}{s}{s}", .{ if (units) "" else "#define TF_SIMD_FRAGS 1\n", @import("kernel_sources").nax, frozen });
        defer a.free(old_text);
        var old_lib = try mtl.Library.fromSource(device, old_text, mtl.CompileOptions.mlx());
        errdefer old_lib.deinit();
        const old_pipe = try mtl.Pipeline.init(device, old_lib, "tf_ink2_attn_prompt", false);
        base.main.deinit();
        base.main = old_pipe;
        const source = if (units) @import("inkling2_metal").prompt_attention else @import("inkling2_metal").prompt_attention_pre_m5;
        var ctrl: ?mtl.Library = null;
        errdefer if (ctrl) |lib| lib.deinit();
        if (m != .none) {
            const from = if (m == .drop_last) "for (uint u = 0; u <= last; ++u)" else "if (ml.x == -INFINITY) continue;";
            const to = if (m == .drop_last) "for (uint u = 0; u < last; ++u)" else "if (false) continue;";
            if (std.mem.count(u8, source, from) != 1) return error.DepthControlEditCount;
            const text = try std.mem.replaceOwned(u8, a, source, from, to);
            defer a.free(text);
            ctrl = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        }
        var raw = if (wide) try host.loadWidePrompt(device) else try mtl.Pipeline.init(device, base.lib, "tf_ink2_attn_depth_raw", false);
        errdefer raw.deinit();
        const fold = try mtl.Pipeline.init(device, ctrl orelse base.lib, "tf_ink2_attn_depth_fold", false);
        return .{ .a = a, .base = base, .frozen_lib = old_lib, .control_lib = ctrl, .raw = raw, .fold = fold, .units = units, .wide = wide, .empty = empty, .mutation = m };
    }
    pub fn deinit(p: *Probe) void {
        p.fold.deinit();
        p.raw.deinit();
        if (p.control_lib) |lib| lib.deinit();
        p.base.deinit();
        p.frozen_lib.deinit();
        p.actual.deinit(p.a);
        p.expected.deinit(p.a);
    }
    pub fn prepare(p: *Probe, requested: c.Shape, fill: g.Fill, seed: u64) !bool {
        // Nonfinite and repeat clamp row counts; restore the smallest served width for the selected producer.
        var s = requested;
        if (p.wide) {
            if (s.rows <= 64) s.rows = wide_shapes[0].rows;
            if (s.rows <= 512 or s.rows > 1024 or s.k > 65536) return false;
        } else {
            if (fill == .nonfinite) s.rows = 1;
            if (s.rows != 1 or s.k == 0 or s.k > host.depth.max_context) return false;
        }
        if (!try p.base.prepare(s, fill, seed)) return false;
        const old = try plan.attend(.{ .rows = @intCast(s.rows), .last_pos = @intCast(s.k - 1) }, p.base.layer, plan.slotsFor(p.base.layer, s.k), 0);
        if (old.path != .prompt) return error.DepthReferencePathChanged;
        const slots = host.depth.capacity(s.k, if (p.wide) 64 else host.depth.max_stride);
        p.po = try p.rig.scratch(s.rows * 24 * slots * 128 * 4);
        p.pml = try p.rig.scratch(s.rows * 24 * slots * 8);
        if (p.empty) {
            @memset(p.base.kc[0 .. @min(s.k, 1024) * 128], 0x7fc0);
            const first = std.mem.sliceAsBytes(p.base.kc[0 .. @min(s.k, 1024) * 128]);
            @memcpy(p.rig.bytes(p.base.refs[1], first.len), first);
        }
        return true;
    }
    pub fn run(p: *Probe) !void {
        const b = &p.base;
        const stride = plan.slotsFor(b.layer, b.shape.k);
        const rows = plan.Rows{ .rows = @intCast(b.shape.rows), .last_pos = @intCast(b.shape.k - 1) };
        const capacity: u32 = @intCast(p.po.buf.length() / (b.shape.rows * 24 * 128 * 4));
        const selected = if (p.wide)
            host.depth.selectPrompt(.{ .decode = false, .original = true, .segments = 1 }, true, p.units, rows, b.layer, stride, capacity)
        else if (b.shape.k < host.depth.min_context)
            host.depth.geometry(rows.last_pos, stride, capacity)
        else
            host.depth.selectServed(.{ .decode = false, .pending_rows = 1, .original = true, .segments = 1 }, rows, b.layer, stride, capacity);
        const launch = selected orelse return error.DepthGeometry;
        const pipes = .{ .depth_raw = p.raw, .depth_fold = p.fold, .merge = b.merge };
        const pass = p.rig.begin();
        host.encodeDepth(&pipes, pass.e, rows, b.layer, launch, .{ .pos = hr(b.meta[0]), .seg_of = hr(b.meta[1]), .segs = hr(b.meta[2]) }, hr(b.refs[0]), .{ .k = hr(b.refs[1]), .v = hr(b.refs[2]) }, hr(b.refs[3]), hr(b.refs[4]), hr(p.po), hr(p.pml), hr(b.refs[5]), hr(b.refs[6]), hr(b.out[0]));
        try p.rig.finish(pass);
    }
    fn packedBytes(p: *Probe, into: *std.ArrayList(u8), po: rig_.Ref, ml: rig_.Ref, stride: usize) ![]const u8 {
        into.clearRetainingCapacity();
        try into.appendSlice(p.a, p.rig.bytes(p.base.out[0], p.base.count() * 2));
        for (0..p.base.shape.rows * 24) |rh| {
            const chunks = plan.slotsFor(p.base.layer, p.base.pos[rh / 24] + 1);
            const at = rh * stride;
            try into.appendSlice(p.a, p.rig.bytes(po, (at + chunks) * 128 * 4)[at * 128 * 4 ..]);
            try into.appendSlice(p.a, p.rig.bytes(ml, (at + chunks) * 8)[at * 8 ..]);
        }
        return into.items;
    }
    fn output(ctx: *anyopaque) ![]const u8 {
        const p: *Probe = @ptrCast(@alignCast(ctx));
        const stride = plan.slotsFor(p.base.layer, p.base.shape.k) * host.depth.per_chunk;
        return p.packedBytes(&p.actual, p.po, p.pml, stride);
    }
    pub fn replaced(p: *Probe) ![]const u8 {
        try p.base.run();
        return p.packedBytes(&p.expected, p.base.po, p.base.pml, plan.slotsFor(p.base.layer, p.base.shape.k));
    }
    pub fn count(p: *const Probe) usize {
        return p.base.count();
    }
    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        return p.base.reference(want, mag);
    }
    pub fn check(p: *Probe, gate: g.Gate) !?[]const u8 {
        if (gate != .nonfinite) return null;
        const got = try output(p);
        const want = try p.replaced();
        return if (std.mem.eql(u8, got, want)) null else "raw chunk states or final BF16 bytes differ from frozen main";
    }
    const vt = blk: {
        var v = g.hooks(Probe);
        v.output = output;
        break :blk v;
    };
    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = .{
            .name = label(p.units, p.wide, p.empty, p.mutation),
            .accum = .none,
            .depth = depth,
            .out = .raw,
            .nan = .{ .stated = "all raw state and final bytes must equal frozen main, including empty-state quirks" },
            .replaces = "frozen main 1K/16K folds and the original chunk/sink/gate merge",
            .served = if (p.wide) &wide_shapes else &shapes,
            .sums = .{ .f16 = 0, .bf16 = 0, .why = "exact FP32 chunk-state and BF16 output bytes; no separate accumulator stress claim" },
        }, .ctx = p, .vt = &vt, .control = if (p.mutation == .none) null else .shapes };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: std.ArrayList(*Probe) = .empty,
    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        const Kind = enum { finite, empty, wide };
        for (std.enums.values(Kind)) |kind| {
            const wide = kind == .wide;
            if (wide and !s.device.tensorUnits()) continue;
            const empty = kind == .empty;
            const m: Mutation = if (empty) .empty_fold else .drop_last;
            for ([_]Mutation{ .none, m }) |mutation| {
                const name = label(s.device.tensorUnits(), wide, empty, mutation);
                if (only) |needle| if (std.mem.indexOf(u8, name, needle) == null) continue;
                const p = try s.a.create(Probe);
                errdefer s.a.destroy(p);
                p.* = try Probe.init(s.a, s.device, s.queue, wide, empty, mutation);
                errdefer p.deinit();
                p.rig = &p.base.rig;
                try contract.register(s.a, &s.probes, &s.kernels, p, p.kernel());
            }
        }
    }
    pub fn deinit(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
    }
};
