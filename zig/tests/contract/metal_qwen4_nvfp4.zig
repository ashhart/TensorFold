//! Qwen4's indexed NVFP4 experts as replacements of the weight-only projection: one expert of a strided pool.
const std = @import("std");
const metal = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const ct = @import("contract");
const rig_ = @import("rig.zig");
const family = @import("qwen4").family;
const experts = family.metal_nvfp4_experts;
const common = tf.weight_only_contract;
const api = tf.weight_only_metal_adapter(tf.weight_only, metal);
const Kernels = experts.Kernels(metal);
const c = ct.spec;

/// Qwen4-35B-A3B's routed gate/up and down at a decode token's eight slots and a 16-token chunk's 128.
const qwen4_shapes = [_]c.Shape{ .{ .rows = 8, .n = 512, .k = 2048 }, .{ .rows = 8, .n = 2048, .k = 512 }, .{ .rows = 128, .n = 512, .k = 2048 }, .{ .rows = 128, .n = 2048, .k = 512 } };
/// The fixture's expert sits at this pool slot, between slots whose NaN scales any wrong read turns into NaN.
const pool_slots = 3;
const at_slot = 1;
const expert_id = 5;
const ids = 8;

/// Planted faults: the last K element skipped (red at shapes) and NaN read as zero (red at non-finite).
fn planted(a: std.mem.Allocator, control: common.Control) ![]u8 {
    const template = experts.template_text;
    const edits: []const [2][]const u8 = switch (control) {
        .tail => &.{
            .{ "lane, 0);", "lane, 3);" },
            .{ "const float a1 = tf_wo_bf(xr[k1]);", "const float a1 = k1 == K - 1 ? 0.0f : tf_wo_bf(xr[k1]);" },
            .{ "const float a1 = tf_wo_bf((XR)[k1]); \\", "const float a1 = k1 == K - 1 ? 0.0f : tf_wo_bf((XR)[k1]); \\" },
        },
        .nan => &.{
            .{ "out[ulong(slot) * p.n + col] = tf_wo_round(total);", "out[ulong(slot) * p.n + col] = tf_wo_round(isnan(total) ? 0.0f : total);" },
            .{ "dst[0] = tf_wo_round(t0);", "dst[0] = tf_wo_round(isnan(t0) ? 0.0f : t0);" },
            .{ "dst[0] = tf_wo_round((T0)); \\", "dst[0] = tf_wo_round(isnan(T0) ? 0.0f : (T0)); \\" },
        },
        else => unreachable,
    };
    var text = try a.dupe(u8, template);
    defer a.free(text);
    for (edits) |e| {
        if (std.mem.count(u8, text, e[0]) != 1) return error.ControlNotPlanted;
        const next = try std.mem.replaceOwned(u8, a, text, e[0], e[1]);
        a.free(text);
        text = next;
    }
    return experts.sourceOf(a, text);
}

fn Backend(comptime form: experts.Form) type {
    return struct {
        const Self = @This();
        pub const name = "metal qwen4-native nvfp4 " ++ @tagName(form);
        pub const Rig = rig_.Rig;
        pub const served: []const c.Shape = &qwen4_shapes;
        kernels: *const Kernels,
        planted: *const Kernels,
        baseline: *const api.Kernels,
        refs: [7]rig_.Ref = undefined,
        base_out: rig_.Ref = undefined,
        w_stride: usize = 0,
        s_stride: usize = 0,
        p: tf.weight_only.Params = undefined,

        pub fn bind(b: *Self, r: *Rig, f: common.Fixture) !void {
            const a = r.a;
            b.p = f.p;
            b.w_stride = f.weight.len + 256;
            b.s_stride = f.scales.len + 128;
            const w = try a.alloc(u8, pool_slots * b.w_stride);
            defer a.free(w);
            const s = try a.alloc(u8, pool_slots * b.s_stride);
            defer a.free(s);
            @memset(w, 0x77);
            @memset(s, 0x7f);
            @memcpy(w[at_slot * b.w_stride ..][0..f.weight.len], f.weight);
            @memcpy(s[at_slot * b.s_stride ..][0..f.scales.len], f.scales);
            var gs: [pool_slots]f32 = @splat(std.math.nan(f32));
            gs[at_slot] = f.p.global_scale;
            var map: [ids]u32 = @splat(experts.unmapped_slot);
            map[expert_id] = at_slot;
            const rows: usize = @intCast(f.p.rows);
            const id = try a.alloc(u32, rows);
            defer a.free(id);
            @memset(id, expert_id);
            b.refs[0] = try r.input(std.mem.sliceAsBytes(f.x));
            b.refs[1] = try r.input(w);
            b.refs[2] = try r.input(s);
            b.refs[3] = try r.input(std.mem.sliceAsBytes(&gs));
            b.refs[4] = try r.input(std.mem.sliceAsBytes(id));
            b.refs[5] = try r.input(std.mem.sliceAsBytes(&map));
            const size = rows * @as(usize, @intCast(f.p.n)) * 2;
            b.refs[6] = try r.output(size);
            b.base_out = try r.scratch(size);
        }

        fn buf(ref: rig_.Ref) Kernels.Buf {
            return .{ .buffer = ref.buf, .offset = ref.off };
        }

        pub fn launch(b: *Self, r: *Rig, p: tf.weight_only.Params, control: common.Control, _: c_int) !void {
            const k = if (control == .production) b.kernels else b.planted;
            const args: experts.Args = .{ .slots = p.rows, .n = p.n, .k = p.k, .group = p.group, .repeat = 1, .use_map = 1, .use_gs_buf = 1, .w_stride_bytes = b.w_stride, .s_stride_bytes = b.s_stride };
            const pass = r.begin();
            k.encodeForm(pass.e, form, buf(b.refs[0]), buf(b.refs[1]), buf(b.refs[2]), buf(b.refs[3]), buf(b.refs[4]), buf(b.refs[5]), buf(b.refs[6]), args) catch |err| {
                try r.finish(pass);
                return err;
            };
            try r.finish(pass);
        }

        /// The weight-only projection on the fixture's own expert bytes in the same pool.
        pub fn replaced(ctx: *anyopaque) anyerror![]const u8 {
            const case: *Case(form) = @ptrCast(@alignCast(ctx));
            const b = &case.backend;
            const size = @as(usize, @intCast(b.p.rows)) * @as(usize, @intCast(b.p.n)) * 2;
            const x = b.refs[0];
            const view = struct {
                fn of(ref: rig_.Ref, extra: usize, len: usize) api.View {
                    return .{ .buffer = ref.buf, .offset = ref.off + extra, .len = len };
                }
            }.of;
            const pass = case.rig.begin();
            try b.baseline.encode(pass.e, b.p, view(x, 0, case.fixture.x.len * 2), view(b.refs[1], at_slot * b.w_stride, case.fixture.weight.len), view(b.refs[2], at_slot * b.s_stride, case.fixture.scales.len), view(b.refs[2], 0, 16), view(b.base_out, 0, size));
            try case.rig.finish(pass);
            return case.rig.bytes(b.base_out, size);
        }
    };
}

fn Case(comptime form: experts.Form) type {
    return common.Case(ct, Backend(form));
}

fn Set(comptime form: experts.Form) type {
    return struct {
        const C = Case(form);
        const vt = blk: {
            var table = ct.gates.hooks(C);
            table.replaced = Backend(form).replaced;
            break :blk table;
        };
        const controls = [_]common.Control{ .production, .tail, .nan };
        cases: [controls.len]C = undefined,
        made: usize = 0,

        fn collect(s: *@This(), a: std.mem.Allocator, device: metal.Device, queue: metal.Queue, k: *const Kernels, planted_tail: *const Kernels, planted_nan: *const Kernels, baseline: *const api.Kernels, out: *std.ArrayList(ct.gates.Kernel), only: ?[]const u8) !void {
            for (controls) |control| {
                const case = &s.cases[s.made];
                case.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .backend = .{ .kernels = k, .planted = if (control == .nan) planted_nan else planted_tail, .baseline = baseline }, .format = .nvfp4, .group = 64, .control = control };
                s.made += 1;
                var kernel = case.kernel();
                kernel.vt = &vt;
                kernel.spec.replaces = if (control == .production) "the metal weight-only projection on the same expert" else null;
                kernel.spec.tiles = switch (form) {
                    .reference => .{ .{ .size = 8 }, .{ .size = 4 }, .{ .size = 64, .step = 16, .min = 16 } },
                    .fast => .{ .{ .size = 8 }, .{ .size = 16 }, .{ .size = 128, .step = 64, .min = 64 } },
                    .grouped => .{ .{ .size = 4 }, .{ .size = 16 }, .{ .size = 128, .step = 64, .min = 64 } },
                };
                if (only) |text| if (std.mem.indexOf(u8, kernel.spec.name, text) == null) continue;
                try out.append(a, kernel);
            }
        }

        fn deinit(s: *@This()) void {
            for (s.cases[0..s.made]) |*x| x.deinit();
        }
    };
}

pub const Suite = struct {
    a: std.mem.Allocator,
    kernels: Kernels,
    tail: Kernels,
    nan: Kernels,
    baseline: api.Kernels,
    reference: Set(.reference) = .{},
    fast: Set(.fast) = .{},
    grouped: Set(.grouped) = .{},

    pub fn create(a: std.mem.Allocator, device: metal.Device, queue: metal.Queue, out: *std.ArrayList(ct.gates.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        errdefer a.destroy(s);
        var kernels = try Kernels.load(a, device);
        errdefer kernels.deinit();
        const tail_text = try planted(a, .tail);
        defer a.free(tail_text);
        var tail = try Kernels.loadText(device, tail_text);
        errdefer tail.deinit();
        const nan_text = try planted(a, .nan);
        defer a.free(nan_text);
        var nan = try Kernels.loadText(device, nan_text);
        errdefer nan.deinit();
        const base_text = try api.source(a, sources.core_weight_only_body, sources.core_weight_only, false);
        defer a.free(base_text);
        var baseline = try api.Kernels.load(device, base_text, false);
        errdefer baseline.deinit();
        s.* = .{ .a = a, .kernels = kernels, .tail = tail, .nan = nan, .baseline = baseline };
        errdefer {
            s.grouped.deinit();
            s.fast.deinit();
            s.reference.deinit();
        }
        try s.reference.collect(a, device, queue, &s.kernels, &s.tail, &s.nan, &s.baseline, out, only);
        try s.fast.collect(a, device, queue, &s.kernels, &s.tail, &s.nan, &s.baseline, out, only);
        try s.grouped.collect(a, device, queue, &s.kernels, &s.tail, &s.nan, &s.baseline, out, only);
        return s;
    }

    pub fn destroy(s: *Suite) void {
        s.grouped.deinit();
        s.fast.deinit();
        s.reference.deinit();
        s.baseline.deinit();
        s.nan.deinit();
        s.tail.deinit();
        s.kernels.deinit();
        s.a.destroy(s);
    }
};
