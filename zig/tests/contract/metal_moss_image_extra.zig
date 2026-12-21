//! MOSS-Image extra Metal kernel suite: fused, LoRA, NAX GEMM, FlashAttention, sampler and TeaCache controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const rig_ = @import("rig.zig");
const mi = @import("metal_moss_image_common.zig");
const fast = @import("metal_moss_image_fast.zig");
const lora_c = @import("metal_moss_image_lora.zig");
const serve = @import("metal_moss_image_serve.zig");
const tc = @import("metal_moss_image_teacache.zig");
const base = @import("metal_moss_image.zig");

const g = mi.g;

pub const Control = struct { kernel: []const u8, gate: g.Gate, what: []const u8, from: []const u8, to: []const u8 };

const controls = [_]Control{
    .{
        .kernel = "mi_situ_v4",
        .gate = .shapes,
        .what = "drops bf16(sigmoid(g))",
        .from = "const float gv = float(gv4[k]), hv = float(hv4[k]);\n    const float sig = mi_bf(1.0f / (1.0f + metal::precise::exp(-gv)));",
        .to = "const float gv = float(gv4[k]), hv = float(hv4[k]);\n    const float sig = (1.0f / (1.0f + metal::precise::exp(-gv)));",
    },
    .{
        .kernel = "mi_gate_add_norm",
        .gate = .shapes,
        .what = "drops bf16(g y)",
        .from = "const bfloat v = bfloat(float(xv0[j]) + mi_bf(float(gv0[j]) * float(yv0[j])));",
        .to = "const bfloat v = bfloat(float(xv0[j]) + (float(gv0[j]) * float(yv0[j])));",
    },
    .{
        .kernel = "mi_lora_a",
        .gate = .sums,
        .what = "accumulates in bf16",
        .from = "for (uint i = lane; i < p.k; i += 32) sum += float(xr[i]) * float(ar[i]);",
        .to = "for (uint i = lane; i < p.k; i += 32) sum = mi_bf(sum + float(xr[i]) * float(ar[i]));",
    },
    .{
        .kernel = "mi_lora_b",
        .gate = .shapes,
        .what = "drops scale",
        .from = "sums[dst] += p.scale * sum;",
        .to = "sums[dst] += sum;",
    },
    .{
        .kernel = "mi_round_f32_bf16",
        .gate = .shapes,
        .what = "truncates instead of nearest-even",
        .from = "y[i] = bfloat(sums[i]);",
        .to = "y[i] = as_type<bfloat>(ushort(as_type<uint>(sums[i]) >> 16));",
    },
    .{
        .kernel = "mi_nax_gemm",
        .gate = .shapes,
        .what = "halves interior output",
        .from = "Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i]);",
        .to = "Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i] * 0.5f);",
    },
    .{
        .kernel = "mi_flash_attn_nax",
        .gate = .shapes,
        .what = "drops attention scale",
        .from = "for (short e = 0; e < 8; e++) s[f][e] *= p.scale2;",
        .to = "for (short e = 0; e < 8; e++) s[f][e] *= 1.0f;",
    },
    .{
        .kernel = "mi_f32_to_bf16",
        .gate = .shapes,
        .what = "drops lane 3",
        .from = "((device bfloat4*)dst)[at] = bfloat4(bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[3]));",
        .to = "((device bfloat4*)dst)[at] = bfloat4(bfloat(v[0]), bfloat(v[1]), bfloat(v[2]), bfloat(v[2]));",
    },
    .{
        .kernel = "mi_cfg_euler",
        .gate = .shapes,
        .what = "flips preview sign",
        .from = "const float nx = x[at] + v * p.dt;\n  x[at] = nx;\n  if (p.write_preview) preview_x[at] = nx - p.sigma_next * v;",
        .to = "const float nx = x[at] + v * p.dt;\n  x[at] = nx;\n  if (p.write_preview) preview_x[at] = nx + p.sigma_next * v;",
    },
    .{
        .kernel = "mi_cfg_dpmpp2m",
        .gate = .shapes,
        .what = "drops prev velocity term",
        .from = "const float v_eff = p.has_prev ? (p.c_curr * v + p.c_prev * prev_v[at]) : v;",
        .to = "const float v_eff = v;",
    },
    .{
        .kernel = "mi_sub_bf16_v4",
        .gate = .shapes,
        .what = "adds instead of subtracting",
        .from = "const float4 d = va - vb;",
        .to = "const float4 d = va + vb;",
    },
    .{
        .kernel = "mi_add_bf16_v4",
        .gate = .shapes,
        .what = "subtracts instead of adding",
        .from = "const float4 s = vx + vr;",
        .to = "const float4 s = vx - vr;",
    },
    .{
        .kernel = "mi_rel_l1_part",
        .gate = .shapes,
        .what = "drops lane 3 diff",
        .from = "d_acc += (ad[0] + ad[1]) + (ad[2] + ad[3]);",
        .to = "d_acc += (ad[0] + ad[1]) + ad[2];",
    },
    .{
        .kernel = "mi_copy_bf16_v4",
        .gate = .shapes,
        .what = "writes zeros",
        .from = "((device bfloat4*)dst)[at] = ((const device bfloat4*)src)[at];",
        .to = "((device bfloat4*)dst)[at] = bfloat4(bfloat(0.0f));",
    },
};

fn compile(a: std.mem.Allocator, device: mtl.Device, ctl: ?Control) !mtl.Library {
    const served = try tf.frags.source(device, a, sources.moss_image);
    defer a.free(served);
    const text = if (ctl) |x| blk: {
        if (std.mem.count(u8, served, x.from) != 1) return error.ControlTextNotFoundOnce;
        break :blk try std.mem.replaceOwned(u8, a, served, x.from, x.to);
    } else try a.dupe(u8, served);
    defer a.free(text);
    return mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
}

const Lazy = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    ctl: ?Control,
    lib: ?mtl.Library = null,

    fn get(l: *Lazy) !mtl.Library {
        if (l.lib == null) l.lib = try compile(l.a, l.device, l.ctl);
        return l.lib.?;
    }
    fn deinit(l: *Lazy) void {
        if (l.lib) |x| x.deinit();
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    pipes: std.ArrayList(mtl.Pipeline) = .empty,
    names: std.ArrayList([]u8) = .empty,
    situ_v4s: std.ArrayList(*fast.SituV4) = .empty,
    gate_norms: std.ArrayList(*fast.GateAddNorm) = .empty,
    lora_as: std.ArrayList(*lora_c.LoraA) = .empty,
    lora_bs: std.ArrayList(*lora_c.LoraB) = .empty,
    rounds: std.ArrayList(*lora_c.RoundBf16) = .empty,
    gemms: std.ArrayList(*fast.NaxGemm) = .empty,
    flash_attns: std.ArrayList(*base.Attention) = .empty,
    casts: std.ArrayList(*serve.F32ToBf16) = .empty,
    eulers: std.ArrayList(*serve.CfgEuler) = .empty,
    dpms: std.ArrayList(*serve.CfgDpm2m) = .empty,
    vecs: std.ArrayList(*tc.Bf16Vec) = .empty,
    l1s: std.ArrayList(*tc.RelL1Part) = .empty,

    fn pipeline(s: *Suite, device: mtl.Device, lib: *Lazy, name: []const u8) !mtl.Pipeline {
        const p = try mtl.Pipeline.init(device, try lib.get(), name, false);
        errdefer p.deinit();
        try s.pipes.append(s.a, p);
        return p;
    }

    fn label(s: *Suite, comptime fmt: []const u8, args: anytype) ![]const u8 {
        const name = try std.fmt.allocPrint(s.a, fmt, args);
        errdefer s.a.free(name);
        try s.names.append(s.a, name);
        return name;
    }

    fn make(s: *Suite, comptime T: type, list: *std.ArrayList(*T), value: T) !*T {
        const t = try s.a.create(T);
        errdefer s.a.destroy(t);
        t.* = value;
        try list.append(s.a, t);
        return t;
    }

    fn add(s: *Suite, device: mtl.Device, queue: mtl.Queue, lib: *Lazy, ctl: ?Control, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !void {
        const suffix = if (ctl) |x| try s.label(" control: {s}", .{x.what}) else "";
        const gate: ?g.Gate = if (ctl) |x| x.gate else null;
        const rig: rig_.Rig = .{ .a = s.a, .device = device, .queue = queue };
        const ends: mi.Ends = .{ .a = s.a };
        const want = struct {
            fn is(x: ?Control, kernel: []const u8) bool {
                return if (x) |y| std.mem.eql(u8, y.kernel, kernel) else true;
            }
            fn keep(o: ?[]const u8, name: []const u8) bool {
                return if (o) |needle| std.mem.indexOf(u8, name, needle) != null else true;
            }
        };
        for ([_]bool{ true, false }) |halves| {
            const name = try s.label("metal moss image mi_situ_v4 {s}{s}", .{ if (halves) "hidden | gate rows" else "two inputs", suffix });
            if (!want.is(ctl, "mi_situ_v4") or !want.keep(only, name) or (ctl != null and !halves)) continue;
            const t = try s.make(fast.SituV4, &s.situ_v4s, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_situ_v4"), .halves = halves, .name = name, .ends = ends });
            try out.append(s.a, t.kernel(gate));
        }
        for ([_]bool{ true, false }) |modulated| {
            const name = try s.label("metal moss image mi_gate_add_norm{s}{s}", .{ if (modulated) " modulated" else "", suffix });
            if (!want.is(ctl, "mi_gate_add_norm") or !want.keep(only, name) or (ctl != null and !modulated)) continue;
            const t = try s.make(fast.GateAddNorm, &s.gate_norms, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_gate_add_norm"), .modulated = modulated, .name = name, .ends = ends });
            try out.append(s.a, t.kernel(gate));
        }
        for ([_]bool{ false, true }) |add_mode| {
            const name = try s.label("metal moss image mi_lora_a{s}{s}", .{ if (add_mode) " add" else "", suffix });
            if (!want.is(ctl, "mi_lora_a") or !want.keep(only, name) or (ctl != null and add_mode)) continue;
            const t = try s.make(lora_c.LoraA, &s.lora_as, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_lora_a"), .add = add_mode, .name = name });
            try out.append(s.a, t.kernel(gate));
        }
        {
            const name = try s.label("metal moss image mi_lora_b{s}", .{suffix});
            if (want.is(ctl, "mi_lora_b") and want.keep(only, name)) {
                const t = try s.make(lora_c.LoraB, &s.lora_bs, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_lora_b"), .name = name });
                try out.append(s.a, t.kernel(gate));
            }
        }
        {
            const name = try s.label("metal moss image mi_round_f32_bf16{s}", .{suffix});
            if (want.is(ctl, "mi_round_f32_bf16") and want.keep(only, name)) {
                const t = try s.make(lora_c.RoundBf16, &s.rounds, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_round_f32_bf16"), .name = name, .ends = ends });
                try out.append(s.a, t.kernel(gate));
            }
        }
        {
            const name = try s.label("metal moss image mi_nax_gemm{s}", .{suffix});
            if (want.is(ctl, "mi_nax_gemm") and want.keep(only, name)) {
                const t = try s.make(fast.NaxGemm, &s.gemms, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_nax_gemm"), .name = name });
                try out.append(s.a, t.kernel(gate));
            }
        }
        {
            const name = try s.label("metal moss image mi_flash_attn_nax{s}", .{suffix});
            if (want.is(ctl, "mi_flash_attn_nax") and want.keep(only, name)) {
                const t = try s.make(base.Attention, &s.flash_attns, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_flash_attn_nax"), .form = 2, .fast = true, .name = name });
                try out.append(s.a, t.kernelControl(gate));
            }
        }
        {
            const name = try s.label("metal moss image mi_f32_to_bf16{s}", .{suffix});
            if (want.is(ctl, "mi_f32_to_bf16") and want.keep(only, name)) {
                const t = try s.make(serve.F32ToBf16, &s.casts, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_f32_to_bf16"), .name = name, .ends = ends });
                try out.append(s.a, t.kernel(gate));
            }
        }
        for ([_]bool{ true, false }) |preview| {
            const name = try s.label("metal moss image mi_cfg_euler{s}{s}", .{ if (preview) " cfg preview" else " unguided", suffix });
            if (!want.is(ctl, "mi_cfg_euler") or !want.keep(only, name) or (ctl != null and !preview)) continue;
            const t = try s.make(serve.CfgEuler, &s.eulers, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_cfg_euler"), .guidance = if (preview) 3.0 else 1.0, .write_preview = preview, .name = name, .ends = ends });
            try out.append(s.a, t.kernel(gate));
        }
        for ([_]bool{ true, false }) |has_prev| {
            const name = try s.label("metal moss image mi_cfg_dpmpp2m{s}{s}", .{ if (has_prev) " ab2 preview" else " first step", suffix });
            if (!want.is(ctl, "mi_cfg_dpmpp2m") or !want.keep(only, name) or (ctl != null and !has_prev)) continue;
            const t = try s.make(serve.CfgDpm2m, &s.dpms, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_cfg_dpmpp2m"), .has_prev = has_prev, .write_preview = has_prev, .name = name, .ends = ends });
            try out.append(s.a, t.kernel(gate));
        }
        for ([_]struct { op: tc.Bf16Op, fn_name: []const u8 }{
            .{ .op = .sub, .fn_name = "mi_sub_bf16_v4" },
            .{ .op = .add, .fn_name = "mi_add_bf16_v4" },
            .{ .op = .copy, .fn_name = "mi_copy_bf16_v4" },
        }) |item| {
            const name = try s.label("metal moss image {s}{s}", .{ item.fn_name, suffix });
            if (!want.is(ctl, item.fn_name) or !want.keep(only, name)) continue;
            const t = try s.make(tc.Bf16Vec, &s.vecs, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, item.fn_name), .op = item.op, .name = name, .ends = ends });
            try out.append(s.a, t.kernel(gate));
        }
        {
            const name = try s.label("metal moss image mi_rel_l1_part{s}", .{suffix});
            if (want.is(ctl, "mi_rel_l1_part") and want.keep(only, name)) {
                const t = try s.make(tc.RelL1Part, &s.l1s, .{ .a = s.a, .rig = rig, .pipe = try s.pipeline(device, lib, "mi_rel_l1_part"), .name = name });
                try out.append(s.a, t.kernel(gate));
            }
        }
    }

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        var base_lib: Lazy = .{ .a = a, .device = device, .ctl = null };
        defer base_lib.deinit();
        try s.add(device, queue, &base_lib, null, out, only);
        for (controls) |x| {
            var lib: Lazy = .{ .a = a, .device = device, .ctl = x };
            defer lib.deinit();
            try s.add(device, queue, &lib, x, out, only);
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        const a = s.a;
        inline for (.{ &s.situ_v4s, &s.gate_norms, &s.lora_as, &s.lora_bs, &s.rounds, &s.gemms, &s.flash_attns, &s.casts, &s.eulers, &s.dpms, &s.vecs, &s.l1s }) |list| {
            for (list.items) |t| {
                t.deinit();
                a.destroy(t);
            }
            list.deinit(a);
        }
        for (s.pipes.items) |p| p.deinit();
        s.pipes.deinit(a);
        for (s.names.items) |n| a.free(n);
        s.names.deinit(a);
        a.destroy(s);
    }
};
