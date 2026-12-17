// Vulkan host dispatch for the Gated DeltaNet kernels.

const std = @import("std");
const dispatch = @import("dispatch.zig");
const memory = @import("memory.zig");
const params = @import("stage1_params");
const tensor = @import("tensor.zig");
const c = @import("vk");
const Device = @import("device.zig").Device;
const subgroup = @import("subgroup.zig");
const norm_sg_optin = @import("norm_subgroup_optin.zig");
const norm_select = @import("norm_select.zig");
const Commands = @import("commands.zig").Commands;
const Buffer = memory.Buffer;
const Error = dispatch.Error;
const View = tensor.View;

/// The fixed Qwen3.5 linear-layer geometry these primitives serve.
pub const Model = struct {
    pub const linear_layers = 18;
    pub const heads = 16;
    pub const head_dim = 128;
    pub const taps = 4;
    pub const conv_channels = 6144;
    pub const conv_state_rows = taps - 1;
    pub const linear_dim = heads * head_dim; // 2048
    pub const state_elements = heads * head_dim * head_dim; // 262144 f32
};

/// qk l2 norm epsilon term, as the Metal oracle writes it: 1e-6 / DK.
const qk_norm_eps: f32 = 1e-6 / @as(f32, Model.head_dim);

const dummy_bytes: u64 = 256;

comptime {
    if (Model.conv_channels != 2 * Model.heads * Model.head_dim + Model.heads * Model.head_dim)
        @compileError("conv channels drifted from 2*NK*DK + NV*DV");
}

pub const Shaders = struct {
    /// conv_dw1d.comp -DUSE_BF16
    conv_dw1d_bf16: []align(4) const u8,
    // gdn_conv_decode.comp -DUSE_BF16 (no APPLE_REDUCTION: the oracle arm uses flag bit 0 only)
    gdn_conv_decode_bf16: []align(4) const u8,
    /// gdn_split.comp -DUSE_BF16
    gdn_split_bf16: []align(4) const u8,
    /// gdn_split.comp -DUSE_BF16 -DSUBGROUP_FOLD; picked when the workgroup is one subgroup.
    gdn_split_bf16_sg: ?[]align(4) const u8 = null,
    // Both prefill passes share this image; a push-constant flag selects the pass.
    prefill_recur_bf16: []align(4) const u8,
    /// gated_delta_decode.comp -DUSE_BF16 (raw gates ride flags bit3|bit9)
    gated_delta_decode_bf16: []align(4) const u8,
    /// fast_norm_gated.comp -DUSE_BF16 (default build, mode 0 at runtime)
    fast_norm_gated_bf16: []align(4) const u8,
    /// The -DSUBGROUP_FOLD gated-norm variants; null keeps the shared-memory tree.
    fast_norm_gated_bf16_sg: ?[]align(4) const u8 = null,
    fast_norm_gated_f32_sg: ?[]align(4) const u8 = null,
    /// copy_general.comp -DUSE_U16
    copy_u16: []align(4) const u8,
    /// conv_dw1d.comp -DUSE_BF16 -DACT_F32: f32 activations over the bf16 taps for the wide layers
    conv_dw1d_f32: []align(4) const u8,
    /// gdn_split.comp -DACT_F32
    gdn_split_f32: []align(4) const u8,
    /// gdn_split.comp -DACT_F32 -DSUBGROUP_FOLD; picked when the workgroup is one subgroup.
    gdn_split_f32_sg: ?[]align(4) const u8 = null,
    /// gated_delta_prefill_oracle.comp -DACT_F32
    prefill_recur_f32: []align(4) const u8,
    /// fast_norm_gated.comp -DACT_F32
    fast_norm_gated_f32: []align(4) const u8,
    /// copy_general.comp -DUSE_U32: the wide prefill conv-state copies
    copy_u32: []align(4) const u8,
};

/// Push block sizes, each equal to the GLSL block glslang emits.
const conv_push_bytes: u32 = 36; // count..output_offset (9 words)
const conv_decode_push_bytes: u32 = 60; // count..flags (15 words)
const full_push_bytes: u32 = params.push_bytes; // 120
// gated_delta_prefill_oracle.comp appends `chunk` and `chunks` after the standard Params: 32 words.
const prefill_push_bytes: u32 = 128;
const decode_raw_gates: u32 = 8;
const decode_f32_alog: u32 = 512;
// Prefill push flags (gated_delta_prefill_oracle.comp): bit2 g is f32, and the output pass adds bit3.
const scan_flags: u32 = 4;
const out_flags: u32 = 4 | 8;
// Decode SiLU/norm flags stay off; the split owns Metal's single SiLU.
const conv_decode_flags: u32 = 0;

// Params plus the prefill scan's trailing chunk fields, matching the shader's push block field for field.
const PrefillPush = extern struct {
    base: params.Params = .{},
    chunk: u32 = 0,
    chunks: u32 = 0,
};

comptime {
    if (@sizeOf(PrefillPush) != prefill_push_bytes) @compileError("prefill push block drifted");
    if (@offsetOf(PrefillPush, "chunk") != params.push_bytes) @compileError("prefill chunk field misaligned");
}
const norm_push_bytes: u32 = @offsetOf(params.Params, "beta") + 4; // 68

fn groups(count: u64, local: u32, max_x: u32) Error![3]u32 {
    const n = std.math.cast(u32, (count + local - 1) / local) orelse return error.TooLarge;
    return .{ @min(n, max_x), 1, 1 };
}

fn wantKind(kind: tensor.Kind, views: []const View) Error!void {
    for (views) |v| if (v.kind != kind) return error.Invalid;
}

fn wantBf16(views: []const View) Error!void {
    try wantKind(.bf16, views);
}

fn wantF32(views: []const View) Error!void {
    for (views) |v| if (v.kind != .f32) return error.Invalid;
}

// Standalone and composite split outputs are bf16 soa/beta and f32 g (narrow) or f32 soa/beta/g (wide).
pub fn wantSplitOutputs(out_soa: View, g_out: View, beta_out: View) Error!void {
    if (out_soa.kind != .bf16 and out_soa.kind != .f32) return error.Invalid;
    if (beta_out.kind != out_soa.kind) return error.Invalid;
    try wantF32(&.{g_out});
}

/// The split's activation kinds: conv_out and out_soa share bf16 (narrow) or f32 (wide layers); pure and host-tested.
pub const SplitVariant = enum { bf16, f32 };

pub fn splitVariant(conv_out: View, out_soa: View) Error!SplitVariant {
    if (conv_out.kind != out_soa.kind) return error.Invalid;
    if (conv_out.kind != .bf16 and conv_out.kind != .f32) return error.Invalid;
    return if (conv_out.kind == .f32) .f32 else .bf16;
}

/// The gated norm's kinds: bf16 everywhere, or f32 y/z/out over a bf16 weight; pure and host-tested.
pub const GatedNormVariant = enum { bf16, f32 };

pub fn gatedNormVariant(out: View, y: View, z: View, weight: View) Error!GatedNormVariant {
    if (weight.kind != .bf16) return error.Invalid;
    if (out.kind != y.kind or y.kind != z.kind) return error.Invalid;
    if (out.kind != .bf16 and out.kind != .f32) return error.Invalid;
    return if (out.kind == .f32) .f32 else .bf16;
}

// Reject cross-dispatch read/write overlap; bind checks same-dispatch overlap.
fn refuseOverlap(writes: []const View, reads: []const View) Error!void {
    for (writes) |w| for (reads) |r| {
        if (w.overlaps(r)) return error.Aliased;
    };
}

/// The -DSUBGROUP_FOLD variant's opt-in and capability policy (see gdn_split_fold.zig).
pub const fold = @import("gdn_split_fold.zig");

pub const Gdn = struct {
    dev: *const Device,
    copy_u16: dispatch.Pipeline,
    conv_bf16: dispatch.Pipeline,
    conv_decode_bf16: dispatch.Pipeline,
    split_bf16: dispatch.Pipeline,
    prefill_bf16: dispatch.Pipeline,
    decode_bf16: dispatch.Pipeline,
    norm_bf16: dispatch.Pipeline,
    split_f32: dispatch.Pipeline,
    prefill_f32: dispatch.Pipeline,
    norm_f32: dispatch.Pipeline,
    conv_f32: dispatch.Pipeline,
    copy_u32: dispatch.Pipeline,
    /// Stand-in for declared bindings a dispatch never touches.
    dummy: Buffer,

    pub fn init(dev: *const Device, shaders: Shaders) Error!Gdn {
        if (!dev.features.storage16 or !dev.features.int16) return error.MissingFeature;
        // Row sums need relative shuffles and four row lanes in a subgroup divisible by four.
        if (dev.v11.subgroupSupportedStages & c.VK_SHADER_STAGE_COMPUTE_BIT == 0) return error.MissingFeature;
        const subgroup_ops = dev.v11.subgroupSupportedOperations;
        const subgroup_want = c.VK_SUBGROUP_FEATURE_BASIC_BIT |
            c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT | c.VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
        if (subgroup_ops & subgroup_want != subgroup_want) return error.MissingFeature;
        if (dev.v11.subgroupSize == 0 or dev.v11.subgroupSize % 4 != 0) return error.MissingFeature;
        // The decode kernel's octet shuffles need a guaranteed 32-lane span.
        if (!subgroup.lanes32(dev.features, dev.v11, dev.v13, .{ 256, 1, 1 })) return error.MissingFeature;
        // A malformed TF_VULKAN_NORM_SUBGROUP is logged by name and refused before any device allocation.
        const sg_opt = norm_sg_optin.fromProcess() catch return error.Invalid;
        var g: Gdn = .{
            .dev = dev,
            .copy_u16 = undefined,
            .conv_bf16 = undefined,
            .conv_decode_bf16 = undefined,
            .split_bf16 = undefined,
            .prefill_bf16 = undefined,
            .decode_bf16 = undefined,
            .norm_bf16 = undefined,
            .split_f32 = undefined,
            .prefill_f32 = undefined,
            .norm_f32 = undefined,
            .conv_f32 = undefined,
            .copy_u32 = undefined,
            .dummy = try Buffer.init(dev, .device, 2 * dummy_bytes),
        };
        errdefer g.dummy.deinit();
        g.copy_u16 = try dispatch.Pipeline.init(dev, shaders.copy_u16, .{ .bindings = 4, .push_bytes = full_push_bytes, .writes = 1 << 2 });
        errdefer g.copy_u16.deinit();
        g.conv_bf16 = try dispatch.Pipeline.init(dev, shaders.conv_dw1d_bf16, .{ .bindings = 3, .push_bytes = conv_push_bytes, .writes = 1 << 2 });
        errdefer g.conv_bf16.deinit();
        g.conv_decode_bf16 = try dispatch.Pipeline.init(dev, shaders.gdn_conv_decode_bf16, .{ .bindings = 5, .push_bytes = conv_decode_push_bytes, .writes = (1 << 3) | (1 << 4) });
        errdefer g.conv_decode_bf16.deinit();
        // The fold image pairs the same lanes as the tree only when the 32-lane workgroup is one subgroup.
        const fold_split = fold.splitFolds(dev.features, dev.v11, dev.v13);
        g.split_bf16 = try dispatch.Pipeline.init(dev, if (fold_split) shaders.gdn_split_bf16_sg orelse shaders.gdn_split_bf16 else shaders.gdn_split_bf16, .{ .bindings = 8, .push_bytes = full_push_bytes, .writes = 0b1110_0000 });
        errdefer g.split_bf16.deinit();
        // 10 bindings each: refused with TooManyBindings while dispatch.max_bindings is 8. See the module doc block.
        g.prefill_bf16 = try dispatch.Pipeline.init(dev, shaders.prefill_recur_bf16, .{ .bindings = 10, .push_bytes = prefill_push_bytes, .writes = (1 << 6) | (1 << 7) | (1 << 9) });
        errdefer g.prefill_bf16.deinit();
        g.decode_bf16 = try dispatch.Pipeline.init(dev, shaders.gated_delta_decode_bf16, .{ .bindings = 10, .push_bytes = full_push_bytes, .writes = (1 << 6) | (1 << 7) });
        errdefer g.decode_bf16.deinit();
        const sg = sg_opt and subgroup.shuffle32(dev.features, dev.v11, dev.v13);
        g.norm_bf16 = try dispatch.Pipeline.init(dev, norm_select.pick(shaders, "fast_norm_gated_bf16", sg), .{ .bindings = 4, .push_bytes = norm_push_bytes, .writes = 1 << 3 });
        errdefer g.norm_bf16.deinit();
        g.split_f32 = try dispatch.Pipeline.init(dev, if (fold_split) shaders.gdn_split_f32_sg orelse shaders.gdn_split_f32 else shaders.gdn_split_f32, .{ .bindings = 8, .push_bytes = full_push_bytes, .writes = 0b1110_0000 });
        errdefer g.split_f32.deinit();
        g.prefill_f32 = try dispatch.Pipeline.init(dev, shaders.prefill_recur_f32, .{ .bindings = 10, .push_bytes = prefill_push_bytes, .writes = (1 << 6) | (1 << 7) | (1 << 9) });
        errdefer g.prefill_f32.deinit();
        g.norm_f32 = try dispatch.Pipeline.init(dev, norm_select.pick(shaders, "fast_norm_gated_f32", sg), .{ .bindings = 4, .push_bytes = norm_push_bytes, .writes = 1 << 3 });
        errdefer g.norm_f32.deinit();
        g.conv_f32 = try dispatch.Pipeline.init(dev, shaders.conv_dw1d_f32, .{ .bindings = 3, .push_bytes = conv_push_bytes, .writes = 1 << 2 });
        errdefer g.conv_f32.deinit();
        g.copy_u32 = try dispatch.Pipeline.init(dev, shaders.copy_u32, .{ .bindings = 4, .push_bytes = full_push_bytes, .writes = 1 << 2 });
        return g;
    }

    pub fn deinit(m: *Gdn) void {
        m.copy_u16.deinit();
        m.conv_bf16.deinit();
        m.conv_decode_bf16.deinit();
        m.split_bf16.deinit();
        m.prefill_bf16.deinit();
        m.decode_bf16.deinit();
        m.norm_bf16.deinit();
        m.split_f32.deinit();
        m.prefill_f32.deinit();
        m.norm_f32.deinit();
        m.conv_f32.deinit();
        m.copy_u32.deinit();
        m.dummy.deinit();
    }

    fn dummyView(m: *const Gdn, kind: tensor.Kind) Error!View {
        return View.init(&m.dummy, kind, 0, dummy_bytes / kind.size());
    }

    fn snapshotDummyView(m: *const Gdn) Error!View {
        // Binding 9 is declared writable even when the single-chunk shader never touches it.
        return View.init(&m.dummy, .f32, dummy_bytes, dummy_bytes / tensor.Kind.f32.size());
    }

    fn bindPrefill(pipe: *dispatch.Pipeline, bindings: []const dispatch.Binding) Error!void {
        pipe.bind(bindings) catch |e| {
            if (e == error.Aliased) {
                const names = [_][]const u8{ "q", "k", "v", "g_bf16_dummy", "beta", "h0", "y", "hf", "g_f32", "snapshot" };
                for (bindings, 0..) |w, i| if (pipe.layout.writes >> @intCast(i) & 1 != 0) {
                    for (bindings, 0..) |r, j| {
                        if (i != j and w.buffer.handle == r.buffer.handle and w.offset < r.offset + r.len and r.offset < w.offset + w.len)
                            std.debug.print("GDN prefill alias: {s} binding={d} buffer={any} bytes=[{d},{d}) overlaps {s} binding={d} buffer={any} bytes=[{d},{d})\n", .{
                                names[i], i, w.buffer.handle, w.offset, w.offset + w.len, names[j], j, r.buffer.handle, r.offset, r.offset + r.len,
                            });
                    }
                };
            }
            return e;
        };
    }

    // Same-shape 1-D copy; narrow rides raw u16 words, wide f32 rides raw u32 words.
    fn copyAny(m: *Gdn, cmds: *Commands, wide: bool, out: View, src: View, timeout_ns: u64) Error!void {
        const d = try m.dummyView(.u32);
        const pipe = if (wide) &m.copy_u32 else &m.copy_u16;
        try pipe.bind(&.{ src.bind(), d.bind(), out.bind(), d.bind() });
        const count = try src.elemCount32();
        var p: params.Params = .{
            .count = count,
            .dims = 1,
            .shape = .{ count, 0, 0, 0 },
            .in_strides = .{ 1, 0, 0, 0 },
            .out_strides = .{ 1, 0, 0, 0 },
        };
        try pipe.run(cmds, std.mem.asBytes(&p), try groups(count, pipe.local[0], m.dev.properties.limits.maxComputeWorkGroupCount[0]), timeout_ns);
    }

    // Split applies SiLU and Q/K L2 norm; V passes through as SoA, gates are f32 g and beta in the layer's kind.
    pub fn split(m: *Gdn, cmds: *Commands, out_soa: View, g_out: View, beta_out: View, conv_out: View, a: View, b: View, a_log: View, dt: View, tokens: u64, timeout_ns: u64) Error!void {
        const variant = try splitVariant(conv_out, out_soa);
        try wantKind(conv_out.kind, &.{ a, b, beta_out });
        try wantBf16(&.{dt});
        try wantF32(&.{ a_log, g_out });
        const plan = try splitPlan(conv_out.elements, out_soa.elements, g_out.elements, beta_out.elements, a.elements, b.elements, a_log.elements, dt.elements, tokens);
        try refuseOverlap(&.{ out_soa, g_out, beta_out }, &.{ conv_out, a, b, a_log, dt });
        const pipe = if (variant == .f32) &m.split_f32 else &m.split_bf16;
        try pipe.bind(&.{
            conv_out.bind(), a.bind(),     b.bind(),        a_log.bind(), dt.bind(),
            out_soa.bind(),  g_out.bind(), beta_out.bind(),
        });
        var p: params.Params = .{
            .count = plan.tokens,
            .lhs_size = plan.conv_channels,
            .rhs_size = plan.tokens,
            .output_size = 3 * Model.heads,
        };
        const most = m.dev.properties.limits.maxComputeWorkGroupCount;
        if (plan.tokens > most[0] or 3 * Model.heads > most[1]) return error.BadGroupCount;
        try pipe.run(cmds, std.mem.asBytes(&p), .{ plan.tokens, 3 * Model.heads, 1 }, timeout_ns);
    }

    // Depthwise conv over the stored conv state and the new tokens, then the SoA split to q/k/v, g and beta.
    pub fn convPrefill(m: *Gdn, cmds: *Commands, out_soa: View, g_out: View, beta_out: View, conv_out: View, conv_input: View, conv_state_in: View, qkv: View, weight: View, a: View, b: View, a_log: View, dt: View, conv_state_out: View, tokens: u64, timeout_ns: u64) Error!void {
        const variant = try splitVariant(conv_out, out_soa);
        const wide = variant == .f32;
        try wantKind(conv_out.kind, &.{ conv_input, conv_state_in, qkv, conv_state_out, beta_out, a, b });
        try wantBf16(&.{ weight, dt });
        try wantF32(&.{ a_log, g_out });
        const plan = try convPrefillPlan(conv_input.elements, conv_state_in.elements, qkv.elements, weight.elements, conv_state_out.elements, tokens);
        try refuseOverlap(&.{ conv_input, conv_state_out }, &.{ conv_state_in, qkv, weight });
        try refuseOverlap(&.{ out_soa, g_out, beta_out, conv_out }, &.{ conv_input, a, b, a_log, dt });
        // rows 0..2 of the conv input are the stored conv state
        try m.copyAny(cmds, wide, try conv_input.slice(0, plan.state_elements), conv_state_in, timeout_ns);
        // rows 3.. are the projection output
        try m.copyAny(cmds, wide, try conv_input.slice(plan.state_elements, plan.tokens_elements), qkv, timeout_ns);
        const conv_pipe = if (wide) &m.conv_f32 else &m.conv_bf16;
        try conv_pipe.bind(&.{ conv_input.bind(), weight.bind(), conv_out.bind() });
        var p: params.Params = .{
            .count = plan.count,
            .operation = Model.taps,
            .lhs_size = plan.l_in,
            .rhs_size = plan.tokens,
            .reduce_size = Model.conv_channels,
            .output_size = 1,
        };
        try conv_pipe.run(cmds, std.mem.asBytes(&p)[0..conv_push_bytes], try groups(plan.count, conv_pipe.local[0], m.dev.properties.limits.maxComputeWorkGroupCount[0]), timeout_ns);
        try m.split(cmds, out_soa, g_out, beta_out, conv_out, a, b, a_log, dt, tokens, timeout_ns);
        // the next conv state: conv input rows tokens..tokens+3
        try m.copyAny(cmds, wide, conv_state_out, try conv_input.slice(plan.tokens_elements, plan.state_elements), timeout_ns);
    }

    // Decode fuses state+x, 4-tap conv and shifted state; raw bf16 output lets split apply the sole SiLU.
    pub fn convDecodeStep(m: *Gdn, cmds: *Commands, out_soa: View, g_out: View, beta_out: View, activated: View, conv_state_in: View, x: View, weight: View, a: View, b: View, a_log: View, dt: View, conv_state_out: View, timeout_ns: u64) Error!void {
        try wantBf16(&.{ activated, conv_state_in, x, weight, a, b, dt, conv_state_out });
        try wantSplitOutputs(out_soa, g_out, beta_out);
        try wantF32(&.{a_log});
        const plan = try convDecodePlan(conv_state_in.elements, x.elements, weight.elements, activated.elements, conv_state_out.elements, out_soa.elements, g_out.elements, beta_out.elements, a.elements, b.elements, a_log.elements, dt.elements);
        try refuseOverlap(&.{ activated, conv_state_out }, &.{ conv_state_in, x, weight });
        try refuseOverlap(&.{ out_soa, g_out, beta_out }, &.{ activated, a, b, a_log, dt });
        try m.conv_decode_bf16.bind(&.{ conv_state_in.bind(), x.bind(), weight.bind(), activated.bind(), conv_state_out.bind() });
        var p: params.Params = .{
            .count = plan.count,
            .operation = Model.taps,
            .lhs_size = Model.conv_state_rows,
            .reduce_size = plan.conv_channels,
            .flags = conv_decode_flags,
        };
        try m.conv_decode_bf16.run(cmds, std.mem.asBytes(&p)[0..conv_decode_push_bytes], try groups(plan.count, m.conv_decode_bf16.local[0], m.dev.properties.limits.maxComputeWorkGroupCount[0]), timeout_ns);
        try m.split(cmds, out_soa, g_out, beta_out, activated, a, b, a_log, dt, 1, timeout_ns);
    }

    // Delta-net prefill recurrence: h0 in, hf out, y written; snap is an optional f32 side output.
    pub fn prefillRecur(m: *Gdn, cmds: *Commands, soa: View, g: View, beta: View, h0: View, y: View, hf: View, snap: ?View, tokens: u64, chunk: u64, timeout_ns: u64) Error!void {
        if (beta.kind != soa.kind) return error.Invalid;
        try wantF32(&.{ g, h0, hf });
        if (snap) |s| try wantF32(&.{s});
        // the scan's activations: soa and y share bf16 (narrow) or f32 (wide layers)
        if (soa.kind != y.kind or (soa.kind != .bf16 and soa.kind != .f32)) return error.Invalid;
        const pipe = if (soa.kind == .f32) &m.prefill_f32 else &m.prefill_bf16;
        const plan = try prefillPlan(soa.elements, g.elements, beta.elements, h0.elements, y.elements, hf.elements, if (snap) |s| s.elements else 0, tokens, chunk);
        const q = try soa.slice(0, plan.section_elements);
        const k = try soa.slice(plan.section_elements, plan.section_elements);
        const v = try soa.slice(2 * plan.section_elements, plan.section_elements);
        try refuseOverlap(&.{ y, hf }, &.{ soa, g, beta, h0 });
        if (snap) |s| try refuseOverlap(&.{s}, &.{ h0, hf, y });
        if (plan.chunks > 1) {
            const snap_v = snap orelse return error.Invalid;
            const db = try m.dummyView(.bf16);
            try bindPrefill(pipe, &.{
                q.bind(),  k.bind(), v.bind(),  db.bind(), beta.bind(),
                h0.bind(), y.bind(), hf.bind(), g.bind(),  snap_v.bind(),
            });
            try m.runPrefillPass(pipe, cmds, scan_flags, plan, timeout_ns);
        }
        const snap_binding = snap orelse try m.snapshotDummyView();
        const db = try m.dummyView(.bf16);
        try bindPrefill(pipe, &.{
            q.bind(),  k.bind(), v.bind(),  db.bind(), beta.bind(),
            h0.bind(), y.bind(), hf.bind(), g.bind(),  snap_binding.bind(),
        });
        try m.runPrefillPass(pipe, cmds, out_flags, plan, timeout_ns);
    }

    fn runPrefillPass(m: *Gdn, pipe: *dispatch.Pipeline, cmds: *Commands, flags: u32, plan: PrefillPlan, timeout_ns: u64) Error!void {
        const base: params.Params = .{
            .dims = plan.tokens,
            .matrix_m = Model.head_dim, // Dk
            .matrix_n = Model.head_dim, // Dv
            .matrix_k = Model.heads, // Hv
            .flags = flags,
            .shape = .{ 0, 0, 0, 0 }, // views bind at their base
        };
        const p: PrefillPush = .{ .base = base, .chunk = plan.chunk, .chunks = plan.chunks };
        const grid_x = Model.heads * 4; // LANES == 4 row blocks per head
        const most = m.dev.properties.limits.maxComputeWorkGroupCount;
        if (grid_x > most[0] or plan.chunks > most[1]) return error.BadGroupCount;
        try pipe.run(cmds, std.mem.asBytes(&p), .{ grid_x, plan.chunks, 1 }, timeout_ns);
    }

    // Decode T=1 computes Metal-rounded raw gates and f32 A_log; state writes out of place.
    pub fn decodeRecur(m: *Gdn, cmds: *Commands, soa: View, a: View, b: View, a_log_u16: View, dt: View, state_in: View, state_out: View, y: View, timeout_ns: u64) Error!void {
        try wantBf16(&.{ soa, a, b, dt, y });
        try wantF32(&.{ state_in, state_out });
        if (a_log_u16.kind != .u16) return error.Invalid;
        _ = try decodePlan(soa.elements, a.elements, b.elements, a_log_u16.elements, dt.elements, state_in.elements, state_out.elements, y.elements);
        const q = try soa.slice(0, Model.linear_dim);
        const k = try soa.slice(Model.linear_dim, Model.linear_dim);
        const v = try soa.slice(2 * Model.linear_dim, Model.linear_dim);
        try refuseOverlap(&.{ state_out, y }, &.{ soa, a, b, a_log_u16, dt, state_in });
        try m.decode_bf16.bind(&.{
            q.bind(),        k.bind(), v.bind(),         a.bind(),         b.bind(),
            state_in.bind(), y.bind(), state_out.bind(), a_log_u16.bind(), dt.bind(),
        });
        var p: params.Params = .{
            .matrix_m = Model.head_dim,
            .matrix_n = Model.head_dim,
            .matrix_k = Model.heads,
            .flags = decode_raw_gates | decode_f32_alog,
            .shape = .{ 0, 0, 0, 0 },
            .in_strides = .{ 0, 0, Model.heads, 0 }, // [2] = Hv for head % Hv
        };
        const most = m.dev.properties.limits.maxComputeWorkGroupCount;
        if (Model.heads > most[0] or (Model.head_dim / 32) > most[1]) return error.BadGroupCount;
        try m.decode_bf16.run(cmds, std.mem.asBytes(&p), .{ Model.heads, Model.head_dim / 32, 1 }, timeout_ns);
    }

    // Gated RMSNorm of y with weight, gated by z.
    pub fn gatedNorm(m: *Gdn, cmds: *Commands, out: View, y: View, z: View, weight: View, rows: u64, eps: f32, timeout_ns: u64) Error!void {
        const variant = try gatedNormVariant(out, y, z, weight);
        const plan = try gatedNormPlan(out.elements, y.elements, z.elements, weight.elements, rows, eps);
        try refuseOverlap(&.{out}, &.{ y, z, weight });
        const pipe = if (variant == .f32) &m.norm_f32 else &m.norm_bf16;
        try pipe.bind(&.{ y.bind(), weight.bind(), z.bind(), out.bind() });
        var p: params.Params = .{
            .operation = 0, // gated mode
            .lhs_size = Model.head_dim, // per-column weight within the head (!= 1)
            .reduce_size = Model.head_dim, // the 128-wide per-head row
            .output_size = plan.rows, // tokens * 16 head-rows
        };
        p.alpha = eps;
        const g = try groups(plan.rows, 1, m.dev.properties.limits.maxComputeWorkGroupCount[0]);
        try pipe.run(cmds, std.mem.asBytes(&p)[0..norm_push_bytes], g, timeout_ns);
    }
};

/// The GDN geometry plans live in gdn_plan.zig; every plan name stays reachable from here.
const plans = @import("gdn_plan.zig");
pub const SplitPlan = plans.SplitPlan;
pub const splitPlan = plans.splitPlan;
pub const ConvPrefillPlan = plans.ConvPrefillPlan;
pub const convPrefillPlan = plans.convPrefillPlan;
pub const ConvDecodePlan = plans.ConvDecodePlan;
pub const convDecodePlan = plans.convDecodePlan;
pub const PrefillPlan = plans.PrefillPlan;
pub const prefillPlan = plans.prefillPlan;
pub const DecodePlan = plans.DecodePlan;
pub const decodePlan = plans.decodePlan;
pub const GatedNormPlan = plans.GatedNormPlan;
pub const gatedNormPlan = plans.gatedNormPlan;

// Independent f64 reference for split/decode gates; host assertions only, never a tensor fallback.
pub const GateF64 = struct { g: f64, beta: f64 };

pub fn gateReferenceF64(a: f64, b: f64, a_log: f64, dt: f64) GateF64 {
    const s = a + dt;
    const sp = @max(s, 0.0) + std.math.log1p(std.math.exp(-@abs(s)));
    return .{
        .g = @exp(-@exp(a_log) * sp),
        .beta = 1.0 / (1.0 + @exp(-b)),
    };
}

const testing = std.testing;

test "splitVariant and gatedNormVariant accept only the narrow and wide combinations" {
    const dev: *const Device = @ptrFromInt(0x5000);
    const words: usize = 4096;
    const buf = Buffer{ .dev = dev, .handle = @ptrFromInt(0x10), .memory = @ptrFromInt(0x20), .len = words * 4, .kind = .device, .mapped = null, .coherent = false };
    const bf = try View.init(&buf, .bf16, 0, words / 2);
    const f3 = try View.init(&buf, .f32, 0, words / 4);
    try testing.expectEqual(SplitVariant.bf16, try splitVariant(bf, bf));
    try testing.expectEqual(SplitVariant.f32, try splitVariant(f3, f3));
    try testing.expectError(error.Invalid, splitVariant(bf, f3)); // mixed activation kinds
    try testing.expectError(error.Invalid, splitVariant(try View.init(&buf, .u16, 0, words / 2), bf));
    const gain = try View.init(&buf, .bf16, 256, 8);
    try testing.expectEqual(GatedNormVariant.bf16, try gatedNormVariant(bf, bf, bf, gain));
    try testing.expectEqual(GatedNormVariant.f32, try gatedNormVariant(f3, f3, f3, gain));
    try testing.expectError(error.Invalid, gatedNormVariant(f3, f3, f3, f3)); // a f32 weight is never accepted
    try testing.expectError(error.Invalid, gatedNormVariant(bf, f3, bf, gain));
    try testing.expectError(error.Invalid, gatedNormVariant(bf, bf, bf, try View.init(&buf, .u16, 512, 8)));
}

test "wantSplitOutputs requires bf16 soa/beta and f32 g on real View kinds" {
    // Fake buffers test view kinds/extents only, as in commands.zig; no device is needed.
    const dev: *const Device = @ptrFromInt(0x5000);
    const words: usize = 4096;
    const buf = Buffer{ .dev = dev, .handle = @ptrFromInt(0x10), .memory = @ptrFromInt(0x20), .len = words * 4, .kind = .device, .mapped = null, .coherent = false };
    const soa = try View.init(&buf, .bf16, 0, words / 2);
    const g = try View.init(&buf, .f32, 0, words / 4);
    const beta = try View.init(&buf, .bf16, 256, words / 2 - 128);
    try wantSplitOutputs(soa, g, beta);
    // a bf16 g_out — the regression this guards — must refuse
    const g_bf16 = try View.init(&buf, .bf16, 0, words / 2);
    try testing.expectError(error.Invalid, wantSplitOutputs(soa, g_bf16, beta));
    // so does an f32 beta or a u16 soa (u16 has the same extent as bf16, so the refusal is genuinely the kind check)
    const beta_f32 = try View.init(&buf, .f32, 0, words / 4);
    try testing.expectError(error.Invalid, wantSplitOutputs(soa, g, beta_f32));
    const soa_u16 = try View.init(&buf, .u16, 0, words / 2);
    try testing.expectError(error.Invalid, wantSplitOutputs(soa_u16, g, beta));
    // the wide layers: f32 soa takes an f32 beta (the shader stores floats) and refuses a bf16 one
    const soa_f32 = try View.init(&buf, .f32, 0, words / 4);
    try wantSplitOutputs(soa_f32, g, beta_f32);
    try testing.expectError(error.Invalid, wantSplitOutputs(soa_f32, g, beta));
}

test "gateReferenceF64 behaves like exp(-exp(A_log) softplus) and a sigmoid" {
    const g0 = gateReferenceF64(0, 0, 0, 0);
    try testing.expectApproxEqAbs(@as(f64, @exp(-@exp(0.0) * std.math.log1p(@as(f64, 1.0)))), g0.g, 1e-12);
    try testing.expectApproxEqAbs(@as(f64, 0.5), g0.beta, 1e-12);
    // larger a (larger softplus) decays g; larger a_log decays it harder
    const up = gateReferenceF64(2, 0, 0, 0);
    try testing.expect(g0.g > up.g and up.g > 0 and up.g < 1);
    const loud = gateReferenceF64(2, 0, 2, 0);
    try testing.expect(loud.g < up.g);
    try testing.expect(gateReferenceF64(0, 4, 0, 0).beta > g0.beta);
    try testing.expect(gateReferenceF64(-40, 0, 0, 0).g > 0.999); // softplus saturates to 0
}

test "the fixed model constants agree with the Metal kernel constexprs" {
    try testing.expectEqual(@as(usize, 16), Model.heads);
    try testing.expectEqual(@as(usize, 128), Model.head_dim);
    try testing.expectEqual(@as(usize, 6144), Model.conv_channels);
    try testing.expectEqual(@as(usize, 4), Model.taps);
    try testing.expectEqual(@as(usize, 18), Model.linear_layers);
    try testing.expectEqual(@as(usize, 262144), Model.state_elements);
}

test "single-chunk prefill read and written snapshot dummies are disjoint" {
    var m: Gdn = undefined;
    m.dummy = .{ .dev = undefined, .handle = null, .memory = null, .len = 2 * dummy_bytes, .kind = .device, .mapped = null, .coherent = false };
    const read = try m.dummyView(.bf16);
    const snapshot = try m.snapshotDummyView();
    try testing.expect(read.buffer == snapshot.buffer);
    try testing.expect(!read.overlaps(snapshot));
    try testing.expectEqual(@as(u64, 0), read.byte_offset);
    try testing.expectEqual(dummy_bytes, snapshot.byte_offset);
    try testing.expectEqual(dummy_bytes, read.byteLen());
    try testing.expectEqual(dummy_bytes, snapshot.byteLen());
}

test "gdn push flags match the masks the embedded shaders actually test" {
    const src = @import("vulkan_comp_sources");
    // Decode uses bit3 for raw gates and bit9 for f32 A_log; 0x300 missed the shader's &8u test.
    try testing.expectEqual(@as(u32, 8), decode_raw_gates);
    try testing.expectEqual(@as(u32, 512), decode_f32_alog);
    try testing.expect(std.mem.indexOf(u8, src.gated_delta_decode, "(params.flags & 8u)") != null);
    try testing.expect(std.mem.indexOf(u8, src.gated_delta_decode, "(params.flags & 512u)") != null);
    // Prefill: scan pass keeps g f32 (bit2); the output pass adds bit3.
    try testing.expectEqual(@as(u32, 4), scan_flags);
    try testing.expectEqual(@as(u32, 4 | 8), out_flags);
    try testing.expect(std.mem.indexOf(u8, src.gated_delta_prefill_oracle, "(params.flags & 4u)") != null);
    try testing.expect(std.mem.indexOf(u8, src.gated_delta_prefill_oracle, "(params.flags & 8u)") != null);
    // Conv decode SiLU/norm masks exist but stay off; split owns the sole SiLU.
    try testing.expectEqual(@as(u32, 0), conv_decode_flags);
    try testing.expect(std.mem.indexOf(u8, src.gdn_conv_decode, "(params.flags & 1u)") != null);
    try testing.expect(std.mem.indexOf(u8, src.gdn_conv_decode, "(params.flags & 2u)") != null);
}

test "gdn_split stores each gate from the value-head workgroup only" {
    const src = @import("vulkan_comp_sources");
    // One dispatch spans q, k and v head classes over the same hv slots; q and k workgroups must not repeat the store.
    try testing.expect(std.mem.indexOf(u8, src.gdn_split, "if (lane == 0u && !isq && !isk)") != null);
}
