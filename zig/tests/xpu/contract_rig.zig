//! The XPU contract's device: the card by PCI id, its images, and guarded buffers with poisoned outputs.
const std = @import("std");
const xpu = @import("xpu");
const ze = @import("ze");
const core = @import("core");
const images = @import("xpu_contract_images");

const guarded = @import("contract_guarded.zig");

pub const guard = guarded.guard;

/// The image a kernel lives in: the Qwen3.8-27B glue, TP, gate 5's controls, gates 1 to 4's, or Inkling 2's three.
pub const Image = enum { glue, tp, decode, drafter128, attn_upstream, merge_upstream, controls, gate, flashnext_fp8, flashnext35_gdnexact, flashnext35_ctrlfast, flashnext_ultra, tfq6, inkling2, inkling2_upstream, inkling2_controls, builtins, prep_rsqrt, prep_sqrt, glue2, glue2_tiny, glue2_up, c_sum, c_round, c_recip, c_tie, c_slice, c_fold, c_math, probe_glue, pp, pp_slices, pp_trunc, pp_denorm, experts, experts_upstream, experts_controls, experts_probe, experts_act_round, experts_act_trunc, experts_act_mid, experts_combine, experts_scatter, loop, loop_up, probe_loop, l_sum, l_part, l_block, l_round, l_recip, l_score, l_state, l_term, l_math, l_cr0, dsp, dsp_up, probe_dsp, ds_sum, ds_add, ds_silu, ds_gate, ds_tie, ds_merge, ds_math, vit, vit_kblock, vit_round, vit_sum, vit_score, vit_sign, vit_merge, vit_pos, vit_probe, tiny_s, tiny_g, up_tiny_s, up_tiny_g, ctl_tiny_g };

pub fn blob(i: Image) []const u8 {
    return switch (i) {
        .glue => &images.glue,
        .tp => &images.tp,
        .decode => &images.decode,
        .drafter128 => &images.drafter128,
        .attn_upstream => &images.attn_upstream,
        .merge_upstream => &images.merge_upstream,
        .controls => &images.controls,
        .gate => &images.gate_controls,
        .flashnext_fp8 => &images.flashnext_fp8,
        .flashnext35_gdnexact => &images.flashnext35_gdnexact,
        .flashnext35_ctrlfast => &images.flashnext35_ctrlfast,
        .flashnext_ultra => &images.flashnext_ultra,
        .tfq6 => &images.tfq6,
        .inkling2 => &images.inkling2,
        .inkling2_upstream => &images.inkling2_upstream,
        .inkling2_controls => &images.inkling2_controls,
        .tiny_s => &images.inkling2_attention_tiny_sliding,
        .tiny_g => &images.inkling2_attention_tiny_global,
        .up_tiny_s => &images.contract_inkling2_upstream_tiny_sliding,
        .up_tiny_g => &images.contract_inkling2_upstream_tiny_global,
        .ctl_tiny_g => &images.contract_inkling2_controls_tiny_global,
        .builtins => &images.contract_probe,
        .probe_glue => &images.contract_probe_glue,
        .prep_rsqrt => &images.contract_inkling2_prep_rsqrt,
        .prep_sqrt => &images.contract_inkling2_prep_sqrt,
        .loop => &images.inkling2_loop,
        .loop_up => &images.contract_inkling2_loop_upstream,
        .probe_loop => &images.contract_probe_loop,
        .l_sum => &images.contract_inkling2_loop_c_sum,
        .l_part => &images.contract_inkling2_loop_c_part,
        .l_block => &images.contract_inkling2_loop_c_block,
        .l_round => &images.contract_inkling2_loop_c_round,
        .l_recip => &images.contract_inkling2_loop_c_recip,
        .l_score => &images.contract_inkling2_loop_c_score,
        .l_state => &images.contract_inkling2_loop_c_state,
        .l_term => &images.contract_inkling2_loop_c_term,
        .l_math => &images.contract_inkling2_loop_c_math,
        .l_cr0 => &images.contract_inkling2_loop_c_cr0,
        .dsp => &images.inkling2_dspark,
        .dsp_up => &images.contract_inkling2_dspark_upstream,
        .probe_dsp => &images.contract_probe_dspark,
        .ds_sum => &images.contract_inkling2_dspark_c_sum,
        .ds_add => &images.contract_inkling2_dspark_c_add,
        .ds_silu => &images.contract_inkling2_dspark_c_silu,
        .ds_gate => &images.contract_inkling2_dspark_c_gate,
        .ds_tie => &images.contract_inkling2_dspark_c_tie,
        .ds_merge => &images.contract_inkling2_dspark_c_merge,
        .ds_math => &images.contract_inkling2_dspark_c_math,
        .glue2 => &images.inkling2_glue,
        .glue2_tiny => &images.inkling2_glue_tiny,
        .glue2_up => &images.contract_inkling2_glue_upstream,
        .c_sum => &images.contract_inkling2_glue_c_sum,
        .c_round => &images.contract_inkling2_glue_c_round,
        .c_recip => &images.contract_inkling2_glue_c_recip,
        .c_tie => &images.contract_inkling2_glue_c_tie,
        .c_slice => &images.contract_inkling2_glue_c_slice,
        .c_fold => &images.contract_inkling2_glue_c_fold,
        .c_math => &images.contract_inkling2_glue_c_math,
        .pp => &images.inkling2_proj_p,
        .pp_slices => &images.contract_inkling2_proj_p_slices,
        .pp_trunc => &images.contract_inkling2_proj_p_trunc,
        .pp_denorm => &images.contract_inkling2_proj_p_denorm,
        .experts => &images.experts,
        .experts_upstream => &images.experts_upstream,
        .experts_controls => &images.experts_controls,
        .experts_probe => &images.experts_probe,
        .experts_act_round => &images.experts_act_round,
        .experts_act_trunc => &images.experts_act_trunc,
        .experts_act_mid => &images.experts_act_mid,
        .experts_scatter => &images.experts_scatter,
        .experts_combine => &images.experts_combine,
        .vit => &images.inkling2_vision,
        .vit_kblock => &images.contract_inkling2_vision_c_kblock,
        .vit_round => &images.contract_inkling2_vision_c_round,
        .vit_sum => &images.contract_inkling2_vision_c_sum,
        .vit_score => &images.contract_inkling2_vision_c_score,
        .vit_sign => &images.contract_inkling2_vision_c_sign,
        .vit_merge => &images.contract_inkling2_vision_c_merge,
        .vit_pos => &images.contract_inkling2_vision_c_pos,
        .vit_probe => &images.contract_probe_vision,
    };
}

/// One card, its context and stream, and the contract images loaded native for it.
pub const Dev = struct {
    drv: xpu.Driver,
    ctx: xpu.Context,
    s: xpu.Stream,
    glue: xpu.Module,
    tp: xpu.Module,
    decode: xpu.Module,
    drafter128: xpu.Module,
    attn_upstream: xpu.Module,
    merge_upstream: xpu.Module,
    controls: ?xpu.Module, // the driver refuses the whole image when one control asks for more SLM than it has
    controls_err: ?anyerror = null,
    gate: xpu.Module,
    flashnext_fp8: xpu.Module,
    flashnext35_gdnexact: xpu.Module,
    flashnext35_ctrlfast: xpu.Module,
    flashnext_ultra: xpu.Module,
    tfq6: xpu.Module,
    inkling2: xpu.Module,
    inkling2_upstream: xpu.Module,
    inkling2_controls: xpu.Module,
    tiny: [5]xpu.Module, // Mini-tiny's attention images (sliding, global), their frozen baselines, the global control
    builtins: xpu.Module,
    probe_glue: xpu.Module,
    prep_rsqrt: xpu.Module,
    prep_sqrt: xpu.Module,
    loop: xpu.Module,
    loop_up: xpu.Module,
    probe_loop: xpu.Module,
    l_sum: xpu.Module,
    l_part: xpu.Module,
    l_block: xpu.Module,
    l_round: xpu.Module,
    l_recip: xpu.Module,
    l_score: xpu.Module,
    l_state: xpu.Module,
    l_term: xpu.Module,
    l_math: xpu.Module,
    l_cr0: xpu.Module,
    dsp: xpu.Module,
    dsp_up: xpu.Module,
    probe_dsp: xpu.Module,
    ds_sum: xpu.Module,
    ds_add: xpu.Module,
    ds_silu: xpu.Module,
    ds_gate: xpu.Module,
    ds_tie: xpu.Module,
    ds_merge: xpu.Module,
    ds_math: xpu.Module,
    glue2: xpu.Module,
    glue2_tiny: xpu.Module,
    glue2_up: xpu.Module,
    c_sum: xpu.Module,
    c_round: xpu.Module,
    c_recip: xpu.Module,
    c_tie: xpu.Module,
    c_slice: xpu.Module,
    c_fold: xpu.Module,
    c_math: xpu.Module,
    pp: xpu.Module,
    pp_slices: xpu.Module,
    pp_trunc: xpu.Module,
    pp_denorm: xpu.Module,
    experts: [9]xpu.Module, // Inkling 2 experts: image, baseline, controls, probes, faulty builds
    vit: xpu.Module,
    vit_kblock: xpu.Module,
    vit_round: xpu.Module,
    vit_sum: xpu.Module,
    vit_score: xpu.Module,
    vit_sign: xpu.Module,
    vit_merge: xpu.Module,
    vit_pos: xpu.Module,
    vit_probe: xpu.Module,

    /// Opens the card `ordinal` names, else the first Arc card, and loads every image; `self` stays where it is.
    pub fn init(self: *Dev, ordinal: ?u32) !void {
        self.drv = try xpu.Driver.open();
        self.ctx = try xpu.Context.init(&self.drv, ordinal);
        self.s = try xpu.Stream.init(&self.ctx);
        self.glue = try self.load(.glue);
        self.tp = try self.load(.tp);
        self.decode = try self.load(.decode);
        self.drafter128 = try self.load(.drafter128);
        self.attn_upstream = try self.load(.attn_upstream);
        self.merge_upstream = try self.load(.merge_upstream);
        self.controls = xpu.Module.loadNative(&self.ctx, blob(.controls)) catch |e| blk: {
            self.controls_err = e;
            break :blk null;
        };
        self.gate = try self.load(.gate);
        self.flashnext_fp8 = try self.load(.flashnext_fp8);
        self.flashnext35_gdnexact = try self.load(.flashnext35_gdnexact);
        self.flashnext35_ctrlfast = try self.load(.flashnext35_ctrlfast);
        self.flashnext_ultra = try self.load(.flashnext_ultra);
        self.tfq6 = try self.load(.tfq6);
        self.inkling2 = try self.load(.inkling2);
        self.inkling2_upstream = try self.load(.inkling2_upstream);
        self.inkling2_controls = try self.load(.inkling2_controls);
        inline for (.{ .tiny_s, .tiny_g, .up_tiny_s, .up_tiny_g, .ctl_tiny_g }, 0..) |im, i| self.tiny[i] = try self.load(im);
        self.loop = try self.load(.loop);
        self.loop_up = try self.load(.loop_up);
        self.probe_loop = try self.load(.probe_loop);
        self.l_sum = try self.load(.l_sum);
        self.l_part = try self.load(.l_part);
        self.l_block = try self.load(.l_block);
        self.l_round = try self.load(.l_round);
        self.l_recip = try self.load(.l_recip);
        self.l_score = try self.load(.l_score);
        self.l_state = try self.load(.l_state);
        self.l_term = try self.load(.l_term);
        self.l_math = try self.load(.l_math);
        self.l_cr0 = try self.load(.l_cr0);
        self.dsp = try self.load(.dsp);
        self.dsp_up = try self.load(.dsp_up);
        self.probe_dsp = try self.load(.probe_dsp);
        self.ds_sum = try self.load(.ds_sum);
        self.ds_add = try self.load(.ds_add);
        self.ds_silu = try self.load(.ds_silu);
        self.ds_gate = try self.load(.ds_gate);
        self.ds_tie = try self.load(.ds_tie);
        self.ds_merge = try self.load(.ds_merge);
        self.ds_math = try self.load(.ds_math);
        self.glue2 = try self.load(.glue2);
        self.glue2_tiny = try self.load(.glue2_tiny);
        self.glue2_up = try self.load(.glue2_up);
        self.c_sum = try self.load(.c_sum);
        self.c_round = try self.load(.c_round);
        self.c_recip = try self.load(.c_recip);
        self.c_tie = try self.load(.c_tie);
        self.c_slice = try self.load(.c_slice);
        self.c_fold = try self.load(.c_fold);
        self.c_math = try self.load(.c_math);
        inline for (.{ "pp", "pp_slices", "pp_trunc", "pp_denorm" }) |f| @field(self, f) = try self.load(@field(Image, f));
        inline for (.{ "vit", "vit_kblock", "vit_round", "vit_sum", "vit_score", "vit_sign", "vit_merge", "vit_pos", "vit_probe" }) |f| @field(self, f) = try self.load(@field(Image, f));
        self.builtins = try self.load(.builtins);
        self.probe_glue = try self.load(.probe_glue);
        self.prep_rsqrt = try self.load(.prep_rsqrt);
        self.prep_sqrt = try self.load(.prep_sqrt);
        for (&self.experts, 0..) |*m, i| m.* = try self.load(@fromBackingInt(@intCast(@backingInt(Image.experts) + i)));
    }

    /// One image onto the card; a failure names the image, so a rig that cannot start says which blob it refused.
    fn load(self: *Dev, i: Image) !xpu.Module {
        return xpu.Module.loadNative(&self.ctx, blob(i)) catch |e| {
            std.log.err("contract rig: image {s} did not load: {s}", .{ @tagName(i), @errorName(e) });
            return e;
        };
    }

    pub fn deinit(self: *Dev) void {
        self.flashnext35_ctrlfast.unload();
        self.flashnext35_gdnexact.unload();
        self.flashnext_fp8.unload();
        self.flashnext_ultra.unload();
        self.tfq6.unload();
        inline for (.{ "vit_probe", "vit_pos", "vit_merge", "vit_sign", "vit_score", "vit_sum", "vit_round", "vit_kblock", "vit" }) |f| @field(self, f).unload();
        inline for (.{ "pp_denorm", "pp_trunc", "pp_slices", "pp" }) |f| @field(self, f).unload();
        for (&self.experts) |*m| m.unload();
        self.prep_sqrt.unload();
        self.prep_rsqrt.unload();
        self.probe_glue.unload();
        self.builtins.unload();
        self.c_math.unload();
        self.c_fold.unload();
        self.c_slice.unload();
        self.c_tie.unload();
        self.c_recip.unload();
        self.c_round.unload();
        self.c_sum.unload();
        self.glue2_up.unload();
        self.glue2_tiny.unload();
        self.glue2.unload();
        self.ds_math.unload();
        self.ds_merge.unload();
        self.ds_tie.unload();
        self.ds_gate.unload();
        self.ds_silu.unload();
        self.ds_add.unload();
        self.ds_sum.unload();
        self.probe_dsp.unload();
        self.dsp_up.unload();
        self.dsp.unload();
        self.l_cr0.unload();
        self.l_math.unload();
        self.l_term.unload();
        self.l_state.unload();
        self.l_score.unload();
        self.l_recip.unload();
        self.l_round.unload();
        self.l_block.unload();
        self.l_part.unload();
        self.l_sum.unload();
        self.probe_loop.unload();
        self.loop_up.unload();
        self.loop.unload();
        for (&self.tiny) |*m| m.unload();
        self.inkling2_controls.unload();
        self.inkling2_upstream.unload();
        self.inkling2.unload();
        self.gate.unload();
        if (self.controls) |*m| m.unload();
        self.tp.unload();
        self.glue.unload();
        self.decode.unload();
        self.drafter128.unload();
        self.attn_upstream.unload();
        self.merge_upstream.unload();
        self.s.deinit();
        self.ctx.deinit();
        self.drv.close();
    }

    pub fn module(self: *Dev, i: Image) !*xpu.Module {
        return switch (i) {
            .glue => &self.glue,
            .tp => &self.tp,
            .decode => &self.decode,
            .drafter128 => &self.drafter128,
            .attn_upstream => &self.attn_upstream,
            .merge_upstream => &self.merge_upstream,
            .controls => if (self.controls) |*m| m else error.ControlsNotBuilt,
            .gate => &self.gate,
            .flashnext_fp8 => &self.flashnext_fp8,
            .flashnext35_gdnexact => &self.flashnext35_gdnexact,
            .flashnext35_ctrlfast => &self.flashnext35_ctrlfast,
            .flashnext_ultra => &self.flashnext_ultra,
            .tfq6 => &self.tfq6,
            .inkling2 => &self.inkling2,
            .inkling2_upstream => &self.inkling2_upstream,
            .inkling2_controls => &self.inkling2_controls,
            .tiny_s, .tiny_g, .up_tiny_s, .up_tiny_g, .ctl_tiny_g => &self.tiny[@backingInt(i) - @backingInt(Image.tiny_s)],
            .builtins => &self.builtins,
            .probe_glue => &self.probe_glue,
            .prep_rsqrt => &self.prep_rsqrt,
            .prep_sqrt => &self.prep_sqrt,
            .loop => &self.loop,
            .loop_up => &self.loop_up,
            .probe_loop => &self.probe_loop,
            .l_sum => &self.l_sum,
            .l_part => &self.l_part,
            .l_block => &self.l_block,
            .l_round => &self.l_round,
            .l_recip => &self.l_recip,
            .l_score => &self.l_score,
            .l_state => &self.l_state,
            .l_term => &self.l_term,
            .l_math => &self.l_math,
            .l_cr0 => &self.l_cr0,
            .dsp => &self.dsp,
            .dsp_up => &self.dsp_up,
            .probe_dsp => &self.probe_dsp,
            .ds_sum => &self.ds_sum,
            .ds_add => &self.ds_add,
            .ds_silu => &self.ds_silu,
            .ds_gate => &self.ds_gate,
            .ds_tie => &self.ds_tie,
            .ds_merge => &self.ds_merge,
            .ds_math => &self.ds_math,
            .glue2 => &self.glue2,
            .glue2_tiny => &self.glue2_tiny,
            .glue2_up => &self.glue2_up,
            .c_sum => &self.c_sum,
            .c_round => &self.c_round,
            .c_recip => &self.c_recip,
            .c_tie => &self.c_tie,
            .c_slice => &self.c_slice,
            .c_fold => &self.c_fold,
            .c_math => &self.c_math,
            .pp => &self.pp,
            .pp_slices => &self.pp_slices,
            .pp_trunc => &self.pp_trunc,
            .pp_denorm => &self.pp_denorm,
            .experts, .experts_upstream, .experts_controls, .experts_probe, .experts_act_round, .experts_act_trunc, .experts_act_mid, .experts_scatter, .experts_combine => &self.experts[@backingInt(i) - @backingInt(Image.experts)],
            .vit => &self.vit,
            .vit_kblock => &self.vit_kblock,
            .vit_round => &self.vit_round,
            .vit_sum => &self.vit_sum,
            .vit_score => &self.vit_score,
            .vit_sign => &self.vit_sign,
            .vit_merge => &self.vit_merge,
            .vit_pos => &self.vit_pos,
            .vit_probe => &self.vit_probe,
        };
    }

    /// The record of the launch `symbol` names, so the kernel is made at the work-group the audit checked.
    pub fn kernelFor(self: *Dev, i: Image, symbol: []const u8, a: std.mem.Allocator) !xpu.Kernel {
        const rec = recordOf(symbol) orelse return error.NoRecord;
        const name = try a.allocSentinel(u8, rec.launch.symbol.len, 0);
        defer a.free(name); // zeKernelCreate copies the name
        @memcpy(name, rec.launch.symbol);
        return (try self.module(i)).kernel(name, rec.launch.threads);
    }

    /// A kernel by its exact name with the work-group size the caller sets.
    pub fn kernel(self: *Dev, i: Image, symbol: [:0]const u8, threads: [3]u32) !xpu.Kernel {
        return (try self.module(i)).kernel(symbol, threads);
    }

    /// A kernel by name with no work-group set: its own properties, not a refused size, are what a caller reads.
    pub fn probe(self: *Dev, i: Image, symbol: [:0]const u8) !xpu.Kernel {
        return (try self.module(i)).kernelAt(symbol);
    }

    /// The kernel's own properties as the driver reports them.
    pub fn properties(self: *Dev, k: xpu.Kernel) !ze.KernelProperties {
        var p: ze.KernelProperties = .{};
        try self.ctx.d.check(self.ctx.d.api.zeKernelGetProperties(k.handle, &p), "zeKernelGetProperties");
        return p;
    }
};

/// The nGEN image `name` of the runner's images (zig/build/xpu_contract.zig's inkling2 prompt experts).
pub fn ngenBlob(name: []const u8) []const u8 {
    for (images.ngen_names, images.ngen_blobs) |n, b| if (std.mem.eql(u8, n, name)) return b;
    unreachable;
}

/// The launch record `symbol` names, from the XPU records the audit holds.
pub fn recordOf(symbol: []const u8) ?core.xpu_records.Record {
    for (core.xpu_records.records) |r| if (std.mem.eql(u8, r.launch.symbol, symbol)) return r;
    return null;
}

/// One call's device buffers on the contract's card.
pub const Rig = guarded.Rig(Dev);
