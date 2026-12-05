//! Metal attention pipeline bundle and loader for Inkling 2 Mini.
const std = @import("std");
const mtl = @import("metal");
const src = @import("inkling2_exl3_metal");
pub const planning = @import("attention_plan.zig");
const attn_nax = @import("prefill_attn_nax.zig");
const gqa3_v2_mod = @import("attention_gqa3_v2.zig");
const gqa3_v2d_mod = @import("attention_gqa3_v2_direct.zig");
const attention_tree = @import("attention_tree.zig");
const Profile = @import("profile.zig").Profile;

pub const Kernels = struct {
    scalar_lib: mtl.Library,
    prompt_lib: mtl.Library,
    prep: mtl.Pipeline,
    prep_slots: mtl.Pipeline,
    rel_table: mtl.Pipeline,
    decode: mtl.Pipeline,
    decode_slots: mtl.Pipeline,
    merge: mtl.Pipeline,
    prompt: mtl.Pipeline,
    prompt_sliding: mtl.Pipeline,
    units: bool,
    prefill_m5u: bool = false,
    prefill_w4: bool = false,
    prompt_m5u_lib: ?mtl.Library = null,
    prompt_m5u: ?mtl.Pipeline = null,
    prompt_m5u_single: ?mtl.Pipeline = null,
    prompt_sliding_m5u: ?mtl.Pipeline = null,
    prompt_w4_lib: ?mtl.Library = null,
    prompt_w4_sub: ?mtl.Pipeline = null,
    prep_fuse_lib: ?mtl.Library = null,
    rel_table_from_raw: ?mtl.Pipeline = null,
    rel_table_from_raw_v4r3: ?mtl.Pipeline = null,
    static_kv_conv_prep: ?mtl.Pipeline = null,
    attn_gqa3: bool = false,
    gqa3_lib: ?mtl.Library = null,
    prep_batched: ?mtl.Pipeline = null,
    decode_gqa: ?mtl.Pipeline = null,
    decode_gqa_batched: ?mtl.Pipeline = null,
    prompt_nax: ?attn_nax.Pipelines = null,
    gqa3_v2: ?gqa3_v2_mod.Pipelines = null,
    gqa3_v2d: ?gqa3_v2d_mod.Pipelines = null,
    tree: attention_tree.Pipelines,

    pub fn init(a: std.mem.Allocator, device: mtl.Device) !Kernels {
        return initWith(a, device, Profile.bare());
    }

    pub fn initWith(a: std.mem.Allocator, device: mtl.Device, prof: Profile) !Kernels {
        var scalar_lib = try mtl.Library.fromSource(device, src.attention, mtl.CompileOptions.mlx());
        errdefer scalar_lib.deinit();
        const units = device.tensorUnits();
        const prompt_src = try a.dupe(u8, if (units) src.prompt_attention else src.prompt_attention_pre_m5);
        defer a.free(prompt_src);
        var prompt_lib = try mtl.Library.fromSource(device, prompt_src, mtl.CompileOptions.mlx());
        errdefer prompt_lib.deinit();
        var pipes: [8]mtl.Pipeline = undefined;
        var made: usize = 0;
        errdefer for (pipes[0..made]) |pipe| pipe.deinit();
        const libs = [_]mtl.Library{ scalar_lib, scalar_lib, scalar_lib, scalar_lib, scalar_lib, scalar_lib, prompt_lib, prompt_lib };
        const names = [_][]const u8{
            "tf_ink2_prep",  "tf_ink2_prep_slots",  "tf_ink2_rel_table",           "tf_ink2_attn_scalar", "tf_ink2_attn_slots",
            "tf_ink2_merge", "tf_ink2_attn_prompt", "tf_ink2_attn_prompt_sliding",
        };
        for (libs, names, &pipes) |lib, name, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            made += 1;
        }
        var prompt_m5u_lib: ?mtl.Library = null;
        var prompt_m5u: ?mtl.Pipeline = null;
        var prompt_m5u_single: ?mtl.Pipeline = null;
        var prompt_sliding_m5u: ?mtl.Pipeline = null;
        errdefer if (prompt_sliding_m5u) |pipe| pipe.deinit();
        errdefer if (prompt_m5u_single) |pipe| pipe.deinit();
        errdefer if (prompt_m5u) |pipe| pipe.deinit();
        errdefer if (prompt_m5u_lib) |*lib| lib.deinit();
        var prefill_m5u = false;
        if (prof.prefill_attn_m5u and units) {
            prompt_m5u_lib = try mtl.Library.fromSource(device, src.prompt_attention_m5u, mtl.CompileOptions.mlx());
            prompt_m5u = try mtl.Pipeline.init(device, prompt_m5u_lib.?, "tf_ink2_attn_prompt_m5u", false);
            prompt_m5u_single = try mtl.Pipeline.init(device, prompt_m5u_lib.?, "tf_ink2_attn_prompt_m5u_single", false);
            prompt_sliding_m5u = try mtl.Pipeline.init(device, prompt_m5u_lib.?, "tf_ink2_attn_prompt_sliding_m5u", false);
            prefill_m5u = true;
            std.log.info("inkling2: prompt attention uses zero-TG-memory 64-pair M5 tensor-unit kernels", .{});
        }
        var prompt_w4_lib: ?mtl.Library = null;
        var prompt_w4_sub: ?mtl.Pipeline = null;
        errdefer if (prompt_w4_sub) |pipe| pipe.deinit();
        errdefer if (prompt_w4_lib) |*lib| lib.deinit();
        var prefill_w4 = false;
        if (prof.prefill_attn_w4 and units) {
            prompt_w4_lib = try mtl.Library.fromSource(device, src.prompt_attention_w4, mtl.CompileOptions.mlx());
            prompt_w4_sub = try mtl.Pipeline.init(device, prompt_w4_lib.?, "tf_ink2_attn_prompt_w4_sub", false);
            prefill_w4 = true;
            std.log.info("inkling2: global prompt attention uses sub-chunk tensor-unit kernel at >=4096 keys", .{});
        }
        var prep_fuse_lib: ?mtl.Library = null;
        var rel_table_from_raw: ?mtl.Pipeline = null;
        var rel_table_from_raw_v4r3: ?mtl.Pipeline = null;
        var static_kv_conv_prep: ?mtl.Pipeline = null;
        errdefer if (static_kv_conv_prep) |pipe| pipe.deinit();
        errdefer if (rel_table_from_raw_v4r3) |pipe| pipe.deinit();
        errdefer if (rel_table_from_raw) |pipe| pipe.deinit();
        errdefer if (prep_fuse_lib) |*lib| lib.deinit();
        if (prof.fuse_rel_prep or prof.fuse_kv_conv_prep) {
            prep_fuse_lib = try mtl.Library.fromSource(device, src.attention_prep_fuse, mtl.CompileOptions.mlx());
            rel_table_from_raw = try mtl.Pipeline.init(device, prep_fuse_lib.?, "tf_ink2_rel_table_from_raw", false);
            rel_table_from_raw_v4r3 = try mtl.Pipeline.init(device, prep_fuse_lib.?, "tf_ink2_rel_table_from_raw_v4r3", false);
            if (rel_table_from_raw_v4r3.?.maxThreads() < planning.rel_table_v4_threads) return error.AttentionThreads;
            static_kv_conv_prep = try mtl.Pipeline.init(device, prep_fuse_lib.?, "tf_ink2_static_kv_conv_prep", false);
        }
        var gqa3_v2 = try gqa3_v2_mod.Pipelines.loadIf(device, prof.attn_gqa3_v2);
        errdefer if (gqa3_v2) |*v| v.deinit();
        var gqa3_v2d = try gqa3_v2d_mod.Pipelines.loadIf(device, prof.attn_gqa3_v2_direct);
        errdefer if (gqa3_v2d) |*v| v.deinit();
        const attn_gqa3 = prof.attn_gqa3 or gqa3_v2 != null or gqa3_v2d != null;
        var gqa3_lib: ?mtl.Library = null;
        var prep_batched: ?mtl.Pipeline = null;
        var decode_gqa: ?mtl.Pipeline = null;
        var decode_gqa_batched: ?mtl.Pipeline = null;
        errdefer if (decode_gqa_batched) |pipe| pipe.deinit();
        errdefer if (decode_gqa) |pipe| pipe.deinit();
        errdefer if (prep_batched) |pipe| pipe.deinit();
        errdefer if (gqa3_lib) |*lib| lib.deinit();
        if (attn_gqa3) {
            gqa3_lib = try mtl.Library.fromSource(device, src.attention_gqa3, mtl.CompileOptions.mlx());
            prep_batched = try mtl.Pipeline.init(device, gqa3_lib.?, "tf_ink2_prep_batched", false);
            decode_gqa = try mtl.Pipeline.init(device, gqa3_lib.?, "tf_ink2_attn_scalar_gqa", false);
            decode_gqa_batched = try mtl.Pipeline.init(device, gqa3_lib.?, "tf_ink2_attn_scalar_gqa_batched", false);
            if (prep_batched.?.maxThreads() < 32 or decode_gqa.?.maxThreads() < 32 or decode_gqa_batched.?.maxThreads() < 32) return error.AttentionThreads;
            std.log.info("inkling2: exact 0-TG GQA 3:1 decode KV reuse and multi-stream batched attention enabled", .{});
        }
        var prompt_nax: ?attn_nax.Pipelines = if (units and prefill_m5u) blk: {
            const p = try attn_nax.Pipelines.load(device);
            std.log.info("inkling2: M5+ NAX 4-SG 13KB-TG cooperative matmul2d prompt attention enabled (0-ULP)", .{});
            break :blk p;
        } else null;
        errdefer if (prompt_nax) |*p| p.deinit();
        var tree = try attention_tree.Pipelines.load(device);
        errdefer tree.deinit();
        return .{
            .scalar_lib = scalar_lib,
            .prompt_lib = prompt_lib,
            .prep = pipes[0],
            .prep_slots = pipes[1],
            .rel_table = pipes[2],
            .decode = pipes[3],
            .decode_slots = pipes[4],
            .merge = pipes[5],
            .prompt = pipes[6],
            .prompt_sliding = pipes[7],
            .units = units,
            .prefill_m5u = prefill_m5u,
            .prefill_w4 = prefill_w4,
            .prompt_m5u_lib = prompt_m5u_lib,
            .prompt_m5u = prompt_m5u,
            .prompt_m5u_single = prompt_m5u_single,
            .prompt_sliding_m5u = prompt_sliding_m5u,
            .prompt_w4_lib = prompt_w4_lib,
            .prompt_w4_sub = prompt_w4_sub,
            .prep_fuse_lib = prep_fuse_lib,
            .rel_table_from_raw = rel_table_from_raw,
            .rel_table_from_raw_v4r3 = rel_table_from_raw_v4r3,
            .static_kv_conv_prep = static_kv_conv_prep,
            .attn_gqa3 = attn_gqa3,
            .gqa3_lib = gqa3_lib,
            .prep_batched = prep_batched,
            .decode_gqa = decode_gqa,
            .decode_gqa_batched = decode_gqa_batched,
            .prompt_nax = prompt_nax,
            .gqa3_v2 = gqa3_v2,
            .gqa3_v2d = gqa3_v2d,
            .tree = tree,
        };
    }

    pub fn attendOpts(k: *const Kernels) planning.AttendOpts {
        return .{ .decode_chunk_max = 0, .prefill_m5u = k.prefill_m5u, .prefill_w4 = k.prefill_w4, .gqa3 = k.attn_gqa3 };
    }

    pub fn deinit(k: *Kernels) void {
        k.tree.deinit();
        if (k.gqa3_v2d) |*v| v.deinit();
        if (k.gqa3_v2) |*v| v.deinit();
        if (k.prompt_nax) |*p| p.deinit();
        if (k.decode_gqa_batched) |pipe| pipe.deinit();
        if (k.decode_gqa) |pipe| pipe.deinit();
        if (k.prep_batched) |pipe| pipe.deinit();
        if (k.gqa3_lib) |*lib| lib.deinit();
        if (k.static_kv_conv_prep) |pipe| pipe.deinit();
        if (k.rel_table_from_raw_v4r3) |pipe| pipe.deinit();
        if (k.rel_table_from_raw) |pipe| pipe.deinit();
        if (k.prep_fuse_lib) |*lib| lib.deinit();
        if (k.prompt_w4_sub) |pipe| pipe.deinit();
        if (k.prompt_w4_lib) |*lib| lib.deinit();
        if (k.prompt_sliding_m5u) |pipe| pipe.deinit();
        if (k.prompt_m5u_single) |pipe| pipe.deinit();
        if (k.prompt_m5u) |pipe| pipe.deinit();
        if (k.prompt_m5u_lib) |*lib| lib.deinit();
        k.prompt_sliding.deinit();
        k.prompt.deinit();
        k.merge.deinit();
        k.decode_slots.deinit();
        k.decode.deinit();
        k.rel_table.deinit();
        k.prep_slots.deinit();
        k.prep.deinit();
        k.prompt_lib.deinit();
        k.scalar_lib.deinit();
        k.* = undefined;
    }
};
