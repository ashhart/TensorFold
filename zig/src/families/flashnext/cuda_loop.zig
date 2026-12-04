const flashnext_geom = @import("cuda_shape.zig");

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        //! --loop-adapter startup: the overlay read, folded for --loop-passes, checked and put on the device.
        const std = @import("std");
        const cuda = @import("cuda");
        const la = @import("loop_adapter.zig");
        const st = @import("cuda_loop_state.zig");
        const wt = @import("cuda_prompt_wt.zig").NS(S);
        const projection_load = @import("cuda_projection_load.zig").NS(S);

        pub const Loop = st.Loop;

        /// What the engine serves beside the adapter; each its passes cannot keep refuses the load (drafts are kept).
        pub const Serving = struct { drafts: bool, tp: usize, slide: bool, paging: bool, decode_graph: bool, pockets: bool };

        pub fn refusal(s: Serving) ?anyerror {
            if (s.tp != 1) return error.LoopAdapterWithRanks;
            if (s.slide) return error.LoopAdapterWithSlide;
            if (s.paging) return error.LoopAdapterWithPages; // a pool's lanes hold linear_n and attn_n slots only
            if (s.decode_graph) return error.LoopAdapterWithDecodeGraph;
            if (s.pockets) return error.LoopAdapterWithPockets; // a taught folder's widened shared experts
            return null;
        }

        /// Overlay at `path` on engine `e` for `passes`; null at one: stock. `cd_*` override sidecar.
        pub fn attach(e: anytype, path: []const u8, passes: usize, serving: Serving, cd_omega: ?f32, cd_ref_first: ?bool) !?*Loop {
            if (cd_omega) |w| if (!std.math.isFinite(w)) return error.BadLoopCdOmega;
            if (passes <= 1) {
                std.log.info("flashnext: --loop-passes 1 serves the stock model; {s} is not loaded", .{path});
                if (cd_omega) |w| if (w != 0) std.log.warn("flashnext: --loop-cd-omega {d} needs two passes or more; one pass serves without it", .{w});
                return null;
            }
            if (passes > la.max_passes) return error.LoopPassesOverMax;
            if (refusal(serving)) |err| return err;
            const gpa = e.gpa;
            const io = e.io;
            const geo: la.Geometry = .{};
            var cfg: la.Config = .{};
            if (std.mem.endsWith(u8, path, ".safetensors")) {
                const side = try std.mem.concat(gpa, u8, &.{ path[0 .. path.len - ".safetensors".len], ".json" });
                defer gpa.free(side);
                if (std.Io.Dir.cwd().readFileAlloc(io, side, gpa, .limited(1 << 20))) |text| {
                    defer gpa.free(text);
                    const doc = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
                    defer doc.deinit();
                    cfg = la.parseConfig(doc.value) catch |err| {
                        if (@import("loop_config.zig").diagnostic(err)) |why| std.log.err("flashnext: sidecar: {s}", .{why});
                        return err;
                    };
                } else |err| switch (err) {
                    error.FileNotFound => std.log.warn("flashnext: no {s}; the loop adapter takes Strata's defaults", .{side}),
                    else => return err,
                }
            }
            if (cd_omega) |w| cfg.cd_omega = w;
            if (cd_ref_first) |f| cfg.cd_ref_first = f;
            try cfg.check(geo);
            if (cfg.cdOn(passes) and cfg.core_end >= geo.layers) return error.LoopCdWithoutCoda;
            if (cfg.deeperThanTrained(passes)) std.log.warn("flashnext: --loop-passes {d} is deeper than the {d} passes {s} was trained for; its pass and remaining slots past that were not trained, so answers may degrade", .{ passes, cfg.num_passes.?, path });
            var file = blk: {
                const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 32));
                defer gpa.free(bytes);
                break :blk try la.File.parse(gpa, bytes);
            };
            defer file.deinit();
            var f = try la.fold(gpa, &file, cfg, geo, passes);
            defer f.deinit();

            const d: *const cuda.Driver = e.driver;
            var mod = try cuda.Module.load(d, cuda.kernels.flashnext_loop);
            const fns = resolve(mod) catch |err| {
                mod.unload();
                return err;
            };
            var width: ?usize = null;
            const l = try build(gpa, d, mod, fns, cfg, geo, passes, &f, &width);
            errdefer l.deinit();

            // each layer a shared-expert LoRA touches keeps its own copy, recomputed with LoRA on
            if (width) |w| {
                if (w != e.widths.shared) {
                    std.log.err("flashnext: the loop adapter's shared-expert LoRAs are {d} wide; the model's shared expert is {d}", .{ w, e.widths.shared });
                    return error.BadLoopTensor;
                }
                var store = try wt.Store.open(gpa, io, e.model_dir);
                defer store.deinit();
                var buf: [160]u8 = undefined;
                for (0..st.layers_n) |layer| {
                    const any = for (0..passes) |p| {
                        if (l.lora(p, layer, .sh_gate) != null or l.lora(p, layer, .sh_up) != null or l.lora(p, layer, .sh_down) != null) break true;
                    } else false;
                    if (!any) continue;
                    const root = "language_model.model.layers.";
                    var gate = try projection_load.load(gpa, @constCast(d), &store, try std.fmt.bufPrint(&buf, "{s}{d}.mlp.shared_expert.gate_proj", .{ root, layer }), w, st.dims);
                    errdefer gate.free();
                    var up = try projection_load.load(gpa, @constCast(d), &store, try std.fmt.bufPrint(&buf, "{s}{d}.mlp.shared_expert.up_proj", .{ root, layer }), w, st.dims);
                    errdefer up.free();
                    const down = try projection_load.load(gpa, @constCast(d), &store, try std.fmt.bufPrint(&buf, "{s}{d}.mlp.shared_expert.down_proj", .{ root, layer }), st.dims, w);
                    l.shared[layer] = .{ .gate = gate, .up = up, .down = down, .width = w };
                }
            }
            std.log.info("flashnext: loop adapter {s}: layers [{d}, {d}) {d} passes, {d} LoRAs, coda {d}; {d} DeltaNet and {d} attention slots a stream more", .{ path, cfg.core_start, cfg.core_end, passes, f.hooks, cfg.coda_lora_layers, l.slots.linear, l.slots.attn });
            if (cfg.cdOn(passes)) {
                std.log.info("flashnext: LoopCD-Hidden omega {d} after pass {d} (ref {s}, rms match {}): the streams entering layer {d}", .{ cfg.cd_omega, passes, if (cfg.cd_ref_first) "first" else "prev", cfg.cd_rms_match, cfg.core_end });
            } else if (cfg.cd_omega != 0) std.log.info("flashnext: LoopCD-Hidden omega {d} is off: loop_cd_thinking is false", .{cfg.cd_omega});
            return l;
        }

        /// The Loop for folded `f` on `mod`, which it owns: on error the module, every device buffer and the Loop are freed.
        pub fn build(gpa: std.mem.Allocator, d: *const cuda.Driver, mod: cuda.Module, fns: st.Fns, cfg: la.Config, geo: la.Geometry, passes: usize, f: *const la.Folded, width: *?usize) !*Loop {
            const l = gpa.create(Loop) catch |err| {
                var owned = mod;
                owned.unload();
                return err;
            };
            l.* = .{ .gpa = gpa, .driver = d, .cfg = cfg, .passes = passes, .steps = &.{}, .loras = &.{}, .entries = &.{}, .mixers = &.{}, .mod = mod, .f = fns, .slots = .{ .linear = 0, .attn = 0 }, .li0 = 0, .lin_n = 0, .ai0 = 0, .att_n = 0 };
            // from here the Loop owns what it holds: deinit frees every buffer put in so far, and the Loop
            errdefer l.deinit();
            l.scratch.m0_on = cfg.cdOn(passes) and cfg.cd_ref_first; // m_0's rows are allocated only for LoopCD with ref first
            l.loras = try gpa.alloc(?st.Lora, passes * st.layers_n * la.Target.count);
            @memset(l.loras, null);
            const ex = la.extraSlots(cfg, geo, passes);
            l.slots = .{ .linear = ex.linear, .attn = ex.attn };
            var first_li: ?usize = null;
            var first_ai: ?usize = null;
            for (cfg.core_start..cfg.core_end) |layer| {
                if (geo.isAttn(layer)) {
                    if (first_ai == null) first_ai = wt.attnIndex(layer);
                    l.att_n += 1;
                } else {
                    if (first_li == null) first_li = wt.linearIndex(layer);
                    l.lin_n += 1;
                }
            }
            l.li0 = first_li orelse 0;
            l.ai0 = first_ai orelse 0;
            l.steps = try la.schedule(gpa, cfg, st.layers_n, passes);

            for (0..passes) |p| for (0..st.layers_n) |layer| for (0..la.Target.count) |ti| {
                const t: la.Target = @fromBackingInt(@intCast(ti));
                const got = f.lora(p, layer, t) orelse continue;
                l.loras[(p * st.layers_n + layer) * la.Target.count + ti] = try upload(d, got.*);
                if (t == .sh_gate or t == .sh_up) width.* = got.out_dim;
            };
            try l.shared_bufs.ensureTotalCapacity(gpa, 4 + 3 * cfg.coreLen());
            const ent = f.entry;
            const e_norm_s = try keep(l, d, ent.norm_s);
            const e_norm_a = try keep(l, d, ent.norm_a);
            const e_a = try keep(l, d, ent.a);
            const e_b = try keep(l, d, ent.b);
            // each list deinits after its errdefer frees its buffers; reserved before uploads so an append cannot fail
            var entries: std.ArrayList(st.Entry) = .empty;
            defer entries.deinit(gpa);
            errdefer for (entries.items) |*x| {
                x.gs.free();
                x.gm.free();
            };
            try entries.ensureTotalCapacityPrecise(gpa, passes - 1);
            for (1..passes) |p| {
                var gs = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(ent.gs[p - 1]));
                errdefer gs.free();
                const gm = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(ent.gm[p - 1]));
                entries.appendAssumeCapacity(.{ .norm_s = e_norm_s, .norm_a = e_norm_a, .a = e_a, .b = e_b, .rank = ent.rank, .gs = gs, .gm = gm });
            }
            var mixers: std.ArrayList(st.Mixer) = .empty;
            defer mixers.deinit(gpa);
            errdefer for (mixers.items) |*x| {
                x.g.free();
                x.dk.free();
            };
            try mixers.ensureTotalCapacityPrecise(gpa, (passes - 1) * f.mixers.len);
            const shared_mix = try gpa.alloc([3]u64, cfg.coreLen());
            defer gpa.free(shared_mix);
            for (f.mixers, shared_mix) |m, *o| o.* = .{ try keep(l, d, m.norm), try keep(l, d, m.a), try keep(l, d, m.b) };
            for (1..passes) |p| for (f.mixers, shared_mix) |m, sm| {
                var g = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(m.g[p - 1]));
                errdefer g.free();
                const dk = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(m.dk[p - 1]));
                mixers.appendAssumeCapacity(.{ .norm = sm[0], .a = sm[1], .b = sm[2], .rank = m.rank, .g = g, .dk = dk });
            };
            l.entries = try entries.toOwnedSlice(gpa);
            l.mixers = try mixers.toOwnedSlice(gpa);
            return l;
        }

        fn resolve(mod: cuda.Module) !st.Fns {
            return .{
                .rms = try mod.function("fn_loop_rms"),
                .down_bf16 = try mod.function("fn_loop_down_bf16"),
                .down_f32 = try mod.function("fn_loop_down_f32"),
                .up_bf16 = try mod.function("fn_loop_up_bf16"),
                .up_f32 = try mod.function("fn_loop_up_f32"),
                .entry = try mod.function("fn_loop_entry"),
                .mixer = try mod.function("fn_loop_mixer"),
                .swiglu = try mod.function("fn_loop_swiglu"),
                .widen = try mod.function("fn_loop_widen"),
                .cd = try mod.function("fn_loop_cd"),
            };
        }

        fn upload(d: *const cuda.Driver, l: la.Lora) !st.Lora {
            var a = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(l.a));
            errdefer a.free();
            const b = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(l.b_eff));
            return .{ .a = a, .b = b, .in = l.in_dim, .out = l.out_dim, .rank = l.rank };
        }

        /// A pass-independent tensor onto the device, owned by the Loop.
        fn keep(l: *Loop, d: *const cuda.Driver, v: []const f32) !u64 {
            const b = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(v));
            l.shared_bufs.appendAssumeCapacity(b);
            return b.ptr;
        }

        /// Extra device bytes each stream holds with the adapter: extra passes DeltaNet states and caches.
        pub fn streamBytes(l: ?*const Loop, cap: usize, h: anytype) usize {
            const x = l orelse return 0;
            const sizes = @import("cuda_seq_bytes.zig").NS(S);
            const att = 2 * sizes.kvBytes(cap, h) + sizes.indexBytes(cap) + sizes.pooledBytes(cap);
            return x.slots.linear * (sizes.convBytes(h) + sizes.stateBytes(h)) + x.slots.attn * att;
        }

        test {
            _ = @import("cuda_loop_open_test.zig").NS(S);
        }
    };
}
