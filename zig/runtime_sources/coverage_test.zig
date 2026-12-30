//! Every exported Metal source string must be assembled into a runtime library or explicitly excluded.
const std = @import("std");
const sources = @import("kernel_sources");
const inventory = @import("root.zig");

const Exclusion = struct { path: []const u8, reason: []const u8 };
const exclusions = [_]Exclusion{
    .{ .path = "kernel_sources.core_contract_controls", .reason = "planted kernel-contract violations, not engine runtime libraries" },
    .{ .path = "kernel_sources.drama3", .reason = "the engine loads prebuilt Drama3 metallibs; these texts are for kernel contracts" },
    .{ .path = "kernel_sources.zonos3", .reason = "the engine loads prebuilt ZONOS3 metallibs; these texts are for kernel contracts" },
    .{ .path = "kernel_sources.qwen3_asr", .reason = "the binding embeds a prebuilt Qwen3-ASR metallib; this text is for kernel contracts" },
    .{ .path = "kernel_sources.muse_glimmer_exl3_fuse", .reason = "the engine loads prebuilt muse_glimmer metallibs; these texts are for kernel contracts" },
    .{ .path = "kernel_sources.muse_glimmer_ops", .reason = "the engine loads prebuilt muse_glimmer metallibs; these texts are for kernel contracts" },
    .{ .path = "kernel_sources.muse_glimmer_dflash2", .reason = "the engine loads prebuilt muse_glimmer metallibs; these texts are for kernel contracts" },
    .{ .path = "kernel_sources.muse_glimmer_dflash2_q8", .reason = "the engine loads prebuilt muse_glimmer metallibs; these texts are for kernel contracts" },
    .{ .path = "kernel_sources.muse_glimmer_tree", .reason = "the engine loads prebuilt muse_glimmer metallibs; these texts are for kernel contracts" },
    .{ .path = "kernel_sources.muse_glimmer_tree_sample", .reason = "the engine loads prebuilt muse_glimmer metallibs; these texts are for kernel contracts" },
    .{ .path = "kernel_sources.muse_glimmer_attn", .reason = "the engine loads prebuilt muse_glimmer metallibs; these texts are for kernel contracts" },
    .{ .path = "kernel_sources.packed_metallib", .reason = "prebuilt binary bytes, not a runtime source export" },
    .{ .path = "kernel_sources.rms_row", .reason = "include-only fragment inlined into ops/embed_norm and glm_glue; never compiled alone" },
    .{ .path = "kernel_sources.core_w4a8_nax", .reason = "isolated W4A8/W8A8 NAX operators with no engine loader yet; register them once one serves them" },
    .{ .path = "kernel_sources.core_sioq_hi6_lut64", .reason = "SiOQ v0.9.8 kernels consumed by PRs #11011, #11012, #11013, and #11017; register once a consumer lands" },
    .{ .path = "kernel_sources.nemotron_paged.glue_names", .reason = "pipeline symbols, not Metal source" },
    .{ .path = "kernel_sources.nemotron_paged.partial_names", .reason = "pipeline symbols, not Metal source" },
    .{ .path = "kernel_sources.nemotron_paged.tree_name", .reason = "pipeline symbol, not Metal source" },
    .{ .path = "kernel_sources.nemotron_paged.prefill_tags", .reason = "source-selection tags, not Metal source" },
    .{ .path = "kernel_sources.nemotron_paged.prefill_names", .reason = "pipeline symbols, not Metal source" },
    .{ .path = "kernel_sources.nemotron_prompt_masked.tags", .reason = "source-selection tags, not Metal source" },
    .{ .path = "h3_kernels.gemm_whole", .reason = "pipeline symbol, not Metal source" },
    .{ .path = "h3_kernels.gemm_ragged", .reason = "pipeline symbol, not Metal source" },
    .{ .path = "h3_kernels.gemm_32x64", .reason = "pipeline symbol, not Metal source" },
    .{ .path = "h3_kernels.gemm_32x64_ragged", .reason = "pipeline symbol, not Metal source" },
    .{ .path = "h3_kernels.gemm_swiglu", .reason = "pipeline symbol, not Metal source" },
    .{ .path = "h3_kernels.gemm_swiglu_ragged", .reason = "pipeline symbol, not Metal source" },
    .{ .path = "h3_kernels.names", .reason = "pipeline symbols, not Metal source" },
    .{ .path = "h3_image_encoder_kernels.names", .reason = "pipeline symbols, not Metal source" },
    .{ .path = "h3_prompt_kernels.names", .reason = "pipeline symbols, not Metal source" },
};

const Checker = struct {
    sets: []const inventory.Set,
    failures: usize = 0,
    report_failures: bool = false,

    const OptionRule = enum { mlx, precise, mlx_or_precise };
    const precise_exports = [_][]const u8{
        "h3_image_encoder_kernels.source",
        "inkling2_metal.affine4",
        "inkling2_metal.inkling2_dflash2",
        "kernel_sources.inkling2.affine4",
        "kernel_sources.inkling2.inkling2_dflash2",
        "kernel_sources.core_affine_embed",
        "kernel_sources.core_shared_attention",
        "kernel_sources.dory_glue",
        "kernel_sources.flint_glue",
        "kernel_sources.glm32_draw",
        "kernel_sources.glm32_hc",
        "kernel_sources.glm32_kda",
        "kernel_sources.glm32_linear",
        "kernel_sources.glm32_mla",
        "kernel_sources.glm_draft_attention",
        "kernel_sources.llama_glue",
        "kernel_sources.minimax_m3_dflash2",
        "kernel_sources.minimax_m3_glue",
        "kernel_sources.qwen3_heads",
        "kernel_sources.mistral_contrastive_ops",
        "kernel_sources.ricursive_dflash2",
        "kernel_sources.ricursive_fp4",
        "kernel_sources.ricursive_glue",
        "kernel_sources.spark25_glue",
        "kernel_sources.step5_attend_nax",
        "kernel_sources.step5_glue",
        "kernel_sources.step5_sparse",
    };
    const dual_exports = [_][]const u8{
        "kernel_sources.core_moe_route",
        "kernel_sources.minimax_m3_dspark",
        "kernel_sources.nax",
    };

    fn requiredOptions(path: []const u8) OptionRule {
        for (precise_exports) |candidate| if (std.mem.eql(u8, path, candidate)) return .precise;
        for (dual_exports) |candidate| if (std.mem.eql(u8, path, candidate)) return .mlx_or_precise;
        return .mlx;
    }

    fn optionsMatch(rule: OptionRule, actual: @import("metal").CompileOptions) bool {
        const mlx = @import("metal").mlx();
        if (std.meta.eql(actual, mlx)) return rule != .precise;
        if (rule == .mlx) return false;
        var precise = mlx;
        precise.math_functions = .precise;
        return std.meta.eql(actual, precise);
    }

    fn registered(self: *const Checker, path: []const u8, text: []const u8) bool {
        if (std.mem.startsWith(u8, path, "kernel_sources.core_fitq_") or std.mem.startsWith(u8, path, "kernel_sources.core_fitq2_")) {
            const m32 = @import("metal").CompileOptions{
                .language = @import("metal").types.languageVersion(3, 2),
                .math_functions = .precise,
            };
            for (self.sets) |set| for (set.origins.items) |origin| {
                if (std.mem.eql(u8, origin.text, text) and std.meta.eql(origin.options, m32)) return true;
            };
            return false;
        }
        const rule = requiredOptions(path);
        for (self.sets) |set| for (set.origins.items) |origin| {
            if (!std.mem.eql(u8, origin.text, text)) continue;
            if (optionsMatch(rule, origin.options)) return true;
        };
        return false;
    }

    fn excluded(path: []const u8) bool {
        for (exclusions) |entry| {
            if (std.mem.eql(u8, entry.path, path)) return true;
            if (path.len > entry.path.len and std.mem.startsWith(u8, path, entry.path) and path[entry.path.len] == '.') return true;
        }
        return false;
    }

    fn source(self: *Checker, path: []const u8, text: []const u8) void {
        if (self.registered(path, text) or excluded(path)) return;
        self.failures += 1;
        if (self.report_failures) {
            std.debug.print("unregistered Metal source export: {s} ({d} bytes)\n", .{ path, text.len });
        }
    }

    fn structure(self: *Checker, comptime item_value: anytype, path: []const u8) !void {
        inline for (comptime @typeInfo(@TypeOf(item_value)).@"struct".field_names) |field_name| {
            if (comptime !std.mem.eql(u8, field_name, "text") and !std.mem.eql(u8, field_name, "source")) continue;
            const field_path = try std.fmt.allocPrint(std.testing.allocator, "{s}.{s}", .{ path, field_name });
            defer std.testing.allocator.free(field_path);
            try self.value(@field(item_value, field_name), field_path);
        }
    }

    fn value(self: *Checker, comptime item_value: anytype, path: []const u8) !void {
        const T = @TypeOf(item_value);
        if (comptime T == type) return self.namespace(item_value, path);
        switch (comptime @typeInfo(T)) {
            .pointer => |p| {
                if (comptime isString(T)) {
                    const text: []const u8 = item_value;
                    self.source(path, text);
                } else if (comptime p.size == .slice) {
                    if (comptime isString(p.child)) {
                        inline for (item_value) |item| self.source(path, item);
                    } else if (comptime @typeInfo(p.child) == .@"struct") {
                        inline for (item_value) |item| try self.structure(item, path);
                    }
                } else if (comptime p.size == .one and @typeInfo(p.child) == .@"struct") {
                    try self.structure(item_value.*, path);
                }
            },
            .array => |a| {
                if (comptime isString(a.child)) {
                    inline for (item_value) |item| self.source(path, item);
                } else if (comptime @typeInfo(a.child) == .@"struct") {
                    inline for (item_value) |item| try self.structure(item, path);
                }
            },
            .@"struct" => try self.structure(item_value, path),
            else => {},
        }
    }

    fn namespace(self: *Checker, comptime module: type, prefix: []const u8) !void {
        inline for (comptime std.meta.declarations(module)) |decl| {
            const path = try std.fmt.allocPrint(std.testing.allocator, "{s}.{s}", .{ prefix, decl });
            defer std.testing.allocator.free(path);
            try self.value(@field(module, decl), path);
        }
    }
};

fn isString(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => |p| switch (p.size) {
            .one => switch (@typeInfo(p.child)) {
                .array => |a| a.child == u8,
                else => false,
            },
            .slice => p.child == u8,
            else => false,
        },
        else => false,
    };
}

test "Metal runtime source coverage: every export is registered or explicitly excluded" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const sets = [_]inventory.Set{
        try inventory.generateForOs(a, false, 13, 26),
        try inventory.generateForOs(a, true, 17, 27),
    };
    var checker = Checker{ .sets = &sets, .report_failures = true };
    try checker.namespace(sources, "kernel_sources");
    try checker.namespace(@import("inkling2_metal"), "inkling2_metal");
    try checker.namespace(@import("qwen_runtime_sources"), "qwen_runtime_sources");
    try checker.namespace(@import("bf16_topk_sources"), "bf16_topk_sources");
    try checker.namespace(@import("tree_round_sources"), "tree_round_sources");
    try checker.namespace(@import("tree_commit_sources"), "tree_commit_sources");
    try checker.namespace(@import("draft_ops_sources"), "draft_ops_sources");
    try checker.namespace(@import("h3_kernels"), "h3_kernels");
    try checker.namespace(@import("../kernels/metal/h3/image_encoder.zig"), "h3_image_encoder_kernels");
    try checker.namespace(@import("../kernels/metal/h3/prompt_kernels.zig"), "h3_prompt_kernels");
    try checker.namespace(@import("../kernels/metal/h3/image_decoder.zig"), "h3_image_decoder_kernels");
    try checker.namespace(@import("../kernels/metal/ling/sources.zig"), "ling_sources");
    if (checker.failures != 0) return error.UnregisteredMetalSources;
}

test "Metal runtime source coverage: controls reject an unregistered slice export" {
    const Fixture = struct {
        pub const text: []const u8 = "kernel void unregistered_slice() {}\n";
    };
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const set = inventory.Set{ .a = arena.allocator(), .units = false, .generation = 13 };
    var checker = Checker{ .sets = &.{set} };
    try checker.value(Fixture.text, "fixture.slice");
    try std.testing.expectEqual(@as(usize, 1), checker.failures);
}

test "Metal runtime source coverage: controls reject a new struct array entry" {
    const Fixture = struct {
        pub const files = [_]struct { text: []const u8 }{.{ .text = "kernel void unregistered_struct() {}\n" }};
    };
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const set = inventory.Set{ .a = arena.allocator(), .units = false, .generation = 13 };
    var checker = Checker{ .sets = &.{set} };
    try checker.value(Fixture.files, "fixture.files");
    try std.testing.expectEqual(@as(usize, 1), checker.failures);
}

test "Metal runtime source coverage: controls reject an unregistered near-duplicate" {
    const base = "shared longest source line in the registered library\nshared source line two\nshared source line three\nshared source line four\nunique registered line\n";
    const candidate = "shared longest source line in the registered library\nshared source line two\nshared source line three\nshared source line four\nunique unregistered line\n";
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var set = inventory.Set{ .a = arena.allocator(), .units = false, .generation = 13 };
    try set.add("fixture", "base", base, @import("metal").mlx());
    var checker = Checker{ .sets = &.{set} };
    checker.source("fixture.near_duplicate", candidate);
    try std.testing.expectEqual(@as(usize, 1), checker.failures);
}

test "Metal runtime source coverage: controls reject wrong compiler options in both directions" {
    const mtl = @import("metal");
    const ling = @import("../kernels/metal/ling/sources.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var precise = mtl.mlx();
    precise.math_functions = .precise;
    var set = inventory.Set{ .a = arena.allocator(), .units = false, .generation = 13 };
    try set.add("fixture", "mlx-only", ling.route, precise);
    try set.add("fixture", "precise-only", sources.qwen3_heads, mtl.mlx());
    var checker = Checker{ .sets = &.{set} };
    checker.source("ling_sources.route", ling.route);
    try std.testing.expectEqual(@as(usize, 1), checker.failures);
    checker.source("kernel_sources.qwen3_heads", sources.qwen3_heads);
    try std.testing.expectEqual(@as(usize, 2), checker.failures);
}

test "Metal runtime source coverage: controls reject an altered prefix" {
    const original = "#define TF_RUNTIME_PROBE 1\nkernel void registered() {}\n";
    const altered = "#define TF_RUNTIME_PROBE 0\nkernel void registered() {}\n";
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var set = inventory.Set{ .a = arena.allocator(), .units = false, .generation = 13 };
    try set.add("fixture", "base", original, @import("metal").mlx());
    var checker = Checker{ .sets = &.{set} };
    checker.source("fixture.prefix", altered);
    try std.testing.expectEqual(@as(usize, 1), checker.failures);
}

test "Metal runtime source coverage: simulated macOS 26 and 27 gate tensor-unit experts" {
    const dsv = @import("dsv41.zig");
    const xm = @import("../src/families/deepseek_v41/metal/experts_mma.zig");
    for ([_]struct { major: u32, eligible: bool }{ .{ .major = 26, .eligible = false }, .{ .major = 27, .eligible = true } }) |case| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const device = @import("metal").Device{ .units = true, .gen = 17, .os_major = case.major };
        try std.testing.expectEqual(case.eligible, dsv.expertUnits(device));
        const set = try inventory.generateForOs(a, true, 17, case.major);
        const expected = try xm.source(a, "", &.{}, true);
        var entries: usize = 0;
        var origins: usize = 0;
        for (set.entries.items) |entry| if (std.mem.eql(u8, entry.family, "deepseek-v41") and std.mem.eql(u8, entry.name, "expert-mma-units")) {
            entries += 1;
            try std.testing.expectEqualStrings(expected, entry.text);
            try std.testing.expect(std.meta.eql(entry.options, @import("metal").mlx()));
        };
        for (set.origins.items) |origin| if (std.mem.eql(u8, origin.text, sources.dsv41.xunits)) {
            origins += 1;
            try std.testing.expect(std.meta.eql(origin.options, @import("metal").mlx()));
        };
        try std.testing.expectEqual(@as(usize, @intFromBool(case.eligible)), entries);
        try std.testing.expectEqual(@as(usize, @intFromBool(case.eligible)), origins);
    }
}

test "Metal runtime source coverage: Qwen4 NAX q8 HC is emitted whole with its loader's options only for tensor units" {
    const nax = @import("../src/families/qwen4/metal_nax_q8.zig");
    const mtl = @import("metal");
    for ([_]u32{ 13, 14, 15, 16, 17 }) |generation| for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const device = mtl.Device{ .units = units, .gen = generation };
        const set = try inventory.generate(arena.allocator(), units, generation);
        const options = nax.compileOptions(mtl);
        try std.testing.expectEqual(mtl.types.languageVersion(4, 0), options.language);
        try std.testing.expect(options.math_functions == .precise);
        var entries: usize = 0;
        for (set.entries.items) |entry| if (std.mem.eql(u8, entry.name, "nax-q8-hc")) {
            entries += 1;
            try std.testing.expectEqualStrings("qwen4", entry.family);
            try std.testing.expectEqualStrings(nax.source, entry.text);
            try std.testing.expect(std.meta.eql(entry.options, options));
            try std.testing.expectEqual(nax.pipe_names.len, std.mem.count(u8, entry.text, "[[kernel]] void "));
            for (nax.pipe_names) |name| {
                const head = try std.fmt.allocPrint(arena.allocator(), "[[kernel]] void {s}(", .{name});
                try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, entry.text, head));
            }
        };
        var origins: usize = 0;
        for (set.origins.items) |origin| if (std.mem.eql(u8, origin.text, nax.source) and std.meta.eql(origin.options, options)) {
            origins += 1;
        };
        try std.testing.expectEqual(@as(usize, @intFromBool(nax.available(device))), entries);
        try std.testing.expectEqual(entries, origins);
    };
}

test "Metal runtime source emitter argument contracts" {
    _ = inventory.emit_args;
}

test "Metal runtime source coverage: DeepSeek V4.1 tensor-unit decode and prefill libraries match their loaders' text" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const ks = sources.dsv41;
    const set = try inventory.generateForOs(arena.allocator(), true, 17, 26);
    const want = [_]struct { name: []const u8, text: []const u8 }{
        .{ .name = "fp8_mma_nax", .text = "#define TF_DSV41_NAX_QUALIFIED 1\n" ++ ks.fp8_mma },
        .{ .name = "fp8_nax_dec", .text = ks.fp8_nax_dec },
        .{ .name = "fp8_dec_turbo", .text = ks.fp8_dec_turbo },
        .{ .name = "decode_turbo", .text = ks.decode_turbo },
        .{ .name = "decode_fused", .text = ks.decode_fused },
        .{ .name = "prefill_fused", .text = ks.prefill_fused },
    };
    for (want) |w| {
        var found: usize = 0;
        for (set.entries.items) |entry| if (std.mem.eql(u8, entry.family, "deepseek-v41") and std.mem.eql(u8, entry.name, w.name)) {
            found += 1;
            try std.testing.expectEqualStrings(w.text, entry.text);
        };
        try std.testing.expectEqual(@as(usize, 1), found);
    }
}

test "Metal runtime source coverage: DeepSeek V4.1 csa2_nax, xdec and route_turbo cover Metal 4.0, Metal 4.1 and non-NAX fallback" {
    for ([_]u32{ 26, 27 }) |os_major| for ([_]bool{ false, true }) |units| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const set = try inventory.generateForOs(arena.allocator(), units, if (units) 17 else 15, os_major);
        var n_csa2: usize = 0;
        var n_xdec: usize = 0;
        var n_rt: usize = 0;
        for (set.entries.items) |entry| if (std.mem.eql(u8, entry.family, "deepseek-v41")) {
            if (std.mem.eql(u8, entry.name, "csa2_nax")) n_csa2 += 1;
            if (std.mem.eql(u8, entry.name, "xdec")) n_xdec += 1;
            if (std.mem.eql(u8, entry.name, "route_turbo")) n_rt += 1;
        };
        try std.testing.expectEqual(@as(usize, @intFromBool(units)), n_csa2);
        try std.testing.expectEqual(@as(usize, @intFromBool(units)), n_xdec);
        try std.testing.expectEqual(@as(usize, 2), n_rt);
    };
}
