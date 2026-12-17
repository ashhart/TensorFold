//! Unit tests for model reference classification, HF validation, fuzzy aliases, and hardware picking.
const std = @import("std");
const catalog = @import("catalog.zig");
const model_ref = @import("model_ref.zig");
const models = @import("models.zig");
const sys = @import("sys");
const Machine = sys.machine.Machine;

const gib: u64 = sys.machine.gib;

fn macChip(chip: []const u8, mem_gib: u64, gpu_gib: u64) Machine {
    var mc: Machine = .{ .backend = .metal, .memory = mem_gib * gib, .gpu_limit = gpu_gib * gib };
    mc.setChip(chip);
    return mc;
}

fn mac(mem_gib: u64, gpu_gib: u64) Machine {
    return macChip("Apple M5 Max", mem_gib, gpu_gib);
}

fn gpu(vram_gib: u64) Machine {
    var mc: Machine = .{ .backend = .cuda, .memory = vram_gib * gib, .gpu_limit = vram_gib * gib };
    mc.setChip("GB10");
    return mc;
}

test "model_ref classifies local directory paths including relative, absolute, tilde, and existing dirs" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    var env: std.process.Environ.Map = .init(a);
    try env.put("HOME", home_dir);

    const rel = try model_ref.resolve(a, "./weights/demo", .{ .env = &env });
    try std.testing.expectEqual(model_ref.SourceKind.local_dir, rel.resolved.kind);
    try std.testing.expectEqualStrings("./weights/demo", rel.resolved.target);
    try std.testing.expectEqualStrings("demo", rel.resolved.title);
    try std.testing.expectEqualStrings("local", rel.resolved.format);

    const abs = try model_ref.resolve(a, "/opt/models/qwen4", .{ .env = &env });
    try std.testing.expectEqual(model_ref.SourceKind.local_dir, abs.resolved.kind);
    try std.testing.expectEqualStrings("/opt/models/qwen4", abs.resolved.target);

    const tilde = try model_ref.resolve(a, "~/models/my-ckpt", .{ .env = &env });
    try std.testing.expectEqual(model_ref.SourceKind.local_dir, tilde.resolved.kind);
    const expected_tilde = try std.fs.path.join(a, &.{ home_dir, "models/my-ckpt" });
    try std.testing.expectEqualStrings(expected_tilde, tilde.resolved.target);

    try tmp.dir.createDirPath(std.testing.io, "local-ckpt");
    const disk_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/local-ckpt", .{tmp.sub_path});
    const on_disk = try model_ref.resolve(a, disk_path, .{ .io = std.testing.io });
    try std.testing.expectEqual(model_ref.SourceKind.local_dir, on_disk.resolved.kind);
    try std.testing.expectEqualStrings(disk_path, on_disk.resolved.target);
}

test "model_ref resolves friendly aliases case-insensitively and omits unqualified fallback residency" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const m64 = mac(64, 48);

    const q4_35 = try model_ref.resolve(a, "QWEN4-35B", .{ .machine = m64 });
    try std.testing.expectEqual(model_ref.SourceKind.catalog_alias, q4_35.resolved.kind);
    try std.testing.expectEqualStrings("RadixArk/Qwen4-35B-A3B-NVFP4", q4_35.resolved.target);
    try std.testing.expect(q4_35.resolved.resident_bytes == null);
    try std.testing.expect(q4_35.resolved.need_bytes == null);

    const q4_small = try model_ref.resolve(a, "qwen4", .{ .machine = mac(32, 24) });
    try std.testing.expectEqualStrings("RadixArk/Qwen4-35B-A3B-NVFP4", q4_small.resolved.target);

    const dsv = try model_ref.resolve(a, "DeepSeek-V4.1-Flash", .{ .machine = m64 });
    try std.testing.expectEqualStrings("deepseek-ai/DeepSeek-V4.1-Flash", dsv.resolved.target);
    const dsv_short = try model_ref.resolve(a, "DSV41", .{ .machine = m64 });
    try std.testing.expectEqualStrings("deepseek-ai/DeepSeek-V4.1-Flash", dsv_short.resolved.target);

    const ink = try model_ref.resolve(a, "Inkling2-Mini", .{ .machine = m64 });
    try std.testing.expectEqualStrings("Blackfrost-AI/Inkling-2-Mini-Derisked", ink.resolved.target);
    try std.testing.expectEqual(models.Fit.fits, ink.resolved.fit);

    const direct = try model_ref.resolve(a, "Kolibri-1", .{ .machine = gpu(128) });
    try std.testing.expectEqualStrings("Aleph-Alpha/Kolibri-1", direct.resolved.target);
}

test "model_ref enforces shared 2 GiB memory margin, M5 drafter rules, and backend/untested classifications" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const ink_cuda = try model_ref.resolve(a, "inkling2-mini", .{ .machine = gpu(128) });
    try std.testing.expectEqual(models.Fit.other_backend, ink_cuda.resolved.fit);

    const super_mac = try model_ref.resolve(a, "nemotron-super", .{ .machine = mac(256, 192) });
    try std.testing.expectEqual(models.Fit.other_backend, super_mac.resolved.fit);

    const glm_mac = try model_ref.resolve(a, "glm-5.3-flash", .{ .machine = mac(256, 192) });
    try std.testing.expectEqual(models.Fit.pair, glm_mac.resolved.fit);

    const flint_m4 = try model_ref.resolve(a, "flint", .{ .machine = macChip("Apple M4 Max", 64, 48) });
    try std.testing.expectEqual(models.Fit.untested, flint_m4.resolved.fit);
    try std.testing.expectEqualStrings("flint-int4", flint_m4.resolved.hf_dir.?);

    const flint_m5 = try model_ref.resolve(a, "flint", .{ .machine = macChip("Apple M5 Max", 64, 48) });
    try std.testing.expectEqual(models.Fit.fits, flint_m5.resolved.fit);

    const gemma_m5 = try model_ref.resolve(a, "gemma4", .{ .machine = macChip("Apple M5 Max", 64, 48) });
    try std.testing.expectEqualStrings("z-lab/gemma-4-31B-it-DFlash", gemma_m5.resolved.drafter.?);
    const gemma_m4 = try model_ref.resolve(a, "gemma4", .{ .machine = macChip("Apple M4 Max", 64, 48) });
    try std.testing.expect(gemma_m4.resolved.drafter == null);
    try std.testing.expect(gemma_m4.resolved.drafter_revision == null);

    const boundary_entry = catalog.Entry{
        .title = "Qwen4-35B-A3B",
        .format = "TFQ",
        .repo = "Org/Qwen4-Boundary",
        .download = 20 * gib,
        .metal = true,
        .cuda = true,
        .recipe = "docs/recipes/qwen4-35b-a3b-cuda.md",
    };
    const between_1_and_2 = gpu(21);
    const at_2_gib = gpu(22);
    const at_comfort = gpu(26);
    try std.testing.expectEqual(models.fitOf(&boundary_entry, &between_1_and_2), model_ref.entryFit(&boundary_entry, between_1_and_2));
    try std.testing.expectEqual(models.Fit.too_big, model_ref.entryFit(&boundary_entry, between_1_and_2));
    try std.testing.expectEqual(models.Fit.tight, model_ref.entryFit(&boundary_entry, at_2_gib));
    try std.testing.expectEqual(models.Fit.fits, model_ref.entryFit(&boundary_entry, at_comfort));
}

test "model_ref picks best-fitting catalog quant by hardware RAM/VRAM budget and backend" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const lfm_big = try model_ref.resolve(a, "lfm2.5", .{ .machine = mac(64, 48) });
    try std.testing.expectEqualStrings("LiquidAI/LFM2.5-24B-A2B-MLX-8bit", lfm_big.resolved.target);

    const lfm_mid = try model_ref.resolve(a, "lfm2.5", .{ .machine = mac(32, 25) });
    try std.testing.expectEqualStrings("LiquidAI/LFM2.5-24B-A2B-MLX-6bit", lfm_mid.resolved.target);

    const lfm_tight = try model_ref.resolve(a, "lfm25", .{ .machine = mac(24, 19) });
    try std.testing.expectEqualStrings("LiquidAI/LFM2.5-24B-A2B-MLX-4bit", lfm_tight.resolved.target);

    const lfm_cuda = try model_ref.resolve(a, "lfm2.5", .{ .machine = gpu(64) });
    try std.testing.expectEqualStrings("LiquidAI/LFM2.5-24B-A2B-MLX-4bit", lfm_cuda.resolved.target);

    const custom = [_]catalog.Entry{
        .{ .title = "Qwen4-35B-A3B", .format = "MLX 4-bit", .repo = "Org/Qwen4-35B-4bit", .download = 18 * gib, .metal = true, .cuda = true, .recipe = "docs/recipes/qwen4-35b-a3b-cuda.md" },
        .{ .title = "Qwen4-35B-A3B", .format = "TFQ", .repo = "Org/Qwen4-35B-TFQ", .download = 24 * gib, .metal = true, .cuda = true, .recipe = "docs/recipes/qwen4-35b-a3b-cuda.md" },
        .{ .title = "Qwen4-35B-A3B", .format = "BF16", .repo = "Org/Qwen4-35B-BF16", .download = 70 * gib, .metal = true, .cuda = true, .recipe = "docs/recipes/qwen4-35b-a3b-cuda.md" },
    };
    const pick_bf16 = try model_ref.resolve(a, "qwen4-35b", .{ .entries = &custom, .machine = mac(128, 96) });
    try std.testing.expectEqualStrings("Org/Qwen4-35B-BF16", pick_bf16.resolved.target);

    const pick_tfq = try model_ref.resolve(a, "qwen4-35b", .{ .entries = &custom, .machine = mac(48, 36) });
    try std.testing.expectEqualStrings("Org/Qwen4-35B-TFQ", pick_tfq.resolved.target);
    try std.testing.expectEqualStrings("TFQ", pick_tfq.resolved.format);

    const pick_4bit = try model_ref.resolve(a, "qwen4-35b", .{ .entries = &custom, .machine = mac(32, 24) });
    try std.testing.expectEqualStrings("Org/Qwen4-35B-4bit", pick_4bit.resolved.target);
}

test "model_ref validates Hugging Face repo IDs and rejects traversal or URL injection" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const hf_prefixed = try model_ref.resolve(a, "hf:Qwen/Qwen4-35B-A3B@main", .{});
    try std.testing.expectEqual(model_ref.SourceKind.hf_repo, hf_prefixed.resolved.kind);
    try std.testing.expectEqualStrings("Qwen/Qwen4-35B-A3B", hf_prefixed.resolved.target);
    try std.testing.expectEqualStrings("main", hf_prefixed.resolved.revision.?);

    const hf_catalog = try model_ref.resolve(a, "HF:mlx-community/Qwen3.5-2B-MLX-4bit", .{ .machine = mac(32, 24) });
    try std.testing.expectEqual(model_ref.SourceKind.hf_repo, hf_catalog.resolved.kind);
    try std.testing.expectEqualStrings("Qwen3.5-2B", hf_catalog.resolved.title);
    try std.testing.expect(hf_catalog.resolved.revision != null);

    const bare_hf = try model_ref.resolve(a, "owner-1/model_v2.5", .{});
    try std.testing.expectEqual(model_ref.SourceKind.hf_repo, bare_hf.resolved.kind);

    const hostile = [_][]const u8{
        "",
        "hf:",
        "hf:no-slash",
        "hf:a/b/c",
        "hf:../evil",
        "hf:org/..hidden",
        "hf:org/.hidden",
        "hf:org/repo.",
        "hf:-org/repo",
        "hf:org/repo?token=secret",
        "hf:org/repo#frag",
        "hf:org/repo%2f..",
        "hf:org/repo@../main",
        "hf:org/repo@a@b",
        "https://huggingface.co/org/repo",
        "http://evil.invalid/org/repo",
        "file://opt/model",
        "org/repo?x=1",
        "org/repo#frag",
        "org/repo/extra",
        "org/repo\nwhoami",
        "qwen4\x00evil",
        "org/repo\\evil",
    };
    for (hostile) |bad| {
        const res = try model_ref.resolve(a, bad, .{});
        if (res != .invalid) return error.HostileRefAccepted;
    }
}

test "model_ref offers fuzzy did-you-mean suggestions within edit distance 2 and normalizes TFQ" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const cases = [_]struct { typo: []const u8, expected: []const u8 }{
        .{ .typo = "qwen4-34b", .expected = "qwen4-35b" },
        .{ .typo = "qwen4-35", .expected = "qwen4-35b" },
        .{ .typo = "gema4", .expected = "gemma4" },
        .{ .typo = "lfm2.6", .expected = "lfm2.5" },
        .{ .typo = "dsv42", .expected = "deepseek-v4.1-flash" },
        .{ .typo = "inklng2-mini", .expected = "inkling2-mini" },
    };
    for (cases) |c| {
        const res = try model_ref.resolve(a, c.typo, .{});
        try std.testing.expect(res == .not_found);
        try std.testing.expectEqualStrings(c.expected, res.not_found.suggestion.?);
    }
    const unrelated = try model_ref.resolve(a, "completely-unknown-model-xyz", .{});
    try std.testing.expect(unrelated == .not_found and unrelated.not_found.suggestion == null);

    try std.testing.expectEqualStrings("TFQ", model_ref.displayFormat("TFQ"));
    try std.testing.expectEqualStrings("TFQ", model_ref.displayFormat("tfq-packed"));
    try std.testing.expectEqualStrings("TFQ", model_ref.displayFormat("TFP-pack"));
    try std.testing.expectEqualStrings("NVFP4", model_ref.displayFormat("NVFP4"));
}
