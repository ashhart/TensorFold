//! Unit and regression tests for `tensorfold doctor` (all tests run directly on std.testing.allocator).
const std = @import("std");
const builtin = @import("builtin");
const doctor = @import("doctor.zig");
const checks = doctor.checks;
const probes = doctor.probes;
const t = std.testing;
const gib = checks.gib;

fn healthyMacSnapshot() checks.Snapshot {
    return .{
        .os = .macos,
        .gpu = .{
            .os = .macos,
            .arch_arm64 = true,
            .metal_device_detected = true,
            .metal_gpu_cores = 60,
            .macos_major = 26,
            .macos_minor = 1,
            .metal4_available = true,
            .apple_chip = "Apple M3 Ultra",
        },
        .grammar = .{ .os = .macos, .library_name = "libtfgrammar.dylib", .state = .usable, .found_path = "/opt/tensorfold/lib/libtfgrammar.dylib" },
        .memory = .{ .os = .macos, .total_ram_bytes = 128 * gib, .available_ram_bytes = 104 * gib, .unified_memory = true, .gpu_backend = .metal },
        .storage = .{
            .os = .macos,
            .cache_dir = "/Volumes/FastSSD/hub",
            .cache_fs = .nvme_ssd,
            .cache_free_bytes = 512 * gib,
            .cache_access = .ok,
            .spill_dir = "/Volumes/FastSSD/spill",
            .spill_fs = .nvme_ssd,
            .spill_free_bytes = 512 * gib,
            .spill_access = .ok,
        },
        .env = .{ .os = .macos, .backend = .metal, .port = 8080, .port_available = true },
    };
}

test "doctor: Apple Silicon Metal 4 healthy report, JSON round-trip, and non-Metal macOS cases" {
    const a = t.allocator;
    var rep = try doctor.evaluate(a, healthyMacSnapshot());
    defer rep.deinit();
    try t.expectEqual(@as(u8, 0), rep.exitCode());
    try t.expectEqual(@as(u32, 5), rep.ok_count);
    try t.expectEqual(@as(u32, 0), rep.warn_count);
    try t.expectEqual(@as(u32, 0), rep.fail_count);

    var human_out: std.Io.Writer.Allocating = .init(a);
    defer human_out.deinit();
    try doctor.renderHuman(rep, &human_out.writer);
    try t.expect(std.mem.indexOf(u8, human_out.written(), "[OK]") != null);
    try t.expect(std.mem.indexOf(u8, human_out.written(), "Metal 4 ready on Apple M3 Ultra") != null);

    const json = try doctor.renderJsonAlloc(a, rep);
    defer a.free(json);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    try t.expectEqual(@as(i64, 1), parsed.value.object.get("schema_version").?.integer);
    try t.expectEqualStrings("ok", parsed.value.object.get("status").?.string);

    var intel = try checks.evaluateGpu(a, .{ .os = .macos, .arch_arm64 = false, .macos_major = 15 });
    defer intel.deinit(a);
    try t.expectEqual(checks.Status.fail, intel.status);

    var headless = try checks.evaluateGpu(a, .{ .os = .macos, .arch_arm64 = true, .metal_device_detected = false, .macos_major = 26 });
    defer headless.deinit(a);
    try t.expectEqual(checks.Status.fail, headless.status);

    var unknown_mac = try checks.evaluateGpu(a, .{ .os = .macos });
    defer unknown_mac.deinit(a);
    try t.expectEqual(checks.Status.warn, unknown_mac.status);
}

test "doctor: NVIDIA driver R580+, ROCm kfd/group permissions, and Vulkan fallback" {
    const a = t.allocator;
    var old_nv = try checks.evaluateGpu(a, .{
        .os = .linux,
        .nvidia_smi_found = true,
        .nvidia_gpu_name = "RTX 5090",
        .nvidia_gpu_count = 1,
        .nvidia_vram_mib = 32768,
        .nvidia_vram_free_mib = 30000,
        .nvidia_driver_version = "570.12.01",
    });
    defer old_nv.deinit(a);
    try t.expectEqual(checks.Status.fail, old_nv.status);
    try t.expect(std.mem.indexOf(u8, old_nv.fix.?, "R580+") != null);

    var bad_rocm = try checks.evaluateGpu(a, .{
        .os = .linux,
        .rocm_hip_found = true,
        .rocm_kfd_exists = true,
        .rocm_kfd_accessible = false,
        .rocm_in_render_group = false,
        .rocm_in_video_group = true,
        .rocm_gpu_name = "Radeon RX 9070 XT",
    });
    defer bad_rocm.deinit(a);
    try t.expectEqual(checks.Status.fail, bad_rocm.status);
    try t.expect(std.mem.indexOf(u8, bad_rocm.fix.?, "usermod -aG render,video $USER") != null);

    var vk = try checks.evaluateGpu(a, .{ .os = .linux, .vulkan_available = true, .vulkan_device_name = "Mesa RADV" });
    defer vk.deinit(a);
    try t.expectEqual(checks.Status.warn, vk.status);
    try t.expect(std.mem.indexOf(u8, vk.fix.?, "--backend vulkan") != null);
}

test "doctor: NVIDIA selection authenticates CUDA ordinals, preserves invalid device diagnostics, and leaves unauthenticated multi-GPU VRAM unknown" {
    const a = t.allocator;
    const smi =
        \\0, GPU-11111111-aaaa-bbbb-cccc-000000000000, NVIDIA RTX 5090, 32768, 2048, 580.65.06
        \\1, GPU-22222222-aaaa-bbbb-cccc-111111111111, NVIDIA RTX 6000, 98304, 90112, 580.65.06
    ;
    const single_smi = "0, GPU-11111111-aaaa-bbbb-cccc-000000000000, NVIDIA RTX 5090, 32768, 28672, 580.65.06";

    var uuid_buf: [40]u8 = undefined;
    const fmt_id = probes.formatCudaUuid(.{ 0x11, 0x11, 0x11, 0x11, 0xaa, 0xaa, 0xbb, 0xbb, 0xcc, 0xcc, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 }, &uuid_buf);
    try t.expectEqualStrings("GPU-11111111-aaaa-bbbb-cccc-000000000000", fmt_id);

    const multi_unset = probes.parseNvidiaSmi(smi, null, null, null);
    try t.expect(multi_unset.nvidia_smi_found);
    try t.expectEqual(checks.CudaSelectionError.none, multi_unset.nvidia_selection_error);
    try t.expectEqual(@as(?u64, null), multi_unset.nvidia_vram_free_mib);
    try t.expect(!multi_unset.nvidia_unified_memory);
    var multi_gpu_chk = try checks.evaluateGpu(a, multi_unset);
    defer multi_gpu_chk.deinit(a);
    try t.expectEqual(checks.Status.ok, multi_gpu_chk.status);
    try t.expect(std.mem.indexOf(u8, multi_gpu_chk.summary, "VRAM unmeasured") != null);
    try t.expect(std.mem.indexOf(u8, multi_gpu_chk.summary, "unified memory") == null);

    const multi_num = probes.parseNvidiaSmi(smi, "0", null, null);
    try t.expect(multi_num.nvidia_smi_found);
    try t.expectEqual(@as(?u64, null), multi_num.nvidia_vram_free_mib);

    const by_resolved = probes.parseNvidiaSmi(smi, null, null, "GPU-22222222-aaaa-bbbb-cccc-111111111111");
    try t.expect(by_resolved.nvidia_smi_found);
    try t.expectEqualStrings("NVIDIA RTX 6000", by_resolved.nvidia_gpu_name);
    try t.expectEqual(@as(?u64, 90112), by_resolved.nvidia_vram_free_mib);

    const by_uuid = probes.parseNvidiaSmi(smi, "GPU-22222222", null, null);
    try t.expect(by_uuid.nvidia_smi_found);
    try t.expectEqual(@as(u32, 1), by_uuid.nvidia_gpu_count);
    try t.expectEqualStrings("NVIDIA RTX 6000", by_uuid.nvidia_gpu_name);
    try t.expectEqual(@as(?u64, 90112), by_uuid.nvidia_vram_free_mib);

    const ordered_uuids = probes.parseNvidiaSmi(smi, "GPU-22222222,GPU-11111111", "1", null);
    try t.expect(ordered_uuids.nvidia_smi_found);
    try t.expectEqualStrings("NVIDIA RTX 5090", ordered_uuids.nvidia_gpu_name);
    try t.expectEqual(@as(?u64, 2048), ordered_uuids.nvidia_vram_free_mib);

    const mixed_unauth = probes.parseNvidiaSmi(smi, "GPU-22222222,0", "1", null);
    try t.expect(mixed_unauth.nvidia_smi_found);
    try t.expectEqual(@as(?u64, null), mixed_unauth.nvidia_vram_free_mib);

    const single_ok = probes.parseNvidiaSmi(single_smi, null, null, null);
    try t.expect(single_ok.nvidia_smi_found);
    try t.expectEqual(@as(?u64, 28672), single_ok.nvidia_vram_free_mib);

    const invalid_uuid = probes.parseNvidiaSmi(smi, "GPU-99999999", null, null);
    try t.expect(!invalid_uuid.nvidia_smi_found);
    try t.expectEqual(@as(?u64, null), invalid_uuid.nvidia_vram_free_mib);

    const invalid_dev_gpu = probes.parseNvidiaSmi(single_smi, null, "not-a-gpu", null);
    try t.expect(invalid_dev_gpu.nvidia_smi_found);
    try t.expectEqual(@as(?u64, null), invalid_dev_gpu.nvidia_vram_free_mib);
    try t.expect(!invalid_dev_gpu.nvidia_unified_memory);
    const backend = probes.resolveBackend(.linux, invalid_dev_gpu);
    try t.expectEqual(checks.BackendKind.cuda, backend);
    const dev_entries = [_][2][]const u8{.{ "TF_CUDA_DEVICE", "not-a-gpu" }};
    const dev_issues = try checks.inspectEnvEntries(a, .linux, backend, false, null, &dev_entries);
    defer checks.deinitEnvIssues(a, dev_issues);
    try t.expectEqual(@as(usize, 1), dev_issues.len);
    var env_chk = try checks.evaluateEnvHygiene(a, .{ .os = .linux, .backend = backend, .env_issues = dev_issues });
    defer env_chk.deinit(a);
    try t.expectEqual(checks.Status.fail, env_chk.status);
    try t.expect(std.mem.indexOf(u8, env_chk.summary, "TF_CUDA_DEVICE") != null);
    var inv_gpu_chk = try checks.evaluateGpu(a, invalid_dev_gpu);
    defer inv_gpu_chk.deinit(a);
    try t.expectEqual(checks.Status.fail, inv_gpu_chk.status);
    try t.expect(std.mem.indexOf(u8, inv_gpu_chk.summary, "TF_CUDA_DEVICE") != null);
    var mem_chk = try checks.evaluateMemory(a, .{ .os = .linux, .total_ram_bytes = 64 * gib, .available_ram_bytes = 40 * gib, .gpu_backend = backend });
    defer mem_chk.deinit(a);
    try t.expectEqual(checks.Status.warn, mem_chk.status);

    const oor_cases = [_]struct { csv: []const u8, vis: ?[]const u8, dev: []const u8 }{
        .{ .csv = single_smi, .vis = null, .dev = "1" },
        .{ .csv = smi, .vis = "GPU-22222222", .dev = "1" },
        .{ .csv = smi, .vis = "0,0", .dev = "1" },
        .{ .csv = smi, .vis = null, .dev = "5" },
    };
    for (oor_cases) |c| {
        const g_oor = probes.parseNvidiaSmi(c.csv, c.vis, c.dev, null);
        try t.expect(g_oor.nvidia_smi_found);
        try t.expectEqual(checks.CudaSelectionError.out_of_range, g_oor.nvidia_selection_error);
        try t.expectEqual(checks.BackendKind.cuda, probes.resolveBackend(.linux, g_oor));
        var snap = healthyMacSnapshot();
        snap.os = .linux;
        snap.gpu = g_oor;
        snap.memory = .{ .os = .linux, .total_ram_bytes = 64 * gib, .available_ram_bytes = 40 * gib, .gpu_backend = .cuda };
        var rep_oor = try doctor.evaluate(a, snap);
        defer rep_oor.deinit();
        try t.expectEqual(checks.Status.fail, rep_oor.checks[0].status);
        try t.expect(std.mem.indexOf(u8, rep_oor.checks[0].summary, "TF_CUDA_DEVICE") != null);
        try t.expectEqual(@as(u8, 1), rep_oor.exitCode());
    }
}

test "doctor: memory budget applies backend-specific Metal 2 GiB margin and CUDA/HIP Pool.room(0) ordering" {
    const a = t.allocator;

    const b_default = checks.computeUsableBudget(32 * gib, 24 * gib, false, .cuda, null, null);
    try t.expectEqual(1 * gib, b_default.reserve);
    try t.expectEqual(23 * gib, b_default.usable);
    var r_tier = try checks.evaluateMemory(a, .{
        .os = .linux,
        .total_ram_bytes = 128 * gib,
        .available_ram_bytes = 96 * gib,
        .vram_total_bytes = 32 * gib,
        .vram_available_bytes = 24 * gib,
        .gpu_backend = .cuda,
    });
    defer r_tier.deinit(a);
    try t.expectEqual(checks.Status.ok, r_tier.status);
    try t.expect(std.mem.indexOf(u8, r_tier.summary, "23.0 GiB usable") != null);
    try t.expect(std.mem.indexOf(u8, r_tier.detail.?, "14B-24B compact tier") != null);

    const b_order = checks.computeUsableBudget(48 * gib, 44 * gib, false, .cuda, 2 * gib, 4 * gib);
    try t.expectEqual(4 * gib, b_order.usable);
    var r_order = try checks.evaluateMemory(a, .{
        .os = .linux,
        .total_ram_bytes = 64 * gib,
        .available_ram_bytes = 48 * gib,
        .vram_total_bytes = 48 * gib,
        .vram_available_bytes = 44 * gib,
        .memory_cap_bytes = 4 * gib,
        .memory_reserve_bytes = 2 * gib,
        .gpu_backend = .cuda,
    });
    defer r_order.deinit(a);
    try t.expectEqual(checks.Status.warn, r_order.status);
    try t.expect(std.mem.indexOf(u8, r_order.summary, "4.0 GiB usable") != null);

    var r_metal = try checks.evaluateMemory(a, .{
        .os = .macos,
        .total_ram_bytes = 64 * gib,
        .available_ram_bytes = 10 * gib,
        .vram_total_bytes = 48 * gib,
        .memory_reserve_bytes = 20 * gib,
        .unified_memory = true,
        .gpu_backend = .metal,
    });
    defer r_metal.deinit(a);
    try t.expectEqual(checks.Status.ok, r_metal.status);
    try t.expect(std.mem.indexOf(u8, r_metal.summary, "8.0 GiB usable after 2.0 GiB reserve") != null);

    var r_cuda_unified = try checks.evaluateMemory(a, .{
        .os = .linux,
        .total_ram_bytes = 64 * gib,
        .available_ram_bytes = 10 * gib,
        .vram_total_bytes = 48 * gib,
        .unified_memory = true,
        .gpu_backend = .cuda,
    });
    defer r_cuda_unified.deinit(a);
    try t.expectEqual(checks.Status.fail, r_cuda_unified.status);
    try t.expect(std.mem.indexOf(u8, r_cuda_unified.summary, "3.6 GiB usable") != null);

    var r_busy = try checks.evaluateMemory(a, .{
        .os = .linux,
        .total_ram_bytes = 64 * gib,
        .available_ram_bytes = 40 * gib,
        .vram_total_bytes = 24 * gib,
        .vram_available_bytes = 1 * gib,
        .gpu_backend = .cuda,
    });
    defer r_busy.deinit(a);
    try t.expectEqual(checks.Status.fail, r_busy.status);
}

const GrammarStub = struct {
    var tried_count: usize = 0;
    var ok_suffix: []const u8 = "";
    var bad_abi_suffix: []const u8 = "";
    var saw_relative: bool = false;

    fn reset(ok_s: []const u8, bad_s: []const u8) void {
        tried_count = 0;
        ok_suffix = ok_s;
        bad_abi_suffix = bad_s;
        saw_relative = false;
    }

    fn open(path: []const u8) probes.LibOpenStatus {
        tried_count += 1;
        if (std.mem.indexOfAny(u8, path, "/\\") != null and path[0] != '/' and !std.fs.path.isAbsolute(path)) saw_relative = true;
        if (bad_abi_suffix.len > 0 and std.mem.endsWith(u8, path, bad_abi_suffix)) return .missing_symbols;
        if (ok_suffix.len > 0 and std.mem.endsWith(u8, path, ok_suffix)) return .ok;
        return .open_failed;
    }
};

test "doctor: grammar discovery falls back on open failure, halts on ABI mismatch, and obeys macOS dyld policy" {
    const a = t.allocator;
    const io = t.io;

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "root/bin");
    try tmp.dir.createDirPath(io, "root/lib");
    const bin_dir = try tmp.dir.realPathFileAlloc(io, "root/bin", a);
    defer a.free(bin_dir);

    for ([_]checks.OsKind{ .linux, .windows }) |os| {
        const lib = checks.grammarLibName(os);
        const lib_path = try std.fs.path.join(a, &.{ "root/lib", lib });
        defer a.free(lib_path);
        const bin_path = try std.fs.path.join(a, &.{ "root/bin", lib });
        defer a.free(bin_path);
        try tmp.dir.writeFile(io, .{ .sub_path = lib_path, .data = "" });
        try tmp.dir.writeFile(io, .{ .sub_path = bin_path, .data = "non-empty-stub" });
        const expected_bin = try std.fs.path.join(a, &.{ bin_dir, lib });
        defer a.free(expected_bin);

        GrammarStub.reset(expected_bin, "");
        var p_fallback = try probes.probeGrammarWith(a, io, os, bin_dir, null, null, GrammarStub.open);
        defer p_fallback.deinit();
        try t.expectEqual(checks.GrammarState.usable, p_fallback.info.state);
        try t.expectEqualStrings(expected_bin, p_fallback.info.found_path.?);

        GrammarStub.reset(lib, expected_bin);
        var p_abi = try probes.probeGrammarWith(a, io, os, bin_dir, null, null, GrammarStub.open);
        defer p_abi.deinit();
        try t.expectEqual(checks.GrammarState.found_unusable, p_abi.info.state);
        try t.expectEqual(@as(usize, 1), GrammarStub.tried_count);
        try t.expect(std.mem.indexOf(u8, p_abi.info.load_error.?, "tfg_*") != null);

        GrammarStub.reset("", "");
        var p_all_bad = try probes.probeGrammarWith(a, io, os, bin_dir, null, null, GrammarStub.open);
        defer p_all_bad.deinit();
        try t.expectEqual(checks.GrammarState.found_unusable, p_all_bad.info.state);
        try t.expect(std.mem.indexOf(u8, p_all_bad.info.load_error.?, "empty") != null);

        var p_real = try probes.probeGrammarInDir(a, io, os, bin_dir, null);
        defer p_real.deinit();
        try t.expect(p_real.info.state == .found_unusable or p_real.info.state == .usable);
    }

    const mac_good = try std.fs.path.join(a, &.{ "/opt/good", "libtfgrammar.dylib" });
    defer a.free(mac_good);
    GrammarStub.reset(mac_good, "");
    var p_mac = try probes.probeGrammarWith(a, io, .macos, null, ".:rel/dir:/opt/good", "", GrammarStub.open);
    defer p_mac.deinit();
    try t.expect(!GrammarStub.saw_relative);
    try t.expectEqual(checks.GrammarState.usable, p_mac.info.state);
    try t.expectEqualStrings(mac_good, p_mac.info.found_path.?);

    const mac_default = try std.fs.path.join(a, &.{ "/usr/lib", "libtfgrammar.dylib" });
    defer a.free(mac_default);
    GrammarStub.reset(mac_default, "");
    var p_mac_empty_fb = try probes.probeGrammarWith(a, io, .macos, null, ".:rel", "", GrammarStub.open);
    defer p_mac_empty_fb.deinit();
    try t.expectEqual(checks.GrammarState.missing, p_mac_empty_fb.info.state);
    try t.expectEqual(@as(usize, 0), GrammarStub.tried_count);
}

test "doctor: storage rejects APFS-as-SSD assumption, parses diskutil, and reclaims probe allocations" {
    const a = t.allocator;
    const io = t.io;

    const mac_mounts =
        \\/dev/disk4s1 on /Volumes/UsbDrive (apfs, local, nodev, nosuid, journaled)
        \\//nas/models on /Volumes/Models (smbfs, nodev, nosuid)
    ;
    const apfs = probes.parseMacMountFs(mac_mounts, "/Volumes/UsbDrive/hub");
    try t.expectEqual(checks.FsKind.unknown, apfs.fs);
    try t.expectEqualStrings("/dev/disk4s1", apfs.device);
    try t.expectEqual(checks.FsKind.network, probes.parseMacMountFs(mac_mounts, "/Volumes/Models/qwen").fs);

    try t.expectEqual(checks.FsKind.nvme_ssd, probes.parseDiskutilSolidState("   Protocol:                 Apple Fabric\n   Solid State:              Yes\n"));
    try t.expectEqual(checks.FsKind.hdd, probes.parseDiskutilSolidState("   Protocol:                 USB\n   Solid State:              No\n"));
    try t.expectEqual(checks.FsKind.unknown, probes.parseDiskutilSolidState("   Protocol:                 Disk Image\n"));

    var unknown_apfs = try checks.evaluateStorage(a, .{
        .os = .macos,
        .cache_dir = "/Volumes/UsbDrive/hub",
        .cache_fs = .unknown,
        .cache_free_bytes = 200 * gib,
        .cache_access = .ok,
        .spill_dir = "/Volumes/UsbDrive/spill",
        .spill_fs = .unknown,
        .spill_free_bytes = 200 * gib,
        .spill_access = .ok,
    });
    defer unknown_apfs.deinit(a);
    try t.expectEqual(checks.Status.warn, unknown_apfs.status);

    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "blocker", .data = "x" });
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    const missing_child = try std.fs.path.join(a, &.{ root_abs, "new_cache", "nested" });
    defer a.free(missing_child);
    const blocked_child = try std.fs.path.join(a, &.{ root_abs, "blocker", "sub" });
    defer a.free(blocked_child);

    var vp_ok = try probes.resolveAndProbeStorage(a, io, .linux, "", "", missing_child);
    defer vp_ok.deinit();
    try t.expectEqual(checks.AccessState.ok, vp_ok.volume.access);

    var vp_blk = try probes.resolveAndProbeStorage(a, io, .linux, "", "", blocked_child);
    defer vp_blk.deinit();
    try t.expectEqual(checks.AccessState.not_a_directory, vp_blk.volume.access);

    var tmpfs_fail = try checks.evaluateStorage(a, .{
        .os = .linux,
        .cache_dir = "/data/hub",
        .cache_fs = .nvme_ssd,
        .cache_free_bytes = 100 * gib,
        .cache_access = .ok,
        .spill_dir = "/dev/shm/spill",
        .spill_fs = .tmpfs,
        .spill_free_bytes = 32 * gib,
        .spill_access = .ok,
    });
    defer tmpfs_fail.deinit(a);
    try t.expectEqual(checks.Status.fail, tmpfs_fail.status);
}

test "doctor: canonical environment trimming, masking, scope, HIP cap, reserve bounds, and API key privacy" {
    const a = t.allocator;

    const valid_entries = [_][2][]const u8{
        .{ "TENSORFOLD_PULL_CONNECT_SECONDS", "\t30\t" },
        .{ "TENSORFOLD_PULL_STALL_SECONDS", " \t\n " },
        .{ "TENSORFOLD_TOOL_GRAMMAR", " 1 " },
        .{ "TF_NO_TREES", "" },
        .{ "TF_DRAFT_NODES", "\x07bad" },
        .{ "TF_CUDA_DEVICE", " 1 " },
        .{ "TENSORFOLD_CUDA_MEMORY_LIMIT_GB", " 24.5 " },
        .{ "TENSORFOLD_MEMORY_RESERVE_GIB", " 1.5 " },
    };
    const ok_issues = try checks.inspectEnvEntries(a, .linux, .cuda, false, 32 * gib, &valid_entries);
    defer checks.deinitEnvIssues(a, ok_issues);
    try t.expectEqual(@as(usize, 0), ok_issues.len);

    const out_of_scope = [_][2][]const u8{.{ "TF_CUDA_DEVICE", "\x07bad" }};
    const mac_issues = try checks.inspectEnvEntries(a, .macos, .metal, true, 64 * gib, &out_of_scope);
    defer checks.deinitEnvIssues(a, mac_issues);
    try t.expectEqual(@as(usize, 0), mac_issues.len);

    const bad_hip = [_][2][]const u8{
        .{ "TENSORFOLD_HIP_MEMORY_LIMIT_GB", "0" },
        .{ "TENSORFOLD_MEMORY_RESERVE_GIB", "0.1" },
    };
    const hip_issues = try checks.inspectEnvEntries(a, .linux, .rocm, false, 24 * gib, &bad_hip);
    defer checks.deinitEnvIssues(a, hip_issues);
    try t.expectEqual(@as(usize, 2), hip_issues.len);

    const tab_budget = [_][2][]const u8{
        .{ "TENSORFOLD_MEMORY_RESERVE_GIB", "\t" },
        .{ "TENSORFOLD_CUDA_MEMORY_LIMIT_GB", "\t" },
    };
    const tab_cuda_issues = try checks.inspectEnvEntries(a, .linux, .cuda, false, 32 * gib, &tab_budget);
    defer checks.deinitEnvIssues(a, tab_cuda_issues);
    try t.expectEqual(@as(usize, 2), tab_cuda_issues.len);

    const tab_hip = [_][2][]const u8{.{ "TENSORFOLD_HIP_MEMORY_LIMIT_GB", "\t" }};
    const tab_hip_issues = try checks.inspectEnvEntries(a, .linux, .rocm, false, 24 * gib, &tab_hip);
    defer checks.deinitEnvIssues(a, tab_hip_issues);
    try t.expectEqual(@as(usize, 1), tab_hip_issues.len);

    const space_default = [_][2][]const u8{
        .{ "TENSORFOLD_MEMORY_RESERVE_GIB", "   " },
        .{ "TENSORFOLD_HIP_MEMORY_LIMIT_GB", "0" },
    };
    const cuda_hip0_issues = try checks.inspectEnvEntries(a, .linux, .cuda, false, 32 * gib, &space_default);
    defer checks.deinitEnvIssues(a, cuda_hip0_issues);
    try t.expectEqual(@as(usize, 0), cuda_hip0_issues.len);

    const bad_unified_res = [_][2][]const u8{.{ "TENSORFOLD_MEMORY_RESERVE_GIB", "1.5" }};
    const uni_issues = try checks.inspectEnvEntries(a, .linux, .cuda, true, 128 * gib, &bad_unified_res);
    defer checks.deinitEnvIssues(a, uni_issues);
    try t.expectEqual(@as(usize, 1), uni_issues.len);

    const over_total_res = [_][2][]const u8{.{ "TENSORFOLD_MEMORY_RESERVE_GIB", "40" }};
    const over_issues = try checks.inspectEnvEntries(a, .linux, .cuda, false, 24 * gib, &over_total_res);
    defer checks.deinitEnvIssues(a, over_issues);
    try t.expectEqual(@as(usize, 1), over_issues.len);

    const key_bad = checks.validateApiKey("secret_val_with space");
    try t.expect(!key_bad.valid);
    var env_res = try checks.evaluateEnvHygiene(a, .{
        .os = .linux,
        .api_key_set = true,
        .api_key_valid = false,
        .api_key_issue = key_bad.reason,
    });
    defer env_res.deinit(a);
    try t.expectEqual(checks.Status.fail, env_res.status);
    try t.expect(std.mem.indexOf(u8, env_res.summary, "secret_val") == null);

    try t.expect(checks.noProxyBypassesLoopback("localhost,127.0.0.1,api.example.test"));
    try t.expect(!checks.noProxyBypassesLoopback("proxy.example.invalid"));
}

test "doctor: PowerShell/POSIX quoting, CLI flags, and live local probe leak-free smoke" {
    const a = t.allocator;
    const io = t.io;

    const w_dollar = try checks.shellQuoteAlloc(a, .windows, "D:\\Models\\$draft");
    defer a.free(w_dollar);
    try t.expectEqualStrings("'D:\\Models\\$draft'", w_dollar);

    const w_pct = try checks.shellQuoteAlloc(a, .windows, "D:\\Models\\%TEMP%");
    defer a.free(w_pct);
    try t.expectEqualStrings("'D:\\Models\\%TEMP%'", w_pct);

    const w_apos = try checks.shellQuoteAlloc(a, .windows, "D:\\Models\\a'b");
    defer a.free(w_apos);
    try t.expectEqualStrings("'D:\\Models\\a''b'", w_apos);

    const w_at = try checks.shellQuoteAlloc(a, .windows, "@splat");
    defer a.free(w_at);
    try t.expectEqualStrings("'@splat'", w_at);

    const p_mix = try checks.shellQuoteAlloc(a, .linux, "/tmp/a'b $x");
    defer a.free(p_mix);
    try t.expectEqualStrings("'/tmp/a'\\''b $x'", p_mix);

    try t.expect(doctor.parseArgs(&.{ "--port", "0" }) == null);
    try t.expect(doctor.parseArgs(&.{"--unknown"}) == null);
    const opts = doctor.parseArgs(&.{ "--json", "--port", "9090" }).?;
    try t.expect(opts.json);
    try t.expectEqual(@as(u16, 9090), opts.port);

    var wide_buf: [1024:0]u16 = undefined;
    try t.expect(probes.encodeWindowsWidePath(&wide_buf, "C:\\Models\\tfgrammar.dll") != null);
    const max_ok: [1023]u8 = @splat('a');
    try t.expectEqual(@as(usize, 1023), probes.encodeWindowsWidePath(&wide_buf, &max_ok).?.len);
    const too_long: [1024]u8 = @splat('a');
    try t.expectEqual(@as(?[:0]u16, null), probes.encodeWindowsWidePath(&wide_buf, &too_long));
    const way_too_long: [1500]u8 = @splat('b');
    try t.expectEqual(@as(?[:0]u16, null), probes.encodeWindowsWidePath(&wide_buf, &way_too_long));

    if (comptime builtin.os.tag == .linux) {
        const st_info = try std.Io.Dir.cwd().statFile(io, "/proc/self/status", .{});
        try t.expectEqual(@as(u64, 0), st_info.size);
        const proc_status = probes.readSmallFileAlloc(a, io, "/proc/self/status").?;
        defer a.free(proc_status);
        try t.expect(std.mem.indexOf(u8, proc_status, "Groups:") != null);
        const etc_group = probes.readSmallFileAlloc(a, io, "/etc/group").?;
        defer a.free(etc_group);
        _ = probes.parseLinuxGroups(proc_status, etc_group);

        const proc_mounts = probes.readSmallFileAlloc(a, io, "/proc/self/mounts").?;
        defer a.free(proc_mounts);
        try t.expect(proc_mounts.len > 0);
        const root_m = try probes.parseMountFs(a, proc_mounts, "/");
        try t.expect(root_m.device.len > 0);

        const proc_mem = probes.readSmallFileAlloc(a, io, "/proc/meminfo").?;
        defer a.free(proc_mem);
        const parsed_mem = probes.parseMeminfo(proc_mem);
        try t.expect(parsed_mem.total_ram_bytes != null);
        try t.expect(parsed_mem.available_ram_bytes != null);
    }

    var owned = try probes.collectLocal(a, io, null, .{ .port = 0 });
    defer owned.deinit();
    if (comptime builtin.os.tag == .linux) try t.expect(owned.snapshot.memory.available_ram_bytes != null);
    var rep = try doctor.evaluate(a, owned.snapshot);
    defer rep.deinit();
    try t.expectEqual(@as(u32, 5), rep.ok_count + rep.warn_count + rep.fail_count);
}

test "doctor: rendered human and JSON reports include macOS APFS purgeable capacity detail" {
    const a = t.allocator;
    var snap = healthyMacSnapshot();
    snap.storage.cache_free_bytes = 180 * gib;
    snap.storage.cache_raw_free_bytes = 4 * gib;
    snap.storage.cache_apfs_important_bytes = 180 * gib;
    snap.storage.spill_free_bytes = 180 * gib;
    snap.storage.spill_raw_free_bytes = 4 * gib;
    snap.storage.spill_apfs_important_bytes = 180 * gib;
    var rep = try doctor.evaluate(a, snap);
    defer rep.deinit();
    try t.expectEqual(@as(u8, 0), rep.exitCode());
    var human: std.Io.Writer.Allocating = .init(a);
    defer human.deinit();
    try doctor.renderHuman(rep, &human.writer);
    try t.expect(std.mem.indexOf(u8, human.written(), "raw 4.0 GiB") != null);
    try t.expect(std.mem.indexOf(u8, human.written(), "APFS important-available 180.0 GiB") != null);
    try t.expect(std.mem.indexOf(u8, human.written(), "176.0 GiB purgeable") != null);
    const json = try doctor.renderJsonAlloc(a, rep);
    defer a.free(json);
    try t.expect(std.mem.indexOf(u8, json, "APFS important-available 180.0 GiB") != null);
}

test "doctor distinguishes CUDA API compatibility from the NVIDIA release" {
    const a = t.allocator;
    var gpu: checks.GpuInfo = .{ .os = .linux, .cuda_driver_api = 13000, .nvidia_gpu_count = 1, .nvidia_gpu_name = "NVIDIA GB10", .nvidia_unified_memory = true };
    try t.expectEqual(checks.BackendKind.cuda, probes.resolveBackend(.linux, gpu));
    var unknown = try checks.evaluateGpu(a, gpu);
    defer unknown.deinit(a);
    try t.expectEqual(checks.Status.warn, unknown.status);
    gpu.nvidia_driver_version = "580.196.07";
    var ready = try checks.evaluateGpu(a, gpu);
    defer ready.deinit(a);
    try t.expectEqual(checks.Status.ok, ready.status);
    gpu.cuda_driver_api = 12090;
    var old = try checks.evaluateGpu(a, gpu);
    defer old.deinit(a);
    try t.expectEqual(checks.Status.fail, old.status);
}

test "doctor fails when the CUDA driver rejects initialization" {
    const a = t.allocator;
    var result = try checks.evaluateGpu(a, .{ .os = .linux, .cuda_init_error = 803 });
    defer result.deinit(a);
    try t.expectEqual(checks.Status.fail, result.status);
}
