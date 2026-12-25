//! Injectable diagnostic check types and pure evaluators for `tensorfold doctor`.
const std = @import("std");
pub const env = @import("doctor_env.zig");
const Allocator = std.mem.Allocator;

pub const gib = env.gib;
pub const min_nvidia_driver_major: u32 = 580;
pub const min_free_disk_warn_bytes: u64 = 20 * gib;
pub const min_free_disk_fail_bytes: u64 = 2 * gib;
pub const metal_reserve_margin_bytes = env.metal_reserve_margin_bytes;

pub const OsKind = env.OsKind;
pub const BackendKind = env.BackendKind;
pub const EnvIssueKind = env.EnvIssueKind;
pub const EnvIssue = env.EnvIssue;
pub const ApiKeyValidation = env.ApiKeyValidation;
pub const deinitEnvIssues = env.deinitEnvIssues;
pub const shellQuoteAlloc = env.shellQuoteAlloc;
pub const validateApiKey = env.validateApiKey;
pub const noProxyBypassesLoopback = env.noProxyBypassesLoopback;
pub const parsePositiveGibBytes = env.parsePositiveGibBytes;
pub const parseReserveGibBytes = env.parseReserveGibBytes;
pub const inspectEnvEntries = env.inspectEnvEntries;
pub const defaultMacGpuLimit = env.defaultMacGpuLimit;
pub const defaultReserveBytes = env.defaultReserveBytes;
pub const computeUsableBudget = env.computeUsableBudget;
pub const recommendMemoryTier = env.recommendMemoryTier;

pub const FsKind = enum { nvme_ssd, hdd, tmpfs, ramfs, network, fuse, unknown };
pub const AccessState = enum { ok, access_denied, not_a_directory, probe_failed };
pub const GrammarState = enum { usable, found_unusable, missing, unverified };
pub const CudaSelectionError = enum { none, invalid_value, out_of_range };

pub const Status = enum {
    ok,
    warn,
    fail,

    pub fn tag(self: Status) []const u8 {
        return switch (self) {
            .ok => "[OK]",
            .warn => "[WARN]",
            .fail => "[FAIL]",
        };
    }

    pub fn jsonName(self: Status) []const u8 {
        return @tagName(self);
    }
};

pub const CheckId = enum {
    gpu_driver,
    grammar_library,
    memory_headroom,
    storage_spill,
    env_hygiene,

    pub fn id(self: CheckId) []const u8 {
        return @tagName(self);
    }

    pub fn title(self: CheckId) []const u8 {
        return switch (self) {
            .gpu_driver => "GPU & Driver",
            .grammar_library => "Grammar library",
            .memory_headroom => "Memory headroom",
            .storage_spill => "Storage & Spill",
            .env_hygiene => "Local port & Env",
        };
    }
};

pub const CheckResult = struct {
    id: CheckId,
    status: Status,
    summary: []const u8,
    detail: ?[]const u8 = null,
    fix: ?[]const u8 = null,

    pub fn deinit(self: *CheckResult, a: Allocator) void {
        a.free(self.summary);
        if (self.detail) |d| a.free(d);
        if (self.fix) |f| a.free(f);
        self.* = undefined;
    }
};

pub const GpuInfo = struct {
    os: OsKind = .linux,
    arch_arm64: ?bool = null,
    metal_device_detected: ?bool = null,
    metal_gpu_cores: u32 = 0,
    macos_major: u16 = 0,
    macos_minor: u16 = 0,
    metal4_available: ?bool = null,
    apple_chip: []const u8 = "",
    cuda_init_error: ?c_int = null,
    cuda_driver_api: ?c_int = null,
    nvidia_smi_found: bool = false,
    nvidia_gpu_name: []const u8 = "",
    nvidia_gpu_count: u32 = 0,
    nvidia_vram_mib: u64 = 0,
    nvidia_vram_free_mib: ?u64 = null,
    nvidia_unified_memory: bool = false,
    nvidia_selection_error: CudaSelectionError = .none,
    nvidia_requested_device: ?u32 = null,
    nvidia_driver_version: []const u8 = "",
    rocm_hip_found: bool = false,
    rocm_kfd_exists: bool = false,
    rocm_kfd_accessible: bool = false,
    rocm_in_render_group: bool = false,
    rocm_in_video_group: bool = false,
    rocm_gpu_name: []const u8 = "",
    vulkan_available: bool = false,
    vulkan_device_name: []const u8 = "",
};

pub const GrammarInfo = struct {
    os: OsKind = .linux,
    library_name: []const u8 = "",
    state: GrammarState = .missing,
    found_path: ?[]const u8 = null,
    load_error: ?[]const u8 = null,
    exe_dir: []const u8 = "",
};

pub const MemoryInfo = struct {
    os: OsKind = .linux,
    total_ram_bytes: ?u64 = null,
    available_ram_bytes: ?u64 = null,
    swap_total_bytes: u64 = 0,
    swap_free_bytes: u64 = 0,
    unified_memory: bool = false,
    vram_total_bytes: ?u64 = null,
    vram_available_bytes: ?u64 = null,
    memory_cap_bytes: ?u64 = null,
    memory_reserve_bytes: ?u64 = null,
    gpu_backend: BackendKind = .none,
};

pub const StorageInfo = struct {
    os: OsKind = .linux,
    cache_dir: []const u8 = "",
    cache_fs: FsKind = .unknown,
    cache_free_bytes: ?u64 = null,
    cache_raw_free_bytes: ?u64 = null,
    cache_apfs_important_bytes: ?u64 = null,
    cache_access: AccessState = .ok,
    spill_dir: []const u8 = "",
    spill_fs: FsKind = .unknown,
    spill_free_bytes: ?u64 = null,
    spill_raw_free_bytes: ?u64 = null,
    spill_apfs_important_bytes: ?u64 = null,
    spill_access: AccessState = .ok,
};

pub const EnvHygieneInfo = struct {
    os: OsKind = .linux,
    backend: BackendKind = .none,
    port: u16 = 8080,
    port_available: ?bool = null,
    api_key_set: bool = false,
    api_key_valid: bool = true,
    api_key_issue: []const u8 = "",
    http_proxy_set: bool = false,
    https_proxy_set: bool = false,
    all_proxy_set: bool = false,
    no_proxy_value: []const u8 = "",
    env_issues: []const EnvIssue = &.{},
};

pub const Snapshot = struct {
    os: OsKind = .linux,
    gpu: GpuInfo = .{},
    grammar: GrammarInfo = .{},
    memory: MemoryInfo = .{},
    storage: StorageInfo = .{},
    env: EnvHygieneInfo = .{},
};

fn ownedResult(a: Allocator, id: CheckId, status: Status, summary: []const u8, detail: ?[]const u8, fix: ?[]const u8) Allocator.Error!CheckResult {
    const s = try a.dupe(u8, summary);
    errdefer a.free(s);
    const d = if (detail) |x| try a.dupe(u8, x) else null;
    errdefer if (d) |x| a.free(x);
    const f = if (fix) |x| try a.dupe(u8, x) else null;
    return .{ .id = id, .status = status, .summary = s, .detail = d, .fix = f };
}

/// Platform filename for the optional grammar runtime library.
pub fn grammarLibName(os: OsKind) []const u8 {
    return switch (os) {
        .macos => "libtfgrammar.dylib",
        .windows => "tfgrammar.dll",
        else => "libtfgrammar.so",
    };
}

/// Parses the leading major version integer from a driver string such as "580.65.06".
pub fn parseDriverMajor(version: []const u8) ?u32 {
    const trimmed = std.mem.trim(u8, version, " \t\r\n");
    if (trimmed.len == 0 or !std.ascii.isDigit(trimmed[0])) return null;
    var end: usize = 0;
    while (end < trimmed.len and std.ascii.isDigit(trimmed[end])) end += 1;
    return std.fmt.parseInt(u32, trimmed[0..end], 10) catch null;
}

fn cudaDriverUpgradeFix(os: OsKind) []const u8 {
    return switch (os) {
        .windows => "Install NVIDIA Game Ready or Studio driver R580+ (CUDA 13.0) from nvidia.com/drivers, then reboot",
        .linux => "Install NVIDIA driver R580+ (CUDA 13.0) via your distro driver packages or NVIDIA installer, then reboot",
        else => "Install NVIDIA driver R580+ (CUDA 13.0) for your platform and re-run `tensorfold doctor`",
    };
}

/// Evaluates GPU and driver readiness for Metal, CUDA, ROCm, or Vulkan fallback.
pub fn evaluateGpu(a: Allocator, g: GpuInfo) Allocator.Error!CheckResult {
    if (g.os == .macos) {
        if (g.arch_arm64 == false) {
            return ownedResult(a, .gpu_driver, .fail, "Intel Mac detected; native Metal kernels require Apple Silicon (arm64)", null, "Run on Apple Silicon (M1-M5), or start Qwen3.5-2B with `--backend cpu`");
        }
        if (g.metal_device_detected == false) {
            return ownedResult(a, .gpu_driver, .fail, "No compatible Apple Metal GPU device detected on this macOS host", null, "Verify Metal hardware with `system_profiler SPDisplaysDataType` (headless VMs lack Metal)");
        }
        if (g.arch_arm64 == null or g.metal_device_detected == null) {
            return ownedResult(a, .gpu_driver, .warn, "macOS detected, but Apple Silicon Metal hardware readiness could not be confirmed", null, "Run `ioreg -r -c AGXAccelerator -d 1` and `system_profiler SPDisplaysDataType` to verify Metal support");
        }
        const chip = if (g.apple_chip.len > 0) g.apple_chip else "Apple Silicon";
        if (g.metal4_available == true and g.macos_major >= 26) {
            const msg = try std.fmt.allocPrint(a, "Metal 4 ready on {s} ({d} GPU cores, macOS {d}.{d})", .{ chip, g.metal_gpu_cores, g.macos_major, g.macos_minor });
            defer a.free(msg);
            return ownedResult(a, .gpu_driver, .ok, msg, null, null);
        }
        if (g.macos_major > 0 and g.macos_major < 14) {
            const msg = try std.fmt.allocPrint(a, "Metal detected on {s} (macOS {d}.{d}); older macOS release", .{ chip, g.macos_major, g.macos_minor });
            defer a.free(msg);
            return ownedResult(a, .gpu_driver, .warn, msg, null, "Upgrade macOS (macOS 26+ enables Metal 4 acceleration on supported Apple Silicon)");
        }
        const msg = try std.fmt.allocPrint(a, "Metal ready on {s} ({d} GPU cores)", .{ chip, g.metal_gpu_cores });
        defer a.free(msg);
        const det = if (g.macos_major > 0) try std.fmt.allocPrint(a, "macOS {d}.{d} detected; macOS 26+ unlocks Metal 4 kernels", .{ g.macos_major, g.macos_minor }) else null;
        defer if (det) |d| a.free(d);
        return ownedResult(a, .gpu_driver, .ok, msg, det, null);
    }

    if (g.cuda_init_error) |code| {
        if (!g.rocm_hip_found) {
            const msg = try std.fmt.allocPrint(a, "CUDA initialization failed (cuInit error {d})", .{code});
            defer a.free(msg);
            return ownedResult(a, .gpu_driver, .fail, msg, null, "Check GPU access and that the NVIDIA kernel module and driver libraries match");
        }
    }
    if ((g.nvidia_smi_found or g.cuda_driver_api != null) and g.nvidia_gpu_count > 0) {
        const name = if (g.nvidia_gpu_name.len > 0) g.nvidia_gpu_name else "NVIDIA GPU";
        if (g.nvidia_selection_error == .out_of_range) {
            const req = g.nvidia_requested_device orelse g.nvidia_gpu_count;
            const msg = try std.fmt.allocPrint(a, "TF_CUDA_DEVICE={d} is out of range for {d} visible NVIDIA GPU(s)", .{ req, g.nvidia_gpu_count });
            defer a.free(msg);
            const fix = if (g.nvidia_gpu_count > 1)
                try std.fmt.allocPrint(a, "Unset `TF_CUDA_DEVICE` or choose a visible ordinal in 0..{d}", .{g.nvidia_gpu_count - 1})
            else
                try a.dupe(u8, "Unset `TF_CUDA_DEVICE` or set `TF_CUDA_DEVICE=0`");
            defer a.free(fix);
            return ownedResult(a, .gpu_driver, .fail, msg, null, fix);
        }
        if (g.nvidia_selection_error == .invalid_value) {
            return ownedResult(a, .gpu_driver, .fail, "TF_CUDA_DEVICE is invalid; CUDA device selection failed", null, "Unset `TF_CUDA_DEVICE` or set it to a valid GPU ordinal (for example, `TF_CUDA_DEVICE=0`)");
        }
        if (g.cuda_driver_api) |api| {
            if (api < 13000 or parseDriverMajor(g.nvidia_driver_version) == null) {
                const msg = try std.fmt.allocPrint(a, "{s} reports CUDA driver API {d}.{d}, {s}", .{ name, @divTrunc(api, 1000), @divTrunc(@mod(api, 1000), 10), if (api < 13000) "below required CUDA 13.0" else "NVIDIA driver release unknown" });
                defer a.free(msg);
                return ownedResult(a, .gpu_driver, if (api < 13000) .fail else .warn, msg, null, "Verify NVIDIA driver R580 or newer is installed");
            }
        }
        if (parseDriverMajor(g.nvidia_driver_version)) |major| {
            if (major < min_nvidia_driver_major) {
                const msg = try std.fmt.allocPrint(a, "NVIDIA driver {s} on {s} is below required R580 (CUDA 13.0)", .{ g.nvidia_driver_version, name });
                defer a.free(msg);
                return ownedResult(a, .gpu_driver, .fail, msg, null, cudaDriverUpgradeFix(g.os));
            }
            const mem_lbl = if (g.nvidia_vram_mib > 0)
                try std.fmt.allocPrint(a, "{d:.1} GiB VRAM", .{@as(f64, @floatFromInt(g.nvidia_vram_mib)) / 1024.0})
            else if (g.nvidia_unified_memory)
                try a.dupe(u8, "unified memory")
            else
                try a.dupe(u8, "VRAM unmeasured");
            defer a.free(mem_lbl);
            const msg = try std.fmt.allocPrint(a, "CUDA ready: {d}x {s} ({s}), driver {s} (>= R580)", .{ g.nvidia_gpu_count, name, mem_lbl, g.nvidia_driver_version });
            defer a.free(msg);
            return ownedResult(a, .gpu_driver, .ok, msg, null, null);
        }
        const msg = try std.fmt.allocPrint(a, "NVIDIA {s} found, but driver version could not be read", .{name});
        defer a.free(msg);
        return ownedResult(a, .gpu_driver, .warn, msg, null, "Run `nvidia-smi` and verify NVIDIA driver R580 or newer is installed");
    }

    if (g.rocm_hip_found or g.rocm_kfd_exists) {
        const gpu = if (g.rocm_gpu_name.len > 0) g.rocm_gpu_name else "AMD ROCm GPU";
        if (!g.rocm_hip_found) {
            const msg = try std.fmt.allocPrint(a, "AMD /dev/kfd found for {s}, but libamdhip64 is missing", .{gpu});
            defer a.free(msg);
            return ownedResult(a, .gpu_driver, .fail, msg, null, "Install the ROCm HIP runtime (rocm-hip-runtime) so libamdhip64.so is on the loader path");
        }
        if (g.os == .linux and (!g.rocm_kfd_accessible or !g.rocm_in_render_group or !g.rocm_in_video_group)) {
            const msg = try std.fmt.allocPrint(a, "ROCm libamdhip64 found for {s}, but /dev/kfd or render/video group access is missing", .{gpu});
            defer a.free(msg);
            return ownedResult(a, .gpu_driver, .fail, msg, null, "Run `sudo usermod -aG render,video $USER` and log out/in to enable /dev/kfd access");
        }
        const msg = try std.fmt.allocPrint(a, "ROCm HIP ready on {s} (libamdhip64 + /dev/kfd)", .{gpu});
        defer a.free(msg);
        return ownedResult(a, .gpu_driver, .ok, msg, null, null);
    }

    if (g.vulkan_available) {
        const dev = if (g.vulkan_device_name.len > 0) g.vulkan_device_name else "Vulkan device";
        const msg = try std.fmt.allocPrint(a, "Vulkan fallback active ({s}); no native Metal/CUDA/ROCm driver found", .{dev});
        defer a.free(msg);
        return ownedResult(a, .gpu_driver, .warn, msg, null, "Pass `--backend vulkan`, or install NVIDIA R580+ / AMD ROCm drivers for native kernels");
    }

    return ownedResult(a, .gpu_driver, .fail, "No supported GPU runtime detected (Metal, NVIDIA CUDA R580+, AMD ROCm, or Vulkan)", null, "Install GPU drivers (NVIDIA R580+, AMD ROCm with render/video groups, or Vulkan ICD) and re-run `tensorfold doctor`");
}

/// Evaluates loadability and ABI readiness of the optional grammar runtime (`libtfgrammar`).
pub fn evaluateGrammar(a: Allocator, g: GrammarInfo) Allocator.Error!CheckResult {
    const name = if (g.library_name.len > 0) g.library_name else grammarLibName(g.os);
    switch (g.state) {
        .usable => {
            const loc = g.found_path orelse "system loader path";
            const msg = try std.fmt.allocPrint(a, "{s} loaded and ABI verified ({s})", .{ name, loc });
            defer a.free(msg);
            return ownedResult(a, .grammar_library, .ok, msg, null, null);
        },
        .found_unusable => {
            const loc = g.found_path orelse name;
            const why = g.load_error orelse "failed to load or missing required tfg_* symbols";
            const msg = try std.fmt.allocPrint(a, "{s} at {s} is unusable ({s}); structured output and required tool calls will fail with HTTP 400", .{ name, loc, why });
            defer a.free(msg);
            return ownedResult(a, .grammar_library, .warn, msg, null, "Replace it with the matching release archive lib/ directory beside tensorfold, or rebuild via `zig build grammar -Dxgrammar=DIR`");
        },
        .unverified => {
            const msg = try std.fmt.allocPrint(a, "{s} was not found beside tensorfold and dynamic loader search could not be verified in this build", .{name});
            defer a.free(msg);
            return ownedResult(a, .grammar_library, .warn, msg, null, "Place the matching release archive lib/ directory beside tensorfold, or verify structured output with a release build");
        },
        .missing => {
            const msg = try std.fmt.allocPrint(a, "{s} missing; structured output and required tool calls will fail with HTTP 400", .{name});
            defer a.free(msg);
            return ownedResult(a, .grammar_library, .warn, msg, null, "Restore the matching release archive lib/ directory beside tensorfold, or run `zig build grammar -Dxgrammar=DIR`");
        },
    }
}

/// Evaluates measured available host RAM, VRAM, unified memory, runtime reserve/cap, and model tier.
pub fn evaluateMemory(a: Allocator, m: MemoryInfo) Allocator.Error!CheckResult {
    const f_gib = @as(f64, @floatFromInt(gib));
    if (m.total_ram_bytes == null and m.vram_total_bytes == null) {
        return ownedResult(a, .memory_headroom, .warn, "Could not determine system RAM or GPU memory headroom", null, "Verify OS memory reporting and run `tensorfold fit <model>` before serving");
    }

    const discrete_gpu = !m.unified_memory and (m.gpu_backend == .cuda or m.gpu_backend == .rocm or m.gpu_backend == .vulkan);
    if (discrete_gpu and m.vram_available_bytes == null) {
        const ram_note = if (m.total_ram_bytes) |tr| try std.fmt.allocPrint(a, "Host RAM {d:.1} GiB", .{@as(f64, @floatFromInt(tr)) / f_gib}) else try a.dupe(u8, "Host RAM unknown");
        defer a.free(ram_note);
        const msg = if (m.vram_total_bytes) |vt|
            try std.fmt.allocPrint(a, "{s}; GPU VRAM {d:.1} GiB total (available VRAM unmeasured)", .{ ram_note, @as(f64, @floatFromInt(vt)) / f_gib })
        else
            try std.fmt.allocPrint(a, "{s}; {s} device VRAM could not be measured", .{ ram_note, @tagName(m.gpu_backend) });
        defer a.free(msg);
        return ownedResult(a, .memory_headroom, .warn, msg, null, "Check free GPU memory (`nvidia-smi` or `rocm-smi`) and run `tensorfold fit <model>` before serving");
    }

    if (m.unified_memory and m.available_ram_bytes == null) {
        const msg = try std.fmt.allocPrint(a, "{d:.1} GiB unified memory (available headroom unmeasured)", .{@as(f64, @floatFromInt(m.total_ram_bytes orelse 0)) / f_gib});
        defer a.free(msg);
        return ownedResult(a, .memory_headroom, .warn, msg, null, "Check free memory in Activity Monitor or `vm_stat`, and run `tensorfold fit <model>`");
    }

    if (!discrete_gpu and !m.unified_memory and m.available_ram_bytes == null) {
        const msg = try std.fmt.allocPrint(a, "{d:.1} GiB RAM (available RAM unmeasured)", .{@as(f64, @floatFromInt(m.total_ram_bytes orelse 0)) / f_gib});
        defer a.free(msg);
        return ownedResult(a, .memory_headroom, .warn, msg, null, "Verify free system memory and run `tensorfold fit <model>` before serving");
    }

    const budget = blk: {
        if (discrete_gpu) {
            const total = m.vram_total_bytes orelse m.vram_available_bytes.?;
            break :blk computeUsableBudget(total, m.vram_available_bytes.?, false, m.gpu_backend, m.memory_reserve_bytes, m.memory_cap_bytes);
        }
        if (m.unified_memory) {
            const total = m.total_ram_bytes orelse 0;
            const wired = m.vram_total_bytes orelse if (m.os == .macos) defaultMacGpuLimit(total) else total * 3 / 4;
            const limiting_free = @min(wired, m.available_ram_bytes.?);
            break :blk computeUsableBudget(total, limiting_free, true, m.gpu_backend, m.memory_reserve_bytes, m.memory_cap_bytes);
        }
        const total = m.total_ram_bytes orelse m.available_ram_bytes.?;
        break :blk computeUsableBudget(total, m.available_ram_bytes.?, true, m.gpu_backend, m.memory_reserve_bytes, m.memory_cap_bytes);
    };
    const usable_gib = budget.usable / gib;
    const tier = recommendMemoryTier(usable_gib, m.gpu_backend);

    const ram_part = if (m.total_ram_bytes) |tr|
        if (m.available_ram_bytes) |ar|
            try std.fmt.allocPrint(a, "{d:.1} GiB RAM ({d:.1} GiB free)", .{ @as(f64, @floatFromInt(tr)) / f_gib, @as(f64, @floatFromInt(ar)) / f_gib })
        else
            try std.fmt.allocPrint(a, "{d:.1} GiB RAM (free unknown)", .{@as(f64, @floatFromInt(tr)) / f_gib})
    else
        try a.dupe(u8, "RAM unknown");
    defer a.free(ram_part);

    const summary = if (m.unified_memory)
        try std.fmt.allocPrint(a, "{d:.1} GiB unified memory ({d:.1} GiB free, {d:.1} GiB usable after {d:.1} GiB reserve)", .{ @as(f64, @floatFromInt(m.total_ram_bytes orelse 0)) / f_gib, @as(f64, @floatFromInt(m.available_ram_bytes.?)) / f_gib, @as(f64, @floatFromInt(budget.usable)) / f_gib, @as(f64, @floatFromInt(budget.reserve)) / f_gib })
    else if (discrete_gpu)
        try std.fmt.allocPrint(a, "{s}, {d:.1}/{d:.1} GiB VRAM free ({d:.1} GiB usable after {d:.1} GiB reserve)", .{ ram_part, @as(f64, @floatFromInt(m.vram_available_bytes.?)) / f_gib, @as(f64, @floatFromInt(m.vram_total_bytes orelse m.vram_available_bytes.?)) / f_gib, @as(f64, @floatFromInt(budget.usable)) / f_gib, @as(f64, @floatFromInt(budget.reserve)) / f_gib })
    else
        try std.fmt.allocPrint(a, "{s} ({d:.1} GiB usable after {d:.1} GiB reserve)", .{ ram_part, @as(f64, @floatFromInt(budget.usable)) / f_gib, @as(f64, @floatFromInt(budget.reserve)) / f_gib });
    defer a.free(summary);

    const detail = if (m.swap_total_bytes > 0)
        try std.fmt.allocPrint(a, "Fits comfortably: {s}; swap {d:.1} GiB", .{ tier, @as(f64, @floatFromInt(m.swap_total_bytes)) / f_gib })
    else
        try std.fmt.allocPrint(a, "Fits comfortably: {s}", .{tier});
    defer a.free(detail);

    if (usable_gib < 4) {
        const fix = if (discrete_gpu)
            "Under 4 GiB usable GPU VRAM; close other GPU processes (`nvidia-smi`/`rocm-smi`) or raise memory limits"
        else
            "Under 4 GiB usable memory; close memory-heavy apps or run `tensorfold run mlx-community/Qwen3.5-2B-MLX-4bit --context 4096`";
        return ownedResult(a, .memory_headroom, .fail, summary, detail, fix);
    }
    if (usable_gib < 8) {
        return ownedResult(a, .memory_headroom, .warn, summary, detail, "Limited usable memory (< 8 GiB); start with `tensorfold run mlx-community/Qwen3.5-2B-MLX-4bit --context 4096`");
    }
    if (m.available_ram_bytes) |ar| if (m.total_ram_bytes) |tr| {
        if (ar < 4 * gib and tr >= 16 * gib) {
            return ownedResult(a, .memory_headroom, .warn, summary, detail, "Under 4 GiB free host RAM right now; close memory-heavy apps before loading a checkpoint");
        }
    };
    return ownedResult(a, .memory_headroom, .ok, summary, detail, null);
}

fn slowMountLabel(fs: FsKind) ?[]const u8 {
    return switch (fs) {
        .hdd => "HDD (rotational disk)",
        .network => "network filesystem (NFS/SMB)",
        .fuse => "FUSE filesystem",
        else => null,
    };
}

fn spillMoveFix(os: OsKind) []const u8 {
    return if (os == .windows)
        "Point spill to a local NTFS SSD/NVMe folder with `--prompt-cache-disk <local-ssd-dir>` and verify via `tensorfold doctor --spill-dir <local-ssd-dir>`"
    else
        "Point spill to a local SSD/NVMe directory with `--prompt-cache-disk <local-ssd-dir>` and verify via `tensorfold doctor --spill-dir <local-ssd-dir>`";
}

fn cacheMoveFix(os: OsKind) []const u8 {
    return if (os == .windows)
        "Set `HF_HUB_CACHE` to a local NTFS SSD/NVMe folder and verify via `tensorfold doctor --cache-dir <local-ssd-dir>`"
    else
        "Set `HF_HUB_CACHE` to a local SSD/NVMe directory and verify via `tensorfold doctor --cache-dir <local-ssd-dir>`";
}

/// Evaluates model cache and spill directory filesystem safety, access, and free space.
pub fn evaluateStorage(a: Allocator, s: StorageInfo) Allocator.Error!CheckResult {
    const spill = if (s.spill_dir.len > 0) s.spill_dir else "<spill-dir>";
    const cache = if (s.cache_dir.len > 0) s.cache_dir else "<cache-dir>";
    const f_gib = @as(f64, @floatFromInt(gib));

    if (s.spill_fs == .tmpfs or s.spill_fs == .ramfs) {
        const fs_name = if (s.spill_fs == .tmpfs) "tmpfs" else "ramfs";
        const msg = try std.fmt.allocPrint(a, "Spill directory {s} is on {s} (RAM-backed spill OOM hazard)", .{ spill, fs_name });
        defer a.free(msg);
        return ownedResult(a, .storage_spill, .fail, msg, null, spillMoveFix(s.os));
    }

    if (s.cache_access != .ok or s.spill_access != .ok) {
        const bad_cache = s.cache_access != .ok;
        const target = if (bad_cache) cache else spill;
        const state = if (bad_cache) s.cache_access else s.spill_access;
        const quoted = try shellQuoteAlloc(a, s.os, target);
        defer a.free(quoted);
        if (state == .not_a_directory) {
            const msg = try std.fmt.allocPrint(a, "Path {s} is blocked by a non-directory file", .{target});
            defer a.free(msg);
            return ownedResult(a, .storage_spill, .fail, msg, null, if (bad_cache) cacheMoveFix(s.os) else spillMoveFix(s.os));
        }
        if (state == .access_denied) {
            const msg = try std.fmt.allocPrint(a, "Directory {s} is not writable (permission denied)", .{target});
            defer a.free(msg);
            const fix = if (s.os == .windows)
                try std.fmt.allocPrint(a, "Grant write permissions on {s} (PowerShell) or redirect with HF_HUB_CACHE / --prompt-cache-disk", .{quoted})
            else
                try std.fmt.allocPrint(a, "Fix permissions (`chmod u+rwx {s}`) or redirect with HF_HUB_CACHE / --prompt-cache-disk", .{quoted});
            defer a.free(fix);
            return ownedResult(a, .storage_spill, .fail, msg, null, fix);
        }
        const msg = try std.fmt.allocPrint(a, "Could not verify storage path {s}", .{target});
        defer a.free(msg);
        return ownedResult(a, .storage_spill, .warn, msg, null, "Pass explicit existing local SSD directories via `--cache-dir` and `--spill-dir`");
    }

    const min_free: ?u64 = if (s.cache_free_bytes != null and s.spill_free_bytes != null)
        @min(s.cache_free_bytes.?, s.spill_free_bytes.?)
    else
        s.cache_free_bytes orelse s.spill_free_bytes;
    const apfs_detail = if (s.os == .macos)
        try @import("doctor_apfs.zig").formatStorageDetail(
            a,
            s.cache_raw_free_bytes,
            s.cache_apfs_important_bytes,
            s.spill_raw_free_bytes,
            s.spill_apfs_important_bytes,
        )
    else
        null;
    defer if (apfs_detail) |d| a.free(d);

    if (min_free) |free_b| if (free_b < min_free_disk_fail_bytes) {
        const msg = try std.fmt.allocPrint(a, "Critically low disk space ({d:.1} GiB free) under {s}", .{ @as(f64, @floatFromInt(free_b)) / f_gib, cache });
        defer a.free(msg);
        const fix = "Free space with `tensorfold models` / `tensorfold rm <repo>` " ++
            "or move HF_HUB_CACHE to a larger volume";
        return ownedResult(a, .storage_spill, .fail, msg, apfs_detail, fix);
    };
    if (s.cache_fs == .tmpfs or s.cache_fs == .ramfs) {
        const msg = try std.fmt.allocPrint(a, "Model cache {s} is on RAM-backed tmpfs/ramfs", .{cache});
        defer a.free(msg);
        return ownedResult(a, .storage_spill, .warn, msg, null, cacheMoveFix(s.os));
    }
    if (slowMountLabel(s.cache_fs)) |label| {
        const msg = try std.fmt.allocPrint(a, "Model cache {s} sits on {s} (slow mmap decode hazard)", .{ cache, label });
        defer a.free(msg);
        return ownedResult(a, .storage_spill, .warn, msg, null, cacheMoveFix(s.os));
    }
    if (slowMountLabel(s.spill_fs)) |label| {
        const msg = try std.fmt.allocPrint(a, "Spill directory {s} sits on {s} (slow spill I/O hazard)", .{ spill, label });
        defer a.free(msg);
        return ownedResult(a, .storage_spill, .warn, msg, null, spillMoveFix(s.os));
    }
    if (min_free) |free_b| if (free_b < min_free_disk_warn_bytes) {
        const msg = try std.fmt.allocPrint(a, "Low free disk space ({d:.1} GiB free; recommended >= 20 GiB)", .{@as(f64, @floatFromInt(free_b)) / f_gib});
        defer a.free(msg);
        const fix = "Remove unused checkpoints (`tensorfold models` then `tensorfold rm <repo>`) or move HF_HUB_CACHE";
        return ownedResult(a, .storage_spill, .warn, msg, apfs_detail, fix);
    };
    if (s.spill_fs == .unknown or s.cache_fs == .unknown or s.cache_free_bytes == null or s.spill_free_bytes == null) {
        const msg = try std.fmt.allocPrint(a, "Storage safety partially unverified for cache ({s}) or spill ({s})", .{ cache, spill });
        defer a.free(msg);
        const fix = "Confirm both cache and spill directories live on local SSD/NVMe with >= 20 GiB free";
        return ownedResult(a, .storage_spill, .warn, msg, apfs_detail, fix);
    }

    const msg = try std.fmt.allocPrint(a, "Cache ({s}) and spill ({s}) on local SSD/NVMe; {d:.1} GiB free", .{ cache, spill, @as(f64, @floatFromInt(min_free.?)) / f_gib });
    defer a.free(msg);
    return ownedResult(a, .storage_spill, .ok, msg, apfs_detail, null);
}

/// Evaluates local port availability, API key hygiene, proxy loopback bypass, and TF_* env vars.
pub fn evaluateEnvHygiene(a: Allocator, e: EnvHygieneInfo) Allocator.Error!CheckResult {
    if (e.api_key_set and !e.api_key_valid) {
        const why = if (e.api_key_issue.len > 0) e.api_key_issue else "invalid format";
        const msg = try std.fmt.allocPrint(a, "TENSORFOLD_API_KEY is invalid ({s})", .{why});
        defer a.free(msg);
        const fix = if (e.os == .windows)
            "Set `TENSORFOLD_API_KEY` to comma-separated keys with no spaces or control characters"
        else
            "Set `export TENSORFOLD_API_KEY=\"$(openssl rand -hex 24)\"` (comma-separated keys, no spaces or control chars)";
        return ownedResult(a, .env_hygiene, .fail, msg, null, fix);
    }
    for (e.env_issues) |iss| if (iss.kind == .syntax) {
        const msg = try std.fmt.allocPrint(a, "Invalid environment setting {s}: {s}", .{ iss.name, iss.reason });
        defer a.free(msg);
        return ownedResult(a, .env_hygiene, .fail, msg, null, iss.fix);
    };
    const proxy_set = e.http_proxy_set or e.https_proxy_set or e.all_proxy_set;
    if (proxy_set and !noProxyBypassesLoopback(e.no_proxy_value)) {
        const fix = if (e.os == .windows)
            "Add `localhost,127.0.0.1,::1` to `NO_PROXY` so local server calls bypass the proxy"
        else
            "Run `export NO_PROXY=\"${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1,::1\"` so local server calls bypass the proxy";
        return ownedResult(a, .env_hygiene, .warn, "Proxy env var is set without loopback bypass (localhost, 127.0.0.1) in NO_PROXY", null, fix);
    }
    if (e.port_available) |avail| if (!avail) {
        const next_port: u16 = if (e.port < 65535) e.port + 1 else 8081;
        const msg = try std.fmt.allocPrint(a, "Local port {d} on 127.0.0.1 is already in use", .{e.port});
        defer a.free(msg);
        const fix = try std.fmt.allocPrint(a, "Stop the service on port {d} or run `tensorfold serve <model> --port {d}`", .{ e.port, next_port });
        defer a.free(fix);
        return ownedResult(a, .env_hygiene, .warn, msg, null, fix);
    };
    for (e.env_issues) |iss| if (iss.kind == .conflict) {
        const msg = try std.fmt.allocPrint(a, "Conflicting environment setting {s}: {s}", .{ iss.name, iss.reason });
        defer a.free(msg);
        return ownedResult(a, .env_hygiene, .warn, msg, null, iss.fix);
    };
    if (e.api_key_set and e.api_key_issue.len > 0) {
        const msg = try std.fmt.allocPrint(a, "TENSORFOLD_API_KEY warning: {s}", .{e.api_key_issue});
        defer a.free(msg);
        return ownedResult(a, .env_hygiene, .warn, msg, null, "Use a random key of at least 16 characters for TENSORFOLD_API_KEY");
    }
    const port_note = if (e.port_available orelse false) try std.fmt.allocPrint(a, "port {d} free", .{e.port}) else try a.dupe(u8, "port check skipped");
    defer a.free(port_note);
    const msg = try std.fmt.allocPrint(a, "Environment clean ({s}, proxy bypass & TF_* syntax ok)", .{port_note});
    defer a.free(msg);
    return ownedResult(a, .env_hygiene, .ok, msg, null, null);
}
