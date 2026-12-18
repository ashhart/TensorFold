//! Shared C ABI structs, Darwin memory helpers, and hardware/shader/NVMe probes for iOS and macOS.
const std = @import("std");
const builtin = @import("builtin");
const M = @import("metal");
const F = @import("qwen4").family;
const sys = @import("sys");

extern "c" fn os_proc_available_memory() usize;
extern "c" fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *anyopaque) c_int;
extern "c" fn getpid() c_int;
extern "c" fn pread(fd: c_int, buf: *anyopaque, count: usize, offset: i64) isize;
extern "c" fn malloc_zone_pressure_relief(zone: ?*anyopaque, goal: usize) usize;

pub fn releaseHeapPressure() void {
    if (comptime builtin.os.tag.isDarwin()) _ = malloc_zone_pressure_relief(null, 0);
}

pub fn procAvailableMemory() u64 {
    if (comptime builtin.os.tag == .ios) return @intCast(os_proc_available_memory());
    return sys.memory_policy.available() orelse 0;
}

pub fn physFootprint() u64 {
    if (comptime builtin.os.tag.isDarwin()) {
        var info: [43]u64 = undefined;
        if (proc_pid_rusage(getpid(), 4, &info) == 0) return info[9];
    }
    return 0;
}

pub fn physicalMemory() u64 {
    if (comptime builtin.os.tag.isDarwin()) {
        const pi = M.objc.msg(M.objc.Id, M.objc.class("NSProcessInfo"), "processInfo", .{});
        return M.objc.msg(u64, pi, "physicalMemory", .{});
    }
    return 0;
}

pub fn copyCStr(dst: []u8, src: []const u8) void {
    if (dst.len == 0) return;
    const n = @min(dst.len - 1, src.len);
    @memcpy(dst[0..n], src[0..n]);
    dst[n] = 0;
}

pub fn writeErr(err_buf: ?[*]u8, err_cap: usize, comptime fmt: []const u8, args: anytype) void {
    const p = err_buf orelse return;
    if (err_cap == 0) return;
    const slice = p[0..err_cap];
    const written = std.fmt.bufPrint(slice[0 .. err_cap - 1], fmt, args) catch slice[0 .. err_cap - 1];
    slice[written.len] = 0;
}

pub const TfIosDeviceInfo = extern struct {
    device_name: [128]u8 = @splat(0),
    arch_name: [64]u8 = @splat(0),
    gpu_generation: u32 = 0,
    has_tensor_units: u32 = 0,
    has_metal4: u32 = 0,
    os_major: i32 = 0,
    os_minor: i32 = 0,
    os_patch: i32 = 0,
    recommended_max_working_set: u64 = 0,
    max_buffer_length: u64 = 0,
    current_allocated_size: u64 = 0,
    physical_memory: u64 = 0,
    proc_available_memory: u64 = 0,
    phys_footprint: u64 = 0,
    shaders_passed: u32 = 0,
    shaders_total: u32 = 0,
    shader_compile_ms: f64 = 0,
    shader_report: [2048]u8 = @splat(0),
};

pub const TfIosMemoryRampResult = extern struct {
    target_mb: u64 = 0,
    allocated_mb: u64 = 0,
    metal_allocated_at_peak: u64 = 0,
    proc_available_before: u64 = 0,
    proc_available_at_peak: u64 = 0,
    proc_available_after: u64 = 0,
    phys_footprint_at_peak: u64 = 0,
    stopped_by_headroom: u32 = 0,
    stopped_by_alloc_fail: u32 = 0,
};

pub const TfIosNvmeBenchResult = extern struct {
    file_size_bytes: u64 = 0,
    ple_4kb_avg_us: f64 = 0,
    ple_4kb_iops: f64 = 0,
    expert_768kb_avg_ms: f64 = 0,
    expert_768kb_mb_s: f64 = 0,
    status: i32 = 0,
    error_msg: [256]u8 = @splat(0),
};

pub const TfQwen4OpenParams = extern struct {
    model_dir: [*:0]const u8,
    context_len: u32 = 8192,
    max_batch_rows: u32 = 256,
    expert_cache_mb: u32 = 0,
    use_q8_backbone: u32 = 0,
    pread_mode: u32 = 1,
};

pub const TfQwen4GenParams = extern struct {
    prompt: [*:0]const u8,
    system_prompt: ?[*:0]const u8 = null,
    max_new_tokens: u32 = 512,
    temperature: f32 = 0.7,
    top_p: f32 = 0.9,
    top_k: u32 = 20,
    presence_penalty: f32 = 0.0,
    enable_thinking: u32 = 0,
    raw_prompt: u32 = 0,
    seed: u64 = 42,
};

pub const TfQwen4Image = extern struct {
    rgb: [*]const u8,
    width: u32,
    height: u32,
    max_tokens: u32 = 0,
};

pub const TfQwen4GenStats = extern struct {
    prompt_tokens: u32 = 0,
    generated_tokens: u32 = 0,
    prefill_ms: f64 = 0,
    decode_ms: f64 = 0,
    prefill_tok_s: f64 = 0,
    decode_tok_s: f64 = 0,
    expert_cache_hits: u64 = 0,
    expert_cache_misses: u64 = 0,
    expert_io_ms: f64 = 0,
    ple_reads: u64 = 0,
    ple_io_ms: f64 = 0,
    metal_allocated_bytes: u64 = 0,
    proc_available_bytes: u64 = 0,
    phys_footprint_bytes: u64 = 0,
};

pub const TfQwen4MemoryStats = extern struct {
    metal_allocated_bytes: u64 = 0,
    proc_available_bytes: u64 = 0,
    phys_footprint_bytes: u64 = 0,
    expert_cache_slots_used: u64 = 0,
    expert_cache_slots_total: u64 = 0,
    expert_cache_bytes: u64 = 0,
    expert_cache_hits: u64 = 0,
    expert_cache_misses: u64 = 0,
    resident_all_experts: u32 = 0,
    context_capacity: u32 = 0,
    current_pos: u32 = 0,
};

pub const TfTokenCallback = ?*const fn (
    utf8_bytes: [*]const u8,
    utf8_len: usize,
    token_id: u32,
    is_thinking: u32,
    user_ctx: ?*anyopaque,
) callconv(.c) c_int;

pub const TfLoadProgressCallback = ?*const fn (
    stage: [*:0]const u8,
    progress_0_to_1: f32,
    detail: [*:0]const u8,
    user_ctx: ?*anyopaque,
) callconv(.c) void;

export fn tf_ios_probe_device(out_opt: ?*TfIosDeviceInfo, compile_shaders: c_int) callconv(.c) c_int {
    const out = out_opt orelse return -1;
    out.* = .{};
    const pool = M.objc.Pool.push();
    defer pool.pop();

    const ver = M.objc.osVersion();
    out.os_major = @intCast(ver.major);
    out.os_minor = @intCast(ver.minor);
    out.os_patch = @intCast(ver.patch);
    out.physical_memory = physicalMemory();
    out.proc_available_memory = procAvailableMemory();
    out.phys_footprint = physFootprint();

    const device = M.Device.init() catch return -2;
    defer device.deinit();

    copyCStr(&out.device_name, std.mem.span(device.name()));
    if (device.responds("architecture")) {
        if (M.objc.msg(?M.objc.Id, device.id, "architecture", .{})) |arch| {
            copyCStr(&out.arch_name, std.mem.span(M.objc.utf8(M.objc.msg(M.objc.Id, arch, "name", .{}))));
        }
    }
    out.gpu_generation = device.generation();
    out.has_tensor_units = @intFromBool(device.tensorUnits());
    out.has_metal4 = @intFromBool(device.hasMetal4());
    out.recommended_max_working_set = device.maxWorkingSet();
    out.max_buffer_length = device.maxBufferLength();
    out.current_allocated_size = device.allocated();

    if (compile_shaders != 0) {
        const t0 = M.clock.seconds();
        const opts = M.CompileOptions.mlx();
        const checks = [_]struct { name: []const u8, src: []const u8 }{
            .{ .name = "bf16_proj", .src = F.metal_bf16.source },
            .{ .name = "bf16_nax", .src = F.metal_bf16.nax_source },
            .{ .name = "q8_proj", .src = F.metal_q8.source },
            .{ .name = "moe_exl3", .src = F.metal_exl3_nax.source },
            .{ .name = "moe_exl3_nax", .src = F.metal_exl3_nax.nax_source },
            .{ .name = "qsa_flash_nax", .src = F.metal_attention.flash_nax_source },
            .{ .name = "gdn_fast", .src = F.metal_gdn.fast_source },
            .{ .name = "gdn_chunk_nax", .src = F.metal_gdn.chunk_nax_source },
        };
        out.shaders_total = checks.len;
        var pos: usize = 0;
        for (checks) |ck| {
            const st = M.clock.seconds();
            const ok = blk: {
                const lib = M.Library.fromSourceNoLog(device, ck.src, opts) catch break :blk false;
                lib.deinit();
                break :blk true;
            };
            const dt_ms = (M.clock.seconds() - st) * 1000.0;
            if (ok) out.shaders_passed += 1;
            const line = std.fmt.bufPrint(out.shader_report[pos .. out.shader_report.len - 1], "{s}: {s} ({d:.1} ms)\n", .{ ck.name, if (ok) "OK" else "FAIL", dt_ms }) catch break;
            pos += line.len;
        }
        out.shader_report[pos] = 0;
        out.shader_compile_ms = (M.clock.seconds() - t0) * 1000.0;
    }
    return 0;
}

export fn tf_ios_probe_memory_ramp(max_mb: u64, min_headroom_mb: u64, out_opt: ?*TfIosMemoryRampResult) callconv(.c) c_int {
    const out = out_opt orelse return -1;
    out.* = .{};
    const pool = M.objc.Pool.push();
    defer pool.pop();
    const device = M.Device.init() catch return -2;
    defer device.deinit();

    const step_mb: u64 = 128;
    const step_bytes: usize = step_mb * 1024 * 1024;
    const cap_mb = if (max_mb == 0) 12288 else max_mb;
    const headroom_bytes = (if (min_headroom_mb < 512) @as(u64, 512) else min_headroom_mb) * 1024 * 1024;
    out.target_mb = cap_mb;
    out.proc_available_before = procAvailableMemory();

    var bufs: [256]M.Buffer = undefined;
    var count: usize = 0;
    defer for (bufs[0..count]) |b| b.deinit();

    while (count < bufs.len and count * step_mb < cap_mb) {
        const avail_now = procAvailableMemory();
        if (avail_now > 0 and avail_now <= headroom_bytes + step_bytes) {
            out.stopped_by_headroom = 1;
            break;
        }
        const b = device.buffer(step_bytes, M.ResourceOptions.shared) catch {
            out.stopped_by_alloc_fail = 1;
            break;
        };
        const ptr = b.contents();
        var off: usize = 0;
        while (off < step_bytes) : (off += 16384) ptr[off] = @truncate(count +% (off >> 14));
        bufs[count] = b;
        count += 1;
        out.allocated_mb = count * step_mb;
        out.metal_allocated_at_peak = device.allocated();
        out.proc_available_at_peak = procAvailableMemory();
        out.phys_footprint_at_peak = physFootprint();
    }
    for (bufs[0..count]) |b| b.deinit();
    count = 0;
    out.proc_available_after = procAvailableMemory();
    return 0;
}

export fn tf_ios_probe_nvme_pread(scratch_dir_z: ?[*:0]const u8, size_mb: u32, out_opt: ?*TfIosNvmeBenchResult) callconv(.c) c_int {
    const out = out_opt orelse return -1;
    out.* = .{};
    const dir = if (scratch_dir_z) |p| std.mem.span(p) else {
        copyCStr(&out.error_msg, "null scratch_dir");
        out.status = -1;
        return -1;
    };
    const mb: usize = @max(@as(usize, 16), @min(@as(usize, 256), size_mb));
    const total_bytes: usize = mb * 1024 * 1024;
    out.file_size_bytes = total_bytes;

    var path_buf: [512]u8 = undefined;
    const path_slice = std.fmt.bufPrint(path_buf[0 .. path_buf.len - 1], "{s}/tf_nvme_probe.bin", .{dir}) catch {
        copyCStr(&out.error_msg, "path too long");
        out.status = -2;
        return -2;
    };
    path_buf[path_slice.len] = 0;
    const path: [:0]const u8 = path_buf[0..path_slice.len :0];

    const a = std.heap.c_allocator;
    const chunk_len: usize = 1024 * 1024;
    const chunk = a.alloc(u8, chunk_len) catch {
        copyCStr(&out.error_msg, "oom");
        out.status = -3;
        return -3;
    };
    defer a.free(chunk);
    for (chunk, 0..) |*byte, i| byte.* = @truncate(i *% 131 +% 17);

    const wfd = std.c.open(path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
    if (wfd < 0) {
        copyCStr(&out.error_msg, "open write failed");
        out.status = -4;
        return -4;
    }
    var written: usize = 0;
    while (written < total_bytes) : (written += chunk_len) {
        if (std.c.write(wfd, chunk.ptr, chunk_len) != @as(isize, @intCast(chunk_len))) {
            _ = std.c.close(wfd);
            _ = std.c.unlink(path.ptr);
            copyCStr(&out.error_msg, "write failed");
            out.status = -5;
            return -5;
        }
    }
    _ = std.c.close(wfd);
    defer _ = std.c.unlink(path.ptr);

    const rfd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (rfd < 0) {
        copyCStr(&out.error_msg, "open read failed");
        out.status = -6;
        return -6;
    }
    defer _ = std.c.close(rfd);
    _ = std.c.fcntl(rfd, 48, @as(c_int, 1)); // F_NOCACHE

    var rng = std.Random.DefaultPrng.init(0x5446_494F_5331);
    const rand = rng.random();
    var buf4k: [4096]u8 align(16) = undefined;
    const n4k: usize = 200;
    const max_off_4k = (total_bytes - 4096) / 4096;
    const t0 = M.clock.seconds();
    for (0..n4k) |_| {
        const off: i64 = @intCast(rand.uintLessThan(usize, max_off_4k) * 4096);
        if (pread(rfd, &buf4k, buf4k.len, off) != 4096) {
            copyCStr(&out.error_msg, "pread 4k failed");
            out.status = -7;
            return -7;
        }
    }
    const dt4k = M.clock.seconds() - t0;
    out.ple_4kb_avg_us = (dt4k * 1e6) / @as(f64, @floatFromInt(n4k));
    out.ple_4kb_iops = if (dt4k > 0) @as(f64, @floatFromInt(n4k)) / dt4k else 0;

    const exp_len: usize = 768 * 1024;
    const exp_buf = a.alloc(u8, exp_len) catch {
        copyCStr(&out.error_msg, "oom exp");
        out.status = -8;
        return -8;
    };
    defer a.free(exp_buf);
    const nexp: usize = 64;
    const max_off_exp = (total_bytes - exp_len) / 4096;
    const t1 = M.clock.seconds();
    for (0..nexp) |_| {
        const off: i64 = @intCast(rand.uintLessThan(usize, max_off_exp) * 4096);
        if (pread(rfd, exp_buf.ptr, exp_len, off) != @as(isize, @intCast(exp_len))) {
            copyCStr(&out.error_msg, "pread 768k failed");
            out.status = -9;
            return -9;
        }
    }
    const dtexp = M.clock.seconds() - t1;
    out.expert_768kb_avg_ms = (dtexp * 1000.0) / @as(f64, @floatFromInt(nexp));
    out.expert_768kb_mb_s = if (dtexp > 0) (@as(f64, @floatFromInt(nexp * exp_len)) / (1024.0 * 1024.0)) / dtexp else 0;
    out.status = 0;
    return 0;
}
