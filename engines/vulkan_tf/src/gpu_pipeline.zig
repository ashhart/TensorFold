//! gpu: loadPipelineCacheFile, savePipelineCacheFile, createPipeline, destroyPipeline, parseIsaWavefrontSize, dumpPipelineIsa in their own module.
const owner_mod = @import("gpu.zig");
const Context = owner_mod.Context;
const Error = owner_mod.Error;
const Pipeline = owner_mod.Pipeline;
const os = owner_mod.os;
const std = owner_mod.std;
const vk = owner_mod.vk;
const deinit = owner_mod.Context.deinit;

const intel_vendor_id: u32 = 0x8086;

pub const StageSubgroupConfig = struct {
    flags: vk.VkPipelineShaderStageCreateFlags = 0,
    attach_required_wave32: bool = false,
};

/// Compute Vulkan shader stage subgroup flags and wave32 attachment.
pub fn computeStageSubgroupConfig(
    caps: owner_mod.DeviceCaps,
    has_full_subgroups: bool,
    require_wave32: bool,
) StageSubgroupConfig {
    if (!caps.has_subgroup_size_ctrl) return .{};
    if (require_wave32) {
        if (caps.min_subgroup_size <= 32 and caps.max_subgroup_size >= 32) {
            return .{
                .flags = if (has_full_subgroups) vk.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT else 0,
                .attach_required_wave32 = true,
            };
        }
        return .{};
    }
    // Intel only: ANV reports 32 but runs SIMD16 without the bit; other vendors keep main's sizes and sums.
    if (caps.vendor_id != intel_vendor_id) return .{};
    return .{
        .flags = vk.VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT,
        .attach_required_wave32 = false,
    };
}

const cache_io = @import("pack_cache_io.zig");

pub const Methods = struct {
    pub fn loadPipelineCacheFile(self: *Context, path: []const u8) void {
        if (self.pipeline_cache_path) |old| self.a.free(old);
        self.pipeline_cache_path = self.a.dupe(u8, path) catch null;
        self.capture_isa = false;

        if (std.mem.lastIndexOfAny(u8, path, "/\\")) |sep| {
            if (sep > 0 and !os.isOwnedDir(self.a, path[0..sep])) return;
        }
        if (!os.isOwnedFile(self.a, path)) return;

        const data = os.readFileAlloc(self.a, path) catch return;
        defer self.a.free(data);
        if (data.len == 0) return;

        const cache_ci = vk.VkPipelineCacheCreateInfo{
            .initialDataSize = data.len,
            .pInitialData = data.ptr,
        };
        var new_cache: vk.VkPipelineCache = vk.VK_NULL_HANDLE;
        if (self.dev.createPipelineCache(self.device, &cache_ci, null, &new_cache) == vk.VK_SUCCESS) {
            if (self.pipeline_cache != vk.VK_NULL_HANDLE) {
                self.dev.destroyPipelineCache(self.device, self.pipeline_cache, null);
            }
            self.pipeline_cache = new_cache;
        }
    }

    pub fn savePipelineCacheFile(self: *Context, path: []const u8) void {
        if (self.pipeline_cache == vk.VK_NULL_HANDLE) return;
        var size: usize = 0;
        if (self.dev.getPipelineCacheData(self.device, self.pipeline_cache, &size, null) != vk.VK_SUCCESS or size == 0) {
            return;
        }
        const buf = self.a.alloc(u8, size) catch return;
        defer self.a.free(buf);
        if (self.dev.getPipelineCacheData(self.device, self.pipeline_cache, &size, buf.ptr) != vk.VK_SUCCESS or size == 0) {
            return;
        }
        if (std.mem.lastIndexOfAny(u8, path, "/\\")) |sep| {
            if (sep > 0) {
                os.makeDirs(self.a, path[0..sep]) catch return;
                if (!os.isOwnedDir(self.a, path[0..sep])) return;
            }
        }
        const tmp_path = std.fmt.allocPrint(self.a, "{s}.tmp.{d}", .{ path, cache_io.currentPid() }) catch return;
        defer self.a.free(tmp_path);
        var sf = cache_io.StreamFile.create(self.a, tmp_path) catch return;
        var renamed = false;
        defer if (!renamed) {
            sf.close();
            cache_io.removeFile(self.a, tmp_path);
        };
        sf.writeAll(buf[0..size]) catch return;
        sf.close();
        cache_io.atomicRename(self.a, tmp_path, path) catch return;
        renamed = true;
    }

    pub fn createPipeline(self: *Context, spv_words: []const u32, name: []const u8, require_wave32: bool) Error!Pipeline {
        if (spv_words.len == 0) return error.ShaderFailed;

        const mod_ci = vk.VkShaderModuleCreateInfo{
            .codeSize = spv_words.len * @sizeOf(u32),
            .pCode = spv_words.ptr,
        };
        var shader_mod: vk.VkShaderModule = vk.VK_NULL_HANDLE;
        if (self.dev.createShaderModule(self.device, &mod_ci, null, &shader_mod) != vk.VK_SUCCESS) {
            return error.ShaderFailed;
        }
        defer self.dev.destroyShaderModule(self.device, shader_mod, null);

        var req_subgrp = vk.VkPipelineShaderStageRequiredSubgroupSizeCreateInfo{
            .requiredSubgroupSize = 32,
        };
        var stage = vk.VkPipelineShaderStageCreateInfo{
            .stage = vk.VK_SHADER_STAGE_COMPUTE_BIT,
            .module = shader_mod,
            .pName = "main",
        };
        const sg_cfg = computeStageSubgroupConfig(self.caps, self.has_full_subgroups, require_wave32);
        stage.flags = sg_cfg.flags;
        if (sg_cfg.attach_required_wave32) {
            stage.pNext = &req_subgrp;
        }
        const wave32_active = sg_cfg.attach_required_wave32;

        const pipe_flags: vk.VkPipelineCreateFlags = if (self.caps.has_exec_props and self.capture_isa)
            vk.VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR | vk.VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR
        else
            0;

        const pipe_ci = vk.VkComputePipelineCreateInfo{
            .flags = pipe_flags,
            .stage = stage,
            .layout = self.pipeline_layout,
        };
        var handle: vk.VkPipeline = vk.VK_NULL_HANDLE;
        if (self.dev.createComputePipelines(self.device, self.pipeline_cache, 1, @ptrCast(&pipe_ci), null, @ptrCast(&handle)) != vk.VK_SUCCESS) {
            return error.PipelineFailed;
        }

        var out = Pipeline{
            .handle = handle,
            .wave32 = wave32_active,
        };
        const n = @min(name.len, out.name.len);
        @memcpy(out.name[0..n], name[0..n]);
        return out;
    }

    pub fn destroyPipeline(self: *Context, p: Pipeline) void {
        if (p.handle != vk.VK_NULL_HANDLE) {
            self.dev.destroyPipeline(self.device, p.handle, null);
        }
    }

    pub fn parseIsaWavefrontSize(text: []const u8) ?u32 {
        const needle = "wavefront_size:";
        const pos = std.mem.indexOf(u8, text, needle) orelse return null;
        var i = pos + needle.len;
        while (i < text.len and (text[i] == ' ' or text[i] == '\t')) : (i += 1) {}
        var val: u32 = 0;
        var digits: usize = 0;
        while (i < text.len and text[i] >= '0' and text[i] <= '9') : (i += 1) {
            val = std.math.mul(u32, val, 10) catch return null;
            val = std.math.add(u32, val, text[i] - '0') catch return null;
            digits += 1;
        }
        if (digits > 0 and (val == 16 or val == 32 or val == 64)) return val;
        return null;
    }

    pub fn dumpPipelineIsa(self: *Context, p: Pipeline, a: std.mem.Allocator) ?[]u8 {
        if (!self.caps.has_exec_props or p.handle == vk.VK_NULL_HANDLE) return null;
        const get_props = self.dev.getPipelineExecutablePropertiesKHR orelse return null;
        const get_stats = self.dev.getPipelineExecutableStatisticsKHR orelse return null;
        const get_irs = self.dev.getPipelineExecutableInternalRepresentationsKHR orelse return null;

        const pipe_info = vk.VkPipelineInfoKHR{ .pipeline = p.handle };
        var exec_count: u32 = 0;
        if (get_props(self.device, &pipe_info, &exec_count, null) != vk.VK_SUCCESS or exec_count == 0) {
            return null;
        }
        const execs = a.alloc(vk.VkPipelineExecutablePropertiesKHR, exec_count) catch return null;
        defer a.free(execs);
        for (execs) |*e| e.* = .{};
        if (get_props(self.device, &pipe_info, &exec_count, execs.ptr) != vk.VK_SUCCESS) {
            return null;
        }

        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(a);
        const pname = std.mem.sliceTo(&p.name, 0);

        for (execs[0..exec_count], 0..) |*ex, idx| {
            const ename = std.mem.sliceTo(&ex.name, 0);
            const exec_info = vk.VkPipelineExecutableInfoKHR{
                .pipeline = p.handle,
                .executableIndex = @intCast(idx),
            };

            var stats_alloc: []vk.VkPipelineExecutableStatisticKHR = &.{};
            defer if (stats_alloc.len > 0) a.free(stats_alloc);
            var stats_len: usize = 0;
            var stat_count: u32 = 0;
            if (get_stats(self.device, &exec_info, &stat_count, null) == vk.VK_SUCCESS and stat_count > 0) {
                if (a.alloc(vk.VkPipelineExecutableStatisticKHR, stat_count)) |sb| {
                    for (sb) |*s| s.* = .{};
                    if (get_stats(self.device, &exec_info, &stat_count, sb.ptr) == vk.VK_SUCCESS) {
                        stats_alloc = sb;
                        stats_len = @min(@as(usize, stat_count), sb.len);
                    } else {
                        a.free(sb);
                    }
                } else |_| {}
            }

            var irs: []vk.VkPipelineExecutableInternalRepresentationKHR = &.{};
            defer if (irs.len > 0) a.free(irs);
            var blobs: []?[]u8 = &.{};
            defer {
                for (blobs) |b_opt| {
                    if (b_opt) |b| a.free(b);
                }
                if (blobs.len > 0) a.free(blobs);
            }
            var ir_valid = false;
            var isa_wave_size: ?u32 = null;

            var ir_count: u32 = 0;
            if (get_irs(self.device, &exec_info, &ir_count, null) == vk.VK_SUCCESS and ir_count > 0) {
                if (a.alloc(vk.VkPipelineExecutableInternalRepresentationKHR, ir_count)) |ir_mem| {
                    for (ir_mem) |*ir| ir.* = .{};
                    if (get_irs(self.device, &exec_info, &ir_count, ir_mem.ptr) == vk.VK_SUCCESS) {
                        irs = ir_mem;
                        if (a.alloc(?[]u8, ir_count)) |blob_mem| {
                            blobs = blob_mem;
                            for (blobs) |*b| b.* = null;
                            var any_text = false;
                            for (irs[0..ir_count], 0..) |*ir, i| {
                                if (ir.isText != 0 and ir.dataSize > 0) {
                                    if (a.alloc(u8, ir.dataSize)) |buf| {
                                        blobs[i] = buf;
                                        ir.pData = buf.ptr;
                                        any_text = true;
                                    } else |_| {}
                                }
                            }
                            if (any_text and get_irs(self.device, &exec_info, &ir_count, irs.ptr) == vk.VK_SUCCESS) {
                                ir_valid = true;
                                for (blobs) |b_opt| {
                                    if (b_opt) |buf| {
                                        if (isa_wave_size == null) {
                                            isa_wave_size = parseIsaWavefrontSize(std.mem.sliceTo(buf, 0));
                                        }
                                    }
                                }
                            }
                        } else |_| {}
                    } else {
                        a.free(ir_mem);
                    }
                } else |_| {}
            }

            const raw_sg = ex.subgroupSize;
            const valid_sg = raw_sg >= self.caps.min_subgroup_size and raw_sg <= self.caps.max_subgroup_size;
            const eff_sg: u32 = if (valid_sg) raw_sg else (isa_wave_size orelse (if (p.wave32) @as(u32, 32) else raw_sg));

            if (eff_sg == raw_sg) {
                out.print(a, "=== Pipeline {s} | Executable {d}: {s} (subgroupSize={d}) ===\n", .{
                    pname, idx, ename, eff_sg,
                }) catch return null;
            } else {
                out.print(a, "=== Pipeline {s} | Executable {d}: {s} (subgroupSize={d}, driver_raw={d}) ===\n", .{
                    pname, idx, ename, eff_sg, raw_sg,
                }) catch return null;
            }

            for (stats_alloc[0..stats_len]) |*st| {
                const sname = std.mem.sliceTo(&st.name, 0);
                switch (st.format) {
                    vk.VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR => {
                        out.print(a, "  {s}: {s}\n", .{ sname, if (st.value.b32 != 0) "true" else "false" }) catch return null;
                    },
                    vk.VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR => {
                        out.print(a, "  {s}: {d}\n", .{ sname, st.value.s64 }) catch return null;
                    },
                    vk.VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR => {
                        out.print(a, "  {s}: {d}\n", .{ sname, st.value.u64_val }) catch return null;
                    },
                    vk.VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR => {
                        out.print(a, "  {s}: {d:.3}\n", .{ sname, st.value.f64_val }) catch return null;
                    },
                    else => {},
                }
            }

            if (ir_valid) {
                const n_ir = @min(@as(usize, ir_count), @min(irs.len, blobs.len));
                for (irs[0..n_ir], 0..) |*ir, i| {
                    if (blobs[i]) |buf| {
                        const ir_name = std.mem.sliceTo(&ir.name, 0);
                        const text = std.mem.sliceTo(buf, 0);
                        out.print(a, "--- {s} ({d} bytes) ---\n{s}\n", .{ ir_name, text.len, text }) catch return null;
                    }
                }
            }
        }

        return out.toOwnedSlice(a) catch null;
    }
};

test "pipeline ISA optional allocation failure releases output" {
    const Fake = struct {
        fn writeName(dst: *[vk.VK_MAX_DESCRIPTION_SIZE]u8, src: []const u8) void {
            @memset(dst, 0);
            @memcpy(dst[0..src.len], src);
        }
        fn propsGrowth(
            _: vk.VkDevice,
            _: *const vk.VkPipelineInfoKHR,
            count: *u32,
            out: ?[*]vk.VkPipelineExecutablePropertiesKHR,
        ) callconv(vk.VKAPI_CALL) vk.VkResult {
            count.* = 2;
            if (out) |ptr| {
                writeName(&ptr[0].name, "host0");
                ptr[0].subgroupSize = 32;
                var long_name: [192]u8 = @splat('x');
                @memcpy(long_name[0..5], "host1");
                writeName(&ptr[1].name, &long_name);
                ptr[1].subgroupSize = 32;
            }
            return vk.VK_SUCCESS;
        }
        fn propsExact(
            _: vk.VkDevice,
            _: *const vk.VkPipelineInfoKHR,
            count: *u32,
            out: ?[*]vk.VkPipelineExecutablePropertiesKHR,
        ) callconv(vk.VKAPI_CALL) vk.VkResult {
            count.* = 2;
            if (out) |ptr| {
                writeName(&ptr[0].name, "host0");
                ptr[0].subgroupSize = 32;
                writeName(&ptr[1].name, "host1");
                ptr[1].subgroupSize = 32;
            }
            return vk.VK_SUCCESS;
        }
        fn statsEmpty(
            _: vk.VkDevice,
            _: *const vk.VkPipelineExecutableInfoKHR,
            count: *u32,
            _: ?[*]vk.VkPipelineExecutableStatisticKHR,
        ) callconv(vk.VKAPI_CALL) vk.VkResult {
            count.* = 0;
            return vk.VK_SUCCESS;
        }
        fn irsEmpty(
            _: vk.VkDevice,
            _: *const vk.VkPipelineExecutableInfoKHR,
            count: *u32,
            _: ?[*]vk.VkPipelineExecutableInternalRepresentationKHR,
        ) callconv(vk.VKAPI_CALL) vk.VkResult {
            count.* = 0;
            return vk.VK_SUCCESS;
        }
    };

    var dummy_dev: usize = 1;
    var ctx: Context = undefined;
    ctx.device = @ptrCast(&dummy_dev);
    ctx.caps = .{ .has_exec_props = true, .min_subgroup_size = 32, .max_subgroup_size = 32 };
    ctx.dev.getPipelineExecutablePropertiesKHR = &Fake.propsGrowth;
    ctx.dev.getPipelineExecutableStatisticsKHR = &Fake.statsEmpty;
    ctx.dev.getPipelineExecutableInternalRepresentationsKHR = &Fake.irsEmpty;

    var pipe = Pipeline{ .handle = 7, .wave32 = true };
    @memcpy(pipe.name[0..4], "host");

    var saw_post_header_refusal = false;
    var saw_success = false;
    for (0..16) |fail_idx| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{
            .fail_index = fail_idx,
            .resize_fail_index = 0,
        });
        const dumped = Methods.dumpPipelineIsa(&ctx, pipe, failing.allocator());
        if (dumped) |buf| {
            defer failing.allocator().free(buf);
            saw_success = true;
            try std.testing.expect(std.mem.indexOf(u8, buf, "=== Pipeline host | Executable 0: host0 (subgroupSize=32) ===\n") != null);
            break;
        }
        try std.testing.expect(failing.has_induced_failure);
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (fail_idx >= 2) saw_post_header_refusal = true;
    }
    try std.testing.expect(saw_post_header_refusal);
    try std.testing.expect(saw_success);

    ctx.dev.getPipelineExecutablePropertiesKHR = &Fake.propsExact;
    const exact = Methods.dumpPipelineIsa(&ctx, pipe, std.testing.allocator).?;
    defer std.testing.allocator.free(exact);
    const expected =
        "=== Pipeline host | Executable 0: host0 (subgroupSize=32) ===\n" ++
        "=== Pipeline host | Executable 1: host1 (subgroupSize=32) ===\n";
    try std.testing.expectEqualStrings(expected, exact);

    ctx.caps.has_exec_props = false;
    var no_alloc = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    try std.testing.expect(Methods.dumpPipelineIsa(&ctx, pipe, no_alloc.allocator()) == null);
    try std.testing.expect(!no_alloc.has_induced_failure);
}

test "gpu_pipeline: ISA wave sizes refuse decimal overflow" {
    for ([_][]const u8{
        "wavefront_size: 4294967296",                     "wavefront_size: 4294967312",
        "wavefront_size: 999999999999999999999999999999", "wavefront_size: 128",
        "wavefront_size:",                                "unrelated text",
    }) |text| try std.testing.expectEqual(@as(?u32, null), Methods.parseIsaWavefrontSize(text));
    try std.testing.expectEqual(@as(?u32, 16), Methods.parseIsaWavefrontSize("wavefront_size: 16"));
    try std.testing.expectEqual(@as(?u32, 32), Methods.parseIsaWavefrontSize("x wavefront_size:\t32\n"));
    try std.testing.expectEqual(@as(?u32, 64), Methods.parseIsaWavefrontSize("wavefront_size: 64 suffix"));
}
