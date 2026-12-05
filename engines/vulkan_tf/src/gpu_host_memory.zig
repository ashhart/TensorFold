//! gpu: tryImportHostHandle, tryAllocExternalHost, tryAllocBufferNoCopy, tryAllocBufferNoCopyDeviceLocal, allocBufferNoCopy, allocExportableWin32Buffer, exportWin32NtHandle in their own module.
const owner_mod = @import("gpu.zig");
const Buffer = owner_mod.Buffer;
const Context = owner_mod.Context;
const Error = owner_mod.Error;
const vk = owner_mod.vk;
const allocDeviceBuffer = owner_mod.Context.allocDeviceBuffer;
const default_buffer_usage = owner_mod.Context.default_buffer_usage;
const findMemoryType = owner_mod.Context.findMemoryType;
const freeBuffer = owner_mod.Context.freeBuffer;
const upload = owner_mod.Context.upload;

pub const Methods = struct {
    pub fn tryImportHostHandle(self: *Context, host_ptr: [*]const u8, byte_len: usize, handle_type: vk.VkExternalMemoryHandleTypeFlags, require_device_local: bool) ?Buffer {
        const get_host_props = self.dev.getMemoryHostPointerPropertiesEXT orelse return null;
        var host_props = vk.VkMemoryHostPointerPropertiesEXT{};
        if (get_host_props(self.device, handle_type, @ptrCast(host_ptr), &host_props) != vk.VK_SUCCESS) {
            return null;
        }
        if (host_props.memoryTypeBits == 0) return null;
        if (require_device_local and self.findMemoryType(host_props.memoryTypeBits, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 0) == null) {
            return null;
        }

        const ext_buf_ci = vk.VkExternalMemoryBufferCreateInfo{
            .handleTypes = handle_type,
        };
        const buf_ci = vk.VkBufferCreateInfo{
            .pNext = &ext_buf_ci,
            .size = byte_len,
            .usage = vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                vk.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            .sharingMode = vk.VK_SHARING_MODE_EXCLUSIVE,
        };
        var handle: vk.VkBuffer = vk.VK_NULL_HANDLE;
        if (self.dev.createBuffer(self.device, &buf_ci, null, &handle) != vk.VK_SUCCESS) {
            return null;
        }

        var req = vk.VkMemoryRequirements{};
        self.dev.getBufferMemoryRequirements(self.device, handle, &req);
        if (req.size > byte_len) {
            self.dev.destroyBuffer(self.device, handle, null);
            return null;
        }

        const valid_bits = req.memoryTypeBits & host_props.memoryTypeBits;
        if (valid_bits == 0) {
            self.dev.destroyBuffer(self.device, handle, null);
            return null;
        }

        const mem_idx = if (require_device_local)
            self.findMemoryType(
                valid_bits,
                vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0,
            ) orelse {
                self.dev.destroyBuffer(self.device, handle, null);
                return null;
            }
        else
            self.findMemoryType(
                valid_bits,
                vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0,
            ) orelse self.findMemoryType(valid_bits, 0, 0, 0) orelse {
                self.dev.destroyBuffer(self.device, handle, null);
                return null;
            };

        const import_info = vk.VkImportMemoryHostPointerInfoEXT{
            .handleType = handle_type,
            .pHostPointer = @ptrCast(@constCast(host_ptr)),
        };
        const flags_info = vk.VkMemoryAllocateFlagsInfo{
            .pNext = &import_info,
            .flags = vk.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        };
        const alloc_info = vk.VkMemoryAllocateInfo{
            .pNext = &flags_info,
            .allocationSize = byte_len,
            .memoryTypeIndex = mem_idx,
        };
        var memory: vk.VkDeviceMemory = vk.VK_NULL_HANDLE;
        if (self.dev.allocateMemory(self.device, &alloc_info, null, &memory) != vk.VK_SUCCESS) {
            self.dev.destroyBuffer(self.device, handle, null);
            return null;
        }
        if (self.dev.bindBufferMemory(self.device, handle, memory, 0) != vk.VK_SUCCESS) {
            self.dev.freeMemory(self.device, memory, null);
            self.dev.destroyBuffer(self.device, handle, null);
            return null;
        }

        const addr_info = vk.VkBufferDeviceAddressInfo{ .buffer = handle };
        const gpu_addr = self.dev.getBufferDeviceAddress(self.device, &addr_info);
        if (gpu_addr == 0) {
            self.dev.freeMemory(self.device, memory, null);
            self.dev.destroyBuffer(self.device, handle, null);
            return null;
        }

        const mt_flags = self.mem_props.memoryTypes[mem_idx].propertyFlags;
        return .{
            .handle = handle,
            .memory = memory,
            .gpu_addr = gpu_addr,
            .ptr = @constCast(host_ptr),
            .len = byte_len,
            .host_visible = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
            .device_local = (mt_flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
            .coherent = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0,
            .external_host = true,
        };
    }

    pub fn tryAllocExternalHost(self: *Context, host_ptr: [*]const u8, byte_len: usize, require_device_local: bool) ?Buffer {
        if (!self.caps.has_ext_host_mem or byte_len == 0) return null;
        if (self.caps.max_alloc_bytes > 0 and byte_len > self.caps.max_alloc_bytes) return null;
        const align_req: usize = @intCast(@max(self.caps.min_host_ptr_align, 1));
        if ((@intFromPtr(host_ptr) % align_req) != 0) return null;
        if ((byte_len % align_req) != 0) return null;
        if (self.tryImportHostHandle(host_ptr, byte_len, vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, require_device_local)) |buf| {
            return buf;
        }
        return self.tryImportHostHandle(host_ptr, byte_len, vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT, require_device_local);
    }

    pub fn tryAllocBufferNoCopy(self: *Context, host_ptr: [*]const u8, byte_len: usize) ?Buffer {
        return self.tryAllocExternalHost(host_ptr, byte_len, false);
    }

    pub fn tryAllocBufferNoCopyDeviceLocal(self: *Context, host_ptr: [*]const u8, byte_len: usize) ?Buffer {
        return self.tryAllocExternalHost(host_ptr, byte_len, true);
    }

    pub fn allocBufferNoCopy(self: *Context, host_ptr: [*]const u8, byte_len: usize) Error!Buffer {
        if (self.tryAllocBufferNoCopy(host_ptr, byte_len)) |buf| {
            return buf;
        }
        const buf = try self.allocDeviceBuffer(byte_len);
        errdefer self.freeBuffer(buf);
        if (byte_len > 0) {
            try self.upload(buf, 0, host_ptr[0..byte_len]);
        }
        return buf;
    }

    pub fn allocExportableWin32Buffer(self: *Context, byte_len: usize) Error!Buffer {
        if (!self.caps.has_ext_mem_win32 or self.dev.getMemoryWin32HandleKHR == null) {
            return error.Unsupported;
        }
        const aligned_len = @max((byte_len + 4095) & ~@as(usize, 4095), 4096);
        const ext_buf_ci = vk.VkExternalMemoryBufferCreateInfo{
            .handleTypes = vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
        };
        const buf_ci = vk.VkBufferCreateInfo{
            .pNext = &ext_buf_ci,
            .size = aligned_len,
            .usage = default_buffer_usage,
            .sharingMode = vk.VK_SHARING_MODE_EXCLUSIVE,
        };
        var handle: vk.VkBuffer = vk.VK_NULL_HANDLE;
        if (self.dev.createBuffer(self.device, &buf_ci, null, &handle) != vk.VK_SUCCESS) {
            return error.AllocFailed;
        }
        errdefer self.dev.destroyBuffer(self.device, handle, null);

        var req = vk.VkMemoryRequirements{};
        self.dev.getBufferMemoryRequirements(self.device, handle, &req);
        const mem_idx = self.findMemoryType(
            req.memoryTypeBits,
            vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0,
        ) orelse self.findMemoryType(req.memoryTypeBits, vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, 0) orelse return error.AllocFailed;

        const export_info = vk.VkExportMemoryAllocateInfo{
            .handleTypes = vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
        };
        const flags_info = vk.VkMemoryAllocateFlagsInfo{
            .pNext = &export_info,
            .flags = vk.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        };
        const alloc_info = vk.VkMemoryAllocateInfo{
            .pNext = &flags_info,
            .allocationSize = req.size,
            .memoryTypeIndex = mem_idx,
        };
        var memory: vk.VkDeviceMemory = vk.VK_NULL_HANDLE;
        if (self.dev.allocateMemory(self.device, &alloc_info, null, &memory) != vk.VK_SUCCESS) {
            return error.AllocFailed;
        }
        errdefer self.dev.freeMemory(self.device, memory, null);

        if (self.dev.bindBufferMemory(self.device, handle, memory, 0) != vk.VK_SUCCESS) {
            return error.AllocFailed;
        }
        const addr_info = vk.VkBufferDeviceAddressInfo{ .buffer = handle };
        const gpu_addr = self.dev.getBufferDeviceAddress(self.device, &addr_info);
        if (gpu_addr == 0) return error.AllocFailed;

        const mt_flags = self.mem_props.memoryTypes[mem_idx].propertyFlags;
        return .{
            .handle = handle,
            .memory = memory,
            .gpu_addr = gpu_addr,
            .ptr = null,
            .len = aligned_len,
            .host_visible = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0,
            .device_local = (mt_flags & vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0,
            .coherent = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0,
            .host_cached = (mt_flags & vk.VK_MEMORY_PROPERTY_HOST_CACHED_BIT) != 0,
            .external_host = false,
        };
    }

    pub fn exportWin32NtHandle(self: *const Context, buf: Buffer) Error!*anyopaque {
        const get_h = self.dev.getMemoryWin32HandleKHR orelse return error.Unsupported;
        const info = vk.VkMemoryGetWin32HandleInfoKHR{
            .memory = buf.memory,
            .handleType = vk.VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT,
        };
        var out: ?*anyopaque = null;
        if (get_h(self.device, &info, &out) != vk.VK_SUCCESS or out == null) {
            return error.AllocFailed;
        }
        return out.?;
    }
};
