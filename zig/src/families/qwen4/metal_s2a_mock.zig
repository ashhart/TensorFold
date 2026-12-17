//! Resource-counting Metal driver for the actual serving adapters and expert loader.
const std = @import("std");
const t = std.testing;
pub var live_pipes: usize = 0;
pub var live_nax: usize = 0;
pub var live_libs: usize = 0;
pub var live_buffers: usize = 0;
pub var fail_name: ?[]const u8 = null;
pub var fail_library = false;
pub var acquired_nax: usize = 0;
pub var dispatches: usize = 0;
pub var last_pipe: []const u8 = "";
pub var first_pipe: []const u8 = "";

pub const Size = struct {
    width: usize,
    height: usize,
    depth: usize,
    pub fn of(w: usize, h: usize, d: usize) Size {
        return .{ .width = w, .height = h, .depth = d };
    }
};
pub const ResourceOptions = struct {
    pub const private = 0;
};
pub const Device = struct {
    id: usize = 1,
    pub fn tensorUnits(_: Device) bool {
        return true;
    }
    pub fn buffer(_: Device, n: usize, _: usize) !Buffer {
        const mem = try t.allocator.alignedAlloc(u8, .@"16", n);
        live_buffers += 1;
        return .{ .mem = mem };
    }
};
pub const Buffer = struct {
    mem: []align(16) u8,
    pub fn length(b: Buffer) usize {
        return b.mem.len;
    }
    pub fn gpuAddress(b: Buffer) u64 {
        return @intFromPtr(b.mem.ptr);
    }
    pub fn deviceId(_: Buffer) usize {
        return 1;
    }
    pub fn deinit(b: Buffer) void {
        t.allocator.free(b.mem);
        live_buffers -= 1;
    }
};
pub const CompileOptions = struct {
    pub fn mlx() CompileOptions {
        return .{};
    }
};
pub const Library = struct {
    pub fn fromSource(_: Device, text: []const u8, _: CompileOptions) !Library {
        if (fail_library and std.mem.indexOf(u8, text, "Qwen4FusedRouterArgs") != null) return error.RouterLibrary;
        live_libs += 1;
        return .{};
    }
    pub const fromSourceNoLog = fromSource;
    pub fn deinit(_: Library) void {
        live_libs -= 1;
    }
};
pub const Pipeline = struct {
    name: []const u8,
    nax: bool,
    pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
        if (fail_name) |fail| if (std.mem.eql(u8, fail, name)) return error.RouterPipeline;
        const nax = std.mem.startsWith(u8, name, "qwen4_moe_exl3_nax_") or
            std.mem.eql(u8, name, "qwen4_moe_exl3_bucket") or std.mem.eql(u8, name, "qwen4_moe_exl3_route_bucket");
        live_pipes += 1;
        if (nax) {
            live_nax += 1;
            acquired_nax += 1;
        }
        return .{ .name = name, .nax = nax };
    }
    pub const initOptional = init;
    pub fn maxThreads(_: Pipeline) usize {
        return 1024;
    }
    pub fn simdWidth(_: Pipeline) usize {
        return 32;
    }
    pub fn deinit(p: Pipeline) void {
        live_pipes -= 1;
        if (p.nax) live_nax -= 1;
    }
};
pub const ComputeEncoder = struct {
    pub fn deviceId(_: ComputeEncoder) usize {
        return 1;
    }
    pub fn setPipeline(_: ComputeEncoder, p: Pipeline) void {
        last_pipe = p.name;
    }
    pub fn setBuffer(_: ComputeEncoder, _: Buffer, _: usize, _: usize) void {}
    pub fn setBytes(_: ComputeEncoder, _: []const u8, _: usize) void {}
    pub fn dispatchGroups(_: ComputeEncoder, _: Size, _: Size) void {
        if (dispatches == 0) first_pipe = last_pipe;
        dispatches += 1;
    }
    pub fn barrier(_: ComputeEncoder) void {}
};
pub const objc = struct {
    pub const Pool = struct {
        pub fn push() Pool {
            return .{};
        }
        pub fn pop(_: Pool) void {}
    };
};
pub const Queue = struct {
    pub fn isMetal4(_: Queue) bool {
        return true;
    }
};
pub const Backend = struct {
    device: Device = .{},
    metal4_kernels: bool = true,
    pub fn upload(b: Backend, bytes: []const u8) !Buffer {
        const out = try b.device.buffer(bytes.len, 0);
        @memcpy(out.mem, bytes);
        return out;
    }
    pub fn release(_: Backend, b: Buffer) void {
        b.deinit();
    }
};
