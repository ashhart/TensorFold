//! Native Darwin wrapper references, compiled without an SDK link or device execution.
const sys = @import("sys");
export fn nativeClock() u64 {
    return sys.machAbsoluteTime();
}
export fn nativeTimebase(info: *sys.MachTimebaseInfo) c_int {
    return sys.machTimebaseInfo(info);
}
export fn nativeSysctl(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: ?*usize) c_int {
    return sys.sysctlByName(name, oldp, oldlenp, null, 0);
}
