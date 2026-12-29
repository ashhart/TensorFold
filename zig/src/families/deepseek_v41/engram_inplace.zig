//! Linux release arrays, validated before the row reader can submit any IO.
const std = @import("std");
const linux = std.os.linux;
const pk = @import("pack.zig");
const ep = @import("engram_pack.zig");
const er = @import("engram_rows.zig");
const io = @import("engram_io.zig");
const dio = @import("engram_dio.zig");

pub fn openTable(a: std.mem.Allocator, pack: *const pk.Pack, layer: u32, span: ep.Span, cap: u32) !io.Table {
    const plan = try ep.tableOf(pack, layer);
    if (plan.rows != span.total) return error.EngramGeometryMismatch;
    var probe: [er.page]u8 align(er.page) = undefined;
    const weight = try openArray(pack, plan.weight, layer, span, .weight, &probe);
    errdefer _ = linux.close(weight.fd);
    const scale = try openArray(pack, plan.scale, layer, span, .scale, &probe);
    errdefer _ = linux.close(scale.fd);
    const h: er.Header = .{ .layer = layer, .lo = span.lo, .hi = span.hi, .total = span.total, .row_bytes = er.row_bytes };
    var table = try io.tableStorage(a, weight.fd, weight.direct, h, weight.size, cap);
    table.split = .{ .weight_start = plan.weight.start, .scale_start = plan.scale.start, .scale = scale };
    return table;
}

const Array = enum { weight, scale };
fn openArray(pack: *const pk.Pack, info: pk.Info, layer: u32, span: ep.Span, array: Array, probe: []align(er.page) u8) !io.File {
    const width: u64 = if (array == .weight) er.values else 8;
    if (info.nbytes != span.total * width) return error.InvalidEngramTable;
    // Open a new file description to set O_DIRECT without changing Pack's reference reads.
    const original = pack.handles.items[info.file].handle;
    var name: [4096]u8 = undefined;
    var file = try io.openFile(try std.mem.printSentinel(&name, "{s}/{s}", .{ pack.dir, pack.files.items[info.file] }, 0));
    errdefer _ = linux.close(file.fd);
    const mask: linux.STATX = .{ .INO = true };
    var parsed: linux.Statx = undefined;
    var opened: linux.Statx = undefined;
    if (linux.errno(linux.statx(original, "", linux.AT.EMPTY_PATH, mask, &parsed)) != .SUCCESS or
        linux.errno(linux.statx(file.fd, "", linux.AT.EMPTY_PATH, mask, &opened)) != .SUCCESS) return error.StatFailed;
    if (parsed.ino != opened.ino or parsed.dev_major != opened.dev_major or parsed.dev_minor != opened.dev_minor)
        return error.EngramSourceChanged;
    if (info.start > file.size or info.nbytes > file.size - info.start) return error.InvalidEngramTable;
    const lo = info.start + span.lo * width;
    const hi = info.start + span.hi * width;
    if (lo != hi) try requireData(file.fd, layer, array, lo, hi);
    if (file.direct) file.direct = try dio.direct(file.fd, probe);
    return file;
}

fn requireData(fd: linux.fd_t, layer: u32, array: Array, lo: u64, hi: u64) !void {
    // Linux UAPI whence values; std.os.linux.SEEK only names SET/CUR/END.
    const seek_data = 3;
    const seek_hole = 4;
    const data = linux.lseek(fd, @intCast(lo), seek_data);
    const first_hole = switch (linux.errno(data)) {
        .NXIO => lo,
        .SUCCESS => if (data != lo) lo else blk: {
            const hole = linux.lseek(fd, @intCast(lo), seek_hole);
            if (linux.errno(hole) != .SUCCESS) return error.EngramHoleCheckFailed;
            break :blk hole;
        },
        else => return error.EngramHoleCheckFailed,
    };
    if (first_hole < hi) {
        if (!@import("builtin").is_test) std.log.scoped(.dsv41).err("engram: layer {d} {s} first hole at byte {d}", .{ layer, @tagName(array), first_hole });
        return error.EngramSourceHole;
    }
}
