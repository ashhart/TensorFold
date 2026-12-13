//! The device allocations for a whole model and the three split layouts, without a GPU.
const std = @import("std");
const cuda = @import("cuda");
const config = @import("config.zig");
const model = @import("model.zig");
const Model = model.Model;
const weights = @import("weights.zig");
const init = @import("work_rows.zig").init;

// Record the length as a device address. The host test only inspects the allocation requests.
const Sizes = struct {
    fn alloc(p: *cuda.abi.DevicePtr, len: usize) callconv(.c) cuda.abi.Result {
        p.* = len;
        return 0;
    }

    fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        return 0;
    }
};

test "work rows: whole, virtual pair and each real half keep only the scratch they use" {
    const t = std.testing;
    var problem: config.Problem = .{};
    const c = try config.parse(t.allocator, @import("config_edit.zig").release_json, &problem);
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = Sizes.alloc;
    d.api.cuMemFree_v2 = Sizes.free;
    for ([_]usize{ 1024, 2048 }) |rows| {
        for ([_]?u1{ null, 0, 1 }) |half| for ([_]bool{ false, true }) |split| {
            if (half != null and !split) continue;
            const w: weights.Weights = .{ .gpa = t.allocator, .config = c, .half = half };
            var m: Model = undefined;
            m.gpa = t.allocator;
            m.d = &d;
            m.w = &w;
            m.store = .{ .positions = 40960 + model.window_rows, .chunk = @intCast(rows) };
            m.rows = rows;
            m.split = split;
            m.inv = 1;
            m.freq = 1;
            m.buffers = .empty;
            m.paging = null;
            defer m.deinit();
            try init(&m);
            try t.expect(m.hb.qrn != 0 and m.hb.st_wrap != 0 and m.hb.tok != 0);
            try t.expect(m.db.kvn != 0 and m.db.picks != 0 and m.db.scores != 0);
            try t.expectEqual(!split, m.hb.q != 0);
            try t.expectEqual(!split, m.hb.parts.po != 0);
            try t.expectEqual(!split, m.db.qa != 0);
            try t.expectEqual(!split, m.db.parts.po != 0);
            try t.expectEqual(!split, m.fb.g != 0);
            if (!split) continue;
            try t.expect(m.sb.halves != 0 and m.sb.zparts != 0);
            for (0..2) |i| {
                const local = half == null or half.? == i;
                const heads: usize = if (local) c.hca.heads / 2 else 0;
                try t.expectEqual(rows * heads * c.hca.head_dim * 4, m.hr[i].parts.po);
                try t.expectEqual(rows * 5 * heads * c.mla.kv_lora * 4, m.dr[i].parts.po);
                try t.expectEqual(local, m.fr[i].a != 0);
            }
        };
    }
}
