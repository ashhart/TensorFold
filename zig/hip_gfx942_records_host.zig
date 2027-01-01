//! Real measured CDNA3 rows must cover every existing launch, preserve RDNA and keep resource controls red.
const std = @import("std");
const core = @import("core");
const records = core.contract.hip_records;
const cdna = records.gfx942;
const t = std.testing;
const nemochonk_count = 37;

test "gfx942 resources: every receiving main launch is measured and supported resources fit" {
    try t.expectEqual(@as(usize, 670 + nemochonk_count), records.records.len);
    try t.expectEqual(@as(usize, 955), cdna.rows.len);
    try t.expectEqual(@as(usize, 0), try cdna.check(t.allocator, &records.records, false));
    var unavailable: usize = 0;
    var exact_list_served: usize = 0;
    var head_screen_traps: usize = 0;
    var nemochonk_traps: usize = 0;
    for (records.records) |r| {
        const row = cdna.find(cdna.launchSymbol(r.launch)) orelse return error.MissingMeasurement;
        if (cdna.isUnserved(row.symbol)) {
            unavailable += 1;
            if (std.mem.startsWith(u8, r.launch.image, "nemochonk_")) {
                try t.expect(!row.usage.served);
                try t.expectEqual(0, row.usage.vgprs);
                try t.expectEqual(6, row.usage.sgprs);
                try t.expectEqual(0, row.agprs);
                try t.expectEqual(0, row.usage.lds);
                try t.expectEqual(0, row.usage.private);
                try t.expectEqual(64, row.usage.wave);
                try t.expectEqual(r.launch.threads, row.usage.bound);
                nemochonk_traps += 1;
            }
            if (std.mem.startsWith(u8, row.symbol, "tf_exl3_head_screen_")) {
                try t.expectEqual(@as(u32, 0), row.usage.vgprs);
                try t.expectEqual(@as(u32, 6), row.usage.sgprs);
                try t.expectEqual(@as(u32, 64), row.usage.wave);
                head_screen_traps += 1;
            }
        } else if (std.mem.startsWith(u8, row.symbol, "tf_exl3_linear_list_")) {
            try t.expect(row.usage.vgprs > 0 and row.agprs > 0);
            try t.expectEqual(@as(u32, 64), row.usage.wave);
            exact_list_served += 1;
        }
    }
    try t.expectEqual(@as(usize, 130 + nemochonk_count), unavailable);
    try t.expectEqual(nemochonk_count, nemochonk_traps);
    try t.expectEqual(@as(usize, 14), head_screen_traps);
    try t.expectEqual(@as(usize, 12), exact_list_served);
    var unmeasured = records.records[0];
    unmeasured.launch.symbol = "tf_gfx942_unmeasured";
    unmeasured.launch.symbols = null;
    try t.expectError(error.MissingGfx942Measurement, cdna.check(t.allocator, &[_]records.Record{unmeasured}, true));
    try t.expectEqual(@as(usize, 0), try records.check(t.allocator, &records.records, false));
}
test "gfx942 resources: bounds, 72 KiB LDS, native32 and bad combined allocation controls fail" {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(t.allocator);
    for (records.controls) |r| {
        const row = cdna.find(r.launch.symbol) orelse return error.MissingControl;
        try t.expect(try cdna.problems(t.allocator, r.launch, row.*, &out) > 0);
        out.clearRetainingCapacity();
    }
    const launch = records.records[0].launch;
    var row = cdna.find(cdna.launchSymbol(launch)).?.*;
    row.usage.wave = 32;
    try t.expect(try cdna.problems(t.allocator, launch, row, &out) > 0);
    row = cdna.find(cdna.launchSymbol(launch)).?.*;
    row.usage.vgprs = 513;
    try t.expect(try cdna.problems(t.allocator, launch, row, &out) > 0);
    row.usage.vgprs = 300;
    row.agprs = 100;
    try t.expect(try cdna.problems(t.allocator, launch, row, &out) > 0);
}
test "gfx942 resources: input measurements remain byte-pinned" {
    try cdna.validate();
}

const hip = @import("hip");
const gate5 = @import("tests/hip/contract_limits.zig");
var native_wave: c_int = 64;
fn attribute(out: *c_int, key: hip.abi.DeviceAttribute, _: hip.abi.Device) callconv(.c) hip.abi.Result {
    out.* = switch (key) {
        .max_threads_per_block => 1024,
        .max_shared_memory_per_block => 65536,
        .warp_size => native_wave,
        else => return 1,
    };
    return 0;
}
test "gfx942 resources: actual live gate accepts the measured architecture before kernel loading" {
    var runtime: hip.Runtime = undefined;
    runtime.api.hipDeviceGetAttribute = attribute;
    const ctx: hip.Context = .{ .r = &runtime, .device = 0, .handle = null };
    try t.expectEqual(@as(usize, 0), try gate5.liveOf(t.allocator, &runtime, ctx, "gfx942:sramecc+:xnack-", &.{}));
    native_wave = 32;
    defer native_wave = 64;
    try t.expect(try gate5.liveOf(t.allocator, &runtime, ctx, "gfx942", &.{}) > 0);
}
