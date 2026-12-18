//! Actual Thor plan and Qwen MLP activation against the default NVFP4 prompt launches.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const Product = @import("contract_prompt_swiglu.zig").Product;
const thor = cuda.nvfp4.thor;
const shape: @import("core").contract.spec.Shape = .{ .rows = thor.rows, .n = thor.output, .k = thor.input };
const bytes = thor.rows * thor.output * 2;

fn liveEquals(before: cuda.memory.Usage) !void {
    const after = cuda.memory.usage(false);
    try check.expect(before.device == after.device and before.host == after.host and before.allocs == after.allocs, "Thor cleanup: device {d}->{d}, pinned {d}->{d}, allocations {d}->{d}", .{ before.device, after.device, before.host, after.host, before.allocs, after.allocs });
}

fn failedReservation(gpu: check.Gpu, module: *const cuda.Module, stream: cuda.Stream) !void {
    const before = cuda.memory.usage(false);
    const limit = try cuda.memory.setAllocationLimit(before.device + before.host);
    defer _ = cuda.memory.setAllocationLimit(limit) catch unreachable;
    if (thor.Plan.init(gpu.gpa, module, stream)) |plan| {
        plan.deinit();
        return error.ThorAllocationControlMissed;
    } else |err| {
        if (err != error.OutOfDeviceMemory) return err;
    }
    try liveEquals(before);
    check.pass("Thor allocation fault leaves device/pinned bytes and live allocation count unchanged", .{});
}

fn equal(product: *Product, label: []const u8, got: u64, want: u64) !void {
    const a = product.rig.gpu.gpa;
    const expected = try a.dupe(u8, try product.rig.bytes(want, bytes));
    defer a.free(expected);
    try check.sameBytes(label, try product.rig.bytes(got, bytes), expected);
    check.pass("{s}: {d} equal bytes", .{ label, bytes });
}

fn poisoned(product: *Product, out: u64, start: usize) !void {
    const tail = try product.rig.bytes(out + start, bytes - start);
    try check.expect(std.mem.allEqual(u8, tail, 0xff), "Thor wrote outside the admitted row bound", .{});
}

fn project(plan: *thor.Plan, product: *Product, gate_up: [2]u64, act: u64) !void {
    try check.expect(try plan.projectPair(product.rig.s, thor.rows, .{ product.gate, product.up }, product.x, gate_up), "Thor declined the admitted projection", .{});
    try product.activate(gate_up[0], gate_up[1], act, product.rows_at);
}

fn compare(plan: *thor.Plan, product: *Product) !void {
    try check.expect(try product.prepare(shape, .random, 0x7431), "Thor fixture did not prepare the admitted shape", .{});
    const gate_up = [2]u64{ try product.rig.output(bytes), try product.rig.output(bytes) };
    const act = try product.rig.output(bytes);
    const inputs = try product.rig.inputBytes();
    const Sha256 = std.crypto.hash.sha2.Sha256;
    var before: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(inputs, &before, .{});

    try check.expect(!try plan.projectPair(product.rig.s, thor.rows - 1, .{ product.gate, product.up }, product.x, gate_up), "Thor admitted the wrong row count", .{});
    for (gate_up) |out| try poisoned(product, out, 0);
    _ = try product.replaced();
    try product.run();
    try project(plan, product, gate_up, act);

    // Check all three tensors before returning so a reduction mismatch keeps its entire receipt.
    var mismatches: usize = 0;
    equal(product, "Thor gate BF16", gate_up[0], product.base[0]) catch |err| switch (err) {
        error.TestFailed => mismatches += 1,
        else => return err,
    };
    equal(product, "Thor up BF16", gate_up[1], product.base[1]) catch |err| switch (err) {
        error.TestFailed => mismatches += 1,
        else => return err,
    };
    equal(product, "Thor SwiGLU BF16", act, product.out) catch |err| switch (err) {
        error.TestFailed => mismatches += 1,
        else => return err,
    };
    try poisoned(product, act, (thor.rows - 37) * thor.output * 2);
    var after: [Sha256.digest_length]u8 = undefined;
    Sha256.hash(try product.rig.inputBytes(), &after, .{});
    try check.expect(std.mem.eql(u8, &before, &after) and try product.rig.intact(), "Thor altered inputs or guards", .{});

    const expected = try product.rig.gpu.gpa.dupe(u8, try product.rig.bytes(act, bytes));
    defer product.rig.gpu.gpa.free(expected);
    for ([3]u64{ gate_up[0], gate_up[1], act }) |ptr| {
        const dst: cuda.DeviceBuffer = .{ .d = product.rig.gpu.d, .ptr = ptr, .len = bytes };
        try dst.fill8(0xff, product.rig.s.handle);
    }
    try project(plan, product, gate_up, act);
    try check.sameBytes("Thor repeated activation", try product.rig.bytes(act, bytes), expected);
    try product.activate(gate_up[1], gate_up[0], act, product.rows_at);
    try check.expect(!std.mem.eql(u8, try product.rig.bytes(act, bytes), expected), "Thor swapped gate/up control missed", .{});
    try product.activate(gate_up[0], gate_up[1], act, 0);
    try check.expect(!std.mem.eql(u8, try product.rig.bytes(act, bytes), expected), "Thor missing row bound control missed", .{});
    check.pass("Thor repeat, input guards and 37 untouched tail rows; swapped gate/up and missing bound controls red", .{});
    try check.expect(mismatches == 0, "Thor projection changed {d} of 3 output tensors", .{mismatches});
}

fn exercise(gpu: check.Gpu, prompt: *const cuda.nvfp4.Prompt, act: cuda.Function, s: cuda.Stream) !void {
    const plan = try thor.Plan.init(gpu.gpa, &prompt.mod, s);
    defer plan.deinit();
    check.pass("Thor plan reserved {d} weight bytes and {d} workspace bytes", .{ plan.weights.len, plan.workspace.len });
    var product: Product = .{ .rig = .{ .gpu = gpu, .s = s }, .prompt = prompt, .act = act, .form = .device_rows };
    defer product.deinit();
    try compare(plan, &product);
}

pub fn run(gpu: check.Gpu) !void {
    const sm = try gpu.d.currentCapability();
    const sms = try gpu.ctx.attribute(.multiprocessor_count);
    if (sm != 110 or sms != 20) {
        std.debug.print("SKIP Thor W4A16: needs sm_110 with 20 SMs, got sm_{d} with {d} SMs\n", .{ sm, sms });
        return;
    }
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var prompt = try cuda.nvfp4.Prompt.load(gpu.d);
    defer prompt.unload();
    var activation = try cuda.Module.load(gpu.d, cuda.kernels.qwen35);
    defer activation.unload();
    const act = try activation.function("tf_q35_mlp_act");
    // The fixture's downloads keep a thread-local bounce separate from the plan.
    cuda.download_stage.drop();
    try failedReservation(gpu, &prompt.mod, s);
    const before = cuda.memory.usage(false);
    const result = exercise(gpu, &prompt, act, s);
    cuda.download_stage.drop();
    try liveEquals(before);
    check.pass("Thor plan and fixture returned all tracked device and pinned allocations", .{});
    try result;
    check.pass("Thor W4A16 4096 x 17408 x 5120: gate, up and SwiGLU byte-equal", .{});
}
