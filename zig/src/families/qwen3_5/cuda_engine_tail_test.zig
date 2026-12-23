//! The real post-load stage and real EXL3 Kit teardown with an inert CUDA ABI.
const std = @import("std");
const cuda = @import("cuda");
const Kit = @import("cuda_exl3_weights.zig").Kit;
const tail = @import("cuda_engine_tail.zig");
const t = std.testing;
const Fake = struct {
    var phase: usize = 0;
    var device: usize = 0;
    var host: usize = 0;
    var host_calls: usize = 0;
    var unloaded: usize = 0;
    var next: u64 = 0x10000;
    fn alloc(out: *u64, _: usize) callconv(.c) cuda.abi.Result {
        if (phase == 1) return cuda.abi.error_not_ready;
        next += 0x10000;
        out.* = next;
        device += 1;
        return 0;
    }
    fn free(_: u64) callconv(.c) cuda.abi.Result {
        device -= 1;
        return 0;
    }
    fn hostAlloc(out: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        host_calls += 1;
        if (phase == 2 or (phase == 3 and host_calls == 2)) return cuda.abi.error_not_ready;
        next += 0x10000;
        out.* = @ptrFromInt(next);
        host += 1;
        return 0;
    }
    fn hostFree(_: ?*anyopaque) callconv(.c) cuda.abi.Result {
        host -= 1;
        return 0;
    }
    fn unload(_: cuda.abi.Module) callconv(.c) cuda.abi.Result {
        unloaded += 1;
        return 0;
    }
    fn wait(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return if (phase == 4) cuda.abi.error_not_ready else 0;
    }
};
const Engine = struct {
    gpa: std.mem.Allocator = t.allocator,
    d: *cuda.Driver,
    kit: ?*Kit,
    stream: cuda.Stream,
    g: struct { vocab: usize = 8 } = .{},
    verify_rows: usize = 2,
    tables: cuda.DeviceBuffer = undefined,
    staged: cuda.HostBuffer = undefined,
    host_logits: cuda.HostBuffer = undefined,
    pub fn stateEntries(_: *const @This()) usize {
        return 0;
    }
    pub fn scratch(_: *@This(), _: enum { allocate }) !usize {
        return 0;
    }
    pub fn finishWarm(_: *@This(), _: std.Io, _: i96) !void {
        return error.InjectedWarmFailure;
    }
};
fn kit(d: *cuda.Driver) !*Kit {
    const k = try t.allocator.create(Kit);
    const module: cuda.Module = .{ .d = d, .handle = @ptrFromInt(16) };
    k.dense = .{ .d = d, .lin = .{ .mod = module, .fns = undefined, .rot_in = undefined }, .xh = try cuda.DeviceBuffer.alloc(d, 64), .z = try cuda.DeviceBuffer.alloc(d, 128), .counters = try cuda.DeviceBuffer.alloc(d, 32) };
    k.experts = undefined;
    k.experts.mod = module;
    k.b16 = undefined;
    k.b16.mod = module;
    k.grouped = .{ .d = d, .kernels = &k.experts, .storage = try cuda.DeviceBuffer.alloc(d, 64) };
    return k;
}

test "EXL3 late init: table pinned logits wait and warm failures release every real Kit owner" {
    for (1..6) |phase| {
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = Fake.alloc;
        d.api.cuMemFree_v2 = Fake.free;
        d.api.cuMemHostAlloc = Fake.hostAlloc;
        d.api.cuMemFreeHost = Fake.hostFree;
        d.api.cuModuleUnload = Fake.unload;
        d.api.cuStreamSynchronize = Fake.wait;
        Fake.phase = 0;
        Fake.host_calls = 0;
        Fake.unloaded = 0;
        const k = try kit(&d);
        var e: Engine = .{ .d = &d, .kit = k, .stream = .{ .d = &d, .handle = null } };
        Fake.phase = phase;
        const result = tail.finish(&e, t.io, 0);
        if (result) |_| return error.ExpectedLateFailure else |_| {}
        const released = Fake.unloaded;
        // Rescue the pre-fix owner before asserting, so a red run does not leak its own fixtures.
        if (released == 0) k.deinit(t.allocator);
        try t.expectEqual(@as(usize, 0), Fake.device);
        try t.expectEqual(@as(usize, 0), Fake.host);
        try t.expectEqual(@as(usize, 3), released);
    }
}

test "EXL3 late init: bound readGeometry reads CT index from snapshot and refuses same-tick tamper or TFQ3" {
    const core = @import("core");
    const io = t.io;
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    // 2a: Compressed-tensors index bound to snapshot without reopening path
    {
        var d = try tmp.dir.createDirPathOpen(io, "ct", .{});
        defer d.close(io);
        const cfg =
            \\{"model_type":"qwen3_5","quantization_config":{"quant_method":"compressed-tensors"},"text_config":{"model_type":"qwen3_5_text","hidden_act":"silu","attn_output_gate":true,"attention_bias":false,"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":4,"vocab_size":151936,"head_dim":256,"layer_types":["linear_attention","full_attention"],"linear_num_value_heads":16,"linear_num_key_heads":16,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"rms_norm_eps":1e-6,"max_position_embeddings":262144,"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}}}
        ;
        const idx =
            \\{"weight_map":{"model.language_model.layers.0.mlp.gate_proj.weight_packed":"model.safetensors"}}
        ;
        try d.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
        try d.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = idx });
        try d.writeFile(io, .{ .sub_path = "model.safetensors", .data = "{}" });
        const dir = try tmp.dir.realPathFileAlloc(io, "ct", a);
        defer a.free(dir);
        var bound = try core.checkpoint_identity.Bound.stamp(a, io, dir);
        defer bound.deinit();
        const g = try tail.readGeometry(a, io, dir, &bound);
        try t.expect(g.kinds.ct);
        try t.expectEqual(.nvfp4, g.kinds.of(0, .gate));
        // Same-tick index tamper must fail before publishing
        const f = try d.openFile(io, "model.safetensors.index.json", .{ .mode = .read_write });
        defer f.close(io);
        const st0 = try f.stat(io);
        const short = "{\"weight_map\":{\"x\":\"model.safetensors\"}}";
        var tampered: [idx.len]u8 = @splat(0x20);
        @memcpy(tampered[0..short.len], short);
        try f.writePositionalAll(io, &tampered, 0);
        try f.setTimestamps(io, .{ .modify_timestamp = .{ .new = st0.mtime } });
        try t.expectError(error.CheckpointChanged, tail.readGeometry(a, io, dir, &bound));
    }
    // 2b: TFQ3 folder explicitly refused in bound hand-off mode
    {
        var d = try tmp.dir.createDirPathOpen(io, "tfq3", .{});
        defer d.close(io);
        const cfg =
            \\{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text","hidden_act":"silu","attn_output_gate":true,"attention_bias":false,"hidden_size":2048,"intermediate_size":6144,"num_hidden_layers":2,"num_attention_heads":16,"num_key_value_heads":4,"vocab_size":151936,"head_dim":256,"layer_types":["linear_attention","full_attention"],"linear_num_value_heads":16,"linear_num_key_heads":16,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"rms_norm_eps":1e-6,"max_position_embeddings":262144,"rope_parameters":{"rope_theta":10000000,"partial_rotary_factor":0.25}}}
        ;
        var hdr: [16]u8 = @splat(0);
        std.mem.writeInt(u32, hdr[0..4], cuda.tfq3_format.magic_tfpn, .little);
        std.mem.writeInt(u32, hdr[4..8], cuda.tfq3_format.format_version, .little);
        std.mem.writeInt(u32, hdr[8..12], 1, .little);
        try d.writeFile(io, .{ .sub_path = "config.json", .data = cfg });
        try d.writeFile(io, .{ .sub_path = "model.safetensors", .data = "{}" });
        try d.writeFile(io, .{ .sub_path = "pw_v3_tables.bin", .data = "PWV3" });
        try d.writeFile(io, .{ .sub_path = "dense.tffpw", .data = &hdr });
        const dir = try tmp.dir.realPathFileAlloc(io, "tfq3", a);
        defer a.free(dir);
        var bound = try core.checkpoint_identity.Bound.stamp(a, io, dir);
        defer bound.deinit();
        try t.expectError(error.Tfq3HandoffUnsupported, tail.readGeometry(a, io, dir, &bound));
    }
}
