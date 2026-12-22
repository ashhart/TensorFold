//! End-to-end host tests for Muse-Glimmer-1.5-30B CUDA loader, KV, forward engine, backend, and controls.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const lanes = @import("lanes");
const cfg_mod = @import("cuda_config.zig");
const layout = @import("cuda_layout.zig");
const kernels = @import("cuda_kernels.zig");
const linear = @import("cuda_linear.zig");
const weights = @import("cuda_weights.zig");
const kv_mod = @import("cuda_kv.zig");
const fwd = @import("cuda_forward.zig");
const be_mod = @import("cuda_backend.zig");
const native = @import("cuda_native.zig");
const ref = @import("cuda_ref.zig");
const fake = @import("cuda_fake_gpu_test.zig");
const fx = @import("cuda_e2e_fixture_test.zig");

const Dtype = cfg_mod.Dtype;
const Micro = fx.Micro;
const t = std.testing;

test "muse_glimmer cuda e2e: real safetensors loader, 0-ULP prefill/decode/multi-stream parity, and FP64 oracle" {
    const io = std.testing.io;
    const prompt_a = [_]u32{ 1, 5, 9, 13, 17, 21, 25, 29, 3 };
    const prompt_b = [_]u32{ 2, 6, 10, 14, 18, 22 };
    const fake_img align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };

    for ([_]Dtype{ .bf16, .fp16 }) |dt| {
        const hw = fx.HostWeights.build(dt);
        const ref_a = fx.cpuForwardRef(&hw, dt, &prompt_a);
        const ref_b = fx.cpuForwardRef(&hw, dt, &prompt_b);
        const ora_a = fx.oracle64Forward(&hw, dt, &prompt_a);

        // Independent FP64 oracle agrees closely with BF16/FP16 reference (tighter in FP16 than BF16).
        const fp64_tol: f64 = if (dt == .bf16) 0.12 else 0.02;
        for (0..Micro.vocab) |v| {
            try t.expect(@abs(@as(f64, ref_a[v]) - ora_a[v]) <= fp64_tol);
        }

        // Write sharded multimodal checkpoint (model.language_model.* + ignored 4D vision tensor).
        var tmp_mm = std.testing.tmpDir(.{});
        defer tmp_mm.cleanup();
        try fx.writeCheckpoint(t.allocator, io, tmp_mm.dir, &hw, dt, true, true);
        const dir_mm = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp_mm.sub_path});
        defer t.allocator.free(dir_mm);

        // Write standalone single-shard checkpoint (model.*) with identical weights.
        var tmp_st = std.testing.tmpDir(.{});
        defer tmp_st.cleanup();
        try fx.writeCheckpoint(t.allocator, io, tmp_st.dir, &hw, dt, false, false);
        const dir_st = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp_st.sub_path});
        defer t.allocator.free(dir_st);

        const gpu = try fake.FakeGpu.init(t.allocator);
        defer {
            gpu.expectClean() catch @panic("fake gpu leaked device or cublas resources");
            gpu.deinit();
        }
        var ops = try kernels.Ops.loadImages(&gpu.drv, &fake_img, &fake_img);
        defer ops.unload();
        var stream = try cuda.Stream.init(&gpu.drv, false);
        defer stream.deinit();

        const expected_bytes = try weights.textWeightBytes(t.allocator, io, dir_mm);
        try t.expectEqual(expected_bytes, try weights.textWeightBytes(t.allocator, io, dir_st));
        try t.expectError(error.VisionNotEnabled, weights.load(t.allocator, io, &gpu.drv, dir_st, true));
        try t.expectError(error.UnsupportedVisionHeadDim, weights.load(t.allocator, io, &gpu.drv, dir_mm, true));

        var w_mm = try weights.load(t.allocator, io, &gpu.drv, dir_mm, false);
        defer w_mm.deinit();
        try t.expectEqual(@as(usize, 1), w_mm.ignored_vision_tensors);
        try t.expectEqual(expected_bytes, w_mm.device_bytes);
        try t.expect(w_mm.config.isEos(2) and w_mm.config.isEos(3));

        var w_st = try weights.load(t.allocator, io, &gpu.drv, dir_st, false);
        defer w_st.deinit();
        try t.expectEqual(@as(usize, 0), w_st.ignored_vision_tensors);

        var lin = try linear.LinearRunner.initWithLibrary(t.allocator, &gpu.drv, gpu.lt(), dt, 4096);
        defer lin.deinit();

        // Chunked prefill across chunk sizes 1..5 (crossing SWA=3 wraparound): 0-ULP bit-exact!
        for ([_]usize{ 1, 2, 3, 4, 5 }) |chunk| {
            var kv = try kv_mod.KvCache.init(t.allocator, &gpu.drv, stream, &w_mm.config, Micro.max_pos, 2, chunk);
            defer kv.deinit();
            var eng = try fwd.Engine.init(t.allocator, &gpu.drv, stream, &ops, &w_mm, &kv, &lin, chunk);
            defer eng.deinit();

            const launches_before = gpu.launch_count;
            const gemms_before = gpu.gemmCount();
            const allocations_before = gpu.allocs.count();
            const pick = try eng.prefill(0, 0, &prompt_a);
            const skipped_launches = gpu.launch_count - launches_before;
            const skipped_gemms = gpu.gemmCount() - gemms_before;
            var got: [Micro.vocab]f32 = undefined;
            try eng.readLogits(1, &got);
            try t.expectEqualSlices(f32, &ref_a, &got);
            try t.expectEqual(ref.argmaxF32(&ref_a).token, pick.token);
            try t.expect(!pick.nonfinite);

            // Compare all target KV bytes and final logits against complete zero-logit intermediate forwards.
            const candidate_kv = try t.allocator.alloc(u8, @intCast(kv.plan.stream_bytes));
            defer t.allocator.free(candidate_kv);
            const baseline_kv = try t.allocator.alloc(u8, candidate_kv.len);
            defer t.allocator.free(baseline_kv);
            try cuda.memory.download(&gpu.drv, kv.stream_bufs[0].ptr, candidate_kv);
            try kv.resetSlot(stream, 0);
            const full_launches_before = gpu.launch_count;
            const full_gemms_before = gpu.gemmCount();
            var at: usize = 0;
            while (at < prompt_a.len) {
                const end = @min(at + chunk, prompt_a.len);
                const done = end == prompt_a.len;
                try eng.forwardChains(&.{.{ .slot = 0, .p0 = at, .tokens = prompt_a[at..end] }}, if (done) end - at - 1 else 0, @intFromBool(done));
                at = end;
            }
            const dead_chunks = (prompt_a.len - 1) / chunk;
            try t.expectEqual(dead_chunks * 4, gpu.launch_count - full_launches_before - skipped_launches);
            try t.expectEqual(dead_chunks * 4, gpu.gemmCount() - full_gemms_before - skipped_gemms);
            try cuda.memory.download(&gpu.drv, kv.stream_bufs[0].ptr, baseline_kv);
            try t.expectEqualSlices(u8, baseline_kv, candidate_kv);
            try eng.readLogits(1, &got);
            try t.expectEqualSlices(f32, &ref_a, &got);
            try t.expectEqual(allocations_before, gpu.allocs.count());
        }

        // Batched multi-stream decode (slot 0 + slot 1 in one forwardChains call) matches single-stream 0-ULP.
        var kv2 = try kv_mod.KvCache.init(t.allocator, &gpu.drv, stream, &w_mm.config, Micro.max_pos, 2, 4);
        defer kv2.deinit();
        var eng2 = try fwd.Engine.init(t.allocator, &gpu.drv, stream, &ops, &w_mm, &kv2, &lin, 4);
        defer eng2.deinit();
        _ = try eng2.prefill(0, 0, prompt_a[0 .. prompt_a.len - 1]);
        _ = try eng2.prefill(1, 0, prompt_b[0 .. prompt_b.len - 1]);
        try eng2.forwardChains(&.{
            .{ .slot = 0, .p0 = prompt_a.len - 1, .tokens = prompt_a[prompt_a.len - 1 ..] },
            .{ .slot = 1, .p0 = prompt_b.len - 1, .tokens = prompt_b[prompt_b.len - 1 ..] },
        }, 0, 2);
        var batched_logits: [2 * Micro.vocab]f32 = undefined;
        try eng2.readLogits(2, &batched_logits);
        try t.expectEqualSlices(f32, &ref_a, batched_logits[0..Micro.vocab]);
        try t.expectEqualSlices(f32, &ref_b, batched_logits[Micro.vocab..]);

        // Standalone model.* checkpoint produces 0-ULP identical logits to sharded multimodal checkpoint.
        var kv_st = try kv_mod.KvCache.init(t.allocator, &gpu.drv, stream, &w_st.config, Micro.max_pos, 1, 4);
        defer kv_st.deinit();
        var eng_st = try fwd.Engine.init(t.allocator, &gpu.drv, stream, &ops, &w_st, &kv_st, &lin, 4);
        defer eng_st.deinit();
        _ = try eng_st.prefill(0, 0, &prompt_a);
        var st_logits: [Micro.vocab]f32 = undefined;
        try eng_st.readLogits(1, &st_logits);
        try t.expectEqualSlices(f32, &ref_a, &st_logits);
        try t.expect(gpu.launch_count > 0 and gpu.gemmCount() > 0);
    }
}

test "muse_glimmer cuda e2e: planted negative controls and NaN refusal fail closed" {
    const io = std.testing.io;
    const prompt = [_]u32{ 1, 5, 9, 13, 17, 21, 25 };
    const fake_img align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const hw = fx.HostWeights.build(.bf16);
    const ref_logits = fx.cpuForwardRef(&hw, .bf16, &prompt);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fx.writeCheckpoint(t.allocator, io, tmp.dir, &hw, .bf16, false, false);
    const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(dir);

    const gpu = try fake.FakeGpu.init(t.allocator);
    defer {
        gpu.expectClean() catch @panic("fake gpu leaked in negative control test");
        gpu.deinit();
    }
    var ops = try kernels.Ops.loadImages(&gpu.drv, &fake_img, &fake_img);
    defer ops.unload();
    var stream = try cuda.Stream.init(&gpu.drv, false);
    defer stream.deinit();
    var w = try weights.load(t.allocator, io, &gpu.drv, dir, false);
    defer w.deinit();
    var lin = try linear.LinearRunner.initWithLibrary(t.allocator, &gpu.drv, gpu.lt(), .bf16, 4096);
    defer lin.deinit();
    var kv = try kv_mod.KvCache.init(t.allocator, &gpu.drv, stream, &w.config, Micro.max_pos, 1, 4);
    defer kv.deinit();
    var eng = try fwd.Engine.init(t.allocator, &gpu.drv, stream, &ops, &w, &kv, &lin, 4);
    defer eng.deinit();

    // Planted negative controls: disabling embed_norm, qk_norm, plain final norm, or sigmoid gate changes logits.
    const planted_cases = [_]fake.Faults{
        .{ .disable_embed_norm = true },
        .{ .disable_qk_norm = true },
        .{ .force_centered_final = true },
        .{ .disable_attn_gate = true },
    };
    for (planted_cases) |fault| {
        gpu.faults = fault;
        try kv.resetSlot(stream, 0);
        _ = try eng.prefill(0, 0, &prompt);
        var got: [Micro.vocab]f32 = undefined;
        try eng.readLogits(1, &got);
        try t.expect(!std.mem.eql(f32, &ref_logits, &got));
    }

    // Planted NaN logit triggers fail-closed error.NonFiniteLogits.
    gpu.faults = .{ .inject_nan_logit = true };
    try kv.resetSlot(stream, 0);
    try t.expectError(error.NonFiniteLogits, eng.prefill(0, 0, &prompt));
    gpu.faults = .{};

    // Negative positions (e.g. pos == -2048) rejected early without touching KV cache or leaving uninit output.
    var q_neg: [Micro.q_dim]u16 = @splat(0x3f80);
    const k_neg: [Micro.kv_dim]u16 = @splat(0x3f80);
    const v_neg: [Micro.kv_dim]u16 = @splat(0x3f80);
    var kc_neg: [Micro.window * Micro.kv_dim]u16 = @splat(0x1234);
    var vc_neg: [Micro.window * Micro.kv_dim]u16 = @splat(0x5678);
    var out_neg: [Micro.q_dim]u16 = @splat(0x9999);
    ref.ropeNeoxKvWriteRing(&q_neg, &k_neg, &v_neg, &kc_neg, &vc_neg, -2048, Micro.heads, Micro.kv_heads, Micro.head_dim, Micro.window, Micro.window, 500000.0, 3.87, 1e-5, .bf16);
    try t.expectEqual(@as(u16, 0x1234), kc_neg[0]);
    try t.expectEqual(@as(u16, 0x5678), vc_neg[0]);
    ref.gqaDecodeGatedRing(&q_neg, &kc_neg, &vc_neg, null, &out_neg, -2048, Micro.heads, Micro.kv_heads, Micro.head_dim, Micro.window, Micro.window, 0.088, .bf16);
    for (out_neg) |val| try t.expectEqual(@as(u16, 0), val);
}

test "muse_glimmer cuda e2e: KV memory-fit admission, OOM rollback, fail-closed safetensors, and Backend serving" {
    const io = std.testing.io;
    const fake_img align(8) = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const hw = fx.HostWeights.build(.bf16);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fx.writeCheckpoint(t.allocator, io, tmp.dir, &hw, .bf16, false, false);
    const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(dir);

    const gpu = try fake.FakeGpu.init(t.allocator);
    defer {
        gpu.expectClean() catch @panic("fake gpu leaked in backend/admission test");
        gpu.deinit();
    }
    var ops = try kernels.Ops.loadImages(&gpu.drv, &fake_img, &fake_img);
    defer ops.unload();
    var stream = try cuda.Stream.init(&gpu.drv, false);
    defer stream.deinit();

    // Device OOM during Weights.load via cuda.setAllocationLimit rolls back cleanly with zero leaks.
    const prev_lim = try cuda.setAllocationLimit(cuda.usage(false).device + 64 * 1024);
    defer _ = cuda.setAllocationLimit(prev_lim) catch {};
    try t.expectError(error.OutOfDeviceMemory, weights.load(t.allocator, io, &gpu.drv, dir, false));
    try t.expectEqual(@as(usize, 0), gpu.allocs.count());
    _ = try cuda.setAllocationLimit(prev_lim);

    var w = try weights.load(t.allocator, io, &gpu.drv, dir, false);
    defer w.deinit();
    var lin = try linear.LinearRunner.initWithLibrary(t.allocator, &gpu.drv, gpu.lt(), .bf16, 4096);
    defer lin.deinit();

    // Memory-fit KV admission: refuses kv8, vision, tight ParallelPastMemory; scales down when !lanes_fixed.
    const kv_plan = try layout.kvPlanForChunk(&w.config, 32, 4);
    const sc_bytes = try layout.scratchBytes(&w.config, 4);
    const budget_for_1 = w.device_bytes + sc_bytes + kv_plan.stream_bytes + 4096;
    try t.expectError(error.UnsupportedOption, kv_mod.KvCache.initWithBudget(t.allocator, &gpu.drv, stream, &w.config, budget_for_1, .{ .context = 32, .kv8 = true, .max_batch_rows = 4, .safety_reserve = 0 }));
    try t.expectError(error.ParallelPastMemory, kv_mod.KvCache.initWithBudget(t.allocator, &gpu.drv, stream, &w.config, budget_for_1, .{ .context = 32, .lanes = 2, .lanes_fixed = true, .max_batch_rows = 4, .safety_reserve = 0 }));
    var kv_fit = try kv_mod.KvCache.initWithBudget(t.allocator, &gpu.drv, stream, &w.config, budget_for_1, .{ .context = 32, .lanes = 4, .lanes_fixed = false, .max_batch_rows = 4, .safety_reserve = 0 });
    defer kv_fit.deinit();
    try t.expectEqual(@as(usize, 1), kv_fit.streams);

    // Exercise real lanes.backend.Backend lifecycle (prefillStep, first, queue, read, verify, keep, release).
    var eng = try fwd.Engine.init(t.allocator, &gpu.drv, stream, &ops, &w, &kv_fit, &lin, 4);
    defer eng.deinit();
    var mg = try be_mod.MuseGlimmer.init(t.allocator, &gpu.drv, &eng);
    defer mg.deinit();
    const b = mg.backend();
    const prompt = [_]u32{ 1, 5, 9, 13, 17 };
    var st_stream = try lanes.Stream.init(t.allocator, .{ .id = "s0", .prompt = &prompt, .max_new = 4 });
    defer st_stream.deinit(t.allocator);
    while (!try b.vtable.prefill_step.?(b.ptr, &st_stream, 2)) {}
    const h0 = try b.vtable.first(b.ptr, &st_stream, prompt.len);
    const tok0 = try b.vtable.read(b.ptr, h0);
    const want0 = ref.argmaxF32(&fx.cpuForwardRef(&hw, .bf16, &prompt)).token;
    try t.expectEqual(want0, tok0);
    const h1 = try b.vtable.queue(b.ptr, &st_stream, .{ .value = tok0 }, prompt.len + 1);
    const tok1 = try b.vtable.read(b.ptr, h1);
    const seq1 = [_]u32{ 1, 5, 9, 13, 17, tok0 };
    try t.expectEqual(ref.argmaxF32(&fx.cpuForwardRef(&hw, .bf16, &seq1)).token, tok1);
    var samp_out = [_]u32{ 0, 0 };
    var draft_out = [_]u32{0};
    var ver_out = [_]lanes.backend.Verified{.{ .sampled = &samp_out, .drafts = &draft_out }};
    const wins = [_]lanes.backend.Window{.{
        .stream = &st_stream,
        .pending = tok1,
        .held = 0,
        .tokens = &.{tok0},
        .parents = null,
        .positions = &.{ prompt.len + 2, prompt.len + 3 },
    }};
    try b.vtable.verify(b.ptr, &wins, &ver_out);
    try b.vtable.keep(b.ptr, &wins, &.{&.{0}});
    try t.expectError(error.NoDraftHead, b.vtable.draft(b.ptr, &.{.{ .stream = &st_stream, .follow = &.{}, .rows = null, .start = 0, .position = 1, .depth = 2 }}));
    b.vtable.release(b.ptr, &st_stream);

    // Verify native explain() covers every Muse-Glimmer refusal error.
    for ([_]anyerror{
        error.BuiltWithoutKernels, error.CapturedKernels,  error.VisionNotEnabled,   error.UnsupportedDtype,
        error.MissingTensor,       error.UnexpectedTensor, error.ContextOverWindow,  error.NonFiniteLogits,
        error.NoFreeSlot,          error.NoDraftHead,      error.ParallelPastMemory, error.NoStreamFits,
    }) |err| try t.expect(native.explain(null, err) != null);
    try t.expect(native.explain(null, error.OutOfMemory) == null);
}

test "muse_glimmer cuda e2e: safetensors fail-closed on missing, unexpected, wrong-dtype, and hostile configs" {
    const io = std.testing.io;
    const hw = fx.HostWeights.build(.bf16);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fx.writeCheckpoint(t.allocator, io, tmp.dir, &hw, .bf16, false, false);
    const dir = try std.fmt.allocPrint(t.allocator, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer t.allocator.free(dir);

    // Overwrite safetensors with a single stray tensor -> fails closed on UnexpectedTensor.
    const dummy = [_]u16{ 1, 2, 3, 4 };
    try core.checkpoint_fixture.write(t.allocator, io, tmp.dir, "model.safetensors", &.{
        .{ .name = "model.stray_scale", .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&dummy) },
    });
    try t.expectError(error.UnexpectedTensor, weights.textWeightBytes(t.allocator, io, dir));

    // Wrong dtype (F32 weight) -> fails closed on UnsupportedDtype.
    const f32_vals = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try core.checkpoint_fixture.write(t.allocator, io, tmp.dir, "model.safetensors", &.{
        .{ .name = "model.norm.weight", .dtype = "F32", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&f32_vals) },
    });
    try t.expectError(error.UnsupportedDtype, weights.textWeightBytes(t.allocator, io, dir));

    // Hostile oversized config dimensions, MLX quantization key, bad vision_config, and alignUp overflow.
    const big_hidden =
        \\{"model_type":"muse_glimmer_text","num_hidden_layers":4,"hidden_size":9999999,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"intermediate_size":512,
        \\"vocab_size":1024,"max_position_embeddings":4096,"sliding_window":64,"rms_norm_eps":1e-5,
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"]}
    ;
    try t.expectError(error.InvalidConfig, cfg_mod.Config.parse(t.allocator, big_hidden, null));
    const mlx_quant =
        \\{"model_type":"muse_glimmer_text","quantization":{"bits":4,"group_size":64},"num_hidden_layers":4,
        \\"hidden_size":256,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"intermediate_size":512,
        \\"vocab_size":1024,"max_position_embeddings":4096,"sliding_window":64,"rms_norm_eps":1e-5,
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"]}
    ;
    try t.expectError(error.UnsupportedDtype, cfg_mod.Config.parse(t.allocator, mlx_quant, null));
    const bad_vis =
        \\{"model_type":"muse_glimmer_text","vision_config":"bad","num_hidden_layers":4,"hidden_size":256,
        \\"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"intermediate_size":512,"vocab_size":1024,
        \\"max_position_embeddings":4096,"sliding_window":64,"rms_norm_eps":1e-5,
        \\"layer_types":["sliding_attention","sliding_attention","sliding_attention","full_attention"]}
    ;
    try t.expectError(error.BadConfig, cfg_mod.Config.parse(t.allocator, bad_vis, null));
    try t.expectError(error.Overflow, layout.alignUpChecked(std.math.maxInt(u64) - 10, 256));
}
