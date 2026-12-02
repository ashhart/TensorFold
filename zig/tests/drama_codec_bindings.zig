//! Compiles codec_net.zig's schedules, engine.zig's orchestration and weight_names.zig's load order over each backend.
const d3 = @import("drama3");

comptime {
    const C = d3.codec.Codec;
    for (.{ &C.load, &C.fork, &C.poison, &C.destroy, &C.reset, &C.decode, &C.encode }) |f| _ = f;
    const O = d3.tts.CodecOnly;
    for (.{ &O.open, &O.close, &O.decode, &O.encode, &O.weightBytes }) |f| _ = f;
    const E = d3.Engine;
    _ = &E.create;
    _ = &E.prefill;
    _ = &E.startPrompt;
    _ = &E.backboneChunk;
    _ = &E.promptChunk;
    _ = &E.finishPrompt;
    _ = &E.towerOnly;
    _ = &E.frameForced;
    _ = &E.frameStep;
    _ = &E.generate;
    _ = &d3.weights.load;
}
