//! Compile the real serving call graph; this object is never linked or run by the host check.
const tf = @import("tensorfold");
const fz = tf.flashnext_replay;
test "TP host sync serving compile" {
    _ = &tf.flashnext_engine.Engine.generateFrom;
    _ = &fz.Model.window;
    _ = &fz.Model.mtpRun;
    _ = &fz.Prompt.chunkPair;
    _ = &tf.flashnext_engine.Engine.loadConfigured;
    _ = &tf.flashnext_engine.Engine.deinit;
}
