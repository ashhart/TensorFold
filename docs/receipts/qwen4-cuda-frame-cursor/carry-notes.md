# Carry notes

Qwen4 CUDA can commit a verified recurrent frame by index. The frame moves only if neither side fits the next run.
The default backend keeps its allocation size and copy path. [#7815](https://github.com/ashhart/TensorFold/pull/7815)
