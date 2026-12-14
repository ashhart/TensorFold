# Inkling 2 Mini Derisked on Metal

TensorFold 1.4.2 served this NVFP4 checkpoint on a 32 GiB Apple M6 Mac with one stream and an 8,192-token context.
The setup was verified with a text request, with the image tower enabled and drafting disabled.

```sh
tensorfold pull Blackfrost-AI/Inkling-2-Mini-Derisked@c352150aacc7d0ca4f6e4f4994cfe39b1077daa8

INKLING2_LOAD_LIMIT_GB=26.800603136 tensorfold serve Blackfrost-AI/Inkling-2-Mini-Derisked \
  --name inkling2-mini --host 127.0.0.1 --port 8080 --context 8192 --parallel 1 \
  --vision --no-drafts --spill-gib 0 --no-update-check
```

Use `inkling2-mini` at the local OpenAI-compatible base URL `http://127.0.0.1:8080/v1`.

On the tested M6, the default process budget refused this context with vision enabled. The command uses
the GPU's recommended Metal working-set size in decimal GB. TensorFold caps this setting at that
recommendation and reserves memory for the system. The setting applies to this server process.

The catalog estimates a 20.8 GiB floor from the safetensors and its 2 GiB runtime margin. Server
startup also accounts for the context and image tower. The released DFlash2 path can fail on long
image prompts as tracked in [#7706](https://github.com/ashhart/TensorFold/issues/7706).
