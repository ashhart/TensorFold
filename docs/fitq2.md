# FITQ 2.0 required features

Before distributing a pack, compare the features it requires with the ones the target
TensorFold build supports. You only need the manifest and the CLI for this check:

```sh
jq '.meta.required_features // []' fitq_manifest.json
tensorfold capabilities --json | jq '.fitq2.required_features'
```

Every name in the first list must appear in the second. An empty second list means
no extensions are supported. A missing `fitq2` entry is not evidence of support.
Even if the lists are compatible, serving requires a loader for the model family and backend.

| Required feature | Reader behavior |
| --- | --- |
| `output_mask` | Refused. Tensor shapes and types do not specify how or when to apply `pre_mask` and `output_mask`. Ignoring them could change the model's output. |
| Unknown feature | Refused. The error names the first unsupported feature. |

For example, a manifest requiring `["output_mask"]` cannot load on a build that reports `[]`.
Use a pack exported without the mask requirement. Do not delete the feature name from the
manifest: that does not convert the weights.
