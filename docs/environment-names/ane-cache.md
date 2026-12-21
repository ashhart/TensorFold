# Persistent macOS ANE compile cache environment names

`TF_ANE_CACHE` defaults to on (`0`/`false`/`off`/`no` disables persistent ANE caching); `XDG_CACHE_HOME` overrides
the default `~/.cache` base directory for `${XDG_CACHE_HOME:-~/.cache}/tensorfold/ane-v1`. See the
[inventory](../environment-names.md) for scopes and auditing.

## Variables

| Name | Scope | Tags |
| --- | --- | --- |
| `TF_ANE_CACHE` | release, tool, test | other |
| `XDG_CACHE_HOME` | release, tool, test | writes, loads |
