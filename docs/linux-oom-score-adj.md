# Linux OOM victim preference

`TF_OOM_SCORE_ADJ=500` or `tensorfold serve MODEL --oom-score-adj 500` opts the inference
process into a Linux OOM score adjustment. The CLI flag overrides a valid environment value;
`--oom-score-adj=0` explicitly requests zero. Unset or exactly empty environment text disables
this feature and performs no write. Whitespace-only environment text is refused.

Values must be decimal integers from `-1000` to `1000`, with an optional minus sign.
A plus sign, padding, separators, trailing text, overflow and out-of-range values stop startup
before model loading. Empty CLI values are invalid. Invalid environment values remain errors
when a flag is present.

Positive scores, such as `500` or `800`, make Linux more likely to select this process as an
OOM victim. This is a preference, not a guarantee or a memory limit. Negative scores reduce
that preference and usually require permission. Linux writes `/proc/self/oom_score_adj`;
other operating systems report `unsupported_os`. A denied or unavailable kernel control
prints a warning and startup continues. No checkpoint or GPU arithmetic changes.
