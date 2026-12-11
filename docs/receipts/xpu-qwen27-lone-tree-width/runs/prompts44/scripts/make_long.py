#!/usr/bin/env python3
"""Long-context set: long1-3 as in prompts.json, plus five code slices at other offsets.
usage: make_long.py PROMPTS.json OUT.json"""
import json, sys
exec(open("make_prompts.py").read().split("# chars per token")[0].replace("H, OUT = sys.argv[1], sys.argv[2]", "H, OUT = '.', None"))
CPT = 20000 / (5179 - 15)
old = [p for p in json.load(open(sys.argv[1])) if p["regime"] == "long"]
lchars = int((131072 - 300) * CPT * 0.97)  # a margin under the 132 096 context, still in band 4 (65 536 to 131 071 rows)
out = old + [{"regime": "long", "id": f"long{i + 4}", "other": False, "content": long("code", start, lchars, ASKS[1 + i % 3])}
             for i, start in enumerate((130000, 260000, 390000, 650000, 780000))]
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(len(out), [len(p["content"]) for p in out])
