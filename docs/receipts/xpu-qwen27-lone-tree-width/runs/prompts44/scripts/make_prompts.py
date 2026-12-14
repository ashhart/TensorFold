#!/usr/bin/env python3
"""The campaign's prompt sets, deterministic. usage: make_prompts.py SCRIPTS_DIR OUT.json
Regimes: short text (10 + 2 other), short code (10 + 2 other), code ~7 600 (16 + 2 other), code 121k (3, descriptive).
Prompt 1 of each regime is the one already measured (text 29, code 7 588, code 121 022)."""
import json, sys
H, OUT = sys.argv[1], sys.argv[2]
CORP = {k: open(f"{H}/inputs/corp_{k}.txt", errors="ignore").read() for k in ("code", "text")}
TEXT = ["Write a detailed essay of about two hundred words on why local inference matters for privacy.",
        "Explain to a new employee, in about two hundred words, how a city's water supply reaches their tap.",
        "Describe the main causes of the French Revolution in a short, well structured essay.",
        "Write a short story of about two hundred words about a lighthouse keeper who receives a letter.",
        "Summarize the advantages and drawbacks of remote work for a small software company.",
        "Explain how vaccines train the immune system, for a curious twelve-year-old reader.",
        "Write a product description for a solar-powered bicycle lamp, with three short paragraphs.",
        "Give practical advice, in a structured list, for preparing a first marathon in six months.",
        "Compare trains and planes for a 600 kilometre trip in Europe, in a balanced short essay.",
        "Write a polite email to a landlord asking to repair a broken heating system before winter."]
CODE = ["Write a complete Python function that parses a CSV file and prints the average of each numeric column, "
        "with comments.",
        "Write a Python class implementing an LRU cache with get and put in constant time, with comments.",
        "Write a complete Python script that walks a directory tree and reports duplicate files by hash.",
        "Write a Python function that validates an email address with a regular expression, and its unit tests.",
        "Write a JavaScript function that debounces another function, with a short usage example.",
        "Write a complete Rust function that reads a text file and counts word frequencies, sorted by count.",
        "Write a Python function that merges overlapping intervals in a list, with docstring and examples.",
        "Write a SQL schema for a small library system with books, members and loans, with comments.",
        "Write a Go HTTP handler that returns the current time as JSON, with error handling.",
        "Write a Python implementation of binary search on a sorted list, iterative and recursive versions."]
TEXT_OTHER = ["Écris un court essai en français sur l'importance des bibliothèques municipales.",
              "Solve step by step: a train leaves at 9:40 at 84 km/h; when has it covered 231 km?"]
CODE_OTHER = ["Write a bash script that backs up a directory into a dated tar.gz and keeps the last seven.",
              "Write a Haskell function computing the Fibonacci sequence lazily, with a short explanation."]
ASKS = ["Review the code above in detail, then write one new, complete Python function in the same style.",
        "Explain what the code above does, function by function, then suggest two improvements with code.",
        "Write unit tests with pytest for the most important functions in the code above.",
        "Find possible bugs or edge cases in the code above and write corrected versions of the affected functions."]

def slice_(kind, start, chars):
    """`chars` of a corpus from the first line start at or after `start`."""
    c = CORP[kind]
    s = c.rfind("\n", 0, start) + 1 if start else 0
    return c[s:s + chars]

def long(kind, start, chars, ask):
    return "Here is the material:\n\n" + slice_(kind, start, chars) + "\n\n" + ask

# chars per token as measured by bench_modes.calib on this tokenizer: deep prompts are sized like the measured ones
import re
CPT = 20000 / (5179 - 15)  # bench_modes.calib on the code corpus: the measured 7 588 and 121 022 prompts, sha-checked
out = []
for i, t in enumerate(TEXT): out.append({"regime": "text", "id": f"text{i+1:02d}", "other": False, "content": t})
for i, t in enumerate(TEXT_OTHER): out.append({"regime": "text", "id": f"text-o{i+1}", "other": True, "content": t})
for i, t in enumerate(CODE): out.append({"regime": "code", "id": f"code{i+1:02d}", "other": False, "content": t})
for i, t in enumerate(CODE_OTHER): out.append({"regime": "code", "id": f"code-o{i+1}", "other": True, "content": t})
deep_chars = int((8192 - 300) * CPT)
# every deep prompt in band 0 (< 8 192 rows) near 7 600: slices rescaled by the prompt tokens a first round measured
import os
PT = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "deep_pt_round1.json")))
def fit(id_, chars): return int(chars * 7588 / PT[id_]) if id_ in PT else chars
for i in range(16):
    start = 0 if i == 0 else i * (len(CORP["code"]) - deep_chars) // 16
    out.append({"regime": "deep", "id": f"deep{i+1:02d}", "other": False,
                "content": long("code", start, fit(f"deep{i+1:02d}", deep_chars), ASKS[0] if i == 0 else ASKS[i % 4])})
tchars = int(deep_chars * 1.0)
for i, start in enumerate((0, 600000)):
    out.append({"regime": "deep", "id": f"deep-o{i+1}", "other": True,
                "content": long("text", start, fit(f"deep-o{i+1}", tchars), "Write a detailed, well structured summary of the documentation above.")})
lchars = int((131072 - 300) * CPT)
for i, start in enumerate((0, 520000, 1040000)):
    out.append({"regime": "long", "id": f"long{i+1}", "other": False, "content": long("code", start, lchars, ASKS[0])})
json.dump(out, open(OUT, "w"), indent=1)
print(len(out), "prompts")
