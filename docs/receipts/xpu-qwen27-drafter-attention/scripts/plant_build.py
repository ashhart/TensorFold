"""Builds inputs/corp_plant.txt: corp_code with one PLANT-7731 line ~1,750 tokens before the end, and plant_ask.txt.
usage: plant_build.py URL INPUTS_DIR [TOKENS]"""
import json, os, random, sys, urllib.request
URL = sys.argv[1]
Q = sys.argv[2].rstrip("/") + "/"
C = open(Q + "corp_code.txt", errors="ignore").read()
T = int(sys.argv[3]) if len(sys.argv) > 3 else 29000
BACK = 1750  # tokens between the planted span and the end of the prompt
ASK = "Quote verbatim the single line that starts with PLANT-7731 from the material above, and nothing else."
rnd = random.Random(7731)
words = ["lark", "mold", "ibis", "quay", "rune", "tarn", "wisp", "yarn", "zinc", "brae", "cove", "dune", "ewer", "fjord", "gale", "hasp"]
PLANT = "PLANT-7731: " + " ".join("%s%d" % (rnd.choice(words), rnd.randrange(10, 99)) for _ in range(34))


def toks(text):
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "max_tokens": 1, "temperature": 0, "draft": False}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=600))["usage"]["prompt_tokens"]


pt = toks("Here is the material:\n\n" + C[:20000] + "\n\n" + ASK)
cpt = 20000 / (pt - 40)
n_total = int((T - 60) * cpt)
back_chars = int(BACK * cpt)
for it in range(3):
    pre = C[: n_total - back_chars]
    post = C[n_total - back_chars : n_total]
    text = "Here is the material:\n\n" + pre + "\n" + PLANT + "\n" + post + "\n\n" + ASK
    total = toks(text)
    upto = toks("Here is the material:\n\n" + pre + "\n" + PLANT)
    dist = total - upto
    print("iter", it, "chars/token %.3f" % cpt, "prompt", total, "span ends", dist, "tokens before the end", flush=True)
    if abs(total - T) < 150 and 1700 <= dist <= 1800:
        break
    back_chars = int(back_chars * (1750 / max(dist, 1)))
    n_total = int(n_total * (T / total))
open(Q + "corp_plant.txt", "w").write(C[: n_total - back_chars] + "\n" + PLANT + "\n" + C[n_total - back_chars : n_total])
open(Q + "plant_ask.txt", "w").write(ASK)
print("PLANT line:", PLANT)
