from pathlib import Path
from collections import Counter
import hashlib

s = Path("shape_diff.py").read_text()
exec(s[:s.index("\nreports = {}")])

base = functions("bench_longk_base.sass")
new = functions("bench_longk.sass")

assert len(base) == 4
assert len(new) == 5

assert set(base).issubset(new)

for symbol,(body,inst) in base.items():

    a = words(body)
    b = words(new[symbol][0])

    hmma,loop = find_loop(inst)

    tile = 128 if hmma == 512 else 64

    mode = (
        "copy" if "CopyLinearCombination" in symbol
        else "general"
    )

    print(
        f"Existing {tile} {mode}:",
        "IDENTICAL" if a == b else "CHANGED"
    )

    assert a == b, symbol

symbol = next(iter(set(new) - set(base)))
body,inst = new[symbol]

hmma,loop = find_loop(inst)

assert hmma == 128

tail = [
    x for x in inst
    if x[0] > loop[-1][0]
]

counts = Counter(
    op.split(".")[0]
    for _,op,_ in loop
)

print("\n==== Split-K 64x64 ====")
print("Total instructions:",len(inst))
print("Mainloop:",len(loop))
print("Post-loop:",len(tail))

for op,n in counts.most_common():
    print(f"{op:12s} {n}")

assert counts["HMMA"] == 128
assert counts["LDG"] == 4
assert counts["LDS"] == 16
assert counts["STS"] == 8

print("\nSEMAPHORE / SYNCHRONIZATION")

for pc,op,asm in tail:
    if any(x in asm for x in (
        "MEMBAR",
        "STRONG",
        "BAR.RED",
        "ERRBAR"
    )):
        print(f"{pc:04x}: {asm}")

Path("longk_split.full.sass").write_text(body)

Path("longk_split.loop.sass").write_text(
    "\n".join(
        f"{pc:04x}: {asm}"
        for pc,op,asm in loop
    )+"\n"
)

print("\nSASS ANALYSIS VERIFIED")
