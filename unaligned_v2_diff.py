from pathlib import Path
from collections import Counter
import re

s = Path("dispatch_diff.py").read_text()
exec(s[:s.index("\nbase = functions(")])

base = functions("unaligned.sass")
new = functions("unaligned_v2.sass")

assert len(base) == 6
assert len(new) == 8

def words(body):
    return re.findall(
        r'/\*\s*(0x[0-9a-fA-F]{16})\s*\*/',
        body
    )

for symbol,(body,inst) in base.items():

    assert symbol in new

    same = words(body) == words(new[symbol][0])

    print(
        "Existing kernel:",
        "IDENTICAL" if same else "CHANGED",
        symbol[:60]
    )

variants = {}

for symbol,(body,inst) in new.items():

    if "wmma_unaligned" not in symbol:
        continue

    loops = []

    for pc,op,asm in inst:

        if op.split(".")[0] != "BRA":
            continue

        match = re.search(
            r"0x([0-9a-fA-F]+)",asm
        )

        if not match:
            continue

        start = int(match[1],16)

        if start >= pc:
            continue

        region = [
            x for x in inst
            if start <= x[0] <= pc
        ]

        hmmas = sum(
            op.startswith("HMMA")
            for _,op,_ in region
        )

        loops.append((start,pc,hmmas,region))

    candidates = [
        x for x in loops if x[2] > 0
    ]

    assert candidates, symbol

    start,end,hmmas,loop = max(
        candidates,key=lambda x:len(x[3])
    )

    if "wmma_unaligned_v2" not in symbol:
        name = "old"
    elif hmmas == 32:
        name = "v2_32"
    elif hmmas == 128:
        name = "v2_64"
    else:
        raise RuntimeError((symbol,hmmas))

    assert name not in variants

    counts = Counter(
        op.split(".")[0]
        for _,op,_ in loop
    )

    variants[name] = counts

    print("\n====",name,"====")
    print("Total instructions:",len(inst))
    print("Mainloop instructions:",len(loop))
    print("Mainloop HMMA:",hmmas)

    for op,n in counts.most_common():
        print(f"{op:12s} {n}")

    nested = [
        x for x in loops
        if start <= x[0] and x[1] < end
    ]

    print("Nested backward branches:",len(nested))

    for begin,finish,h,region in nested:
        print(
            f"  {begin:04x}..{finish:04x}",
            f"instructions={len(region)} HMMA={h}"
        )

    print(
        "Address arithmetic / HMMA:",
        (counts["IMAD"]+counts["LEA"])/hmmas
    )

    Path(
        f"unaligned_v2_{name}.full.sass"
    ).write_text(body)

    Path(
        f"unaligned_v2_{name}.loop.sass"
    ).write_text(
        "\n".join(
            f"{pc:04x}: {asm}"
            for pc,op,asm in loop
        )+"\n"
    )

assert set(variants) == {
    "old","v2_32","v2_64"
}

print("\nWMMA V2 SASS VERIFIED")
