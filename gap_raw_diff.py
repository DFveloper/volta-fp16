import gzip
import re
from pathlib import Path
from collections import Counter

def functions(path):
    s = gzip.open(path,"rt").read()

    return {
        b.splitlines()[0].strip():b
        for b in re.split(
            r"^\s*Function : ",s,flags=re.M
        )[1:]
    }

def encoding(body):
    return re.findall(
        r"/\*\s*(0x[0-9a-fA-F]{16})\s*\*/",
        body
    )

def mainloop(body):

    ins = []

    for m in re.finditer(
        r"^\s*/\*([0-9a-fA-F]+)\*/\s*(.*?)\s*;",
        body,flags=re.M
    ):
        pc = int(m[1],16)
        asm = m[2]

        op = re.sub(
            r"^@\S+\s+","",asm
        ).split()[0].split(".")[0]

        ins.append((pc,op,asm))

    candidates = []

    for pc,op,asm in ins:

        if op != "BRA":
            continue

        m = re.search(r"0x([0-9a-fA-F]+)",asm)

        if not m or int(m[1],16) >= pc:
            continue

        region = [
            x for x in ins
            if int(m[1],16) <= x[0] <= pc
        ]

        if any(x[1]=="HMMA" for x in region):
            candidates.append(region)

    return max(candidates,key=len)

def report(loop):

    c = Counter(op for _,op,_ in loop)
    group = c["HMMA"]//8

    hmma = 0
    loads = [0]*9

    stores = []
    bars = []
    packs = []

    for pc,op,asm in loop:

        if op == "HMMA":
            hmma += 1

        elif op == "LDG":
            loads[min(8,hmma//group)] += 1

        elif op == "STS":
            stores.append(hmma)

        elif op == "PRMT":
            packs.append(hmma)

        elif op == "BAR":
            bars.append(hmma)

    print("Instructions:",len(loop))
    print("HMMA:",c["HMMA"])
    print("LDG:",c["LDG"])
    print("PRMT:",c["PRMT"])
    print("R2P:",c["R2P"])
    print("LDG per MMA group:",loads)
    print("PRMT positions:",packs)
    print("STS positions:",stores)
    print("BAR positions:",bars)
    print("HMMA after BAR:",
          [hmma-x for x in bars])

    return c

a = functions("gap_r2p.sass.gz")
b = functions("gap_raw.sass.gz")

assert set(a) == set(b)

targets = 0

for name in a:

    target = (
        "MmaPipelined" in name and
        (
            "LinearCombinationIfLi1E" in name or
            "ConvertIfLi1E" in name
        )
    )

    if not target:

        assert encoding(a[name]) == encoding(b[name]), (
            "Unexpected change",name
        )

        continue

    targets += 1

    shape = re.search(
        r"GemmShapeILi(\d+)ELi(\d+)ELi32EE",
        name
    )

    mode = (
        "P" if "GemmSplitKParallel" in name
        else "S"
    ) + shape[2]

    print("\n========",mode,"========")

    print("--- Old R2P ---")
    x = mainloop(a[name])
    c0 = report(x)

    print("--- Raw Pipeline ---")
    y = mainloop(b[name])
    c1 = report(y)

    assert c0["HMMA"] == c1["HMMA"]
    assert c0["HMMA"] in (128,256)

    Path(f"gap_raw_{mode}.loop.sass").write_text(
        "\n".join(
            f"{pc:04x}: {asm}"
            for pc,op,asm in y
        )+"\n"
    )

assert targets == 4

print("\nUNRELATED KERNEL ENCODINGS IDENTICAL")
print("RAW SASS CHECK COMPLETE")
