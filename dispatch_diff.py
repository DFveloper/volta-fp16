from pathlib import Path
from collections import Counter
import difflib
import re

def functions(path):
    text = Path(path).read_text()

    parts = re.split(
        r'^\s*Function\s*:\s*(\S+)\s*$',
        text,
        flags=re.M
    )

    out = {}

    for i in range(1,len(parts),2):
        name,body = parts[i:i+2]

        if "HMMA." not in body:
            continue

        inst = []

        for line in body.splitlines():
            m = re.match(
                r"^\s*/\*([0-9a-fA-F]+)\*/"
                r"\s*(.*?)\s*;",
                line
            )

            if not m:
                continue

            pc = int(m[1],16)
            asm = m[2]

            op = re.sub(
                r"^@\S+\s+","",asm
            ).split()[0]

            inst.append((pc,op,asm))

        out[name] = (body,inst)

    return out

def mainloop(inst):
    candidates = []

    for pc,op,asm in inst:
        if op.split(".")[0] != "BRA":
            continue

        m = re.search(r"0x([0-9a-fA-F]+)",asm)

        if not m:
            continue

        start = int(m[1],16)

        if start >= pc:
            continue

        loop = [
            x for x in inst
            if start <= x[0] <= pc
        ]

        if sum(
            x[1].startswith("HMMA")
            for x in loop
        ) == 512:
            candidates.append(loop)

    assert len(candidates) == 1

    return candidates[0]

base = functions("bench_dispatch_base.sass")
new = functions("bench_dispatch.sass")

assert len(base) == 1
assert len(new) == 2

variants = {
    "baseline": next(iter(base.values()))
}

for name,data in new.items():

    if "CopyLinearCombination" in name:
        variants["copy"] = data
    elif "HostLinearCombination" in name:
        variants["general"] = data
    else:
        raise RuntimeError(name)

assert set(variants) == {
    "baseline","general","copy"
}

reports = {}
regions = {}

for name,(body,inst) in variants.items():

    loop = mainloop(inst)

    head = [
        x for x in inst if x[0] < loop[0][0]
    ]

    tail = [
        x for x in inst if x[0] > loop[-1][0]
    ]

    count = Counter(
        op.split(".")[0]
        for _,op,_ in tail
    )

    reports[name] = count
    regions[name] = {"loop":loop,"tail":tail}

    print("\n====",name,"====")
    print("Prologue:",len(head))
    print("Mainloop:",len(loop))
    print("Epilogue:",len(tail))
    print("Total:",len(inst))

    lc = Counter(
        op.split(".")[0]
        for _,op,_ in loop
    )

    for op,n in {
        "HMMA":512,
        "LDG":8,
        "LDS":32,
        "STS":16,
        "BAR":1
    }.items():
        assert lc[op] == n, (name,op,lc[op])

    for op in [
        "FMUL","FFMA","FADD",
        "LDG","STG","ISETP","BRA","BAR"
    ]:
        print(f"{op:12s} {count[op]}")

    Path(f"dispatch_{name}.full.sass").write_text(body)

    for region,data in regions[name].items():
        Path(
            f"dispatch_{name}.{region}.sass"
        ).write_text(
            "\n".join(
                f"{pc:04x}: {asm}"
                for pc,op,asm in data
            )+"\n"
        )

print("\nEPILOGUE DIFF")
print("OP            BASE    GENERAL     COPY")

ops = set().union(
    *(c.keys() for c in reports.values())
)

for op in sorted(ops):
    print(
        f"{op:14}" +
        "".join(
            f"{reports[n][op]:9}"
            for n in ("baseline","general","copy")
        )
    )

for name in ("general","copy"):
    for region in ("loop","tail"):

        a = regions["baseline"][region]
        b = regions[name][region]

        Path(
            f"dispatch_{name}.{region}.diff"
        ).write_text(
            "".join(difflib.unified_diff(
                [asm+"\n" for _,_,asm in a],
                [asm+"\n" for _,_,asm in b],
                fromfile="baseline",
                tofile=name
            ))
        )

# The copy-only output path should need
# neither multiply nor fused multiply-add.
assert reports["copy"]["FMUL"] == 0
assert reports["copy"]["FFMA"] == 0

print("\nCOPY EPILOGUE VERIFIED")
print("SASS ANALYSIS VERIFIED")
