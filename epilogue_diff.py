from pathlib import Path
from collections import Counter
import re
import difflib

# Reuse the verified mainloop extractor.
s = Path("early_stage_diff.py").read_text()
exec(s[:s.index("\nvariants = {")])

paths = {
    "cuBLAS": (
        ref/"bench_swizzle8_2048_4096_4096"
        /"cublas_00.sass"
    ),
    "baseline": Path("bench_epilogue_base.sass"),
    "patched": Path("bench_epilogue.sass")
}

def full_kernel(path):
    text = path.read_text()

    parts = re.split(
        r'^\s*Function\s*:\s*(\S+)\s*$',
        text, flags=re.M
    )

    candidates = [
        parts[i+1]
        for i in range(1,len(parts),2)
        if "HMMA." in parts[i+1]
    ]

    assert len(candidates) == 1, path

    text = candidates[0]
    inst = []

    for line in text.splitlines():
        m = re.match(
            r"^\s*/\*([0-9a-fA-F]+)\*/"
            r"\s*(.*?)\s*;",
            line
        )

        if m:
            pc = int(m[1],16)
            asm = m[2]

            op = re.sub(
                r"^@\S+\s+", "", asm
            ).split()[0]

            inst.append((pc,op,asm))

    assert inst
    return text,inst

tails = {}
loops = {}

for name,path in paths.items():
    text,inst = full_kernel(path)
    loop = extract(path,512)

    start = loop[0][0]
    end = loop[-1][0]

    head = [x for x in inst if x[0] < start]
    tail = [x for x in inst if x[0] > end]

    loops[name] = loop
    tails[name] = tail

    print("\n====",name,"====")
    print("Prologue:",len(head))
    print("Mainloop:",len(loop))
    print("Epilogue:",len(tail))
    print("Total:",len(inst))

    report(name+" mainloop",loop)

    counts = Counter(
        op.split(".")[0]
        for _,op,_ in tail
    )

    print("\nEPILOGUE COUNTS")

    for op,n in counts.most_common():
        print(f"{op:16s} {n}")

    print("\nFIRST 40 POST-LOOP INSTRUCTIONS")

    for pc,op,asm in tail[:40]:
        print(f"{pc:04x}: {asm}")

    Path(f"epilogue_{name}.full.sass").write_text(
        text
    )

    Path(f"epilogue_{name}.tail.sass").write_text(
        "\n".join(
            f"{pc:04x}: {asm}"
            for pc,op,asm in tail
        )+"\n"
    )

    c = Counter(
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
        assert c[op] == n, (name,op,c[op])

print("\nEPILOGUE OPCODE DIFF")
print("OP             BLAS   BASE    NEW")

counts = {
    name: Counter(
        op.split(".")[0]
        for _,op,_ in tail
    )
    for name,tail in tails.items()
}

ops = set().union(
    *(c.keys() for c in counts.values())
)

for op in sorted(ops):
    print(
        f"{op:14}" +
        "".join(
            f"{counts[name][op]:7}"
            for name in paths
        )
    )

for region,data in [
    ("mainloop",loops),
    ("tail",tails)
]:
    Path(f"epilogue_{region}.diff").write_text(
        "".join(difflib.unified_diff(
            [asm+"\n"
             for _,_,asm in data["baseline"]],
            [asm+"\n"
             for _,_,asm in data["patched"]],
            fromfile="baseline",
            tofile="patched"
        ))
    )

print("\nSASS ANALYSIS VERIFIED")
