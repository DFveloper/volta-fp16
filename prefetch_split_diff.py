from pathlib import Path
from collections import Counter
import re
import difflib

root = Path(".")
ref = (
    root / "sass-verified.DFxVaK" / "verified"
)

def extract(path, expected):
    text = path.read_text()

    inst = []
    for line in text.splitlines():
        m = re.match(
            r"^\s*/\*([0-9a-fA-F]+)\*/"
            r"\s*(.*?)\s*;",
            line
        )

        if m:
            addr = int(m[1], 16)
            asm = m[2]
            op = re.sub(
                r"^@\S+\s+", "", asm
            ).split()[0]

            inst.append((addr, op, asm))

    # Split at function address resets.
    functions = []
    part = []

    for x in inst:
        if part and x[0] <= part[-1][0]:
            functions.append(part)
            part = []
        part.append(x)

    if part:
        functions.append(part)

    candidates = []

    for fn in functions:
        for addr, op, asm in fn:
            if op.split(".")[0] != "BRA":
                continue

            m = re.search(
                r"0x([0-9a-fA-F]+)", asm
            )

            if not m:
                continue

            target = int(m[1], 16)

            if target >= addr:
                continue

            body = [
                x for x in fn
                if target <= x[0] <= addr
            ]

            hmma = sum(
                x[1].startswith("HMMA")
                for x in body
            )

            if hmma == expected:
                candidates.append(body)

    assert len(candidates) == 1, (
        path, expected, len(candidates)
    )

    return candidates[0]

def report(name, body):
    h = 0
    events = {}

    for addr,op,asm in body:
        base = op.split(".")[0]

        if base == "HMMA":
            h += 1
        elif base in ("LDG","LDS","STS","BAR","R2P"):
            events.setdefault(base, []).append(h)

    print("\n====", name, "====")
    print("instructions:", len(body))

    for op, positions in events.items():
        print(op, positions)

    return Counter(
        op.split(".")[0]
        for _,op,_ in body
    )


variants = {
    "cuBLAS": (
        ref/"bench_swizzle8_2048_4096_4096"
        /"cublas_00.sass"
    ),
    "combined": root/"bench_combined.sass",
    "early_stage": root/"early_stage.sass",
    "prefetch_split": root/"prefetch_split.sass"
}

bodies = {
    name: extract(path,512)
    for name,path in variants.items()
}

def positions(body):
    h = 0
    events = {}

    for pc,op,asm in body:
        op = op.split(".")[0]

        if op == "HMMA":
            h += 1
        else:
            events.setdefault(op,[]).append(h)

    return events

reference = positions(bodies["cuBLAS"])

for name,body in bodies.items():

    counts = report(name,body)

    p = positions(body)
    distance = 0

    for op in ("LDG","LDS","STS","R2P","BAR"):
        a = reference.get(op,[])
        b = p.get(op,[])

        assert len(a) == len(b), (name,op)

        distance += sum(
            abs(x-y) for x,y in zip(a,b)
        )

    bar = next(
        i for i,(_,op,_) in enumerate(body)
        if op.startswith("BAR.")
    )

    lds = next(
        i for i in range(bar+1,len(body))
        if body[i][1].startswith("LDS.")
    )

    print("Schedule distance:",distance)
    print("BAR -> LDS instructions:",lds-bar-1)
    print("Post-BAR instructions:",len(body)-bar-1)

    print("\nPOST-BAR SASS")

    for pc,op,asm in body[bar:lds+1]:
        print(f"{pc:04x}: {asm}")

    Path(f"prefetch_split_{name}.loop.sass").write_text(
        "\n".join(
            f"{pc:04x}: {asm}"
            for pc,op,asm in body
        )+"\n"
    )

    if name != "cuBLAS":
        Path(f"prefetch_split_{name}.diff").write_text(
            "".join(difflib.unified_diff(
                [op+"\n" for _,op,_ in bodies["cuBLAS"]],
                [op+"\n" for _,op,_ in body],
                fromfile="cuBLAS",
                tofile=name
            ))
        )

    assert counts["HMMA"] == 512
    assert counts["LDG"] == 8
    assert counts["LDS"] == 32
    assert counts["STS"] == 16
    assert counts["BAR"] == 1

print("\nSASS ANALYSIS VERIFIED")
