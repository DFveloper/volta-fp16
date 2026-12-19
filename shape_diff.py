from pathlib import Path
from collections import Counter
import re
import hashlib

s = Path("dispatch_diff.py").read_text()
exec(s[:s.index('\nbase = functions(')])

def words(body):
    return re.findall(
        r'/\*\s*(0x[0-9a-fA-F]{16})\s*\*/',
        body
    )

def find_loop(inst):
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

        hmma = sum(
            op.startswith("HMMA")
            for _,op,_ in loop
        )

        if hmma in (128,512):
            candidates.append((hmma,loop))

    assert len(candidates) == 1

    return candidates[0]

reports = {}

for binary in ("bench_shape_base","bench_shape"):

    kernels = functions(binary+".sass")

    assert len(kernels) == (
        2 if binary == "bench_shape_base" else 4
    )

    for symbol,(body,inst) in kernels.items():

        hmma,loop = find_loop(inst)

        tile = 128 if hmma == 512 else 64

        mode = (
            "copy" if "CopyLinearCombination" in symbol
            else "general"
        )

        tag = f"{binary}_{tile}_{mode}"

        tail = [
            x for x in inst
            if x[0] > loop[-1][0]
        ]

        counts = Counter(
            op.split(".")[0]
            for _,op,_ in tail
        )

        data = words(body)
        assert data

        reports[(binary,tile,mode)] = data

        print("\n====",tag,"====")
        print("Instructions:",len(inst))
        print("Mainloop:",len(loop))
        print("HMMA:",hmma)
        print("Epilogue:",len(tail))

        for op in ("FMUL","FFMA","LDG","STG","BAR"):
            print(op,counts[op])

        if mode == "copy":
            assert counts["FMUL"] == 0
            assert counts["FFMA"] == 0
            assert counts["LDG"] == 0

        print(
            "Encoding SHA256:",
            hashlib.sha256(
                "".join(data).encode()
            ).hexdigest()
        )

        Path(f"{tag}.full.sass").write_text(body)

for mode in ("general","copy"):
    a = reports[("bench_shape_base",128,mode)]
    b = reports[("bench_shape",128,mode)]

    print(
        f"\nLarge {mode}:",
        "IDENTICAL" if a == b else "CHANGED"
    )

print("\nSASS ANALYSIS VERIFIED")
