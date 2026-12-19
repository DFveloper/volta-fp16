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


reference = extract(
    ref/"bench_swizzle8_2048_4096_4096"/"cublas_00.sass",
    512
)

baseline = extract(
    ref/"bench_swizzle8_2048_4096_4096"/"custom_00.sass",
    512
)

patched = extract(root/"address.sass",512)

a = report("cuBLAS",reference)
b = report("baseline",baseline)
c = report("address patched",patched)

print("\nOPCODE DIFF")
print("OP             BLAS   OLD   NEW")

for op in sorted(a.keys() | b.keys() | c.keys()):
    print(
        f"{op:14} "
        f"{a[op]:5} {b[op]:5} {c[op]:5}"
    )

for name,body in [
    ("cublas",reference),
    ("baseline",baseline),
    ("address",patched)
]:
    h = 0
    lines = []

    for pc,op,asm in body:
        if op.startswith("HMMA"):
            h += 1

        elif h < 128:
            lines.append(
                f"HMMA={h:3d} PC={pc:04x} {asm}"
            )

    Path(f"{name}_prefetch.txt").write_text(
        "\n".join(lines)+"\n"
    )

Path("address.diff").write_text(
    "".join(difflib.unified_diff(
        [op+"\n" for _,op,_ in reference],
        [op+"\n" for _,op,_ in patched],
        fromfile="cublas",
        tofile="address"
    ))
)

print("\nSASS ANALYSIS VERIFIED")
