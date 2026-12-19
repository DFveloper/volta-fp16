from pathlib import Path
from collections import Counter
import difflib
import re

root = Path(__file__).parent
symbols = set(
    (root/"symbols.txt").read_text().splitlines()
)

dest = root/"diff"
dest.mkdir(exist_ok=True)

inst_re = re.compile(
    r'^\s*/\*([0-9a-fA-F]+)\*/\s*'
    r'((?:@!?[A-Z]+\d*\s+)?'
    r'[A-Z][A-Z0-9.]*\s+.*?)\s*;'
)

def parse(text):
    result = []

    for line in text.splitlines():
        m = inst_re.match(line)

        if not m:
            continue

        addr = int(m[1],16)
        asm = m[2]
        op = re.sub(
            r'^@\S+\s+', '', asm
        ).split()[0]

        result.append((addr,op,asm))

    return result

def loops(inst):
    candidates = []

    for addr,op,asm in inst:
        if op.split('.')[0] != "BRA":
            continue

        match = re.search(r'\b0x([0-9a-fA-F]+)',asm)
        if not match:
            continue

        target = int(match[1],16)

        if target >= addr:
            continue

        body = [
            i for i in inst
            if target <= i[0] <= addr
        ]

        hmma = sum(
            op.startswith("HMMA")
            for _,op,_ in body
        )

        if hmma:
            candidates.append(
                (hmma,target,addr,body)
            )

    return sorted(
        candidates,
        key=lambda x:x[0],
        reverse=True
    )

def report(inst):
    counts = Counter(
        op.split('.')[0] for _,op,_ in inst
    )

    lines = [
        f"instructions={len(inst)}",
        f"HMMA={counts['HMMA']}",
        "",
        "OPCODE COUNTS"
    ]

    for op,n in counts.most_common():
        lines.append(f"{op:16s} {n:5d}")

    lines.append("\nMEMORY / PREDICATE SCHEDULE")

    hmma = 0
    for addr,op,asm in inst:
        base = op.split('.')[0]

        if base == "HMMA":
            hmma += 1

        if base in {
            "LDG","LDS","STS","BAR","R2P","P2R"
        }:
            lines.append(
                f"HMMA={hmma:4d} "
                f"PC={addr:04x} {asm}"
            )

    return "\n".join(lines)

files = [root/"custom.sass"]
files += list((root/"cubin").rglob("*.sass"))

all_kernels = {}

for f in files:
    text = f.read_text(errors="replace")

    parts = re.split(
        r'^\s*Function\s*:\s*(\S+)\s*$',
        text, flags=re.M
    )

    for i in range(1,len(parts),2):
        sym,body = parts[i:i+2]

        if sym not in symbols:
            continue

        inst = parse(body)
        candidates = loops(inst)

        source = (
            "custom" if f == root/"custom.sass"
            else str(f.parent.name)
        )

        tag = f"{source}_{len(all_kernels):02d}"

        (dest/f"{tag}.full.sass").write_text(
            "Function : "+sym+"\n"+body
        )

        print(tag,sym[:180])

        if not candidates:
            print("  no HMMA backward loop")
            continue

        print("  candidates:",
            [(h,hex(a),hex(b))
             for h,a,b,_ in candidates]
        )

        h,a,b,main = candidates[0]

        (dest/f"{tag}.report.txt").write_text(
            sym+"\n"+
            f"loop={a:#x}..{b:#x}\n"+
            report(main)
        )

        (dest/f"{tag}.loop.sass").write_text(
            "\n".join(
                f"{addr:04x}: {asm}"
                for addr,op,asm in main
            )
        )

        all_kernels[tag] = main

customs = [
    (tag,body) for tag,body in all_kernels.items()
    if tag.startswith("custom_")
]

references = [
    (tag,body) for tag,body in all_kernels.items()
    if not tag.startswith("custom_")
]

for ct,cb in customs:
    for rt,rb in references:

        a = [op for _,op,_ in rb]
        b = [op for _,op,_ in cb]

        diff = difflib.unified_diff(
            a,b,
            fromfile=rt,
            tofile=ct,
            lineterm=""
        )

        (dest/f"{rt}_vs_{ct}.diff").write_text(
            "\n".join(diff)
        )

print("\nDONE:",dest)
