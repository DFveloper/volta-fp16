from pathlib import Path
from collections import Counter
import subprocess
import sqlite3
import hashlib
import difflib
import shutil
import json
import os
import re

root = Path(__file__).resolve().parent
fp16 = Path(os.environ["FP16"])
result = root / "verified"
result.mkdir(exist_ok=False)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def run(args, log, cwd=None, env=None):
    print("+", " ".join(map(str, args)), flush=True)

    with open(log, "w") as f:
        p = subprocess.run(
            list(map(str, args)),
            cwd=cwd,
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT
        )

    if p.returncode:
        print(Path(log).read_text()[-4000:])
        raise RuntimeError(
            f"Command failed: {args[0]}, log={log}"
        )

def sha(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)

    return h.hexdigest()

function_re = re.compile(
    r"^\s*Function\s*:\s*(\S+)"
)

def functions(path, wanted=None):
    found = {}
    name = None
    body = []

    def save():
        if name is None or not body:
            return

        if wanted is not None and name not in wanted:
            return

        value = "".join(body)

        if name in found and found[name] != value:
            raise RuntimeError(
                f"Conflicting symbol: {name}"
            )

        found[name] = value

    with open(path, errors="replace") as f:
        for line in f:
            match = function_re.match(line)

            if match:
                save()
                name = match[1]
                body = [line]

            elif name is not None:
                body.append(line)

        save()

    return found

instruction_re = re.compile(
    r"^\s*/\*([0-9a-fA-F]+)\*/"
    r"\s*(.*?)\s*;"
)

def instructions(text):
    out = []

    for line in text.splitlines():
        match = instruction_re.match(line)

        if not match:
            continue

        addr = int(match[1], 16)
        asm = match[2]

        op = re.sub(
            r"^@\S+\s+", "", asm
        ).split()[0]

        out.append((addr, op, asm))

    return out

def mainloops(text):
    inst = instructions(text)
    loops = []

    for addr, op, asm in inst:
        if op.split(".")[0] != "BRA":
            continue

        m = re.search(r"0x([0-9a-fA-F]+)", asm)

        if not m:
            continue

        target = int(m[1], 16)

        if target >= addr:
            continue

        body = [
            i for i in inst
            if target <= i[0] <= addr
        ]

        hmma = sum(
            op.startswith("HMMA")
            for _, op, _ in body
        )

        if hmma:
            loops.append((hmma, target, addr, body))

    return sorted(
        loops,
        key=lambda x: x[0],
        reverse=True
    )

def report(text, prefix):
    inst = instructions(text)

    require(inst, f"Empty SASS: {prefix}")

    loops = mainloops(text)

    lines = [
        f"Full instructions: {len(inst)}",
        f"HMMA loops: {len(loops)}",
    ]

    for h, a, b, body in loops:
        lines.append(
            f"Candidate: {a:#x}..{b:#x}, "
            f"HMMA={h}, instructions={len(body)}"
        )

    if loops:
        h, a, b, body = loops[0]

        counts = Counter(
            op.split(".")[0]
            for _, op, _ in body
        )

        lines.append("\nOPCODE COUNTS")

        for op, count in counts.most_common():
            lines.append(f"{op:16} {count}")

        lines.append("\nSCHEDULE")

        hmma = 0

        for addr, op, asm in body:
            op = op.split(".")[0]

            if op == "HMMA":
                hmma += 1

            elif op in {
                "LDG", "LDS", "STS",
                "BAR", "R2P", "P2R"
            }:
                lines.append(
                    f"HMMA={hmma:4} "
                    f"PC={addr:04x} {asm}"
                )

        prefix.with_suffix(".loop.sass").write_text(
            "\n".join(
                f"{addr:04x}: {asm}"
                for addr, op, asm in body
            ) + "\n"
        )

    prefix.with_suffix(".report.txt").write_text(
        "\n".join(lines) + "\n"
    )

    return loops

def profile_rows(path):
    with sqlite3.connect(path) as con:
        return con.execute("""
            SELECT
                s.value,
                d.value,
                gridX, gridY, gridZ,
                blockX, blockY, blockZ,
                registersPerThread,
                staticSharedMemory,
                dynamicSharedMemory,
                COUNT(*),
                AVG(k.end-k.start)/1000.0
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            LEFT JOIN StringIds s
                ON s.id=k.mangledName
            LEFT JOIN StringIds d
                ON d.id=k.demangledName
            GROUP BY
                s.value,d.value,
                gridX,gridY,gridZ,
                blockX,blockY,blockZ,
                registersPerThread,
                staticSharedMemory,
                dynamicSharedMemory
            ORDER BY AVG(k.end-k.start) DESC
        """).fetchall()


shapes = [
    (255,  511, 1023, "32", 0, 0),
    (128, 4096, 4095, "64", 0, 0),
    (127,  129,  127, "32", 0, 0),
    (511,  513, 1025, "64", 0, 0),
    (256, 2048, 4096, "old",0, 0),
    (128, 4096, 6144, "old",0, 0),

    # Arbitrary stride / pointer alignment
    (256,  512, 1024, "32", 3, 1),
    (512,  512, 2048, "64", 3, 1),

    # Aligned reference
    (512, 4096, 4096, "old",0, 0),
]


manifest = []
dump_cache = {}

for binary in ("bench_unaligned_v2",):
    exe = fp16 / binary

    require(exe.is_file(), f"Missing {exe}")

    binary_dump = root / f"{binary}.sass"

    run(
        ["cuobjdump", "--dump-sass", exe],
        binary_dump
    )

    local = functions(binary_dump)

    require(local, f"No functions in {binary}")

    for m,n,k,mode,pad,off in shapes:

        os.environ["WMMA_MODE"] = mode
        os.environ["TEST_PAD"] = str(pad)
        os.environ["TEST_OFFSET"] = str(off)
        os.environ["SPLIT_REUSE"] = "1"

        tag = f"{m}_{n}_{k}_{mode}_p{pad}_o{off}"

        work = root / tag
        dest = result / tag

        work.mkdir()
        dest.mkdir()

        args = [exe, m, n, k, 10]

        run(
            [
                "nsys", "profile",
                "--trace=cuda",
                "--sample=none",
                "--force-overwrite=true",
                "-o", work / "profile",
                *args
            ],
            dest / "nsys.log"
        )

        run(
            [
                "nsys", "export",
                "--type=sqlite",
                "--force-overwrite=true",
                "-o", work / "profile.sqlite",
                work / "profile.nsys-rep"
            ],
            dest / "export.log"
        )

        rows = profile_rows(
            work / "profile.sqlite"
        )

        require(rows, f"No profiled kernels: {tag}")

        symbols = {r[0] for r in rows}

        require(
            None not in symbols,
            f"Missing mangled symbol: {tag}"
        )

        custom = symbols & local.keys()
        external = symbols - local.keys()

        require(custom, f"No custom symbol: {tag}")
        require(external, f"No cuBLAS symbol: {tag}")

        profile = []

        for row in rows:
            (
                sym,name,gx,gy,gz,bx,by,bz,
                reg,ss,ds,count,us
            ) = row

            kind = (
                "CUSTOM" if sym in custom
                else "EXTERNAL"
            )

            profile.append(
                f"{kind} | {us:.3f} us | "
                f"grid={gx}x{gy}x{gz} | "
                f"block={bx}x{by}x{bz} | "
                f"regs={reg} | smem={ss+ds} | "
                f"calls={count}\n"
                f"{name}\n{sym}\n"
            )

        (dest / "profile.txt").write_text(
            "\n".join(profile)
        )

        shutil.copy2(
            work / "profile.sqlite",
            dest / "profile.sqlite"
        )


        with sqlite3.connect(work / "profile.sqlite") as con:

            timeline = con.execute("""
                SELECT
                    k.start,
                    k.end,
                    k.streamId,
                    k.correlationId,
                    s.value,
                    k.gridX,k.gridY,k.gridZ,
                    k.blockX,k.blockY,k.blockZ,
                    k.registersPerThread,
                    k.localMemoryPerThread
                FROM CUPTI_ACTIVITY_KIND_KERNEL k
                LEFT JOIN StringIds s
                    ON s.id=k.mangledName
                ORDER BY k.start
            """).fetchall()

        (dest / "timeline.json").write_text(
            json.dumps(timeline,indent=2)
        )

        target = dest / "capture-symbols.txt"

        target.write_text(
            "\n".join(sorted(external)) + "\n"
        )

        env = os.environ.copy()

        env["CAPTURE_SYMBOLS"] = str(target)
        env["LD_PRELOAD"] = str(root / "capture.so")

        capture_log = dest / "capture.log"

        run(
            [exe,m,n,k,10],
            capture_log,
            cwd=work,
            env=env
        )

        log = capture_log.read_text()

        require(
            "CAPTURE_SUBSCRIBED" in log,
            f"CUPTI subscription missing: {tag}"
        )

        require(
            "CAPTURE_SAVED:" in log,
            f"No saved cubin: {tag}"
        )

        cubins = sorted(work.glob("loaded-*.cubin"))

        require(cubins, f"No cubin files: {tag}")

        extracted = {}
        origins = {}

        for cubin in cubins:
            digest = sha(cubin)

            if digest not in dump_cache:
                dump = root / f"{digest}.sass"

                run(
                    ["cuobjdump","--dump-sass",cubin],
                    dump
                )

                dump_cache[digest] = dump

            matched = functions(
                dump_cache[digest], external
            )

            for sym, text in matched.items():
                if sym in extracted:
                    require(
                        extracted[sym] == text,
                        f"Ambiguous cubin symbol: {sym}"
                    )

                extracted[sym] = text
                origins[sym] = digest

        missing = external - extracted.keys()

        require(
            not missing,
            f"Missing external SASS: {tag}\n"
            + "\n".join(sorted(missing))
        )

        custom_loops = {}
        external_loops = {}

        for kind, names, source, loopmap in (
            ("custom", custom, local, custom_loops),
            ("cublas", external, extracted, external_loops)
        ):
            for i, sym in enumerate(sorted(names)):
                text = source[sym]
                prefix = dest / f"{kind}_{i:02d}"

                prefix.with_suffix(".sass").write_text(
                    text
                )

                loopmap[prefix.name] = report(
                    text, prefix
                )

                manifest.append({
                    "run": tag,
                    "kind": kind,
                    "symbol": sym,
                    "file": str(
                        prefix.with_suffix(".sass")
                        .relative_to(result)
                    ),
                    "sha256": sha(
                        prefix.with_suffix(".sass")
                    ),
                    "cubin_sha256": origins.get(sym),
                    "executable_sha256": sha(exe)
                })

        require(
            any(custom_loops.values()),
            f"No custom HMMA loop: {tag}"
        )

        if not any(external_loops.values()):
            print(
                f"NOTICE: No external HMMA loop: {tag}",
                flush=True
            )

        # Diff only loops with equal HMMA counts.
        for cn, cl in custom_loops.items():
            for rn, rl in external_loops.items():
                if not cl or not rl:
                    continue

                if cl[0][0] != rl[0][0]:
                    continue

                a = [op for _,op,_ in rl[0][3]]
                b = [op for _,op,_ in cl[0][3]]

                delta = difflib.unified_diff(
                    a,b,
                    fromfile=rn,
                    tofile=cn,
                    lineterm=""
                )

                (dest / f"{rn}_vs_{cn}.diff").write_text(
                    "\n".join(delta) + "\n"
                )

        print(
            f"VERIFIED: {tag} | "
            f"custom={len(custom)} | "
            f"cuBLAS={len(extracted)} | "
            f"cubins={len(cubins)}",
            flush=True
        )

(result / "manifest.json").write_text(
    json.dumps(manifest, indent=2)
)

for item in manifest:
    file = result / item["file"]

    require(
        file.is_file() and
        sha(file) == item["sha256"],
        f"Manifest verification failed: {file}"
    )


for name in (
    "gemm_unaligned_v2.cuh",
    "bench_unaligned_v2.cu",
    "gemm_unaligned.cuh",
    "gemm_split_v2.cuh"
):
    src = fp16 / name

    if src.exists():
        shutil.copy2(src,result / name)


shutil.copy2(
    root / "capture.cpp",
    result / "capture.cpp"
)

shutil.copy2(
    root / "collect.py",
    result / "collect.py"
)

print("\nALL EXTRACTIONS VERIFIED")
print(f"Manifest entries: {len(manifest)}")
