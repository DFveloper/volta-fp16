from pathlib import Path
import sqlite3

root = Path(__file__).parent
symbols = set()

for db in sorted(root.glob("*.sqlite")):
    print("\n=====", db.stem, "=====")

    con = sqlite3.connect(db)

    rows = con.execute("""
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
            ON k.mangledName=s.id
        LEFT JOIN StringIds d
            ON k.demangledName=d.id
        GROUP BY
            s.value, d.value,
            gridX, gridY, gridZ,
            blockX, blockY, blockZ,
            registersPerThread,
            staticSharedMemory,
            dynamicSharedMemory
        ORDER BY AVG(k.end-k.start) DESC
    """).fetchall()

    for sym,name,gx,gy,gz,bx,by,bz,reg,ss,ds,count,us in rows:
        print(
            f"{us:10.3f} us | "
            f"grid={gx}x{gy}x{gz} | "
            f"block={bx}x{by}x{bz} | "
            f"regs={reg} | smem={ss+ds} | "
            f"calls={count}"
        )
        print(" ", (name or sym or "?")[:300])
        print("  symbol:",sym)

        if sym:
            symbols.add(sym)

    con.close()

(root/"symbols.txt").write_text(
    "\n".join(sorted(symbols))+"\n"
)
