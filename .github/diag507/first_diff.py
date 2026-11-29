"""#507: first divergence between the traced fits of one process (LK_DIAG_TRACE=1, stderr)."""
import sys

fits, cur = [], None
for line in open(sys.argv[1]):
    if not line.startswith("TRACE"):
        continue
    if line.startswith("TRACE start"):
        cur = []
        fits.append(cur)
    cur.append(line.split()[1:])
print(f"{len(fits)} traced fits, {[len(f) for f in fits]} lines")
ref = fits[0]
for k, f in enumerate(fits[1:], 1):
    for i, (a, b) in enumerate(zip(ref, f)):
        if a != b:
            diff = [(x.split("=")[0], x.split("=")[1], y.split("=")[1]) for x, y in zip(a, b) if x != y]
            print(f"fit {k} vs fit 0: first difference at trace line {i} ({' '.join(a[:1])}):")
            for name, x, y in diff:
                print(f"    {name}: {x} vs {y}")
            print("    previous line identical:", " ".join(ref[i - 1][:1]) if i else "-")
            break
    else:
        print(f"fit {k} vs fit 0: identical over {min(len(ref), len(f))} lines")
