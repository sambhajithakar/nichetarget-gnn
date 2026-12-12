"""Index an uncompressed remote tar via HTTP range requests; print name, data offset, size."""
import sys, subprocess
url = sys.argv[1]; out = open(sys.argv[2], "w")
off = 0
while True:
    h = subprocess.run(["curl", "-s", "-r", f"{off}-{off+511}", url], capture_output=True).stdout
    if len(h) < 512 or h[:1] == b"\0":
        break
    name = h[:100].rstrip(b"\0").decode()
    size = int(h[124:136].strip(b"\0 ") or b"0", 8)
    out.write(f"{name}\t{off+512}\t{size}\n"); out.flush()
    off += 512 + ((size + 511) // 512) * 512
