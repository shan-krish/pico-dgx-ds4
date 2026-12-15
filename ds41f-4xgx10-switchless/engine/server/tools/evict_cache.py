"""Drop this box's page cache of big model/engram/checkpoint/build files before the engine starts.
On GB10 a CUDA allocation sees only free pages, not reclaimable cache (docs/findings.md), and a box
can hold >16 GiB of cache from models, rankfiles, HuggingFace checkpoint blobs, or build outputs.
The engine reads its files with O_DIRECT, so their cache is never of use to it. posix_fadvise needs
no root and drops only clean cached pages; the files are untouched. Prints this box's MemFree
before and after.

  python3 evict_cache.py [FILE_OR_GLOB...]   # this project's paths below, and these (run4.sh and
                                             # service.sh pass the fleet file's for the box's rank)
"""
import glob
import os
import sys

GLOBS = [
    "~/DeepSeek-V4.1-Flash*/*.safetensors", "/data/models/DeepSeek-V4.1-Flash*/*.safetensors",
    "~/dsv41-4x-ring/engram/*.bin", "/data/models/dsv41-engram/*.bin",
    "~/dsgb10/engram/*.bin", "~/dsgb10/engram-src/*.bin",
    "/data/dsgb10/engram/*.bin", "~/dsgb10/weights/*.dsw", "/data/dsgb10/weights/*.dsw",
    "~/dsgb10/ckpt-ablit/*", "~/dsgb10/spill/*",
    "~/rankfiles/*.dsw", "~/rankfiles/*.safetensors", "~/rankfiles/spill/*",
    "~/rankfiles-1214/*.dsw", "~/rankfiles-1214/*.safetensors", "~/rankfiles-1214/spill/*",
    "~/.cache/huggingface/hub/blobs/*", "~/.cache/huggingface/hub/blobs/*/*",
    "~/.cache/huggingface/tensorfold-dsv41/*/*/*",
] + sys.argv[1:]

DIRS = [
    "~/models",
    "~/dsgb10",
    "~/rankfiles",
    "~/rankfiles-1214",
    "~/.cache/huggingface",
    "~/pico-vision-1214-v28/ds41f-4xgx10-switchless/engine/build",
    "~/pico-vision-1214-v28/ds41f-4xgx10-switchless/frontend/target",
    "~/pico-vision-1214/ds41f-4xgx10-switchless/engine/build",
    "~/pico-vision/ds41f-4xgx10-switchless/engine/build",
]


def mem_free_gb():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemFree:"):
                return int(line.split()[1]) / 1048576
    return float("nan")


def evict_path(p, seen):
    try:
        rp = os.path.realpath(p)
        st = os.stat(rp)
        if not os.path.isfile(rp) or st.st_size < 1 << 20:
            return
        fk = (st.st_dev, st.st_ino)
        if fk in seen:
            return
        seen.add(fk)
        fd = os.open(rp, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


os.sync()
before = mem_free_gb()
seen = set()
for g in GLOBS:
    for p in glob.glob(os.path.expanduser(g)):
        evict_path(p, seen)
for d in DIRS:
    root = os.path.expanduser(d)
    if not os.path.isdir(root):
        continue
    for dp, _, fns in os.walk(root):
        for fn in fns:
            evict_path(os.path.join(dp, fn), seen)
print(f"{os.uname().nodename}: MemFree {before:.1f} -> {mem_free_gb():.1f} GiB after dropping model/cache files ({len(seen)} files)")
