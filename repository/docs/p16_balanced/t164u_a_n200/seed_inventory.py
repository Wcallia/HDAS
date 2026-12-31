# -*- coding: utf-8 -*-
"""t164u full seed-identity inventory over accessible HDAS ledgers and data.

Reuses the t159u identity method, but collects ALL identity field values and
path-range names rather than testing one pre-assumed block. Does not open
sealed 21001-21020 or 23001-23020 trace/frozen content. Does not grep .pt/.npz
bytes. Writes evidence under this experiment's docs/evidence only.
"""
from __future__ import annotations
import json, os, re, sys, time, traceback
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

SH = timezone(timedelta(hours=8))
NOW = datetime.now(SH).strftime("%Y-%m-%d %H:%M:%S")
CODE = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data")
OUT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103\docs\p16_balanced\t164u_a_n200\evidence")
OUT.mkdir(parents=True, exist_ok=True)

SEALED = set(range(21001, 21021)) | set(range(23001, 23021))
SEALED_DIR = re.compile(r"(2100[1-9]|2101[0-9]|21020|2300[1-9]|2301[0-9]|23020)")
FIELD_NAMES = (
    "test_seed", "eval_seed_base", "seed_start", "seed_end", "eval_seed",
    "replay_seed", "seed_base", "train_seed", "generator_seed", "workflow_seed",
)
FIELD = re.compile(
    r'"(?:' + "|".join(FIELD_NAMES) + r')"\s*:\s*(-?\d+)\b'
)
# directory / file identity patterns
RE_SETTINGC = re.compile(r"settingC_(\d+)-(\d+)", re.I)
RE_TESTSEED_FILE = re.compile(r"(?<![0-9])test_seed_(\d+)(?![0-9])", re.I)
RE_TS_TOKEN = re.compile(r"(?<![0-9A-Za-z])ts(\d{4,6})(?![0-9])", re.I)
RE_RANGE = re.compile(r"(?<![0-9])(\d{4,6})\s*[–-]\s*(\d{4,6})(?![0-9])")

TEXT_EXT = {".md",".py",".txt",".json",".yml",".yaml",".csv",".tsv",".log",".out",".err",
            ".ps1",".bat",".cmd",".xml",".ini",".cfg",".toml",".flags",".stdout",".stderr"}
SKIP_SUF = {".pt",".pth",".pkl",".bin",".npy",".npz",".png",".jpg",".jpeg",".pdf",
            ".tiff",".tif",".svg",".zip",".gz",".pyc",".xlsx",".dll",".so",".exe"}

# Known large jsonl from t159u plus any newly found >50MB text during inventory
KNOWN_LARGE = [
    Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\arch_v2\logit_probe.jsonl"),
    Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p13_prior_scale_20261111\t146u_frozen_replay\_failed\heft_slack3_ts19001_wrongflags_20261112_151743\t146u_trace.jsonl"),
    Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p13_prior_scale_20261111\t146u_frozen_replay\_failed\heft_slack3_ts19003_wrongflags_20261112_151743\t146u_trace.jsonl"),
    Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p13_prior_scale_20261111\t146u_frozen_replay\_failed\heft_slack3_ts19002_wrongflags_20261112_151743\t146u_trace.jsonl"),
]

def log(msg):
    print(datetime.now(SH).strftime("%H:%M:%S"), msg, flush=True)

# seed -> list of compact sources (capped)
sources = defaultdict(list)
path_ranges = []  # settingC ranges
name_hits_sealed_skipped = []
large_files = []
read_fail = []
inaccessible = []
stats = dict(scanned=0, jsonl=0, skipped_bin=0, skipped_sealed_dirs=0, skipped_large_streamed=0,
             read_fail=0, files_with_fields=0)

def add_seed(seed, kind, path, extra=""):
    try:
        seed = int(seed)
    except (TypeError, ValueError):
        return
    # ignore obviously non-identity sizes / years etc. only if we want; keep all and classify later
    if seed < 0 or seed > 10_000_000:
        return
    rec = {"kind": kind, "path": str(path)}
    if extra:
        rec["extra"] = extra
    lst = sources[seed]
    # cap per-seed examples
    if len(lst) < 8 and rec not in lst:
        lst.append(rec)
    elif len(lst) >= 8:
        # keep a counter in a side map
        pass

def add_range(a, b, kind, path):
    try:
        a, b = int(a), int(b)
    except (TypeError, ValueError):
        return
    if a > b or b - a > 100000:
        return
    path_ranges.append({"start": a, "end": b, "kind": kind, "path": str(path)})
    # record endpoints and, for modest ranges, every id via a range tag only
    add_seed(a, kind + "_start", path, f"{a}-{b}")
    add_seed(b, kind + "_end", path, f"{a}-{b}")

def is_sealed_trace_dir(dirpath: str) -> bool:
    p = dirpath.replace("\\", "/").lower()
    if not SEALED_DIR.search(dirpath.replace("\\", "/")):
        return False
    return ("trace" in p) or ("frozen" in p)

def stream_fields(path: Path, max_examples=5):
    n_lines = 0
    n_hits = 0
    examples = []
    values = set()
    with path.open("r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, 1):
            n_lines += 1
            for m in FIELD.finditer(line):
                n_hits += 1
                val = int(m.group(1))
                values.add(val)
                add_seed(val, "json_field", path, f"line={i}")
                if len(examples) < max_examples:
                    examples.append({"line": i, "match": m.group(0), "preview": line.strip()[:200]})
    return {"path": str(path), "bytes": path.stat().st_size, "lines": n_lines,
            "field_hits": n_hits, "unique_values": sorted(values)[:200],
            "n_unique": len(values), "examples": examples}

t0 = time.time()
log("START t164u inventory")

# --- roots present?
roots = [CODE, DATA]
# repo-local data mirror if present
repo_data = CODE / "data"
if repo_data.exists() and repo_data.resolve() != DATA.resolve():
    roots.append(repo_data)

evidence = {
    "audit_time_asia_shanghai": NOW,
    "method": "Updated t159u identity audit: extract all identity JSON fields and path ranges; do not assume 26001 or any candidate a priori. Sealed 21001-21020 and 23001-23020 trace/frozen directories are not entered. Weight/tensor bytes are not grepped.",
    "roots": [str(r) for r in roots],
    "identity_fields": list(FIELD_NAMES),
    "commands": [],
    "inaccessible": [],
    "large_files": [],
}

for r in roots:
    if not r.exists():
        evidence["inaccessible"].append({"path": str(r), "reason": "missing_root"})
        log(f"MISSING ROOT {r}")

# size inventory + discover new large text files
BIG = 50 * 1024 * 1024
discovered_large = []
n_files_meta = 0
n_dirs_meta = 0
name_settingc = []
name_testseed = []
bin_bytes = 0
bin_count = 0

for root in roots:
    if not root.exists():
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        n_dirs_meta += 1
        # do not descend into sealed trace/frozen content
        if is_sealed_trace_dir(dirpath):
            stats["skipped_sealed_dirs"] += 1
            name_hits_sealed_skipped.append(dirpath)
            dirnames[:] = []
            continue
        # also skip descending into clearly unrelated huge caches? none
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        # directory name ranges
        base = Path(dirpath).name
        for m in RE_SETTINGC.finditer(base):
            add_range(m.group(1), m.group(2), "dir_settingC", dirpath)
            name_settingc.append({"dir": dirpath, "range": f"{m.group(1)}-{m.group(2)}"})
        for m in RE_TESTSEED_FILE.finditer(base):
            add_seed(m.group(1), "dir_test_seed", dirpath)
        for fn in filenames:
            p = Path(dirpath) / fn
            n_files_meta += 1
            try:
                sz = p.stat().st_size
            except OSError as e:
                stats["read_fail"] += 1
                read_fail.append({"path": str(p), "error": str(e)})
                continue
            # filename patterns
            if RE_SETTINGC.search(fn) or RE_SETTINGC.search(base):
                for m in RE_SETTINGC.finditer(fn):
                    add_range(m.group(1), m.group(2), "name_settingC", p)
            if RE_TESTSEED_FILE.search(fn):
                for m in RE_TESTSEED_FILE.finditer(fn):
                    add_seed(m.group(1), "file_test_seed", p)
            # tsXXXX in failed-run folder names already handled on dir
            suf = p.suffix.lower()
            if suf in SKIP_SUF or fn.endswith(".jsonl.gz"):
                bin_count += 1
                bin_bytes += sz
            if sz >= BIG and (suf in TEXT_EXT or suf == ".jsonl" or fn.endswith(".jsonl")):
                discovered_large.append(p)

evidence["volume"] = {
    "n_files_seen": n_files_meta,
    "n_dirs_seen": n_dirs_meta,
    "binary_or_media_files": bin_count,
    "binary_or_media_bytes": bin_bytes,
    "binary_or_media_GiB": round(bin_bytes / 1024**3, 3),
    "settingC_dirs": name_settingc,
}
log(f"META files={n_files_meta} dirs={n_dirs_meta} bin_files={bin_count} bin_GiB={bin_bytes/1024**3:.3f} large_text={len(discovered_large)}")

# stream large jsonl
large_set = []
seen_lp = set()
for p in list(KNOWN_LARGE) + discovered_large:
    key = str(p.resolve()) if p.exists() else str(p)
    if key in seen_lp:
        continue
    seen_lp.add(key)
    large_set.append(p)

for p in large_set:
    rec = {"path": str(p), "exists": p.exists()}
    if not p.exists():
        rec["skipped_reason"] = "missing"
        evidence["large_files"].append(rec)
        continue
    rec["bytes"] = p.stat().st_size
    suf = p.suffix.lower()
    if suf in {".tiff", ".tif", ".png", ".jpg", ".pt", ".npz"}:
        rec["skipped_reason"] = "non-text large file; name only"
        rec["name_settingC"] = bool(RE_SETTINGC.search(p.name) or RE_SETTINGC.search(str(p)))
        rec["name_test_seed"] = bool(RE_TESTSEED_FILE.search(p.name))
        evidence["large_files"].append(rec)
        continue
    try:
        info = stream_fields(p, max_examples=8)
        rec.update(info)
        log(f"LARGE {p.name} lines={info['lines']} field_hits={info['field_hits']} unique={info['n_unique']}")
    except Exception as e:
        rec["error"] = str(e)
        rec["traceback"] = traceback.format_exc()[-500:]
        stats["read_fail"] += 1
    evidence["large_files"].append(rec)
    stats["skipped_large_streamed"] += 1

evidence["commands"].append("stream all text/jsonl files >=50MB for identity fields only")

# walk text/json/jsonl
large_keys = {str(p) for p in large_set}
for root in roots:
    if not root.exists():
        continue
    for dirpath, dirnames, filenames in os.walk(root):
        if is_sealed_trace_dir(dirpath):
            dirnames[:] = []
            continue
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fn in filenames:
            p = Path(dirpath) / fn
            if str(p) in large_keys:
                stats["scanned"] += 1
                continue
            suf = p.suffix.lower()
            if suf in SKIP_SUF or fn.endswith(".jsonl.gz"):
                stats["skipped_bin"] += 1
                continue
            is_text = suf in TEXT_EXT or suf == ".jsonl" or fn.endswith(".jsonl")
            if not is_text:
                if suf != "" or (p.exists() and p.stat().st_size > 1_000_000):
                    continue
            try:
                sz = p.stat().st_size
            except OSError as e:
                stats["read_fail"] += 1
                read_fail.append({"path": str(p), "error": str(e)})
                continue
            try:
                if suf == ".jsonl" or fn.endswith(".jsonl"):
                    stats["jsonl"] += 1
                    stats["scanned"] += 1
                    n_before = sum(len(v) for v in sources.values())
                    with p.open("r", encoding="utf-8", errors="replace") as f:
                        for i, line in enumerate(f, 1):
                            for m in FIELD.finditer(line):
                                add_seed(int(m.group(1)), "jsonl_field", p, f"line={i}")
                else:
                    text = p.read_text(encoding="utf-8", errors="replace")
                    stats["scanned"] += 1
                    # fields
                    for m in FIELD.finditer(text):
                        add_seed(int(m.group(1)), "text_field", p)
                    # settingC and test_seed mentions
                    for m in RE_SETTINGC.finditer(text):
                        add_range(m.group(1), m.group(2), "text_settingC", p)
                    for m in RE_TESTSEED_FILE.finditer(text):
                        add_seed(int(m.group(1)), "text_test_seed", p)
                    # ledger-style ranges in md/ledgers/prereg only (avoid hashing years in random text too aggressively)
                    name_u = p.name.upper()
                    rel = str(p).lower()
                    if ("LEDGER" in name_u or "PREREG" in name_u or "PROTOCOL" in name_u
                            or "SCAN_REPORT" in name_u or "seal" in rel or "inventory" in rel):
                        for m in RE_RANGE.finditer(text):
                            a, b = int(m.group(1)), int(m.group(2))
                            if 1000 <= a <= 999999 and 1000 <= b <= 999999 and 0 <= (b - a) <= 5000:
                                add_range(a, b, "ledger_or_protocol_range", p)
            except Exception as e:
                stats["read_fail"] += 1
                read_fail.append({"path": str(p), "error": str(e)})

stats["seconds"] = time.time() - t0
log(f"WALK done scanned={stats['scanned']} jsonl={stats['jsonl']} skipped_bin={stats['skipped_bin']} sealed_dirs={stats['skipped_sealed_dirs']} read_fail={stats['read_fail']} unique_ids={len(sources)}")

# classify ids into compact occupied ranges
ids_sorted = sorted(sources)
# expand settingC / ledger ranges into occupied set for range-finding
occupied = set()
range_occupancy = []
for rec in path_ranges:
    a, b = rec["start"], rec["end"]
    if 0 <= b - a <= 5000:
        occupied.update(range(a, b + 1))
        range_occupancy.append(rec)
for s in ids_sorted:
    # include mid-to-high eval-like identities always; include low seeds if they appear as test_seed or settingC
    kinds = {x["kind"] for x in sources[s]}
    if s >= 1000 or kinds.intersection({
        "file_test_seed", "dir_test_seed", "json_field", "jsonl_field", "text_field",
        "text_test_seed", "dir_settingC_start", "dir_settingC_end", "name_settingC_start",
        "name_settingC_end", "text_settingC_start", "text_settingC_end",
        "ledger_or_protocol_range_start", "ledger_or_protocol_range_end",
    }):
        occupied.add(s)

# compact occupied to intervals
def to_intervals(nums):
    nums = sorted(set(nums))
    if not nums:
        return []
    out = []
    start = prev = nums[0]
    for x in nums[1:]:
        if x == prev + 1:
            prev = x
            continue
        out.append((start, prev))
        start = prev = x
    out.append((start, prev))
    return out

occupied_intervals = to_intervals(occupied)

# candidate 200-length windows in 10000..39999 that do not intersect occupied or sealed
# also explicitly exclude 25001-25020 (already occupied) and sealed
FORBIDDEN = set(occupied) | SEALED | set(range(25001, 25021))
# reserved-by-ledger even if ungenerated already in occupied via ledger ranges if we parsed them

candidates = []
start = 10000
end_lim = 39999
s = start
while s + 199 <= end_lim:
    window = range(s, s + 200)
    if any(x in FORBIDDEN for x in window):
        s += 1
        continue
    candidates.append((s, s + 199))
    s = s + 200  # next non-overlapping; also keep first-of-each-run only? we record all disjoint automatically by jumping 200 once clean. After a hit, continue at s+200. After miss we already did s+=1.

# That loop is slow if we s+=1 through dirty regions... 30k steps is fine.

# pick recommendation: first clean 200 starting at conventional next-thousand block
# above max occupied eval-like id (>=10001), if that block is clean; else first clean window >= that start.
eval_like = [x for x in occupied if x >= 10001]
max_eval = max(eval_like) if eval_like else 10000
# conventional next thousand start: floor to thousands then +1000, or if max is 25020, 26001
def next_thousand_block_start(mx):
    # if mx is 25020, next thousand is 26001 (historical xxx01 starts)
    thousand = ((mx // 1000) + 1) * 1000
    return thousand + 1  # 26001 style

conv = next_thousand_block_start(max_eval)
recommended = None
reason = ""
if conv + 199 <= 39999 and all(x not in FORBIDDEN for x in range(conv, conv + 200)):
    recommended = (conv, conv + 199)
    reason = f"first conventional next-thousand 200-block starting at {conv}, above max occupied/reserved eval-like id {max_eval}; confirmed unused in this inventory"
else:
    after = [c for c in candidates if c[0] >= conv]
    if after:
        recommended = after[0]
        reason = f"conventional start {conv} is not fully free; first later clean 200-window is {after[0]}"
    elif candidates:
        recommended = candidates[0]
        reason = f"no clean 200-window at/after conventional {conv}; first clean window in 10000-39999 is {candidates[0]}"
    else:
        recommended = None
        reason = "NO clean 200-window found in 10000-39999; cannot register a range"

# ledgers list
ledgers = []
if (CODE / "docs").exists():
    for p in (CODE / "docs").rglob("*"):
        if p.is_file() and "LEDGER" in p.name.upper():
            ledgers.append({"path": str(p), "size": p.stat().st_size})

# compact sources for output: only ids >=1000 or with eval-like kinds, plus training 1-4 if present
compact_sources = {}
for s, lst in sources.items():
    if s >= 1000 or s <= 20:
        compact_sources[str(s)] = lst

evidence["stats"] = stats
evidence["read_fail_examples"] = read_fail[:50]
evidence["skipped_sealed_dirs"] = name_hits_sealed_skipped
evidence["ledgers_checked"] = ledgers
evidence["occupied_intervals"] = [{"start": a, "end": b, "n": b - a + 1} for a, b in occupied_intervals]
evidence["n_occupied_ids"] = len(occupied)
evidence["n_unique_source_ids"] = len(sources)
evidence["max_eval_like_id_ge_10001"] = max_eval
evidence["clean_200_windows_10000_39999_disjoint_sample"] = [{"start": a, "end": b} for a, b in candidates[:40]]
evidence["n_clean_200_windows_recorded"] = len(candidates)
evidence["conventional_next_thousand_start"] = conv
evidence["recommended_range"] = None if recommended is None else {"start": recommended[0], "end": recommended[1]}
evidence["recommendation_reason"] = reason
evidence["forbidden_policy"] = "occupied identities + sealed 21001-21020 and 23001-23020 + explicit exclusion of used 25001-25020"
evidence["settingC_or_ledger_ranges_unique"] = sorted(
    {(r["start"], r["end"], r["kind"]) for r in path_ranges}
)

(OUT / "SEED_INVENTORY.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
(OUT / "SEED_SOURCES_COMPACT.json").write_text(json.dumps(compact_sources, indent=2, ensure_ascii=False), encoding="utf-8")
log(f"WROTE evidence seconds={stats['seconds']:.1f}")
print("RECOMMENDED", recommended, reason)
print("MAX_EVAL_LIKE", max_eval, "CONV", conv)
print("OCCUPIED_INTERVALS")
for a, b in occupied_intervals:
    if b >= 1000 or a <= 20:
        print(f"  {a}-{b} (n={b-a+1})")
print("N_CLEAN_WINDOWS", len(candidates))
print("FIRST_CLEAN", candidates[:8])
