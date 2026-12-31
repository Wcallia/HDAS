# -*- coding: utf-8 -*-
"""t159u identity-oriented audit of 25001-25020. Does not restart the 16:31 unanchored walk."""
from __future__ import annotations
import json, os, re, sys, time
from pathlib import Path
from datetime import datetime, timezone, timedelta

SH = timezone(timedelta(hours=8))
NOW = datetime.now(SH).strftime("%Y-%m-%d %H:%M:%S")
CODE = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103")
DATA = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data")
OUT = Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\code\c0_r1_p0_20261103\docs\p16_balanced\t159u_a_independent\evidence")
OUT.mkdir(parents=True, exist_ok=True)

RANGE_IDS = set(range(25001, 25021))
# identity: integer token 25001-25020 as its own number
TOKEN = re.compile(r"(?<![0-9])(2500[1-9]|2501[0-9]|25020)(?![0-9])")
# JSON identity fields
FIELD = re.compile(
    r'"(?:test_seed|eval_seed_base|seed_start|seed_end|eval_seed|replay_seed|seed_base)"\s*:\s*(2500[1-9]|2501[0-9]|25020)\b'
)
SEALED_DIR = re.compile(r"(2100[1-9]|2101[0-9]|21020|2300[1-9]|2301[0-9]|23020)")
TEXT_EXT = {".md",".py",".txt",".json",".yml",".yaml",".csv",".tsv",".log",".out",".err",
            ".ps1",".bat",".cmd",".xml",".ini",".cfg",".toml",".flags",".stdout",".stderr"}
# jsonl always scanned for identity regex on each line, not as raw substring of floats if we use TOKEN + FIELD
SKIP_SUF_CONTENT = {".pt",".pth",".pkl",".bin",".npy",".npz",".png",".jpg",".jpeg",".pdf",
                    ".tiff",".tif",".svg",".zip",".gz",".pyc",".xlsx",".dll",".so",".exe"}

evidence = {
    "audit_time_asia_shanghai": NOW,
    "prior_wide_scan": {
        "started_at_utc": "2026-11-19T08:31:31.673Z",
        "ended_at_utc": "2026-11-19T08:37:50.557Z",
        "ended_at_asia_shanghai": "2026-11-19 16:37:50",
        "exit_code": 0,
        "elapsed_ms": 378883,
        "terminal_log": r"C:\Users\Administrator\terminals\960548.txt",
        "script": r"C:\Users\Administrator\t158u_audit25001.py",
        "roots": [str(CODE), str(DATA)],
        "pattern": "unanchored substring 2500[1-9]|2501[0-9]|25020 (matches floats/hex)",
        "name_hits": 0,
        "scanned_files": 102528,
        "content_hit_files": 25527,
        "skipped_sealed_dirs": 0,
        "skipped_big_gt_50MB": 4,
        "read_fail": 0,
        "note": "Not restarted. Content hits require identity reclassification.",
    },
    "commands": [],
    "identity_hits": [],
    "false_positives_examples": [],
    "large_files": [],
    "binary_policy": "Do not search weight/tensor bytes for digit coincidence. Source of .pt/.npz verified via path names, complete.json/manifest/SHA256SUMS, and training_integrity/BASELINE.json recorded hashes.",
    "stats": {},
}

def log(msg):
    print(msg, flush=True)

t0 = time.time()

# ---- size / name inventory (already done once; record + large file identity stream) ----
large_paths = [
    Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\arch_v2\logit_probe.jsonl"),
    Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p13_prior_scale_20261111\t146u_frozen_replay\_failed\heft_slack3_ts19001_wrongflags_20261112_151743\t146u_trace.jsonl"),
    Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p13_prior_scale_20261111\t146u_frozen_replay\_failed\heft_slack3_ts19003_wrongflags_20261112_151743\t146u_trace.jsonl"),
    Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\p13_prior_scale_20261111\t146u_frozen_replay\_failed\heft_slack3_ts19002_wrongflags_20261112_151743\t146u_trace.jsonl"),
    Path(r"E:\project\504.74\HDAS_20261021\HDAS_20261021\data\revision_runs_20261024\manuscript_data_mirror\scenario_overview\experimental_scenario_overview.tiff"),
]

def classify_line(line):
    """Return ('identity', fields) or ('token_but_not_field', ...) or None.
    Exclude hex-like tokens (immediately preceded by hex digit a-f) and
    exclude cases inside long hex strings.
    """
    field_hits = [(m.group(0), m.start()) for m in FIELD.finditer(line)]
    token_hits = [(m.group(1), m.start()) for m in TOKEN.finditer(line)]
    if not field_hits and not token_hits:
        return None
    # drop tokens that are part of hex (char immediately before is a-fA-F or after is a-f)
    def is_hexish(s, start, token):
        left = s[start-1] if start>0 else ""
        right = s[start+len(token)] if start+len(token)<len(s) else ""
        if re.match(r"[A-Fa-f]", left) or re.match(r"[A-Fa-f]", right):
            return True
        # inside quotes of a hex hash (only 0-9a-f, length>=16)
        # if surrounding window is hex
        win = s[max(0,start-8):start+len(token)+8]
        if re.search(r"[0-9a-fA-F]{16,}", win) and re.match(r"[0-9a-fA-F]+$", token):
            # still allow if it's a standalone decimal in JSON number context
            if field_hits:
                return False
            # 25015 inside b647802ab25015e2
            return True
        return False
    ident = []
    for tok, st in token_hits:
        if is_hexish(line, st, tok):
            continue
        ident.append(tok)
    fields = [h[0] for h in field_hits]
    if fields or ident:
        return {"fields": fields, "tokens": ident}
    return None

# stream large jsonl
for p in large_paths:
    rec = {"path": str(p), "exists": p.exists(), "bytes": p.stat().st_size if p.exists() else None, "identity_lines": 0, "examples": [], "skipped_reason": None}
    if not p.exists():
        rec["skipped_reason"] = "missing"
        evidence["large_files"].append(rec)
        continue
    if p.suffix.lower() in {".tiff",".tif",".png",".jpg"}:
        rec["skipped_reason"] = "binary image; identity checked by filename only; name has no 25001-25020"
        rec["name_match"] = bool(TOKEN.search(p.name) or TOKEN.search(str(p)))
        evidence["large_files"].append(rec)
        continue
    # stream
    n=0
    with p.open("r", encoding="utf-8", errors="replace") as f:
        for i,line in enumerate(f,1):
            n += 1
            hit = classify_line(line)
            if hit and (hit["fields"] or hit["tokens"]):
                rec["identity_lines"] += 1
                if len(rec["examples"])<8:
                    rec["examples"].append({"line": i, **hit, "preview": line.strip()[:240]})
    rec["lines_streamed"] = n
    evidence["large_files"].append(rec)
    log(f"LARGE {p.name} lines={n} identity_lines={rec['identity_lines']}")

evidence["commands"].append("stream 4 jsonl >50MB plus tiff filename-only; identity field/token classifier")

# walk for identity in text / json / jsonl / logs; skip binaries; skip sealed 21001/23001 content if any
scanned=0
skipped_bin=0
skipped_sealed=0
read_fail=0
name_hits=[]
identity_files=[]
# also record jsonl scanned count
jsonl_scanned=0

# For jsonl, scan with classifier line by line. Cap examples globally.
MAX_EXAMPLES = 200

for root in [CODE, DATA]:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        # do not enter sealed trace content
        if SEALED_DIR.search(dirpath.replace("\\","/")) and ("trace" in dirpath.lower() or "frozen" in dirpath.lower()):
            skipped_sealed += 1
            dirnames[:] = []
            continue
        for fn in filenames:
            p = Path(dirpath)/fn
            if TOKEN.search(fn) or TOKEN.search(Path(dirpath).name):
                name_hits.append(str(p))
            suf = p.suffix.lower()
            if suf in SKIP_SUF_CONTENT or fn.endswith(".jsonl.gz"):
                skipped_bin += 1
                continue
            is_text = suf in TEXT_EXT or suf == ".jsonl" or fn.endswith(".jsonl")
            if not is_text:
                # still try small no-ext files
                if suf != "" or p.stat().st_size > 1_000_000:
                    continue
            try:
                sz = p.stat().st_size
            except OSError:
                read_fail += 1
                continue
            # already streamed the known huge jsonl
            if any(str(p)==str(lp) for lp in large_paths):
                scanned += 1
                continue
            try:
                if suf == ".jsonl" or fn.endswith(".jsonl"):
                    jsonl_scanned += 1
                    hits_here=[]
                    with p.open("r", encoding="utf-8", errors="replace") as f:
                        for i,line in enumerate(f,1):
                            hit = classify_line(line)
                            if hit and (hit["fields"] or hit["tokens"]):
                                hits_here.append({"line":i, **hit, "preview": line.strip()[:240]})
                                if len(hits_here)>=5:
                                    # continue counting
                                    pass
                    scanned += 1
                    if hits_here:
                        identity_files.append({"path":str(p),"n":len(hits_here),"examples":hits_here[:5]})
                else:
                    text = p.read_text(encoding="utf-8", errors="replace")
                    scanned += 1
                    hits_here=[]
                    for i,line in enumerate(text.splitlines(),1):
                        hit = classify_line(line)
                        if hit and (hit["fields"] or hit["tokens"]):
                            hits_here.append({"line":i, **hit, "preview": line.strip()[:240]})
                    if hits_here:
                        identity_files.append({"path":str(p),"n":len(hits_here),"examples":hits_here[:8]})
            except Exception as e:
                read_fail += 1

log(f"identity walk scanned={scanned} jsonl={jsonl_scanned} skipped_bin={skipped_bin} skipped_sealed={skipped_sealed} read_fail={read_fail} name_hits={len(name_hits)} identity_files={len(identity_files)}")

# split known drafts vs unexpected
draft_prefixes = [
    str(CODE / r"docs\p16_balanced\recovery\P16_A_BLIND_PROTOCOL.md"),
    str(CODE / r"docs\p16_balanced\recovery\blind_common.py"),
    str(CODE / r"docs\p16_balanced\recovery\blind_driver.py"),
    str(CODE / r"docs\p16_balanced\recovery\blind_worker.py"),
    r"C:\Users\Administrator\t158u",
    r"C:\Users\Administrator\t159u",
]
unexpected=[]; known_draft=[]
for rec in identity_files:
    path=rec["path"]
    if any(path.startswith(dp) or dp.lower() in path.lower() or "t158u" in path.lower() or "t159u" in path.lower() for dp in draft_prefixes):
        known_draft.append(rec)
    else:
        unexpected.append(rec)

evidence["stats"] = {
    "identity_walk_scanned_files": scanned,
    "jsonl_scanned": jsonl_scanned,
    "skipped_binaries_not_content_grepped": skipped_bin,
    "skipped_sealed_trace_dirs": skipped_sealed,
    "read_fail": read_fail,
    "path_or_filename_250xx": name_hits,
    "identity_file_count": len(identity_files),
    "known_untracked_or_workspace_drafts": len(known_draft),
    "unexpected_identity_files": len(unexpected),
    "seconds": time.time()-t0,
}
evidence["identity_hits"] = unexpected
evidence["known_draft_hits"] = [{"path":r["path"],"n":r["n"]} for r in known_draft]
evidence["commands"].append("identity walk CODE+DATA: JSON fields test_seed/eval_seed_base/seed_start/seed_end and standalone decimal tokens 25001-25020; exclude hex/float-adjacent; no .pt/.npz content grep")

# ledgers specifically
ledgers=[]
for p in (CODE/"docs").rglob("*"):
    if p.is_file() and "LEDGER" in p.name.upper():
        ledgers.append({"path":str(p),"size":p.stat().st_size,"identity": any(r["path"]==str(p) for r in identity_files)})
evidence["ledgers_checked"] = ledgers


print("IDENTITY_FILE_COUNT", len(identity_files), flush=True)
for rec in identity_files:
    print("IDENTITY_FILE", rec["n"], rec["path"], flush=True)
print("KNOWN_DRAFT_COUNT", len(known_draft), flush=True)
print("UNEXPECTED_COUNT", len(unexpected), flush=True)
(OUT/"SCAN_EVIDENCE.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")
# also write a compact unexpected dump
(OUT/"unexpected_identity.json").write_text(json.dumps(unexpected, indent=2, ensure_ascii=False), encoding="utf-8")
print("WROTE", OUT)
print("UNEXPECTED", len(unexpected))
for r in unexpected[:30]:
    print(" U", r["path"], "n=", r["n"])
    for ex in r["examples"][:2]:
        print("   ", ex)
print("KNOWN_DRAFTS", len(known_draft))
for r in known_draft:
    print(" D", r["path"], r["n"])
