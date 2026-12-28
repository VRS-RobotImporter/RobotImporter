"""Some CAD programs call every placed part "NAUO12" in the STEP file. This puts the part's real name back in the model made from it."""
from __future__ import annotations

import json
import re
import struct
from collections import defaultdict
from pathlib import Path

PLACEHOLDER = re.compile(r"NAUO\d+")
TEXT = rb"'((?:[^']|'')*)'"
USE = re.compile(rb"NEXT_ASSEMBLY_USAGE_OCCURRENCE\s*\(\s*" + TEXT + rb"\s*,\s*" + TEXT + rb"\s*,\s*" + TEXT + rb"\s*,\s*#\d+\s*,\s*#(\d+)")
DEFINITION = re.compile(rb"#(\d+)\s*=\s*PRODUCT_DEFINITION(?:_WITH_ASSOCIATED_DOCUMENTS)?\s*\(\s*" + TEXT + rb"\s*,\s*" + TEXT + rb"\s*,\s*#(\d+)")
FORMATION = re.compile(rb"#(\d+)\s*=\s*PRODUCT_DEFINITION_FORMATION\w*\s*\(\s*" + TEXT + rb"\s*,\s*" + TEXT + rb"\s*,\s*#(\d+)")
PRODUCT = re.compile(rb"#(\d+)\s*=\s*PRODUCT\s*\(\s*" + TEXT + rb"\s*,\s*" + TEXT)


def part_names(step: bytes) -> dict[str, str]:
    """{"NAUO12": "Omni wheel"} for the placeholders that stand for one kind of part."""
    product = {m[1]: (m[3].strip() or m[2].strip()) for m in PRODUCT.finditer(step)}
    formation = {m[1]: m[4] for m in FORMATION.finditer(step)}
    definition = {m[1]: m[4] for m in DEFINITION.finditer(step)}
    names = defaultdict(set)
    for m in USE.finditer(step): names[m[1]].add(product.get(formation.get(definition.get(m[4]))))
    return {k.decode("latin-1"): next(iter(v)).decode("latin-1").replace("''", "'") for k, v in names.items() if len(v) == 1 and next(iter(v))}


def restore_names(step: Path, glb: Path):
    data = glb.read_bytes(); size = struct.unpack_from("<I", data, 12)[0]; scene = json.loads(data[20:20 + size])
    nodes = [n for n in scene.get("nodes", []) if PLACEHOLDER.fullmatch(n.get("name", ""))]
    if not nodes: return
    names = part_names(Path(step).read_bytes())
    for n in nodes: n["name"] = names.get(n["name"], n["name"])
    text = json.dumps(scene, separators=(",", ":")).encode(); text += b" " * (-len(text) % 4); rest = data[20 + size:]
    glb.write_bytes(data[:8] + struct.pack("<III", 20 + len(text) + len(rest), len(text), 0x4E4F534A) + text + rest)
