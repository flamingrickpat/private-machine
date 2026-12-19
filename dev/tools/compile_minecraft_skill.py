"""Compile scoped survival coaching and PM's deployed tool notes into one resource per role."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[2]
SECTIONS = {"shared": [*range(1, 10), 36, 37, 39, 40, 41, 42, 49, 50],
            "navigator": [10, 11, 12, 13, 26], "recovery": [14, 15, 16, 17, 18, 33, 34, 35],
            "gatherer": [19, 20, 21, 22, 23, 27, 28, 29], "builder": [24, 25],
            "miner": [30, 31, 32]}

# The standalone coach also addresses players with direct script access.
# PM owns the connection, withholds script execution, and persists waypoints.
# Omit only the incompatible lines. Keep their surrounding survival guidance.
STANDALONE_LINES = {
    "Read the whole guide before sustained play.",
    "Read the remaining guide from a safe position.",
    "This file is standalone.",
    "It does not require another prompt skill or a previous chat.",
    "The workspace supplies the server connection and any available behavior scripts.",
    "Those scripts are optional.",
    "| TypeScript | Path, arguments, and supported postconditions |",
    "Use waypoints for temporary nearby targets.",
}


class ResourceReceipt(TypedDict):
    sections: list[int]
    sha256: str
    guidance_source: str
    guidance_sha256: str


class SkillReceipt(TypedDict):
    source: str
    source_sha256: str
    resources: dict[str, ResourceReceipt]  # pm-lint: allow PM004 -- receipts by resource name


def compile_skill(source: Path, output: Path) -> SkillReceipt:
    """Copy upstream sections and local guidance; record every source digest."""
    raw = source.read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    matches = list(re.finditer(r"^## (\d+)\. .*$", text, flags=re.MULTILINE))
    sections = {int(match.group(1)): text[match.start():matches[index + 1].start() if index + 1 < len(matches) else len(text)]
                for index, match in enumerate(matches)}
    output.mkdir(parents=True, exist_ok=True)
    manifest = SkillReceipt(source=str(source), source_sha256=hashlib.sha256(raw).hexdigest(),
                            resources={})  # pm-lint: allow PM005 -- initialize typed resource index
    for name, numbers in SECTIONS.items():
        content = f"# Minecraft {name} resource\n\nCompiled from minecraft-survival-coach with PM gameplay guidance.\n\n"
        coaching = "\n".join(sections[number] for number in numbers)
        if name == "shared":
            coaching = "".join(line for line in coaching.splitlines(keepends=True)
                               if line.rstrip("\n") not in STANDALONE_LINES)
        workflow = ROOT / "workflows/minecraft"
        guidance = (workflow / "guidance/shared.md" if name == "shared"
                    else workflow / "skills" / name / "SKILL.md")
        local = guidance.read_text(encoding="utf-8")
        if local.startswith("---\n"):
            local = local.split("\n---\n", 1)[1].lstrip()
        content += local.rstrip("\n") + "\n\n" + coaching
        target = output / f"{name}.md"
        target.write_text(content, encoding="utf-8", newline="\n")
        manifest["resources"][name] = ResourceReceipt(
            sections=numbers, sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            guidance_source=guidance.relative_to(ROOT).as_posix(), guidance_sha256=hashlib.sha256(guidance.read_bytes()).hexdigest())
    receipt = json.dumps(manifest, indent=2) + "\n"  # pm-lint: allow PM007 -- source digest manifest
    (output / "source.json").write_text(receipt, encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("C:/Users/rick/.agents/skills/minecraft-survival-coach/SKILL.md"))
    parser.add_argument("--output", type=Path, default=ROOT / "workflows/minecraft/resources")
    args = parser.parse_args()
    print(json.dumps(compile_skill(args.source, args.output), indent=2))  # pm-lint: allow PM007 -- print manifest to CLI
