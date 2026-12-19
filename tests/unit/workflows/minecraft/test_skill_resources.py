"""Verify the shipped Minecraft prompt files independently of any local skill install."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from dev.tools.compile_minecraft_skill import ROOT, SECTIONS, SkillReceipt, compile_skill


class SkillResourcesTests(unittest.TestCase):
    def test_checked_in_resources_include_current_guidance(self) -> None:
        base = ROOT / "workflows/minecraft"
        manifest: SkillReceipt = json.loads((base / "resources/source.json").read_bytes())
        self.assertEqual(set(manifest["resources"]), set(SECTIONS))
        for topic, receipt in manifest["resources"].items():
            with self.subTest(topic=topic):
                local = (ROOT / receipt["guidance_source"]).read_bytes()
                guide = (base / "resources" / f"{topic}.md").read_bytes()
                self.assertIn(local.split(b"\n---\n", 1)[-1].strip(), guide)
                self.assertEqual(receipt["sections"], SECTIONS[topic])
                self.assertEqual(receipt["guidance_sha256"], sha256(local).hexdigest())
                self.assertEqual(receipt["sha256"], sha256(guide).hexdigest())

    def test_windows_source_preserves_sections_and_omits_standalone_scripts(self) -> None:
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "SKILL.md"
            out = Path(tmp) / "resources"
            text = "## 1. Start\nThose scripts are optional.\nObserve first.\n"
            text += "".join(f"## {n}. Topic {n}\n" for n in range(2, 51))
            source.write_text(text, encoding="utf-8-sig", newline="\r\n")
            compile_skill(source, out)
            shared = (out / "shared.md").read_bytes()
            self.assertIn(b"Observe first.\n", shared)
            self.assertNotIn(b"Those scripts are optional.", shared)
            self.assertNotIn(b"\r", shared)
            self.assertNotIn(b"## 24.", shared)
            self.assertIn(b"## 24. Topic 24\n", (out / "builder.md").read_bytes())
