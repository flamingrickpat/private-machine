"""Use readable YAML block scalars for authored character and prompt text."""

import yaml


class LiteralTextDumper(yaml.SafeDumper):
    """Keep authored multiline text readable in exported configuration files."""


def _represent_text(_dumper: yaml.SafeDumper, value: str) -> yaml.nodes.ScalarNode:
    style = "|" if "\n" in value else None
    return yaml.nodes.ScalarNode("tag:yaml.org,2002:str", value, style=style)


LiteralTextDumper.add_representer(str, _represent_text)  # pm-lint: allow PM003 -- PyYAML requires a registered scalar representer
