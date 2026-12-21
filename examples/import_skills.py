"""Convert trusted, pre-authorized SKILL.md directories to metadata only."""
import argparse
import json
import re
from pathlib import Path

from skill_router import SkillIndex


def catalog(root):
    import yaml
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Expected a directory")
    paths = sorted(root.rglob("SKILL.md"))
    if not paths:
        raise ValueError("No SKILL.md files found")
    rows = []
    for path in paths:
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            raise ValueError(f"Invalid skill path: {path}")
        with path.open(encoding="utf-8-sig") as src:
            prefix = src.read(65536)
        match = re.match(r"^---[ \t]*\n(.*?)^---[ \t]*(?:\n|$)", prefix, re.M | re.S)
        if not match:
            raise ValueError(f"Missing or oversized YAML front matter: {path}")
        data = yaml.safe_load(match.group(1))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid metadata: {path}")
        sid = path.parent.relative_to(root).as_posix()
        rows.append({"id": sid if sid != "." else root.name, "name": data.get("name"),
                     "description": data.get("description")})
    SkillIndex(rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    for row in catalog(parser.parse_args().root):
        print(json.dumps(row, ensure_ascii=False))
