# SPDX-FileCopyrightText: 2026 NFroehlich1 and Local Skill Router contributors
# SPDX-License-Identifier: MIT
"""Local, read-only discovery for an authorized set of agent skills."""
from .core import Embedder, SkillIndex, SkillProvider, RouterError, read_catalog

__all__ = ["Embedder", "SkillIndex", "SkillProvider", "RouterError", "read_catalog"]
__version__ = "0.4.0"
