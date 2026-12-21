"""Imports from the validated PyG eager backend."""

from __future__ import annotations

from importlib import import_module
from typing import Any

SAGEConv: Any = import_module("torch_geometric.nn").SAGEConv
HGTConv: Any = import_module("torch_geometric.nn.conv.hgt_conv").HGTConv
