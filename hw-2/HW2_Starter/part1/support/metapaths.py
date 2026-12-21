"""Read the same student-defined meta-paths and fixed weights in both parts."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from typing import Iterable, Literal

import yaml

from part1.support.walk_graph import Relation, WalkGraph

GRID_VALUES = (0.25, 0.5, 1.0, 2.0)


@dataclass(frozen=True)
class Metapath:
    """One named walk with a selection probability and ordered FK steps."""

    name: str
    weight: float
    edge_types: tuple[Relation | Literal["*"], ...]


@dataclass(frozen=True)
class MetapathConfig:
    """Resolved meta-paths in YAML order and the node2vec biases for one run."""

    entity_table: str
    metapaths: tuple[Metapath, ...]
    p: float = 1.0
    q: float = 1.0

    def fingerprint(self) -> str:
        """Identify the ordered meta-paths and weights without copying them into outputs.

        Returns:
            A digest independent of YAML formatting and the trial's p and q.
        """
        fields = [self.entity_table, [asdict(m) for m in self.metapaths]]
        return sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def _resolve_step(relations: Iterable[Relation], source: str, fk: str, target: str,
                  label: str) -> Relation:
    """Resolve one hop to the relation used for neighbor lookup.

    Args:
        relations: Directed FK relations present in the graph schema.
        source: Table before this hop.
        fk: Table.column identifier, optionally ending in :forward or :reverse.
        target: Table after this hop.
        label: Meta-path name and step number for error messages.

    Returns:
        The unique directed relation between the two tables.

    Raises:
        ValueError: The FK is unknown, incompatible or ambiguous.
    """
    fk_name, suffix, direction = fk.partition(":")
    if suffix and direction not in ("forward", "reverse"):
        raise ValueError(f"{label}: use :forward or :reverse after the FK name")

    matches = [
        relation for relation in relations
        if relation.source == source and relation.target == target
        and ".".join(relation.fk) == fk_name
        and (not suffix or relation.reverse == (direction == "reverse"))
    ]
    if not matches:
        raise ValueError(f"{label}: {fk} does not connect {source} to {target}")
    if len(matches) > 1:
        raise ValueError(f"{label}: add :forward or :reverse to {fk} to choose a direction")
    return matches[0]


def load_metapaths(path: str | Path, graph: WalkGraph) -> MetapathConfig:
    """Validate the YAML and resolve its directed hops.

    Args:
        path: Student-defined metapaths.yaml, shared by both parts.
        graph: Graph whose schema determines valid FK steps.

    Returns:
        A configuration containing 2–5 named meta-paths and their fixed weights.
        Part 1 supplies p and q for each run. Part 2 uses only the paths.

    Raises:
        ValueError: Invalid paths or weights, or p or q in the input file.
    """
    with Path(path).open(encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: expected entity_table and metapaths")
    entity_table = config.get("entity_table")
    if not isinstance(entity_table, str) or entity_table not in graph.snapshot.node_ids:
        raise ValueError(f"{path}: unknown entity_table {entity_table!r}. Check the YAML and HW1 schema.")
    entries = config.get("metapaths")
    if not isinstance(entries, list) or not 2 <= len(entries) <= 5:
        raise ValueError("Provide 2 to 5 meta-paths in the metapaths list")
    if "p" in config or "q" in config:
        raise ValueError("Remove p and q from metapaths.yaml. Part 1 writes them to p_q.yaml.")

    metapaths = []
    names = set()
    for entry in entries:
        name = entry.get("name") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError("Each meta-path needs a nonempty, unique name")
        names.add(name)
        walk = entry.get("path")
        if (not isinstance(walk, list) or not 3 <= len(walk) <= 13
                or len(walk) % 2 != 1 or any(not isinstance(item, str) for item in walk)):
            raise ValueError(f"{name}: use 1 to 6 hops and alternate table and FK names")
        if walk[0] != entity_table:
            raise ValueError(f"{name}: the path must start at {entity_table}")

        steps = []
        for step, (source, fk, target) in enumerate(zip(walk[::2], walk[1::2], walk[2::2]), 1):
            steps.append(_resolve_step(graph.snapshot.edges, source, fk, target, f"{name}, step {step}"))
        weight = entry.get("weight")
        if type(weight) not in (int, float) or not isfinite(weight) or weight < 0:
            raise ValueError(f"{name}: weight must be a nonnegative, finite number")
        metapaths.append(Metapath(name, float(weight), tuple(steps)))

    weights = [m.weight for m in metapaths]
    if not isclose(sum(weights), 1, rel_tol=0, abs_tol=1e-6):
        raise ValueError("Meta-path weights must sum to 1")
    if max(weights) == min(weights):
        raise ValueError("Choose non-uniform weights. The script runs the uniform baseline separately.")
    return MetapathConfig(entity_table, tuple(metapaths))
