"""USD input to Newton. The builder owns all geometry, mass and inertia math.

No OmniGibson imports or global stage. Topology is a short-lived value for
one read of one composed root. In particular, source and scene roots differ
after joint authoring, and each rebuild reads the live stage again.
"""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class JointEdge:
    name: str
    type_name: str
    parent: str | None
    child: str | None


@dataclass(frozen=True, slots=True)
class Topology:
    links: tuple[str, ...]
    root: str
    joints: tuple[JointEdge, ...]
    fixed: int
    has_attachment: bool

    @property
    def movable(self):
        return len(self.joints) - self.fixed


def read_topology(root, *, source=False, link_type="Xform"):
    """Preserve authored link order and the reverse DFS order of OG's articulation graph."""
    pending = list(root.GetChildren())
    links = tuple(p.GetName() for p in pending if p.GetTypeName() == link_type)
    children = set()
    joints = []
    fixed = 0
    attachment = False
    while pending:
        prim = pending.pop()
        pending.extend(prim.GetChildren())
        name = prim.GetName()
        attachment = attachment or "attachment" in name.lower()
        kind = prim.GetPrimTypeInfo().GetTypeName()
        if "joint" not in kind.lower():
            continue
        fixed += int("fixed" in kind.lower())
        rel0 = prim.GetRelationship("physics:body0")
        rel1 = prim.GetRelationship("physics:body1")
        parents = rel0.GetTargets() if rel0 else ()
        targets = rel1.GetTargets() if rel1 else ()
        if not source and (not rel0 or not rel1 or (parents and not targets)):
            raise ValueError(f"Invalid joint endpoints at {prim.GetPath()}")
        parent = str(parents[0]) if parents else None
        child = str(targets[0]) if targets else None
        if parent and child:
            children.add(child.rsplit("/", 1)[-1])
        joints.append(JointEdge(name, kind, parent, child))

    roots = [name for name in links if name not in children]
    if len(roots) != 1:
        raise ValueError(f"Expected a single root link at {root.GetPath()}, found {roots}")
    return Topology(links, roots[0], tuple(joints), fixed, attachment)
