# Generated from physics_suite/cases/r9_soft_tagged.py by tools/sync_to_repo.py; edit the source.
# source sha256: 2d0e1f215cadb3b4
"""R9: objects the BEHAVIOR knowledge base calls soft bodies, which OmniGibson simulates as rigid, rest on a table
without drifting or jittering (TEST_PLAN.md section 6, R supplement R9; 126 tasks, 8 of them in B100).

How the objects were picked: bddl/generated_data/synsets.csv has an `objectType` column (rigidBody 1817, softBody 95,
cloth 85, liquid 308, ...). The softBody synsets were mapped to dataset categories with
bddl/generated_data/category_mapping.csv and to models in datasets/behavior-1k-assets/objects/<category>/<model>.
OmniGibson only makes an object a deformable (PrimType.CLOTH) when its synset has the 'cloth' ability
(omnigibson/utils/bddl_utils.py, object import for a BDDL task); softBody synsets have none, so they are imported as
ordinary rigid bodies with their (often irregular, low-mass) collision meshes. Six table-sized ones, from different
kinds of soft things (dough, glove, bread, cake, sweets):

    cookie_dough/pewqae    cookie_dough.n.01    20 x 19 x 9.5 cm, 1.95 kg (category mass)
    cupcake/hvyxpw         cupcake.n.01         8.4 x 8.5 x 7.6 cm, standing
    batting_gloves/uteyjv  batting_glove.n.01   23 x 12.5 x 8.6 cm
    marshmallow/nteslm     marshmallow.n.01     6.2 x 6.3 x 6.9 cm, standing, 22 g
    bread_slice/pfggnm     bread_slice.n.01     15 x 15 x 2.3 cm, 44 g
    donut/euibpi           doughnut.n.02        9.7 x 9.6 x 5.4 cm (torus)

Everything else is R1 (cases/r1_rest.py) unchanged: same table, 2 x 3 layout, bound material, settle 2 s, 28 s scored,
same metrics and the same rule shape in thresholds.yaml (drift, net speed over 1 s windows, jitter G2j, rotation,
fall-off, settle quality). The run body IS r1_rest.run with this module's object table swapped in, so the two cases
cannot drift apart. Construction check added here: every object is a rigid prim and its synset is softBody in the
knowledge base the run uses.

@control "kick": the donut gets 0.3 m/s horizontally at t=settle_s (must FAIL G1).
"""

import csv
import os

from cases import r1_rest as R1
from _lib.case import CASES, case

# name -> (category, model, upright), r1_rest's format
OBJECTS = {
    "dough": ("cookie_dough", "pewqae", False),
    "cupcake": ("cupcake", "hvyxpw", True),
    "glove": ("batting_gloves", "uteyjv", False),
    "marshmallow": ("marshmallow", "nteslm", True),
    "bread": ("bread_slice", "pfggnm", False),
    "donut": ("donut", "euibpi", False),
}
SYNSETS = {
    "dough": "cookie_dough.n.01",
    "cupcake": "cupcake.n.01",
    "glove": "batting_glove.n.01",
    "marshmallow": "marshmallow.n.01",
    "bread": "bread_slice.n.01",
    "donut": "doughnut.n.02",
}
# 2 columns (x) x 3 rows (y); per row the two x-widths sum to <= 0.29 m, so AABB gaps stay >= 5 cm
LAYOUT = {
    "dough": (-0.11, -0.36),
    "cupcake": (0.11, -0.36),
    "glove": (-0.11, 0.0),
    "marshmallow": (0.11, 0.0),
    "bread": (-0.11, 0.36),
    "donut": (0.11, 0.36),
}


def _object_types():
    import bddl

    path = os.path.join(os.path.dirname(bddl.__file__), "generated_data", "synsets.csv")
    with open(path) as f:
        return {r["synset"]: r["objectType"] for r in csv.DictReader(f)}, path


@case(
    id="r9_soft_tagged",
    family="R",
    layer="L0",
    priority="P2",
    requirement="Objects the knowledge base tags softBody but OmniGibson simulates as rigid (dough, glove, bread, "
    "cake, sweets) rest on a table like R1: no drift, spin, jitter or sinking.",
    defaults={**CASES["r1_rest"].defaults, "kick_object": "donut"},
)
def run(ctx):
    from omnigibson.utils.constants import PrimType

    types, path = _object_types()
    tagged = {n: types.get(SYNSETS[n]) for n in OBJECTS}
    # knowledge-base tag: static, checked before R1.run starts scoring
    ctx.check("softbody_tagged", all(v == "softBody" for v in tagged.values()), {"objectType": tagged})
    saved = (R1.OBJECTS, R1.LAYOUT)
    R1.OBJECTS, R1.LAYOUT = OBJECTS, LAYOUT
    try:
        R1.run(ctx)
    finally:
        R1.OBJECTS, R1.LAYOUT = saved
    objs = {n: ctx.env.scene.object_registry("name", n) for n in OBJECTS}
    rigid = {n: (o is not None and o.prim_type == PrimType.RIGID) for n, o in objs.items()}
    ctx.info["knowledge_base"] = {
        "synsets_csv": path,
        "synset": SYNSETS,
        "objectType": tagged,
        "omnigibson_prim_rigid": rigid,
    }
    # the premise of the case (OmniGibson loads these soft-tagged objects as rigid bodies); read after R1.run (the
    # objects exist only then), so it is an apparatus rule, not a validity check (scoring has started)
    ctx.apparatus("softbody_objects_loaded_rigid", all(rigid.values()), {"rigid": rigid})
