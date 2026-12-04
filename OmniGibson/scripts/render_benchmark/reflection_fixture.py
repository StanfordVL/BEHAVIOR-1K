"""An independent two-mirror transport fixture on the indoor scene stage."""

from math import cos, pi, sin

from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

ROOT = "/World/ReflectionFixture"
CENTER_Z = 12.0


def author_fixture(stage):
    UsdGeom.Xform.Define(stage, ROOT)

    def material(name, color, roughness, metallic):
        path = f"{ROOT}/{name}"
        mat = UsdShade.Material.Define(stage, path)
        shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    def panel(name, center, right, width, height, mat):
        points = [
            Gf.Vec3f(
                center[0] + x * width * 0.5 * right[0],
                center[1] + x * width * 0.5 * right[1],
                center[2] + z * height * 0.5,
            )
            for x, z in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
        mesh = UsdGeom.Mesh.Define(stage, f"{ROOT}/{name}")
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    mirror = material("Silver", (0.86, 0.86, 0.86), 0.023, 1.0)
    orange = material("WarmTile", (0.74, 0.24, 0.10), 0.57, 0.0)
    teal = material("CoolTile", (0.10, 0.55, 0.53), 0.57, 0.0)
    theta = 25 * pi / 180
    panel("PrimaryMirror", (0.1, 0.0, CENTER_Z), (-1.0, 0.0), 2.1, 1.4, mirror)
    panel("ReturnMirror", (0.42, 1.80, CENTER_Z), (cos(theta), sin(theta)), 1.25, 1.2, mirror)
    panel("WarmReceiver", (1.8, 0.67, CENTER_Z), (0.0, -1.0), 0.9, 1.6, orange)
    panel("CoolReceiver", (1.8, 1.57, CENTER_Z), (0.0, -1.0), 0.9, 1.6, teal)

    key = UsdLux.RectLight.Define(stage, f"{ROOT}/Overhead")
    key.CreateWidthAttr(1.0)
    key.CreateHeightAttr(0.9)
    key.CreateIntensityAttr(2400.0)
    key.CreateColorAttr(Gf.Vec3f(1.0, 0.94, 0.82))
    UsdGeom.Xformable(key).AddTranslateOp().Set(Gf.Vec3d(1.28, 0.95, CENTER_Z + 1.4))
