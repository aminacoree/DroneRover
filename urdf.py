from isaacsim.core.prims import Articulation
from isaacsim.asset.importer.urdf import _urdf
import omni.kit.commands
import os

def load_urdf(name: str, urdf_path: str, fix_base: bool = True) -> Articulation:
    if not os.path.exists(urdf_path):
        raise FileNotFoundError(f"URDF file not found: {urdf_path}")

    import_config = _urdf.ImportConfig()
    import_config.fix_base = fix_base

    result, robot_model = omni.kit.commands.execute(
        "URDFParseFile",
        urdf_path=urdf_path,
        import_config=import_config,
    )
    if not result or robot_model is None:
        raise RuntimeError(f"URDF parse failed for: {urdf_path}")

    result, prim_path = omni.kit.commands.execute(
        "URDFImportRobot",
        urdf_robot=robot_model,
        import_config=import_config,
    )
    if not result or prim_path is None:
        raise RuntimeError(f"URDF import failed for: {urdf_path}")

    return Articulation(prim_paths_expr=prim_path, name=name)


def load_robots(urdfs: list[dict]) -> dict[str, Articulation]:
    robots = {}
    for urdf in urdfs:
        robots[urdf["name"]] = load_urdf(
            name=urdf["name"],
            urdf_path=str(urdf["path"]),
        )
    return robots