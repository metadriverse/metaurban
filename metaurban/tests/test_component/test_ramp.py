import importlib.abc
import importlib.util
import sys
import types

import pytest

_STUB_ROOTS = {
    "pygame",
    "panda3d",
    "direct",
    "cv2",
    "torch",
    "tqdm",
    "psutil",
    "geopandas",
    "gltf",
    "gltflib",
    "trimesh",
    "progressbar",
    "yapf",
    "seaborn",
    "lmdb",
    "open3d",
    "skimage",
    "bind",
    "stable_baselines3",
}


class _StubType(type):
    def __getattr__(cls, name):
        return _StubType(name, (object, ), {"__init__": lambda self, *a, **kw: None})


class _StubModule(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _StubType(name, (object, ), {"__init__": lambda self, *a, **kw: None})


class _MissingDepFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in _STUB_ROOTS:
            return importlib.util.spec_from_loader(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return _StubModule(spec.name)

    def exec_module(self, module):
        pass


if (
    any(importlib.util.find_spec(pkg) is None for pkg in ("pygame", "panda3d"))
    and not any(type(finder).__name__ == "_MissingDepFinder" for finder in sys.meta_path)
):
    sys.meta_path.append(_MissingDepFinder())


def _build_ramp_block(ramp_cls):
    from metaurban.base_class.base_runnable import BaseRunnable
    from metaurban.component.lane.straight_lane import StraightLane
    from metaurban.component.pgblock.pg_block import PGBlockSocket
    from metaurban.component.road_network import Road
    from metaurban.component.road_network.node_road_network import NodeRoadNetwork

    global_network = NodeRoadNetwork()
    pos_lane = StraightLane([0, 0], [50, 0], width=3.5)
    pos_road = Road("0_0_", "0_1_")
    global_network.add_lane(pos_road.start_node, pos_road.end_node, pos_lane)

    neg_lane = StraightLane([50, 3.5], [0, 3.5], width=3.5)
    neg_road = Road("0_1_", "0_0_")
    global_network.add_lane(neg_road.start_node, neg_road.end_node, neg_lane)

    pre_socket = PGBlockSocket(pos_road, neg_road)
    pre_socket.set_index("0S", 0)

    block = ramp_cls.__new__(ramp_cls)
    BaseRunnable.__init__(block, name=f"1{ramp_cls.ID}", random_seed=0)
    block._global_network = global_network
    block.block_network = NodeRoadNetwork()
    block.pre_block_socket = pre_socket
    block.positive_basic_lane = pos_lane
    block.positive_lane_num = 1
    block.lane_width = 3.5
    block.ignore_intersection_checking = False
    block.block_index = 1
    block._sockets = {}
    block._respawn_roads = []
    return block


@pytest.mark.parametrize("ramp_cls_name", ["InRampOnStraight", "OutRampOnStraight"])
def test_ramp_plug_uses_parameter_length(ramp_cls_name):
    from metaurban.component.pg_space import Parameter
    from metaurban.component.pgblock import ramp

    ramp_cls = getattr(ramp, ramp_cls_name)
    block = _build_ramp_block(ramp_cls)
    assert Parameter.length in block.get_config()
    assert block._try_plug_into_previous_block() is True
    assert len(block.get_socket_list()) == ramp_cls.SOCKET_NUM
