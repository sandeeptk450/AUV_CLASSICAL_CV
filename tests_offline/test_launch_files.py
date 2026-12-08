"""The launch files start the classical detector by default and YOLO only on request.

ROS launch is not installed here, so tiny stand-ins record what each launch
file asks for and evaluate the conditions the same way ROS does.
"""
import importlib.util
import os
import sys
import types

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
LAUNCH_DIR = os.path.join(ROOT, 'src', 'auv_mission_planner', 'launch')


class LaunchConfiguration:
    def __init__(self, name):
        self.name = name


class PythonExpression:
    def __init__(self, parts):
        self.parts = parts


class IfCondition:
    def __init__(self, expr):
        self.expr = expr


class DeclareLaunchArgument:
    def __init__(self, name, default_value=None, description=''):
        self.name, self.default_value = name, default_value


class Node:
    def __init__(self, package, executable, name=None, output=None, condition=None,
                 parameters=None, **_):
        self.package, self.executable, self.name = package, executable, name
        self.condition, self.parameters = condition, parameters or []


class IncludeLaunchDescription:
    def __init__(self, source, launch_arguments=()):
        self.source, self.launch_arguments = source, dict(launch_arguments)


class LaunchDescription(list):
    pass


def resolve(value, ctx):
    if isinstance(value, LaunchConfiguration):
        return ctx[value.name]
    if isinstance(value, PythonExpression):
        return str(eval(''.join(resolve(p, ctx) for p in value.parts)))  # as ROS does
    return value


def is_true(condition, ctx):
    if condition is None:
        return True
    return resolve(condition.expr, ctx).strip().lower() in ('true', '1')


@pytest.fixture
def load_launch(monkeypatch):
    def module(name, **attrs):
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)

    module('launch', LaunchDescription=LaunchDescription)
    module('launch.actions', DeclareLaunchArgument=DeclareLaunchArgument,
           IncludeLaunchDescription=IncludeLaunchDescription)
    module('launch.conditions', IfCondition=IfCondition)
    module('launch.substitutions', LaunchConfiguration=LaunchConfiguration,
           PythonExpression=PythonExpression)
    module('launch.launch_description_sources', PythonLaunchDescriptionSource=lambda p: p)
    module('launch_ros')
    module('launch_ros.actions', Node=Node)
    module('ament_index_python')
    module('ament_index_python.packages',
           get_package_share_directory=lambda pkg: f'/opt/share/{pkg}')

    def _load(filename, **args):
        spec = importlib.util.spec_from_file_location(filename, os.path.join(LAUNCH_DIR, filename))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        items = mod.generate_launch_description()
        ctx = {a.name: a.default_value for a in items if isinstance(a, DeclareLaunchArgument)}
        unknown = set(args) - set(ctx)
        assert not unknown, f'{filename} has no launch argument {unknown}'
        ctx.update(args)
        started = [n for n in items if isinstance(n, Node) and is_true(n.condition, ctx)]
        return items, ctx, started
    return _load


@pytest.mark.parametrize('launch_file', ['auv_base.launch.py', 'auv_full.launch.py'])
def test_classical_vision_is_the_default(load_launch, launch_file):
    _, ctx, started = load_launch(launch_file)
    executables = {n.executable for n in started}
    assert 'classical_vision' in executables and 'camera_publisher' in executables
    assert 'yolo_vision' not in executables
    node = next(n for n in started if n.executable == 'classical_vision')
    params = {k: resolve(v, ctx) for k, v in node.parameters[0].items()}
    assert params['config_file'] == '/opt/share/auv_vision/config/classical_vision.yaml'
    assert params['target_buoy_color'] == 'red' and params['target_marker'] == 'X'


@pytest.mark.parametrize('launch_file', ['auv_base.launch.py', 'auv_full.launch.py'])
def test_yolo_only_when_asked(load_launch, launch_file):
    executables = {n.executable for n in load_launch(launch_file, vision_backend='yolo')[2]}
    assert 'yolo_vision' in executables and 'classical_vision' not in executables
    executables = {n.executable for n in load_launch(launch_file, vision_backend='Classical')[2]}
    assert 'classical_vision' in executables


@pytest.mark.parametrize('launch_file', ['auv_base.launch.py', 'auv_full.launch.py'])
def test_no_detector_when_vision_is_off(load_launch, launch_file):
    executables = {n.executable for n in load_launch(launch_file, launch_vision='false')[2]}
    assert not executables & {'classical_vision', 'yolo_vision', 'camera_publisher'}


def test_task_tests_pass_the_vision_choice_to_the_base_launch(load_launch):
    items, _, _ = load_launch('auv_task_test.launch.py')
    include = next(i for i in items if isinstance(i, IncludeLaunchDescription))
    assert {'vision_backend', 'target_buoy_color', 'bin_marker'} <= set(include.launch_arguments)
    items, ctx, _ = load_launch('auv_bin_drop_test.launch.py')
    assert ctx['vision_backend'] == 'classical' and ctx['bin_marker'] == 'X'
    include = next(i for i in items if isinstance(i, IncludeLaunchDescription))
    assert {'vision_backend', 'bin_marker'} <= set(include.launch_arguments)
