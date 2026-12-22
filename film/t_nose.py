import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *; from train import *
a = sys.argv[sys.argv.index('--')+1:]; sc = reset(int(a[1]), int(a[2]), int(a[3]), .05); mt = mats(); fr = float(os.environ.get('FROST', 0))
power_car(mt, os.path.dirname(a[0])+'/maps', .7, fr)
np_mesh('g', [(-60, -40, -.2), (40, -40, -.2), (40, 40, -.2), (-60, 40, -.2)], [(0, 1, 2, 3)], M('g', Base_Color=(.10, .10, .11), Roughness=.7).m)
nt = sc.world.node_tree; nt.nodes['Background'].inputs[0].default_value = (.30, .36, .46, 1); nt.nodes['Background'].inputs[1].default_value = .5
light('AREA', (-4, -9, 5), 1500, (1, .85, .75), 4, target=(-2, 0, 1.5)); light('AREA', (6, 8, 5), 500, (.7, .8, 1), 6, target=(-2, 0, 1.5))
camera((8.2, -5.4, 1.65), (-2.0, 0, 1.70), 62)
sc.render.filepath = a[0]; bpy.ops.render.render(write_still=True)
