import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *; from plants import *
import time
a = sys.argv[sys.argv.index('--')+1:]; sc = reset(int(a[1]), int(a[2]), int(a[3]), .05)
f = M('tw', Base_Color=(.62, .68, .76), Roughness=.8).m; mt = mats()
t = time.time(); T = [tree('a', f, 3, 15), tree('b', f, 8, 12, 3, .6), tree('c', f, 21, 4.5, 6, .65, 3)]
for i, o in enumerate(T): o.location = (i*9-9, 0, 0); print('faces', len(o.data.polygons), time.time()-t)
u = umbel('u', M('st', Base_Color=(.16, .12, .08)).m, mt['frost'], 4)
for o in u: o.location = (-1.0, -23.2, 4.6); o.scale = (1, 1, 1)
sc.world.node_tree.nodes['Background'].inputs[0].default_value = (.02, .03, .05, 1)
light('SUN', (0, 0, 9), 3, target=(3, -5, 4), size=.05); light('SUN', (0, 0, 9), .8, target=(-3, 6, 6), size=.05)
camera((0, -26, 6), (0, 0, 6.5), 35)
sc.render.filepath = a[0]; bpy.ops.render.render(write_still=True)
