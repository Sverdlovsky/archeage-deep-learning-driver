import bpy

PATH = "J:\(5) Files\Загрузки\quickbms\game_pak\game\objects\env\05_nature\01_tropic\marshy_tree_a.dae"

'''
for s in bpy.data.scenes:
    if s.name != bpy.context.scene.name:
        for obj in scene.objects:
            bpy.data.objects.remove(obj, True)
        bpy.data.scenes.remove(scene, True)
'''

bpy.ops.wm.collada_import(filename=PATH)

bpy.data.objects[0].material_slots

'''
bpy.ops.scene.new(type=‘EMPTY’)
'''
