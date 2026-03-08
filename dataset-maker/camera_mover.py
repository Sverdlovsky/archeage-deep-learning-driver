import random
import math
import bpy
import os

PATH = 'D:\\Work\\Datasets\\ArcheAge\\v3\\Raw'

wof = bpy.context.scene.world.node_tree.nodes['World Output']       # With fog
wos = bpy.context.scene.world.node_tree.nodes['World Output.001']   # Without fog
landscape = bpy.data.objects['ground.001']
camera = bpy.data.objects['camera']
bpy.context.scene.camera = camera
bpy.context.scene.render.film_transparent = True                # Render transparency
bpy.context.scene.render.image_settings.color_mode = 'RGBA'     # Use RGBA color scheme

# Preferences
bpy.data.node_groups['Segmentator'].nodes['Value'].outputs["Value"].default_value = 1   # Color object by type
wos.is_active_output = True     # Remove fog

start = len(os.listdir(PATH)) // 8

for i in range(1):
    # Changing camera position and rotation
    verc = len(landscape.data.vertices)
    camera.location = landscape.data.vertices[random.randint(0, verc)].co
    camera.location.z += 206
    camera.rotation_euler.z = random.random() * 2 * math.pi

    # Render layers
    for l in bpy.context.scene.view_layers:
        if l.name == 'all':     # Image
            wof.is_active_output = True
            bpy.data.node_groups['Segmentator'].nodes['Value'].outputs["Value"].default_value = 0
            bpy.ops.render.render(layer=l.name)
            bpy.data.node_groups['Segmentator'].nodes['Value'].outputs["Value"].default_value = 1
            wos.is_active_output = True
        elif l.name != 'background':    # Mask (Without background cuz mask sky and ground is useless)
            bpy.ops.render.render(layer=l.name)
    
    bpy.data.images['Render Result'].save_render(f'D:\\{i}.exr', scene=bpy.data.scene[0])

# Postferences
bpy.data.node_groups['Segmentator'].nodes['Value'].outputs["Value"].default_value = 0   # Return object textures
wof.is_active_output = True     # Return fog
