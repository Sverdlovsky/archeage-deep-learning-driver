import bpy

C = bpy.context

# If object type is mesh and mode is set to object
if C.object.type == 'MESH' and C.mode == 'OBJECT':
    # Edit Mode
    bpy.ops.object.mode_set(mode='EDIT')
    # Seperate by material
    bpy.ops.mesh.separate(type='MATERIAL')
    # Object Mode
    bpy.ops.object.mode_set(mode='OBJECT')
