import json
import numpy as np
import matplotlib.pyplot as plt

def load_skeleton(filename):
    print(f"加载骨架数据: {filename}")
    with open(filename, 'r') as f:
        skeleton_data = json.load(f)
    bones = skeleton_data['bones']
    print(f"加载完成: {len(bones)} 骨骼")
    return bones

def load_obj(filename):
    """加载OBJ文件"""
    vertices = []
    faces = []
    
    print(f"加载OBJ文件: {filename}")
    with open(filename, 'r') as f:
        for line in f:
            if line.startswith('v '):
                parts = line.strip().split()
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith('f '):
                parts = line.strip().split()
                face = []
                for p in parts[1:]:
                    idx = int(p.split('/')[0]) - 1
                    face.append(idx)
                faces.append(face)
    
    vertices = np.array(vertices)
    faces = np.array(faces)
    print(f"加载完成: {len(vertices)} 顶点, {len(faces)} 面片")
    return vertices, faces

def dist_point_segment(p, a, b):
    ab = b - a
    ap = p - a
    t = np.dot(ap, ab) / (np.dot(ab, ab) + 1e-8)
    t = np.clip(t, 0, 1)
    proj = a + t * ab
    return np.linalg.norm(p - proj)

def rotation_matrix(angle, axis):
    """创建旋转矩阵"""
    axis = np.array(axis) / (np.linalg.norm(axis) + 1e-8)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    
    ux, uy, uz = axis
    
    R = np.array([
        [cos_a + ux**2 * (1 - cos_a), 
            ux*uy*(1 - cos_a) - uz*sin_a, 
            ux*uz*(1 - cos_a) + uy*sin_a],
        [uy*ux*(1 - cos_a) + uz*sin_a, 
            cos_a + uy**2 * (1 - cos_a), 
            uy*uz*(1 - cos_a) - ux*sin_a],
        [uz*ux*(1 - cos_a) - uy*sin_a, 
            uz*uy*(1 - cos_a) + ux*sin_a, 
            cos_a + uz**2 * (1 - cos_a)]
    ])
    
    return R