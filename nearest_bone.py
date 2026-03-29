import json
import numpy as np
import matplotlib.pyplot as plt
from utils import load_skeleton, load_obj, dist_point_segment
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from matplotlib.animation import FuncAnimation, PillowWriter
import argparse
import os


class NearestBoneSkinning:
    def __init__(self, vertices, faces, bones):
        self.vertices = vertices
        self.faces = faces
        self.bones = bones
        self.num_vertices = len(vertices)
        self.num_bones = len(bones)
        self.nearest_bone = self._compute_nearest_bones()

    def _compute_nearest_bones(self):
        nearest_bone = np.zeros(self.num_vertices, dtype=int)
        for v_idx, v_pos in enumerate(self.vertices):
            min_dist = float('inf')
            closest_bone = -1
            for bone_idx, (bone_name, bone_data) in enumerate(self.bones.items()):
                bone_start = np.array(bone_data['head'])
                bone_end = np.array(bone_data['tail'])
                dist = dist_point_segment(v_pos, bone_start, bone_end)
                if dist < min_dist:
                    min_dist = dist
                    closest_bone = bone_idx
            nearest_bone[v_idx] = closest_bone
        return nearest_bone
    
    def compute_weights(self):
        """使用最近骨骼算法计算蒙皮权重"""
        weights = np.zeros((self.num_vertices, self.num_bones))
        for v_idx, vertex in enumerate(self.vertices):
            weights[v_idx, self.nearest_bone[v_idx]] = 1.0
        return weights
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="可视化蒙皮权重")
    parser.add_argument('--mesh', type=str, default='bot.obj', help='输入OBJ网格文件路径')
    parser.add_argument('--skeleton', type=str, default='skeleton_bone.json', help='输入骨架JSON文件路径')
    parser.add_argument('--output', type=str, default='output', help='输出可视化图像文件路径')
    args = parser.parse_args()

    # 加载数据
    vertices, faces = load_obj(args.mesh)
    bones = load_skeleton(args.skeleton)

    # 计算蒙皮权重
    skinning_system = NearestBoneSkinning(vertices, faces, bones)
    weights = skinning_system.compute_weights()
    np.save(os.path.join(args.output, "nearest_bone_weights.npy"), weights)
    print(f"蒙皮权重已保存到 {os.path.join(args.output, 'nearest_bone_weights.npy')}")