import json
import numpy as np
import matplotlib.pyplot as plt
from utils import load_skeleton, load_obj, dist_point_segment
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from matplotlib.animation import FuncAnimation, PillowWriter
import argparse
import os


class HeatDiffusionSkinning:
    def __init__(self, vertices, faces, bones):
        self.vertices = vertices
        self.faces = faces
        self.bones = bones
        self.num_vertices = len(vertices)
        self.num_bones = len(bones)
        self.laplacian = self._cotangent_laplacian()
        
    def _cotangent_laplacian(self):
        n = self.num_vertices
        L = lil_matrix((n, n))
        
        for face in self.faces:
            for i in range(3):
                v1 = face[i]
                v2 = face[(i + 1) % 3]
                v3 = face[(i + 2) % 3]
                
                p1 = self.vertices[v1]
                p2 = self.vertices[v2]
                p3 = self.vertices[v3]
                
                e1 = p2 - p1
                e2 = p3 - p1
                e3 = p3 - p2
                
                cos_angle = np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2) + 1e-8)
                sin_angle = np.sqrt(max(0, 1 - cos_angle**2))
                cot = cos_angle / (sin_angle + 1e-8)
                
                L[v2, v3] += cot / 2.0
                L[v3, v2] += cot / 2.0
        
        for i in range(n):
            L[i, i] = -L[i, :].sum()
        
        return csr_matrix(L)
    
    def _compute_nearest_bone_per_vertex(self):
        """预计算每个顶点的最近骨骼索引，用于构建排他性热源"""
        bone_list = list(self.bones.items())
        nearest = np.zeros(self.num_vertices, dtype=int)
        for v_idx, vertex in enumerate(self.vertices):
            min_dist = float('inf')
            for b_idx, (_, bone_data) in enumerate(bone_list):
                d = dist_point_segment(vertex, np.array(bone_data['head']), np.array(bone_data['tail']))
                if d < min_dist:
                    min_dist = d
                    nearest[v_idx] = b_idx
        return nearest

    def compute_weights(self, time_step=0.01, num_iterations=50):
        """使用热传导算法计算蒙皮权重"""
        weights = np.zeros((self.num_vertices, self.num_bones))

        print(f"\n预计算每个顶点的最近骨骼...")
        nearest_bone_per_vertex = self._compute_nearest_bone_per_vertex()

        print(f"开始计算蒙皮权重 (共{self.num_bones}个骨骼)...")

        # 提前构建线性系统矩阵（所有骨骼共用）
        from scipy.sparse import eye as speye
        A = speye(self.num_vertices, format='csr') - time_step * self.laplacian

        for bone_name, bone_data in self.bones.items():
            bone_idx = list(self.bones.keys()).index(bone_name)
            if bone_idx % 5 == 0:
                print(f"进度: {bone_idx}/{self.num_bones} 骨骼")

            # 初始化热源
            heat = np.zeros(self.num_vertices)

            # 排他性热源：只有最近骨骼是当前骨骼的顶点才作为热源
            source_mask = (nearest_bone_per_vertex == bone_idx)

            # 如果没有任何顶点的最近骨骼是当前骨骼，回退到最近的5个顶点
            if not source_mask.any():
                bone_start = np.array(bone_data['head'])
                bone_end = np.array(bone_data['tail'])
                dists = [(dist_point_segment(v, bone_start, bone_end), i)
                         for i, v in enumerate(self.vertices)]
                dists.sort()
                for _, v_idx in dists[:5]:
                    source_mask[v_idx] = True

            heat[source_mask] = 1.0
            
            # 热传导扩散
            I = lil_matrix(np.eye(self.num_vertices))
            A = I - time_step * self.laplacian
            A = csr_matrix(A)

            source_mask = heat > 0
            
            for _ in range(num_iterations):
                heat = spsolve(A, heat)
                heat = np.maximum(heat, 0)
                heat[source_mask] = 1.0
            
            weights[:, bone_idx] = heat
        
        # 归一化权重
        row_sums = weights.sum(axis=1, keepdims=True)
        zero_mask = (row_sums < 1e-6).flatten()
        row_sums[zero_mask] = 1
        weights = weights / row_sums

        # 对全0权重的顶点，回退到最近骨骼
        if zero_mask.any():
            print(f"警告: {zero_mask.sum()} 个顶点权重全为0，回退到最近骨骼")
            for v_idx in np.where(zero_mask)[0]:
                min_dist = float('inf')
                closest_bone = 0
                for bone_idx, (bone_name, bone_data) in enumerate(self.bones.items()):
                    dist = dist_point_segment(
                        self.vertices[v_idx],
                        np.array(bone_data['head']),
                        np.array(bone_data['tail'])
                    )
                    if dist < min_dist:
                        min_dist = dist
                        closest_bone = bone_idx
                weights[v_idx, closest_bone] = 1.0

        print("权重计算完成！")
        return weights
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="可视化蒙皮权重")
    parser.add_argument('--mesh', type=str, default='mesh/bot.obj', help='输入OBJ网格文件路径')
    parser.add_argument('--skeleton', type=str, default='skeleton_bone.json', help='输入骨架JSON文件路径')
    parser.add_argument('--output', type=str, default='output', help='输出可视化图像文件路径')
    args = parser.parse_args()

    # 加载数据
    vertices, faces = load_obj(args.mesh)
    bones = load_skeleton(args.skeleton)

    # 计算蒙皮权重
    skinning_system = HeatDiffusionSkinning(vertices, faces, bones)
    weights = skinning_system.compute_weights(time_step=0.01, num_iterations=50)
    np.save(os.path.join(args.output, "heat_diffusion_weights.npy"), weights)
    print(f"蒙皮权重已保存到 {os.path.join(args.output, 'heat_diffusion_weights.npy')}")