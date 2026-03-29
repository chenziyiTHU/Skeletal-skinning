import numpy as np
import matplotlib.pyplot as plt
import argparse
from utils import load_skeleton, load_obj

def visualize_weights(vertices, faces, weights, bones, output_file):
    """可视化蒙皮权重"""
    print("\n生成权重可视化图...")
    
    num_bones = weights.shape[1]
    cols = 4
    rows = (num_bones + cols - 1) // cols
    
    fig = plt.figure(figsize=(16, rows * 4))
    
    for bone_idx, (bone_name, bone_data) in enumerate(bones.items()):
        ax = fig.add_subplot(rows, cols, bone_idx + 1, projection='3d')
        
        # 获取骨骼名称
        head = bone_data['head']
        tail = bone_data['tail']
        # bone_name = f"{head}-{tail}"
        
        # 顶点权重
        vertex_weights = weights[:, bone_idx]
        
        # 绘制顶点点云，颜色表示权重
        colors = plt.cm.hot(vertex_weights)
        ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2],
                  c=vertex_weights, cmap='hot', s=2, alpha=0.4)
        
        # 绘制当前骨骼
        p1 = np.array(head)
        p2 = np.array(tail)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], 
               'b-', linewidth=4)
        
        ax.set_title(f'Bone {bone_name}', fontsize=8)
        ax.set_xlabel('X', fontsize=6)
        ax.set_ylabel('Y', fontsize=6)
        ax.set_zlabel('Z', fontsize=6)
        
        # 设置相同的视角和范围
        ax.view_init(elev=20, azim=-45)
        max_range = 1
        mid = np.mean(vertices, axis=0)
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
        ax.tick_params(labelsize=6)
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"权重可视化图已保存: {output_file}")
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="可视化蒙皮权重")
    parser.add_argument('--mesh', type=str, default='bot.obj', help='输入OBJ网格文件路径')
    parser.add_argument('--skeleton', type=str, default='skeleton_bone.json', help='输入骨架JSON文件路径')
    parser.add_argument('--weights', type=str, required=True, help='输入.npy权重文件路径')
    parser.add_argument('--output', type=str, default='output/weight_visualization.png', help='输出可视化图像文件路径')
    args = parser.parse_args()

    # 加载数据
    vertices, faces = load_obj(args.mesh)
    bones = load_skeleton(args.skeleton)
    weights = np.load(args.weights)

    # 可视化权重
    visualize_weights(vertices, faces, weights, bones, args.output)