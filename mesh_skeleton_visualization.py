import numpy as np
import matplotlib.pyplot as plt
import json

skeleton_file = "skeleton_bone.json"
mesh_file = "bot.obj"

def load_skeleton(filename):
    print(f"加载骨架数据: {filename}")
    with open(filename, 'r') as f:
        skeleton_data = json.load(f)
    bones = skeleton_data['bones']
    # print(f"加载完成: {len(joints)} 关节, {len(bones)} 骨骼")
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

def plot_mesh_skeleton(vertices, bones):
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # Plot joints
    # xs = [joint['pos'][0] for joint in joints]
    # ys = [joint['pos'][1] for joint in joints]
    # zs = [joint['pos'][2] for joint in joints]
    # ax.scatter(xs, ys, zs, c='r', marker='o')

    # Plot bones
    for bone_name, dict in bones.items():
        head = dict['head']
        tail = dict['tail']
        ax.plot([head[0], tail[0]],
                [head[1], tail[1]],
                [head[2], tail[2]], c='b')
        ax.scatter(head[0], head[1], head[2], c='r', marker='o')
        ax.scatter(tail[0], tail[1], tail[2], c='r', marker='o')

    # Plot mesh vertices
    ax.scatter(vertices[:, 0], vertices[:, 1], vertices[:, 2], 
               c='lightblue', s=2, alpha=0.5)

    ax.set_xlabel('X axis')
    ax.set_ylabel('Y axis')
    ax.set_zlabel('Z axis')
    ax.view_init(elev=20, azim=-45)
    max_range = 1
    mid = np.mean(vertices, axis=0)
    ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
    ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
    ax.set_zlim(mid[2] - max_range, mid[2] + max_range)
    plt.show()
    # plt.savefig("output/mesh_skeleton_visualization.png", dpi=300, bbox_inches='tight')
    # print("网格与骨架可视化图已保存: output/mesh_skeleton_visualization.png")
    # plt.close()

bones = load_skeleton(skeleton_file)
vertices, faces = load_obj(mesh_file)
sample_verts = vertices[::3]
plot_mesh_skeleton(sample_verts, bones)