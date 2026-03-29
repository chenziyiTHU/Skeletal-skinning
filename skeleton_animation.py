import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import json
from utils import load_obj, load_skeleton
import argparse

def apply_lbs(vertices, weights, bone_matrices, weight_index):
    V = vertices.shape[0]
    vertices_h = np.hstack([vertices, np.ones((V, 1))])
    new_vertices = np.zeros((V, 3))
    
    for bone_name, T in bone_matrices.items():
        if bone_name not in weight_index:
            continue
        b = weight_index[bone_name]
        w = weights[:, b:b+1]
        if w.shape[1] == 0:
            continue
        T = np.array(T)
        transformed = (vertices_h @ T.T)[:, :3]
        new_vertices += w * transformed
    return new_vertices

def compute_bone_positions(bones, bone_matrices):
    positions = {}
    for name, bone in bones.items():
        head_rest = np.array(bone['head'] + [1.0])
        tail_rest = np.array(bone['tail'] + [1.0])
        T = np.array(bone_matrices[name])
        head_new = (T @ head_rest)[:3]
        tail_new = (T @ tail_rest)[:3]
        positions[name] = {'head': head_new, 'tail': tail_new}
    return positions

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="创建骨骼动画并保存为视频")
    parser.add_argument('--mesh', type=str, default='mesh/bot.obj', help='输入OBJ网格文件路径')
    parser.add_argument('--skeleton', type=str, default='skeleton_bone.json', help='输入骨架JSON文件路径')
    parser.add_argument('--weights', type=str, default='output/heat_diffusion_weights.npy', help='输入.npy权重文件路径')
    parser.add_argument('--animation', type=str, default='strut_walking.json', help='输入骨骼动画JSON文件路径')
    parser.add_argument('--output', type=str, help='输出MP4视频文件路径')
    parser.add_argument('--duration', type=float, default=12.0, help='视频时长（秒）')
    parser.add_argument('--fps', type=int, default=24, help='视频帧率')
    args = parser.parse_args()

    vertices, faces = load_obj(args.mesh)
    weights = np.load(args.weights)
    bones = load_skeleton(args.skeleton)

    with open(args.animation) as f:
        animation_data = json.load(f)

    weight_index = {name: i for i, name in enumerate(bones.keys())}

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    frame_keys = list(animation_data["frames"].keys())
    num_animation_frames = len(frame_keys)
    total_frames = int(args.duration * args.fps)

    def update(i):
        ax.cla()
        frame_idx = i % num_animation_frames
        frame_key = frame_keys[frame_idx]
        bone_matrices = animation_data["frames"][frame_key]
        new_vertices = apply_lbs(vertices, weights, bone_matrices, weight_index)
        bone_positions = compute_bone_positions(bones, bone_matrices)
        
        for b in bone_positions.values():
            h, t = b['head'], b['tail']
            ax.plot([h[0], t[0]], [h[1], t[1]], [h[2], t[2]], c='b', lw=2)
        
        ax.scatter(new_vertices[:,0], new_vertices[:,1], new_vertices[:,2],
                c='lightblue', s=2, alpha=0.5)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.view_init(elev=20, azim=-45)
        
        max_range = 1
        mid = np.mean(new_vertices, axis=0)
        ax.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax.set_zlim(mid[2] - max_range, mid[2] + max_range)

    num_frames = len(animation_data["frames"])
    ani = FuncAnimation(fig, update, frames=total_frames, repeat=False)

    writer = FFMpegWriter(fps=args.fps)
    if args.output is None:
        args.output = "output/" + args.animation.split('.')[0] + ".mp4"
    ani.save(args.output, writer=writer)
    print("Animation saved to", args.output)