#!/usr/bin/env python3
"""Flask web server for 3D Character Animation Viewer"""

import os
import json
import numpy as np
from flask import Flask, render_template, jsonify, send_from_directory, Response

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MESH_PATH = os.path.join(BASE_DIR, 'mesh', 'bot.obj')
SKELETON_PATH = os.path.join(BASE_DIR, 'bone', 'skeleton_bone.json')
ANIMATION_DIR = os.path.join(BASE_DIR, 'animation')
OUTPUT_DIR = os.path.join(BASE_DIR, 'output')

# In-memory caches
_mesh_cache = None
_weights_cache = {}
_skeleton_cache = None

ALLOWED_ANIMATIONS = {'flair', 'rumba_dancing', 'strut_walking'}
ALLOWED_WEIGHTS = {'nearest_bone', 'heat_diffusion'}


def _load_obj():
    vertices = []
    faces = []
    with open(MESH_PATH, 'r') as f:
        for line in f:
            if line.startswith('v '):
                parts = line.split()
                vertices.append((
                    round(float(parts[1]), 5),
                    round(float(parts[2]), 5),
                    round(float(parts[3]), 5),
                ))
            elif line.startswith('f '):
                parts = line.split()
                face = [int(p.split('/')[0]) - 1 for p in parts[1:]]
                if len(face) == 3:
                    faces.append(face)
                elif len(face) == 4:
                    faces.append([face[0], face[1], face[2]])
                    faces.append([face[0], face[2], face[3]])
    return vertices, faces


def _compute_weights(weight_type):
    npy_path = os.path.join(OUTPUT_DIR, f'{weight_type}_weights.npy')
    weights_array = np.load(npy_path)

    with open(SKELETON_PATH) as f:
        skeleton = json.load(f)
    bone_names = list(skeleton['bones'].keys())

    n_v = weights_array.shape[0]
    skin_indices = []
    skin_weights = []

    for v in range(n_v):
        w = weights_array[v]
        top_idx = np.argsort(w)[::-1][:4].tolist()
        top_w = w[np.argsort(w)[::-1][:4]].tolist()

        while len(top_idx) < 4:
            top_idx.append(0)
            top_w.append(0.0)

        total = sum(top_w)
        if total > 1e-8:
            top_w = [round(x / total, 5) for x in top_w]
        else:
            top_w = [0.0] * 4

        skin_indices.extend(top_idx)
        skin_weights.extend(top_w)

    return {
        'bone_names': bone_names,
        'skin_indices': skin_indices,
        'skin_weights': skin_weights,
    }


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/mesh')
def get_mesh():
    global _mesh_cache
    if _mesh_cache is None:
        print('Loading and caching mesh...')
        vertices, faces = _load_obj()
        flat_v = [c for v in vertices for c in v]
        flat_f = [i for f in faces for i in f]
        obj = {'vertices': flat_v, 'faces': flat_f,
               'vertex_count': len(vertices), 'face_count': len(faces)}
        _mesh_cache = json.dumps(obj, separators=(',', ':'))
        print(f'Mesh cached: {len(vertices)} vertices, {len(faces)} faces')
    return Response(_mesh_cache, mimetype='application/json')


@app.route('/api/skeleton')
def get_skeleton():
    return send_from_directory(BASE_DIR, 'bone/skeleton_bone.json')


@app.route('/api/animation/<name>')
def get_animation(name):
    if name not in ALLOWED_ANIMATIONS:
        return 'Not found', 404
    return send_from_directory(ANIMATION_DIR, f'{name}.json')


@app.route('/api/weights/<weight_type>')
def get_weights(weight_type):
    if weight_type not in ALLOWED_WEIGHTS:
        return 'Not found', 404
    if weight_type not in _weights_cache:
        print(f'Computing and caching weights: {weight_type}...')
        result = _compute_weights(weight_type)
        _weights_cache[weight_type] = json.dumps(result, separators=(',', ':'))
        print(f'Weights cached: {weight_type}')
    return Response(_weights_cache[weight_type], mimetype='application/json')


@app.route('/api/info')
def get_info():
    with open(SKELETON_PATH) as f:
        skeleton = json.load(f)
    bone_names = list(skeleton['bones'].keys())
    return jsonify({
        'bone_count': len(bone_names),
        'bone_names': bone_names,
        'animations': list(ALLOWED_ANIMATIONS),
        'weight_types': list(ALLOWED_WEIGHTS),
    })


if __name__ == '__main__':
    print('=' * 50)
    print(' 3D Character Animation Viewer')
    print('=' * 50)
    print('Open http://localhost:8080 in your browser')
    print()
    app.run(debug=False, port=8080, host='0.0.0.0')
