# 3D Character Animation — 骨骼蒙皮动画

计算机动画课程期末项目。实现了两种蒙皮权重算法（热传导 / 最近骨骼），并提供命令行渲染和交互式 Web 预览两种展示方式。

---

## 项目结构

```
final_project/
├── mesh/
│   └── bot.obj                  # 角色三角网格
├── animation/
│   ├── strut_walking.json        # 走路动画
│   ├── rumba_dancing.json        # 舞蹈动画
│   └── flair.json                # 特技动画
├── output/
│   ├── heat_diffusion_weights.npy
│   ├── nearest_bone_weights.npy
│   ├── heat_diffusion_weight_visualization.png
│   ├── nearest_bone_weight_visualization.png
│   └── *.mp4                     # 渲染输出视频
├── web/
│   ├── app.py                    # Flask 后端
│   ├── requirements.txt
│   ├── static/
│   │   ├── css/style.css
│   │   └── js/viewer.js          # Three.js 前端
│   └── templates/index.html
├── heat_diffusion.py             # 热传导蒙皮权重算法
├── nearest_bone.py               # 最近骨骼蒙皮权重算法
├── skeleton_animation.py         # 命令行动画渲染（输出 MP4）
├── skeleton_bone.json            # 骨架定义（65 块骨骼）
├── utils.py                      # 公共工具函数
├── weight_visualization.py       # 权重可视化
├── heat_diffusion.bash           # 热传导一键脚本
├── nearest_bone.bash             # 最近骨骼一键脚本
└── render.bash                   # 渲染一键脚本
```

---

## 环境依赖

**Python 3.8+**，以及：

```bash
pip install numpy scipy matplotlib flask
```

---

## 使用方法

### 1. 计算蒙皮权重

**热传导算法**（平滑权重，推荐）：

```bash
python heat_diffusion.py \
  --mesh mesh/bot.obj \
  --skeleton skeleton_bone.json \
  --output output
```

**最近骨骼算法**（硬性权重，速度快）：

```bash
python nearest_bone.py \
  --mesh mesh/bot.obj \
  --skeleton skeleton_bone.json \
  --output output
```

权重文件保存至 `output/<method>_weights.npy`。

---

### 2. 渲染动画视频

```bash
python skeleton_animation.py \
  --mesh mesh/bot.obj \
  --skeleton skeleton_bone.json \
  --weights output/heat_diffusion_weights.npy \
  --animation animation/strut_walking.json \
  --duration 12.0 \
  --fps 24
```

输出 MP4 保存至 `output/`。

---

### 3. 交互式 Web 预览

```bash
cd web
python app.py
```

打开浏览器访问 `http://localhost:8080`。

**功能：**
- 切换三种动画序列（走路 / 舞蹈 / 特技）
- 切换蒙皮算法（热传导 / 最近骨骼）
- 切换显示模式（网格 / 线框 / 骨架 / 权重热力图）
- 选择骨骼查看对应权重分布
- 播放控制（播放 / 暂停 / 逐帧 / 进度条 / 速度）
- 恢复默认视角（`⌂`）、恢复 T-Pose（`T`）
- 导入自定义动画 JSON（格式见下方）

---

## 动画 JSON 格式

动画文件结构如下：

```json
{
  "frames": {
    "1": {
      "mixamorig:Hips": [
        [r00, r01, r02, tx],
        [r10, r11, r12, ty],
        [r20, r21, r22, tz],
        [0,   0,   0,   1 ]
      ],
      "mixamorig:Spine": [ ... ]
    },
    "2": { ... }
  }
}
```

- `frames` 的键为帧编号（字符串），值为该帧所有骨骼的 **4×4 蒙皮变换矩阵**（pose × inverse bind pose）
- 骨骼名称须与 `skeleton_bone.json` 中一致（Mixamo 命名规范）
- 可通过 Web 界面的"＋ 导入动画 JSON"按钮直接加载

---

## 算法说明

### 热传导蒙皮权重（Heat Diffusion）

基于余切拉普拉斯算子在网格表面模拟热传导：

1. 为每根骨骼设定**排他性热源**——每个顶点只属于距它最近的骨骼，避免相邻骨骼热源重叠。
2. 隐式求解热方程 $(I - t \cdot L)\,\mathbf{u} = \mathbf{u}_{\text{prev}}$，迭代 50 次（时间步长 0.01）。
3. 对所有骨骼的热量归一化，得到每个顶点的混合权重。

### 最近骨骼蒙皮权重（Nearest Bone）

对每个顶点计算到所有骨骼线段的最短距离，将权重 1.0 全部赋给最近骨骼，产生硬性边界。

### 线性混合蒙皮（LBS）

$$\mathbf{v}' = \sum_{b} w_b \cdot T_b \cdot \mathbf{v}$$

其中 $w_b$ 为骨骼 $b$ 的蒙皮权重，$T_b$ 为该骨骼的蒙皮变换矩阵（已包含 inverse bind pose）。
