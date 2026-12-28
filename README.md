# Fast Simulation

基于 **ROS 2 Humble + Gazebo Classic 11** 的具身智能仿真示例，包含两个可直接运行的 Demo：

| Demo | 功能 | 主要包 |
| --- | --- | --- |
| Demo 1 | 小车追人：YOLOv8n 检测行人，P 控制器驱动差速底盘持续跟随 | `my_robot`、`yolo_detector` |
| Demo 2 | 移动双臂机器人取放：4 个杯子、4 个盘子和左右双臂的闭环任务 | `demo2_*` |

Demo 2 当前基线使用 Gazebo 真值定位、解析 IK 和确定性状态机，不依赖 MoveIt 2、强化学习或大模型，适合直接复现和二次开发。

## 目录结构

```text
.
├── Dockerfile
├── README.md
└── src
    ├── my_robot/                # Demo 1 机器人模型、Gazebo 世界和追人节点
    ├── yolo_detector/           # YOLOv8 ROS 2 检测节点
    ├── demo2_interfaces/        # Demo 2 消息与服务接口
    ├── demo2_description/       # Demo 2 双臂机器人 URDF/xacro
    ├── demo2_baseline/          # Demo 2 任务状态机、运动学和 CLI
    └── demo2_bringup/           # Demo 2 场景、世界生成和 launch
```

## 环境要求

- Linux 宿主机，已安装 Docker 和 X11 图形环境。
- 推荐 NVIDIA GPU 与 `nvidia-container-toolkit`；没有 GPU 时也可使用 CPU 运行 YOLO。
- 磁盘空间建议 15 GB 以上，首次构建镜像需要网络访问 apt、PyPI 和 Ultralytics。
- Demo 1 首次生成 `person_standing` 行人模型时需要访问 Gazebo 在线模型库。

获取代码：

```bash
git clone https://github.com/Noah1997088/fast-simulation.git
cd fast-simulation
```

## 1. 构建 Docker 镜像

在仓库根目录执行：

```bash
docker build -t fast-simulation:humble .
```

镜像基于 `osrf/ros:humble-desktop-full`，会安装 Gazebo 插件、Xacro、视觉消息、OpenCV、PyTorch 和 Ultralytics。`Dockerfile` 默认使用清华镜像源，如所在网络环境不同，可自行替换 apt/PyPI 源。

## 2. 启动容器

宿主机先允许 Docker 访问 X11：

```bash
xhost +local:docker
```

启动并挂载当前仓库（GPU 版本）：

```bash
docker run -itd \
  --name fast_sim \
  --gpus all \
  --network host \
  --ipc host \
  --privileged \
  -e DISPLAY="$DISPLAY" \
  -e QT_X11_NO_MITSHM=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v /dev/dri:/dev/dri \
  -v "$(pwd)":/root/project/simulation \
  fast-simulation:humble \
  bash

docker exec -it fast_sim bash
```

如果宿主机没有 NVIDIA GPU，或者 `--gpus all` 报错，删除 `--gpus all` 和 `-v /dev/dri:/dev/dri` 两项，后续运行 YOLO 时把 `device` 改为 `cpu`。

已有同名容器时不要重复创建，直接启动并进入：

```bash
docker start fast_sim
docker exec -it fast_sim bash
```

如果 `xhost` 提示找不到命令，在宿主机执行：

```bash
sudo apt-get install -y x11-xserver-utils
```

## 3. 编译 ROS 2 工作区

在容器内执行：

```bash
source /opt/ros/humble/setup.bash
cd /root/project/simulation
colcon build --symlink-install
source install/setup.bash
```

检查包是否构建成功：

```bash
ros2 pkg list | grep -E 'my_robot|yolo_detector|demo2'
```

运行 Demo 2 基础单测：

```bash
cd /root/project/simulation
PYTHONPATH=src/demo2_baseline:src/demo2_bringup \
  python3 -m unittest discover -s src/demo2_baseline/test -p 'test_*.py' -v
PYTHONPATH=src/demo2_baseline:src/demo2_bringup \
  python3 -m unittest discover -s src/demo2_bringup/test -p 'test_*.py' -v
```

应分别通过 17 项和 12 项测试。

每次新开终端运行 ROS 命令前，都需要重新 source：

```bash
source /opt/ros/humble/setup.bash
source /root/project/simulation/install/setup.bash
```

## 4. 准备 YOLO 模型

Demo 1 的检测节点默认读取 `/root/project/models/yolov8n.pt`。容器内首次使用前执行：

```bash
mkdir -p /root/project/models
cd /root/project/models
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

该命令会将预训练权重下载到 `/root/project/models/yolov8n.pt`。离线环境请提前把模型文件放到同一路径。

## 5. 运行 Demo 1：小车追人

### 终端 A：启动 Gazebo 与机器人

```bash
docker exec -it fast_sim bash
source /opt/ros/humble/setup.bash
source /root/project/simulation/install/setup.bash
ros2 launch my_robot bringup.launch.py
```

### 终端 B：启动 YOLO 检测

```bash
docker exec -it fast_sim bash
source /opt/ros/humble/setup.bash
source /root/project/simulation/install/setup.bash
ros2 run yolo_detector detector --ros-args -p conf:=0.35 -p device:=0
```

CPU 运行改为：

```bash
ros2 run yolo_detector detector --ros-args -p conf:=0.35 -p device:=cpu
```

可用下面的命令确认检测输出：

```bash
ros2 topic hz /detections
```

### 终端 C：生成行人并启动追人节点

```bash
docker exec -it fast_sim bash
source /opt/ros/humble/setup.bash
source /root/project/simulation/install/setup.bash

eval $(gz model -m my_robot -p | awk '{printf "RX=%s;RY=%s;RYAW=%s\n",$1,$2,$6}')
ros2 run gazebo_ros spawn_entity.py \
  -database person_standing -entity person1 \
  -x $(awk "BEGIN{print $RX+3*cos($RYAW)}") \
  -y $(awk "BEGIN{print $RY+3*sin($RYAW)}") \
  -z 0

python3 /root/project/simulation/src/my_robot/follow_person.py
```

机器人应跟随相机画面中的行人。可选：在另一个终端运行下面的脚本，让行人左右往复移动：

```bash
bash /root/project/simulation/src/my_robot/walk.sh
```

## 6. 运行 Demo 2：移动双臂取放

### 手动触发任务

终端 A 启动 Gazebo、机器人和任务节点：

```bash
docker exec -it fast_sim bash
source /opt/ros/humble/setup.bash
source /root/project/simulation/install/setup.bash
ros2 launch demo2_bringup demo2.launch.py auto_start:=false gui:=true
```

等待 Gazebo 中出现 A、B 两张桌子和机器人。终端 B 下发任务：

```bash
docker exec -it fast_sim bash
source /opt/ros/humble/setup.bash
source /root/project/simulation/install/setup.bash
ros2 run demo2_baseline mission_cli \
  --cup cup_red --plate plate_green --arm right_arm --reset-before
```

机器人会从 A 桌抓取红杯，移动到 B 桌并放到绿盘上，最后回到 home。任务结束后节点停在 `SUCCEEDED` 状态，下次下发时加 `--reset-before`，或先执行复位。

### 一条命令自动运行

```bash
ros2 launch demo2_bringup demo2.launch.py \
  auto_start:=true \
  target_cup:=cup_blue \
  target_plate:=plate_orange \
  active_arm:=left_arm \
  gui:=true
```

不显示 Gazebo 窗口的无界面模式：

```bash
ros2 launch demo2_bringup demo2.launch.py \
  auto_start:=true \
  target_cup:=cup_yellow \
  target_plate:=plate_cyan \
  active_arm:=right_arm \
  gui:=false
```

### 可操作对象

场景包含 4 个杯子和 4 个盘子，所有对象均为独立颜色与实体：

| 类型 | 实体名 | 颜色 | 所在桌 |
| --- | --- | --- | --- |
| 杯子 | `cup_red` | 红 | A 桌 |
| 杯子 | `cup_blue` | 蓝 | A 桌 |
| 杯子 | `cup_yellow` | 黄 | A 桌 |
| 杯子 | `cup_purple` | 紫 | A 桌 |
| 盘子 | `plate_green` | 绿 | B 桌 |
| 盘子 | `plate_orange` | 橙 | B 桌 |
| 盘子 | `plate_cyan` | 青 | B 桌 |
| 盘子 | `plate_white` | 白 | B 桌 |

执行臂可选 `left_arm` 或 `right_arm`。例如：

```bash
ros2 run demo2_baseline mission_cli \
  --cup cup_purple --plate plate_white --arm left_arm --reset-before
```

### 复位与状态查看

只复位场景：

```bash
ros2 run demo2_baseline mission_cli --reset-only
```

查看任务状态：

```bash
ros2 topic echo /demo2/mission_status --once
```

Demo 2 最终由 Gazebo 真值检查放置结果：杯心相对盘心 XY 误差不超过 3 cm、Z 误差不超过 2 cm、线速度不超过 0.03 m/s、角速度不超过 0.15 rad/s、直立余弦不低于 0.95，并要求机器人回到 home。

## 7. 关闭流程

1. 在运行节点的各终端按 `Ctrl+C`。
2. 关闭 Gazebo 窗口。
3. 退出容器后，在宿主机停止容器：

```bash
docker stop fast_sim
```

源码通过 `-v` 挂载在宿主机，停止或删除容器不会丢失仓库代码；如果容器内还保存了额外模型或环境，删除前请先备份。

## 8. 常见问题

### `docker: permission denied`

当前用户没有 Docker socket 权限。使用有权限的账号，或将用户加入 `docker` 组后重新登录。

### Gazebo 报 `Address already in use`

容器内已有旧的 Gazebo 进程占用端口。先查看进程：

```bash
pgrep -af 'gzserver|gzclient|gazebo|ros2 launch'
```

按 PID 结束旧进程，或停止对应的旧 launch 终端。例如仅清理 Demo 2：

```bash
pkill -INT -f 'ros2 launch demo2_bringup'
pkill -TERM -f 'demo2_scene.world'
pkill -x gzclient
```

### Gazebo 窗口打不开或报 X11 错误

在宿主机执行 `xhost +local:docker`，确认 `$DISPLAY` 非空，并检查容器启动命令包含：

```bash
-e DISPLAY="$DISPLAY" -v /tmp/.X11-unix:/tmp/.X11-unix:rw
```

### YOLO 报 CUDA 或 GPU 错误

如果宿主机没有配置 NVIDIA Container Toolkit，删除 `--gpus all` 启动容器，并将检测节点参数改为 `-p device:=cpu`。也可以先检查 GPU 模型权重是否存在：

```bash
ls -l /root/project/models/yolov8n.pt
```

### 找不到 `person_standing`

`spawn_entity.py -database person_standing` 会从 Gazebo 在线模型库获取模型。首次运行需要联网，下载完成后会缓存到 `~/.gazebo/models/`；离线环境请提前把 `person_standing` 模型放入该目录。

### 找不到 `/get_entity_state` 或 `/set_entity_state`

确认镜像安装成功，并在容器内检查插件是否存在：

```bash
ls /opt/ros/humble/lib/libgazebo_ros_state.so
ls /opt/ros/humble/lib/libgazebo_ros_joint_pose_trajectory.so
```

若使用旧容器，先安装：

```bash
apt-get update && apt-get install -y ros-humble-gazebo-ros-pkgs ros-humble-gazebo-plugins
```

然后重新启动完整 Gazebo launch，不要只重启任务节点。

### `Package 'demo2_bringup' not found` 或修改 URDF 后行为不一致

重新 source 并清理编译：

```bash
source /opt/ros/humble/setup.bash
cd /root/project/simulation
rm -rf build install log
colcon build --symlink-install
source install/setup.bash
```

URDF、Gazebo world 或 `scene.yaml` 修改后必须重启整个 Gazebo launch。

### 任务提示 `mission node is busy in state SUCCEEDED`

上一次任务没有复位。执行：

```bash
ros2 run demo2_baseline mission_cli --reset-only
```

或者下次执行任务时加 `--reset-before`。

## 说明

- Demo 1 使用 COCO 预训练的 YOLOv8n 检测行人类，配合固定参数 P 控制器追踪目标；目标被遮挡或离开视野时会停车等待。
- Demo 2 当前版本使用 Gazebo 真值、解析 IK 和确定性状态机完成取放，不包含训练模型权重；如需替换为视觉感知或学习策略，可在现有接口基础上扩展。
- 本仓库不分发第三方模型权重；Ultralytics、ROS、Gazebo 等组件请遵循各自许可证。

---

## License

本项目采用 [MIT License](LICENSE) 开源。

仓库不分发第三方模型权重；ROS 2、Gazebo、Ultralytics 等依赖组件遵循其各自许可证。