# A2D 双臂机器人、RY-H5 与三相机交接

本包对应 episode_12181 的固定掌壳标定版本。当前可复现约 34.05 秒的运动和三路相机视角。机器人本体按录制数据拟合，A2D 是录制配置代号，具体整机型号待确认。双手采用用户确认的 RY-H5。未使用智元 G1 的官方整机 CAD。

## 在 Ubuntu 上先看回放

1. 解压整个目录。在 Isaac Sim 中用 File → Open 打开 **isaac/A2D_H5_replay.usda**，按播放键或拖动时间轴。场景自带几何、材质、照明和相机，无需安装额外 Python 包。若初始视图没有对准机器人，在 Stage 中选中 /World/A2D 后按 F。
2. 在视口相机菜单选择 head_fit、left_wrist_fit 或 right_wrist_fit。头部用 1280 × 800，两腕各用 848 × 480。需要采集图像时，按 isaac/cameras_usd.json 中的相机路径和分辨率创建 Render Product。视口宽高比不同时会出现裁切差异。
3. 对照 docs/preview.mp4 中的 MuJoCo 回放以及 docs/shell_overlay.png 的实拍局部。USD 采用米、Z 向上、每秒 30 个时间码，按 1,023 个时刻写入姿态，含最后一帧。外观和光照可能与 MuJoCo 有差别。

USD 供查看运动和镜头，无物理关节驱动。OpenUSD 已在 Mac 上重新打开并与 MuJoCo 对照，Ubuntu 和 Isaac Sim 内的加载、渲染及物理仿真仍待现场验证。包内无原始 RRD、完整实拍视频、Python 环境或 Isaac Sim 安装程序。可独立回放、检查和重算已有标定点。

## 接着做 Isaac Sim 关节模型

- **model/A2D_H5.urdf** 是整机运动学导入起点。用 URDF Importer 导入，固定基座，首次建议关闭合并固定关节，保留手掌、TCP 和光学坐标系。保留 model/meshes 目录及大小写。三路光学系是固定关节坐标标记，导入 URDF 后需要另建 Camera。现成的 Camera 位于回放 USD 中。
- **model/robot.xml** 是 MuJoCo 基准模型。双臂各 7 轴，躯干 2 轴，左右手各 15 个活动关节，共 46 个坐标。每侧 arm_joint7_body 下的 palm 同时承载 H5 和腕相机。转腕时相机随掌转动，这一安装关系是目前模型假设，交接后请对实机复核。
- **model/joints.csv** 按列给出名称、父子坐标系、局部关节轴、参考值与录制范围。URDF 回放请读 **model/urdf_motion.npz** 的 names、time、qpos，按关节名重新排序。已做 q_URDF = q_MJCF − ref，切勿再次扣除参考值。平移用米，旋转用弧度。原始 MuJoCo 回放用 model/motion.npz。
- 整机 URDF 提供视觉外形和运动链。胶囊由圆柱及两端球组成。未提供碰撞体或已校准惯量，未测量的臂轴按连续关节表示。升降轴几乎不动，范围只包围本段轨迹。速度与力矩上限 0 是占位符。导入器可能锁定关节或自动补默认值，需先用硬件资料补齐实际限位、惯量、碰撞和驱动，再测试 PhysX、接触和抓取。不要把此包用于真机控制。
- reference/0615L 和 0615R 的 XML、URDF 为厂商单手模型参考，网格路径已改为包内相对路径。厂商附件关节和执行器定义与整机回放有差别。整机将每指末端的附属垫固定在零位。各手 6 路反馈并不提供全部指节真值。tools/hand_mapping.py 展示并检查角度映射和被动联动近似。

## 相机接入

以 **model/cameras.json** 为准。三路的 parent 分别为 chest、left_palm、right_palm。center_m 是相机中心在父系的位置。采用列向量时，P_cv = R_parent_to_opencv × P_parent + t_parent_to_opencv_m。OpenCV 的 +X 向右、+Y 向下、+Z 向前。USD 相机 +Y 向上，朝 −Z 看。若直接挂到父系，局部旋转为 R_parent_to_opencv 的转置乘 diag(1,−1,−1)，平移用 center_m。若挂在 URDF 已有的 *_optical 下，只需零平移并绕局部 X 轴转 180°。两种方法选其一。

USD 用等效焦距和光圈尺寸匹配像素焦距，实体传感器尺寸未测。主点取画面中心，畸变为零。仅以固定掌壳标定，排除了指根、指尖和指套。两腕焦距 424 px、时差 −16.67 ms 是假设值。腕相机与掌壳相对静止，无法仅靠局部边缘辨识完整内外参。精确定位前应补拍多姿态标定板并复核相机安装。

同一批留出掌壳边缘平均误差为头部 0.70、右腕 0.83、左腕 0.94 像素。右腕抓取阶段底部窄边为 4.56 像素。测量范围和局限见 [标定说明](docs/calibration.md)。

## 数据和验证

| 文件 | 内容 |
|---|---|
| model/motion.npz | 6,737 个时间点，time 为秒，qpos 为绝对坐标，names 为列名，right 和 left 为录制 FK 的时间、XYZ、四元数 XYZW |
| model/feedback.npz | 每手 6 路手部反馈，每路 3,065 行时间和值 |
| model/sync.csv | 1,020 组三路配对，图像编号从 0 开始，corrected_s 为各路回放时间 |
| model/evidence.npz、metrics.json、comparison.json | 掌壳校准观测、验收值及两版比较 |
| calibration/ | 重算脚本、掌部姿态和标定解 |
| tools/ | 跨格式检查、手指映射和可重复导出脚本 |
| docs/validation.txt | 打包前的本机实测输出 |

以下命令从解压后的 A2D_H5 目录执行。用单独的 Python 3.12 环境做离线测试，避免向 Isaac Sim 自带的 Python 中安装 usd-core。requirements.txt 记录打包时的版本。若目标平台没有相同版本的安装包，可在兼容版本下运行并重新验收。

```bash
sha256sum -c SHA256SUMS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/verify.py
python tools/hand_mapping.py
python model/replay.py --check
python calibration/refit.py
python model/check.py
```

最后一条需要可用的 OpenGL 渲染环境。无显示器的 NVIDIA 主机可尝试 MUJOCO_GL=egl python model/check.py。Ubuntu 桌面运行 python model/replay.py 可查看原版 MuJoCo 动作，按 4、8、9 切换头、左腕、右腕。tools/build_usd.py 与 tools/build_urdf.py 会覆盖对应导出文件，建议在副本上运行。

## 来源

- 机器人运动与相机观测来自用户提供的 episode_12181.rrd。双臂与 FK 的一致性检查反映本段录制的数值映射，缺少外部绝对定位测量。
- [RY-H5 官方资料](https://www.ruirobot.cn/products/docs/hands/ry-h5/specifications/) · [左手 0615L](https://img.ruiyanrobot.com/ProductsCenter/zh-CN/products/hands/ry-h5/mechanical/0615L.zip) · [右手 0615R](https://img.ruiyanrobot.com/ProductsCenter/zh-CN/products/hands/ry-h5/mechanical/0615R.zip)。后续对外分发请核对厂商授权。
