# MicroDuck on RK3588：取玩具

<p align="center">
  <a href="README.md"><kbd>&nbsp;English&nbsp;</kbd></a>
  &nbsp;
  <a href="README.zh-CN.md"><kbd>&nbsp;<b>简体中文</b>&nbsp;</kbd></a>
</p>

一个小型双足机器人按指令去取指定的玩具：先在地面上搜索，走到玩具旁，用嘴叼起来，带到托盘前放进去。
机器人的软件全部运行在 RK3588 开发板上：50 Hz 控制环和它的策略网络、NPU 上的 YOLO 检测器、做决策的状态机。
身体、头部相机和测距传感器在 Mac 上的 MuJoCo 里仿真，通过网线和开发板相连。
本项目没有实体机器人；开发板上运行的程序与在实体机器人上运行的相同。
检测器的预处理和后处理还有一个板上的 C++17 版本，和 Python 版对拍过（见[下文](#板端-c-检测器)）。

## 演示

<p align="center">
  <a href="docs/media/stage5_room_demo_rk3588_int8.mp4">
    <img src="docs/media/stage5_room_demo_rk3588_int8.gif" width="640"
         alt="房间演示：机器人依次取回校车、Henry 和番茄酱瓶，分别放进碗里">
  </a>
  <br>
  <sub>预览为 4 倍速，橙色线是走过的路径。点击可看原速完整视频（2 分 52 秒，9.1 MB）。</sub>
</p>

阶段 5 房间演示：4.4 x 4.4 m 的房间，有家具和 12 个玩具。机器人按指令依次取回校车（bus）、Henry
和番茄酱瓶（ketchup），中间不重置，每次都站在碗沿外把玩具放进碗里。这一轮由 RK3588 运行 robotd、
brain 和 NPU 上的 YOLO11n INT8；Mac 仿真身体、相机和测距传感器。

- 这一轮（布局 seed 5000）在 165 s 内送达 3/3，没有跌倒，也没有把玩具撞出。
  它是演示，不是正式结果；一轮结果不代表成功率。
- 房间里每种目标有两个。机器人锁定最先找到的那个并一直取它；先找到哪个取决于当时的朝向，
  所以不一定是较近的那个。
- 并非处处完美：取番茄酱那一局，机器人在碗前停步时碰到了碗 0.06 s；三次开嘴时离碗心都约 19 cm，
  比设定的 22 cm 近。玩具仍然都进了碗。
- 同一份代码在 Mac 上（YOLO 跑在 CPU）对这个布局也送达 3/3，共一轮；其中一次看碗偏了 4.5 cm，
  另一次退回用里程计。
- 视频是事后根据运行日志渲染的离线回放，不是实时录屏。
- 代码：分支 [`microduck-stage5-v5`](https://github.com/Baro7ue/microduck-rk3588-toy-retrieval/tree/microduck-stage5-v5)。

## 板端 C++ 检测器

检测器的预处理和后处理还用 C++17 写了一个板上的独立程序（[`cpp/board_bench/`](cpp/board_bench/)）。
它从相机原始画面一直做到最终的框，通过 Rockchip 的 `rknn_api` C 接口调用 NPU：

1. 解码相机的 UYVY 画面并转正（360 x 640 RGB）。
2. 截取搜索窗口或对整帧做 letterbox，用定点双线性缩放到 320 x 320，结果和 OpenCV 的 `INTER_LINEAR` 逐字节相同。
3. 在 NPU 上跑 YOLO11n INT8，取回 9 个原始 int8 输出张量。
4. 反量化，用分数和图跳过空格子，用 DFL 解出框的四条边，再做按类别的 NMS（稳定排序）。

在板上和 Python 流水线对拍：同一个 INT8 模型、同样的 100 帧相机画面（50 帧搜索窗口、50 帧 letterbox），都绑在核 4-6。

| | C++ | Python |
|---|---|---|
| 每帧框数 | 100 帧中 100 帧相同 | |
| 最差框 IoU / 置信度差 | 0.99998 / 0 | |
| 320 x 320 模型输入 | 逐字节相同（检查 20 帧，20 帧相同） | |
| 预处理 P50 | 4.5 ms（解码 2.6 + 缩放 1.8） | 10.4 ms |
| NPU 推理 P50 | 5.5 ms | 6.7 ms |
| 后处理 P50 | 0.035 ms | 0.68 ms |

- 9 个单元测试把每一步钉在 Python 代码算出的答案上；Mac 和板上都通过。
- 这是离线基准：闭环和下面的结果用的仍是 Python 检测器。
- 2026-12-09 的运行，`runs/20261209T120813Z_s2h_cpp_bench`（本地）。代码：分支
  [`microduck-stage2h-v1`](https://github.com/Baro7ue/microduck-rk3588-toy-retrieval/tree/microduck-stage2h-v1)。

## 结果

正式测试（阶段 4）：3 种目标玩具 x 20 个随机布局 = 每种配置 60 局，每局限时 180 s，最多抓 3 次。
场地里有两个容易混淆的干扰物：颜色和 Henry 相同的鳄鱼，形状和 Henry 相同的 Thomas。
方括号里是 Wilson 95% 置信区间。

| 配置 | 送达 | 拿错玩具 | 跌倒 | 平均用时 |
|---|---|---|---|---|
| **RK3588，NPU 上的 YOLO INT8**（主配置） | **52/60 = 86.7%** [75.8, 93.1] | 0 | 0 | 37.0 s |
| Mac，CPU 上的 YOLO FP32 | 54/60 = 90.0% [79.8, 95.3] | 0 | 0 | 35.4 s |
| RK3588，NPU 上的 YOLO FP16 | 12/15 = 80.0% [54.8, 93.0] | 0 | 0 | 37.2 s |
| RK3588，CPU 上的 YOLO FP32 | 14/15 = 93.3% [70.2, 98.8] | 0 | 0 | 37.1 s |
| Mac，用颜色阈值代替 YOLO（基线） | 40/60 = 66.7% [54.1, 77.3] | 8 | 0 | 50.0 s |

- 板端 INT8 与 Mac FP32 没有显著差异（配对 McNemar 检验 p = 0.79）。颜色基线更差（p = 0.004）：
  它的 8 次拿错都发生在取 Henry 时（6 次拿了鳄鱼，2 次拿了 Thomas）。
- 板端 INT8 的失败：6 局用完了三次抓取机会，2 局投放时没有落进托盘。

检测，在 2100 张渲染的测试图上离线评估（阶段 2）：

| 检测器 | 目标 mAP50 | 搜索半径 | 近处拿错 |
|---|---|---|---|
| YOLO11n，COCO 权重 | 0.011 | 0 m | 0.5% |
| 颜色阈值（HSV） | 0.929 | 1.8 m | 7.9% |
| YOLO11n 微调，FP32 | 0.990 | 1.8 m | 0% |
| YOLO11n 微调，RK3588 NPU 上的 INT8 | 0.990 | 1.8 m | 0% |

闭环中板端的检测耗时（先取每局的 P50 和 P99，再对各局取中位数）：

| 后端 | 推理 P50 | 端到端 P50 | 端到端 P99 | brain 占用 CPU |
|---|---|---|---|---|
| INT8，NPU | 7.1 ms | 32.0 ms | 45.8 ms | 一个核的 17% |
| FP16，NPU | 14.5 ms | 39.3 ms | 52.5 ms | 一个核的 19% |
| FP32，CPU（ONNX Runtime） | 49.0 ms | 71.3 ms | 84.3 ms | 一个核的 38% |

相机每秒发 15 帧，即每 66 ms 一帧。两个 NPU 版本都跟得上；CPU 版本跟不上，会跳帧，状态机可以容忍。
INT8 下，预处理（19.8 ms）比推理更耗时。brain 的 CPU 占用来自每个后端 15 局（seed 1000-1004）。

同一个检测器在板上用 C++ 重写的版本另外测量，见[板端 C++ 检测器](#板端-c-检测器)。

已知限制：

- 只有仿真。嘴合在玩具上时，MuJoCo 用一个焊接约束把玩具固定住；没有对真实接触建模。
- 板端 INT8 的 60 局里，robotd 在 112,357 个控制周期中漏了 116 个，超过测试允许的 8 个。
  漏的周期与 Mac 仿真机体的停顿对得上，与板子的负载无关。
- 板端 C++ 检测器（`cpp/board_bench/`）只做了离线测量，没有接进闭环。

## 工作原理

```mermaid
flowchart LR
  subgraph mac["Mac：MuJoCo"]
    body["机器人身体、玩具、托盘"]
  end
  subgraph board["RK3588 开发板"]
    yolo["YOLO11n INT8<br/>NPU"]
    brain["brain<br/>状态机（Python）"]
    robotd["robotd，50 Hz<br/>CPU 上的 ONNX 策略"]
  end
  body -- "头部相机，TCP 7901" --> yolo
  yolo --> brain
  body -- "ToF 测距，TCP 7801" --> brain
  brain -- "移动、抓取（JSON-RPC）" --> robotd
  robotd -- "关节目标与关节/IMU 状态，TCP 7801" --> body
```

- **运动：** `robotd` 是 Pollen Robotics 的 Rust 运行时，以 50 Hz 运行控制环。每个周期把关节角和 IMU
  组成 61 维观测，运行一个小型 ONNX 网络（61-512-256-128-14），输出 14 个关节目标。
  用到三个网络：`walk_17500`（行走，本项目训练）、Pollen 的 `velstand`（站立、防摔和起身）、
  Pollen 的 `alpha_ground_pick`（下蹲并抓取）。
- **感知：** YOLO11n 在 3500 张仿真渲染图上微调，共六类（3 个目标、2 个干扰物、托盘）。
  它只看地平线附近的一个窗口，缩放到 320 x 320。导出模型时保留 9 个分开的输出张量，
  这样 INT8 量化不会把类别分数压平；再用 rknn-toolkit2 转换。
- **决策：** 基于规则的状态机：原地转圈搜索，走向玩具，靠近，最后一小步盲走，抓取，确认叼住，
  搬运，找托盘，投放。在板上它运行在 4-6 号核，nice 10；7 号核留给 robotd 独占。

## 阶段

每个阶段结束时都有一张实测事实表，下一阶段只从这张表里取数。

| 阶段 | 确定了什么 | 事实表 |
|---|---|---|
| 0 | 上游机器人能做什么：最小的可靠步长和转角、地面抓取、跌倒后起身 | `configs/control/stage0_facts.json` |
| 1 | 场地、玩具、仿真里的抓取、最后 25 cm（视觉小步或盲走一步）、搬运 | `configs/control/stage1_facts.json` |
| 2 | 数据集、YOLO 微调、ONNX 和 RKNN（FP16、INT8）、离线精度和板端耗时 | `configs/vision/stage2_facts.json` |
| 3 | 整个任务在 Mac 和板端端到端跑通；冻结于标签 `stage3-freeze` | `configs/control/stage3_facts.json` |
| 4 | 正式的 60 局测试和对比；标签 `stage4-results` | `results/stage4/` |
| 5 | 房间演示：12 个玩具，连续三次送进碗里（分支 `microduck-stage5-v5`，不是正式结果；见[演示](#演示)） | |
| 2H | 检测器的预处理和后处理用 C++17 在板上实现，框和 Python 相同（分支 `microduck-stage2h-v1`，离线；见[板端 C++ 检测器](#板端-c-检测器)） | |

## 仓库结构

| 路径 | 内容 |
|---|---|
| `src/microduck_toy/` | Python 包：`stage0`-`stage3`（测试和 brain）、`control/`、`vision/`、`scene/`、`sim/`、`rpc/` |
| `scripts/` | zsh 启动脚本：`sim/`（Mac）、`board/`（通过 SSH）、`stage3/run_batch.zsh`、`stage4/`（表格）、`tools/run_tests.zsh` |
| `configs/` | robotd 配置、控制和视觉参数、各阶段的事实表 |
| `models/` | robotd 策略（ONNX）和 YOLO 模型（ONNX、RKNN），附导出和转换记录 |
| `results/stage4/` | 最终表格（CSV、JSON）和图 |
| `sim/` | 玩具网格和 MuJoCo 场景 |
| `tests/` | 单元测试 |
| `cpp/board_bench/` | C++17 板端检测器基准（和 Python 结果一致，离线） |
| `docs/` | 计划、分步指南、分析和调研笔记（英文；中文原文在 `docs/zh/`）；`media/` 里是演示视频 |
| `third_party/` | 上游的 `microduck` 和 `microduck_rl`，以 git 子模块引入 |
| `runs/`、`data/`、`evidence/`、`offline/` | 只在本地；git 里只保留 README 或带大小和 SHA-256 的 `MANIFEST.tsv` |
| `references/` | 只有一个说明和一份文件清单：资料本身放在仓库之外 |

最早的追球原型（2026-10-04 至 10-10：`archive/` 和 G3/G4 分步指南）已于 2026-11-01 从 `main` 移除；
它仍在历史记录里，位于标签 `stage4-results`。

## 运行

需要一台装有 [uv](https://github.com/astral-sh/uv) 和 Rust 1.89 的 Mac。板端部分还需要一块按
`configs/board/README_board.md` 配置好的 RK3588 开发板；板子的地址和路径是 `env.sh` 里的 `MD_*` 变量。

```zsh
git clone --recurse-submodules https://github.com/Baro7ue/microduck-rk3588-toy-retrieval.git "RK3588 Microduck"
cd "RK3588 Microduck"
(cd third_party/microduck_rl && uv sync --locked)
uv pip install --python third_party/microduck_rl/.venv/bin/python opencv-python-headless==4.11.0.86
zsh scripts/sim/build_mac_runtime.zsh
zsh scripts/tools/run_tests.zsh
```

在 Mac 上跑一局，开三个终端，都从仓库根目录启动：

```zsh
scripts/sim/stage1/run_arena_body.zsh --camera
scripts/sim/stage0/run_robotd.zsh s2
scripts/sim/stage3/run_test.zsh 3e --episodes 3000:bus
```

同一局，把 robotd 和 brain 放到板上运行：

```zsh
scripts/sim/stage1/run_arena_body.zsh --camera --board
scripts/board/stage0/run_board_robotd.zsh s2
scripts/board/stage3/run_board_brain.zsh 3e --episodes 3000:bus
```

正式测试用的是 `scripts/stage3/run_batch.zsh --target board --backend int8 --formal` 和
`scripts/stage4/run_tables.zsh`。每次运行都会在 `runs/` 下写入自己的目录。

C++ 检测器：先在 Mac 上跑单元测试（不需要板子），再用阶段 2 的评估包在板上和 Python 对拍（第一次运行会把 Rockchip 的 `rknn_api.h` 下载到 `offline/`）：

```zsh
cmake -S cpp/board_bench -B cpp/board_bench/build -DMD_WITH_RKNN=OFF && cmake --build cpp/board_bench/build && cpp/board_bench/build/unit_tests
scripts/board/stage2/run_cpp_bench.zsh runs/<UTC>_s2e_pack
```

## 致谢与许可

- [Pollen Robotics](https://github.com/pollen-robotics)：MicroDuck 及其运行时、仿真、训练代码和官方策略。
- [Ultralytics](https://github.com/ultralytics/ultralytics) YOLO11n；Rockchip rknn-toolkit2。
- Google Scanned Objects，经由 [mujoco_scanned_objects](https://github.com/kevinzakka/mujoco_scanned_objects)。

本项目自己的代码和文档采用 Apache License 2.0（[LICENSE](LICENSE)）。
第三方文件保留各自的许可，列在 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；
YOLO 模型文件为 AGPL-3.0。模型、数据和文档的来源记录在 [PROVENANCE.md](PROVENANCE.md)。
