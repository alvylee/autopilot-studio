# AutoPilot Studio

**PC 桌面与安卓模拟器混合自动化工作台**（Windows + Python + PySide6）

专为手游挂机、图形界面操作与日常重复任务设计，融合 **OpenCV 找图**、**多点找色**、**离线 OCR 文字识别** 与 **ADB 控件树定位** 四大引擎，并提供所见即所得的可视化流程编排界面。

---

## 核心特性

1. **多端设备驱动**
   - **安卓模拟器自动扫描**：一键探测并连接常见本地模拟器端口（MuMu 12/6、雷电 LDPlayer、夜神 Nox、逍遥 MEmu、蓝叠 BlueStacks），兼容 `adb` 与可选 `uiautomator2` 加速。
   - **PC 桌面/窗口驱动**：支持截取并操作 Windows 主屏幕或指定应用窗口（基于 `mss` + `pyautogui` + `pywin32`）。
   - **内置手游演示模拟器**：无需提前配置安卓模拟器，打开软件即可直接体验找图、多点找色、OCR、ADB 控件树与完整流程运行。

2. **混合识别引擎**
   - **OpenCV 模板匹配（找图）**：支持相似度阈值、ROI 搜索区域限定、灰度匹配、多尺度缩放适配，且原生兼容 Windows 中文路径。
   - **向量化多点找色**：基于 NumPy 实现毫秒级基准色 + 相对偏移点组匹配，适合红点检测、血条/状态判定。
   - **离线中英文 OCR**：基于 `rapidocr-onnxruntime`，无需联网、无需 GPU，支持包含/精确/正则匹配。
   - **ADB 控件树定位**：支持按 `text`、`resource-id`、`content-desc`、`class` 精准定位 Android 控件。

3. **可视化桌面工作台**
   - **极简模式 — 万国觉醒 · 一键任务中心（默认启动，零截图开箱即用）**：参考 MIT 开源 RoK 任务循环架构，结合 1280×720 固定 HUD 比例自适应坐标与中英文离线 OCR，直接勾选「自动野外采集资源（支持粮/木/石/金轮采与降级搜索）」「自动攻打野蛮人」「自动建筑升级（含前置跳转与队列避让）」「自动领取任务与每日 5 个活跃宝箱」「自动联盟帮助」「自动过新手教程」，连接 MuMu 即可循环执行，同时内置可选示范录制。
   - **安全守护常驻**：遇到人机验证弹窗立即响铃暂停等待人工接管（不绕过验证码），自动拦截误触的「退出游戏」弹窗并点击取消。
   - **专业模式 — 交互式实时画面与规则编辑器**：支持直接点击操作设备、拖拽框选截图保存为模板、点击取坐标、划定 ROI、多点取色器、ADB 控件树可视化叠加框选，以及界面状态机与 14 种步骤顺序流程编排。
   - **CLI 静默运行模式**：编排好的 `.json` 流程可直接通过命令行定时运行。

---

## 快速开始（Windows）

### 1. 一键安装并启动（推荐）

双击运行项目根目录下的 `scripts\run_windows.bat`（自动创建虚拟环境、使用国内镜像安装依赖并启动界面），或在 PowerShell 中手动安装：

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

### 2. 三步上手（MuMu 12 + 万国觉醒，零截图）

1. **第 1 步（连接模拟器）**：在 MuMu 12 中建议将分辨率设为 **1280×720** 并开启 **ADB 调试**（默认端口 `16384`，支持自动识别正在运行的 MuMu 进程及 `MuMuManager.exe` 端口），点击左侧蓝色 **一键连接 MuMu 模拟器**。
2. **第 2 步（勾选自动任务）**：直接勾选需要运行的任务（采集资源/攻打野蛮人/建筑升级/领取任务与每日宝箱/联盟帮助/新手教程）并设置队数与轮间休息分钟数。
3. **第 3 步（开始全自动挂机）**：点击底部绿色 **▶ 第 3 步：开始全自动挂机** 即可循环执行。如需微调底层规则或顺序流程，可点击右上角 **切换到专业模式**。

### 3. 命令行静默运行

```powershell
# 运行 SLG 全流程演示（教程 -> 升级 -> 采集）
python main.py --cli --device mock_slg_full --workflow workflows/demo_slg_full.scene.json

# 自动连接首个在线 MuMu 模拟器运行状态机方案
python main.py --cli --device auto --workflow workflows/slg_mumu_starter.scene.json
```

### 4. 打包为 Windows 独立 `.exe`

双击运行 `scripts/build_windows.bat`，打包产物将输出到 `dist/AutoPilotStudio/AutoPilotStudio.exe`。

---

## 目录结构

```text
autopilot_studio/
├── main.py                      # GUI 与 CLI 双模式入口
├── requirements.txt             # Python 依赖列表
├── scripts/run_windows.bat      # Windows 一键安装依赖并启动脚本
├── scripts/build_windows.bat    # Windows 一键 PyInstaller 打包脚本
├── assets/templates/            # 模板截图目录
├── workflows/                   # JSON 状态机与顺序流程目录
├── autopilot/
│   ├── models.py                # 通用数据结构 (Rect, MatchResult, ColorPoint, UIElement)
│   ├── rok/                     # 万国觉醒零截图高层任务调度引擎 (RoKTaskBot, RoKConfig)
│   ├── drivers/                 # 设备驱动 (ADBDriver, PCWindowDriver, MockSLGFullDriver)
│   ├── vision/                  # 识别引擎 (matcher, color, ocr, ui_tree, tutorial)
│   ├── scene/                   # 游戏界面状态机引擎 (SceneProfile, SceneEngine)
│   ├── workflow/                # 顺序流程与示范录制引擎 (schema, runner, recorder)
│   └── ui/                      # PySide6 桌面界面 (main_window, simple_panel, screen_canvas)
└── tests/                       # 单元测试与 GUI 渲染冒烟测试
```
