# Pixel Character Generator (Video Frame + Pixel Art)

一个基于 `tkinter` 的桌面工具：  
可导入图片，或从视频中按间隔抽帧，再一键做抠图、像素化、减色，并导出 PNG / Sprite Sheet。

## 功能

- 导入图片到待处理队列
- 导入视频并按帧间隔抽帧后批量加入队列
- 抠图方式可选：
  - `GrabCut（照片）`
  - `纯色背景`
  - `不抠图`
- 批量像素化（目标高度可调）
- K-Means 颜色量化（颜色数可调）
- 结果页预览动画（播放、逐帧切换、速度调节）
- 结果图支持橡皮擦微调 + 撤销
- 导出单帧 / 批量帧 / 放大图 / Sprite Sheet

## 环境要求

- Python 3.9+（建议 3.10 或 3.11）
- Windows / macOS / Linux（需支持 `tkinter`）

## 安装

```bash
pip install -r requirements.txt
```

## 运行

```bash
python app_video.py
```

## 项目文件

```text
dabao/
├── app_video.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 依赖说明

- `numpy`：数组与像素数据处理
- `opencv-python`：视频读取、抠图、图像变换、K-Means
- `Pillow`：图像与 `tkinter` 显示桥接、导出 PNG

## 常见问题

- 如果报 `No module named tkinter`：
  - Linux 需安装系统包（例如 `python3-tk`）
  - Windows 官方 Python 通常自带
- 若视频读取失败，先确认视频格式受本机 OpenCV 编码器支持

## 许可证

当前仓库未附带 License 文件。  
如果你准备公开开源，建议补充 `LICENSE`（如 MIT）。
