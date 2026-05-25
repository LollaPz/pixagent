# PixAgent — AI 图像智能代理

> Pixel + Agent，让 AI 看懂你的图片 🐾

基于 **FastAPI + PyTorch** 的智能商品识别系统，支持图像去噪、商品分类、相似检索，并通过 **AI Agent** 实现自然语言交互。

## ✨ 功能

| 功能 | 说明 | 技术 |
|------|------|------|
| 🔊 图像去噪 | 模拟噪声 + 自编码器恢复清晰图像 | ConvDenoiser |
| 🔍 商品分类 | 5 类商品识别 + 置信度分布 | CNN Classifier |
| 📦 相似检索 | 特征向量 + KNN 余弦距离 Top-5 | ConvEncoder + KNN |
| 🤖 AI Agent | 自然语言对话式操作 | 意图路由 + 工具调用 |

## 🖥 界面预览

- 拖拽上传 / 批量操作
- 去噪前后对比 + 一键下载
- 置信度可视化柱状图
- 相似商品排名展示
- AI 助手聊天面板
- 暗色 / 浅色主题切换

## 🛠 技术栈

- **后端框架**: FastAPI + Uvicorn
- **深度学习**: PyTorch (支持 CUDA / MPS / CPU)
- **向量检索**: scikit-learn KNN
- **前端**: 纯 HTML/CSS/JS（零框架依赖）

## 🚀 快速开始

```bash
# 1. 安装依赖
pip install fastapi uvicorn torch torchvision pillow scikit-learn jinja2

# 2. 训练模型（如果还没有预训练权重）
# cd image_denoising && python denoising_train.py
# cd Dimage_classification && python classification_train.py
# cd image_similarity && python similarity_train.py

# 3. 启动服务
python web/web_app.py

# 4. 打开浏览器
# 首页: http://localhost:9000
# API 文档: http://localhost:9000/docs
```

## 📁 项目结构

```
pixagent/
├── web/                        # FastAPI Web 服务
│   ├── web_app.py              # 主程序（含 /chat Agent 接口）
│   └── templates/
│       └── index.html          # 前端单页面
├── image_denoising/            # 图像去噪模块
│   ├── denoising_model.py      # ConvDenoiser 模型
│   ├── denoising_train.py      # 训练脚本
│   ├── denoising_engine.py     # 训练引擎
│   ├── denoising_data.py       # 数据加载（自动加噪）
│   └── denoising_config.py     # 配置
├── Dimage_classification/      # 商品分类模块
│   ├── classification_model.py # CNN 分类器
│   ├── classification_train.py # 训练脚本
│   ├── classification_engine.py
│   ├── classification_data.py
│   └── classification_config.py
├── image_similarity/           # 相似检索模块
│   ├── similarity_model.py     # 自编码器 (Encoder + Decoder)
│   ├── similarity_train.py     # 训练 + 嵌入生成
│   ├── similarity_engine.py
│   ├── similarity_data.py
│   └── similarity_config.py
├── common/                     # 公共模块
│   ├── utils.py                # 随机种子等工具
│   └── fashion-labels.csv      # 分类标签
└── logo/                       # Logo 资源
```

## 🔌 API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/` | 前端首页 |
| GET | `/health` | 健康检查 |
| GET | `/docs` | Swagger API 文档 |
| POST | `/denoising` | 图像去噪 |
| POST | `/classification` | 商品分类（含置信度） |
| POST | `/simimages` | 相似商品检索 |
| POST | `/chat` | AI Agent 对话 |

## 🤖 AI Agent 示例

```
用户: "帮我给这张图片去噪"
Agent → 调用 Denoiser → 返回清晰图片

用户: "这件衣服是什么类型"
Agent → 调用 Classifier → "上身衣服，置信度 92%"

用户: "找一些类似的商品"
Agent → 调用 KNN 检索 → 展示 Top 5

用户: "全面分析一下"
Agent → 一键执行去噪 + 分类 + 相似检索
```

## 🎯 学习路线

本项目是 **FastAPI → Agent → K8s** AI 应用工程路线中的实战项目。

- [x] FastAPI 工程化（Pydantic / Swagger / 异常处理）
- [x] AI Agent 对话接口（意图路由 + 工具调用）
- [ ] K8s 容器化部署（规划中）

## 📄 License

MIT
