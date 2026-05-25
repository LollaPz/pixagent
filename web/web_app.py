"""
PixAgent - 智能商品识别系统
FastAPI 后端服务，支持图像去噪、商品分类、相似商品检索和 AI Agent 对话
"""

from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
import jinja2
import torch
import numpy as np
from io import BytesIO
import base64
import uvicorn
import re
import time
from contextlib import asynccontextmanager

from image_denoising import denoising_config
from image_denoising import denoising_model
from Dimage_classification import classification_config
from Dimage_classification import classification_model
from image_similarity import similarity_config
from image_similarity import similarity_model

from sklearn.neighbors import NearestNeighbors
import torchvision.transforms as T
import torch.nn.functional as F
import os
from PIL import Image


# ============================================================
# Pydantic 响应模型
# ============================================================

class DenoiseResponse(BaseModel):
    """图像去噪接口返回模型"""
    noisy_img: str = Field(..., description="添加噪声后的图像 (Base64)")
    denoised_image: str = Field(..., description="去噪后的清晰图像 (Base64)")


class ClassProb(BaseModel):
    """单个分类类别的概率"""
    name: str = Field(..., description="分类名称")
    probability: float = Field(..., description="置信度 [0, 1]")


class ClassificationResponse(BaseModel):
    """商品分类接口返回模型"""
    result: str = Field(..., description="分类结果文字")
    top_category: str = Field(..., description="最可能的商品类别")
    confidence: float = Field(..., description="置信度 [0, 1]")
    all_probs: list[ClassProb] = Field(default_factory=list, description="所有类别的概率分布")


class SimilarityResponse(BaseModel):
    """相似商品检索接口返回模型"""
    indices_list: list[int] = Field(..., description="最相似的图片索引列表")


class HealthResponse(BaseModel):
    """健康检查返回模型"""
    status: str = Field(default="ok", description="服务状态")
    device: str = Field(..., description="当前使用的计算设备")
    models_loaded: bool = Field(..., description="所有模型是否加载成功")
    uptime: float = Field(..., description="服务运行时间 (秒)")

class ChatRequest(BaseModel):
    """AI Agent 对话请求"""
    message: str = Field(..., description="用户输入的自然语言指令", min_length=1)
    image_base64: Optional[str] = Field(None, description="图片的 Base64 编码（可选）")

class ChatResponse(BaseModel):
    """AI Agent 对话响应"""
    reply: str = Field(..., description="Agent 的自然语言回复")
    action: Optional[str] = Field(None, description="Agent 执行的操作类型")
    result_data: Optional[dict] = Field(None, description="操作结果数据")


# ============================================================
# 应用生命周期
# ============================================================

start_time = time.time()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI 生命周期管理"""
    print("=" * 50)
    print("PixAgent系统启动中...")
    print("=" * 50)
    yield
    print("PixAgent系统关闭")


# 创建 FastAPI 应用实例
app = FastAPI(
    title="PixAgent - 智能商品识别系统",
    description="""
## 功能简介

基于深度学习的智能商品识别系统，提供以下能力：

- **图像去噪**：去除图片噪点，提升画质
- **商品分类**：识别商品类型（上身衣服/鞋/包/下身衣服/手表）
- **相似检索**：基于图像特征的相似商品推荐
- **AI Agent**：自然语言交互，一句话完成图像分析

## 技术栈

FastAPI + PyTorch + 纯前端 HTML/JS
    """,
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS 中间件
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件目录
app.mount("/dataset", StaticFiles(directory="../common/dataset"), name="dataset")
app.mount("/pictures", StaticFiles(directory="../pictures"), name="pictures")

# 模板引擎
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
jinja_env = jinja2.Environment(loader=jinja2.FileSystemLoader(os.path.join(BASE_DIR, "templates")))


# ============================================================
# 模型加载
# ============================================================

models_loaded = False

# 设备检测与设置（优先使用GPU，Mac 用 MPS）
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"计算设备: {device}")

try:
    print("加载去噪模型...")
    denoiser = denoising_model.ConvDenoiser()
    denoiser.load_state_dict(torch.load(
        os.path.join('../image_denoising', denoising_config.DENOISER_MODEL_NAME), map_location=device))
    denoiser.to(device)
    denoiser.eval()
    print("  去噪模型 ✓")

    print("加载分类模型...")
    classifier = classification_model.Classifier()
    classifier.load_state_dict(torch.load(
        os.path.join('../Dimage_classification', classification_config.CLASSIFIER_MODEL_NAME), map_location=device))
    classifier.to(device)
    classifier.eval()
    print("  分类模型 ✓")

    print("加载嵌入模型...")
    encoder = similarity_model.ConvEncoder()
    encoder.load_state_dict(torch.load(
        os.path.join('..', similarity_config.PACKAGE_NAME, similarity_config.ENCODER_MODEL_NAME),
        map_location=device))
    encoder.to(device)
    encoder.eval()
    print("  嵌入模型 ✓")

    print("加载向量数据库...")
    embedding = np.load(os.path.join(
        '..', similarity_config.PACKAGE_NAME, similarity_config.EMBEDDING_NAME))
    print("  向量数据库 ✓")

    models_loaded = True
    print("=" * 50)
    print("所有模型加载完毕，服务就绪！")
    print("=" * 50)
except Exception as e:
    print(f"模型加载失败: {e}")
    print("服务启动但部分功能不可用")


# ============================================================
# 工具函数
# ============================================================

def compute_similar_images(image_tensor, num_images, embedding, device):
    """通过 KNN 余弦距离查找最相似的图像"""
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        image_embedding = encoder(image_tensor).cpu().detach().numpy()
    flattened_embedding = image_embedding.reshape((image_embedding.shape[0], -1))
    knn = NearestNeighbors(n_neighbors=num_images, metric="cosine")
    knn.fit(embedding)
    _, indices = knn.kneighbors(flattened_embedding)
    return indices.tolist()


def pil_to_base64(img: Image.Image, format: str = "PNG") -> str:
    """PIL 图像转 Base64 字符串"""
    buffered = BytesIO()
    img.save(buffered, format=format)
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


async def read_image_as_tensor(upload_file: UploadFile, resize_size: tuple[int, int], device: torch.device) -> tuple[torch.Tensor, str]:
    """
    读取上传文件并转换为张量
    返回: (image_tensor, error_msg)
    """
    try:
        image_bytes = await upload_file.read()
        image = Image.open(BytesIO(image_bytes)).convert("RGB")
        t = T.Compose([T.Resize(resize_size), T.ToTensor()])
        image_tensor = t(image).unsqueeze(0)
        return image_tensor, ""
    except Exception as e:
        return None, f"图片读取失败: {str(e)}"


# ============================================================
# 路由：页面
# ============================================================

@app.get("/", response_class=HTMLResponse, summary="首页", tags=["页面"])
async def index(request: Request):
    """返回PixAgent前端页面"""
    template = jinja_env.get_template("index.html")
    return HTMLResponse(template.render())


@app.get("/logo/{filename}", summary="Logo 资源", tags=["静态资源"])
async def serve_logo(filename: str):
    """提供 Logo 图片文件"""
    file_path = os.path.join("../logo", filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Logo 文件不存在")
    return FileResponse(file_path)


# ============================================================
# 路由：健康检查
# ============================================================

@app.get("/health", response_model=HealthResponse, summary="健康检查", tags=["系统"])
async def health_check():
    """返回服务运行状态和模型加载情况"""
    return HealthResponse(
        status="ok",
        device=str(device),
        models_loaded=models_loaded,
        uptime=round(time.time() - start_time, 1)
    )


# ============================================================
# 路由：图像去噪
# ============================================================

@app.post(
    "/denoising",
    response_model=DenoiseResponse,
    summary="图像去噪",
    description="对上传的图片添加随机噪声后进行去噪处理，返回噪声图和去噪结果",
    tags=["AI 功能"]
)
async def get_denoised_image(
    image: UploadFile = File(..., description="待去噪的图片文件"),
):
    """图像去噪处理"""
    if not models_loaded:
        raise HTTPException(status_code=503, detail="模型尚未加载完毕，请稍后重试")

    # 文件大小校验（10MB）
    content = await image.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="图片大小超过 10MB 限制")

    try:
        image = Image.open(BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="无法解析图片文件，请上传有效的图片")

    # 预处理
    t = T.Compose([T.Resize((68, 68)), T.ToTensor()])
    image_tensor = t(image)

    # 添加噪声
    noisy_img = image_tensor + denoising_config.NOISE_FACTOR * torch.randn(*image_tensor.shape)
    noisy_img = torch.clip(noisy_img, 0., 1.).unsqueeze(0)

    # 推理
    with torch.no_grad():
        noisy_img = noisy_img.to(device)
        denoised_image = denoiser(noisy_img)

    # 后处理
    denoised_image = denoised_image.squeeze(0).cpu().permute(1, 2, 0).numpy() * 255
    noisy_img = noisy_img.squeeze(0).cpu().permute(1, 2, 0).numpy() * 255

    return DenoiseResponse(
        noisy_img=pil_to_base64(Image.fromarray(noisy_img.astype('uint8'))),
        denoised_image=pil_to_base64(Image.fromarray(denoised_image.astype('uint8')))
    )


# ============================================================
# 路由：商品分类（增强版，返回置信度）
# ============================================================

@app.post(
    "/classification",
    response_model=ClassificationResponse,
    summary="商品分类",
    description="识别商品类型，返回最可能的类别和所有类别的置信度分布",
    tags=["AI 功能"]
)
async def classification(
    image: UploadFile = File(..., description="待分类的商品图片"),
):
    """商品分类（增强版：返回置信度分布）"""
    if not models_loaded:
        raise HTTPException(status_code=503, detail="模型尚未加载完毕")

    content = await image.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="图片大小超过 10MB 限制")

    try:
        pil_image = Image.open(BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="无法解析图片文件")

    t = T.Compose([T.Resize((64, 64)), T.ToTensor()])
    image_tensor = t(pil_image).unsqueeze(0)

    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        logits = classifier(image_tensor)

    probs = F.softmax(logits, dim=1).cpu().detach().numpy()[0]
    top_idx = int(np.argmax(probs))
    top_name = classification_config.classification_names[top_idx]

    all_probs = [
        ClassProb(name=classification_config.classification_names[i], probability=round(float(p), 4))
        for i, p in enumerate(probs)
    ]

    return ClassificationResponse(
        result=f"您搜索的商品类型是：{top_name}",
        top_category=top_name,
        confidence=round(float(probs[top_idx]), 4),
        all_probs=all_probs
    )


# ============================================================
# 路由：相似商品检索
# ============================================================

@app.post(
    "/simimages",
    response_model=SimilarityResponse,
    summary="相似商品检索",
    description="基于图像特征向量，在数据库中查找最相似的 5 张商品图片",
    tags=["AI 功能"]
)
async def simimages(
    image: UploadFile = File(..., description="查询图片"),
):
    """相似商品检索"""
    if not models_loaded:
        raise HTTPException(status_code=503, detail="模型尚未加载完毕")

    content = await image.read()
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="图片大小超过 10MB 限制")

    try:
        pil_image = Image.open(BytesIO(content)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="无法解析图片文件")

    t = T.Compose([T.Resize((64, 64)), T.ToTensor()])
    image_tensor = t(pil_image).unsqueeze(0)

    indices = compute_similar_images(image_tensor, num_images=5, embedding=embedding, device=device)

    return SimilarityResponse(indices_list=indices[0])


# ============================================================
# 路由：AI Agent 对话
# ============================================================

# 意图路由关键词
INTENT_PATTERNS = {
    "denoise": ["去噪", "降噪", "清晰", "模糊", "噪点", "干净"],
    "classify": ["分类", "是什么", "什么类型", "哪种", "识别类型", "归类"],
    "search_similar": ["相似", "类似的", "推荐", "找一下", "同款", "差不多的"],
    "full_analysis": ["分析", "全面", "完整", "综合", "帮我看看", "识别一下"],
}

def detect_intent(message: str) -> tuple[str, float]:
    """基于关键词匹配检测用户意图"""
    scores = {}
    for intent, keywords in INTENT_PATTERNS.items():
        score = sum(1 for kw in keywords if kw in message)
        if score > 0:
            scores[intent] = score

    if not scores:
        return "classify", 0.3  # 默认分类

    best = max(scores, key=scores.get)
    return best, min(scores[best] / 3, 1.0)


def generate_agent_reply(action: str, result_data: dict, user_message: str) -> str:
    """生成 Agent 的自然语言回复"""
    replies = {
        "denoise": lambda d: (
            f"好的！我已经帮你完成了图像去噪处理 ✨\n\n"
            f"处理过程中为图片添加了 {denoising_config.NOISE_FACTOR*100:.0f}% 的模拟噪声，"
            f"然后通过卷积自编码器恢复了清晰图像。"
        ),
        "classify": lambda d: (
            f"🔍 分析完毕！这张图片中的商品是 **{d.get('top_category', '未知')}**，"
            f"置信度为 **{d.get('confidence', 0)*100:.1f}%**。\n\n"
            f"其他可能性：\n" +
            "\n".join(
                f"  • {p['name']}: {p['probability']*100:.1f}%"
                for p in d.get('all_probs', [])
                if p['name'] != d.get('top_category')
            )
        ),
        "search_similar": lambda d: (
            f"📦 找到了 **5 张最相似的商品**！正在为你展示……\n\n"
            f"这些结果基于图像特征向量的余弦距离排序，相似度由高到低排列。"
        ),
        "full_analysis": lambda d: (
            f"📊 完整分析报告：\n\n"
            f"**分类结果**: {d.get('classify', {}).get('top_category', 'N/A')} "
            f"(置信度 {d.get('classify', {}).get('confidence', 0)*100:.1f}%)\n\n"
            f"**去噪处理**: 已完成，图片更清晰\n\n"
            f"**相似推荐**: 已找到 5 件相似商品\n\n"
            f"需要更详细的分析吗？可以对去噪结果再做进一步处理哦 🐾"
        ),
    }
    fn = replies.get(action, lambda d: f"收到！已执行 {action} 操作。")
    return fn(result_data)


@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="AI Agent 对话",
    description="用自然语言操作三个 AI 功能。支持：去噪/分类/相似检索/完整分析。可携带图片。",
    tags=["AI Agent"]
)
async def agent_chat(
    request: ChatRequest,
):
    """
    AI Agent 对话接口

    示例:
    - "帮我给这张图去噪"
    - "这件衣服是什么类型"
    - "找类似的商品"
    - "完整分析一下"
    """
    if not models_loaded:
        return ChatResponse(reply="抱歉，AI 模型还在加载中，请稍后再试 😅")

    message = request.message.strip()
    action, confidence = detect_intent(message)

    result_data = {}

    # 解析图片
    if request.image_base64:
        try:
            # 去除可能的 data:image/xxx;base64, 前缀
            b64_data = re.sub(r'^data:image/\w+;base64,', '', request.image_base64)
            image_bytes = base64.b64decode(b64_data)
            pil_image = Image.open(BytesIO(image_bytes)).convert("RGB")
            pil_image_base64 = pil_to_base64(pil_image)
        except Exception:
            return ChatResponse(reply="抱歉，我无法解析这张图片，请重新上传 😅")
    else:
        return ChatResponse(reply="请上传一张图片，我才能帮你分析哦~ 📸")

    # 执行对应操作
    try:
        if action == "denoise":
            t = T.Compose([T.Resize((68, 68)), T.ToTensor()])
            tensor = t(pil_image).unsqueeze(0)
            noisy = tensor + denoising_config.NOISE_FACTOR * torch.randn(*tensor.shape)
            noisy = torch.clip(noisy, 0., 1.)
            with torch.no_grad():
                clean = denoiser(noisy.to(device))
            clean_img = clean.squeeze(0).cpu().permute(1, 2, 0).numpy() * 255
            noisy_img = noisy.squeeze(0).cpu().permute(1, 2, 0).numpy() * 255
            result_data = {
                "noisy_img": pil_to_base64(Image.fromarray(noisy_img.astype('uint8'))),
                "denoised_image": pil_to_base64(Image.fromarray(clean_img.astype('uint8'))),
            }

        elif action == "classify":
            t = T.Compose([T.Resize((64, 64)), T.ToTensor()])
            tensor = t(pil_image).unsqueeze(0)
            with torch.no_grad():
                logits = classifier(tensor.to(device))
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            top_idx = int(np.argmax(probs))
            result_data = {
                "top_category": classification_config.classification_names[top_idx],
                "confidence": round(float(probs[top_idx]), 4),
                "all_probs": [
                    {"name": classification_config.classification_names[i], "probability": round(float(p), 4)}
                    for i, p in enumerate(probs)
                ],
            }

        elif action == "search_similar":
            t = T.Compose([T.Resize((64, 64)), T.ToTensor()])
            tensor = t(pil_image).unsqueeze(0)
            indices = compute_similar_images(tensor, num_images=5, embedding=embedding, device=device)
            result_data = {"indices_list": indices[0]}

        elif action == "full_analysis":
            # 分类
            t_cls = T.Compose([T.Resize((64, 64)), T.ToTensor()])
            tensor_cls = t_cls(pil_image).unsqueeze(0)
            with torch.no_grad():
                logits = classifier(tensor_cls.to(device))
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            top_idx = int(np.argmax(probs))

            # 去噪
            t_den = T.Compose([T.Resize((68, 68)), T.ToTensor()])
            tensor_den = t_den(pil_image).unsqueeze(0)
            noisy = tensor_den + denoising_config.NOISE_FACTOR * torch.randn(*tensor_den.shape)
            noisy = torch.clip(noisy, 0., 1.)
            with torch.no_grad():
                clean = denoiser(noisy.to(device))
            clean_img = clean.squeeze(0).cpu().permute(1, 2, 0).numpy() * 255
            noisy_img = noisy.squeeze(0).cpu().permute(1, 2, 0).numpy() * 255

            # 相似
            indices = compute_similar_images(tensor_cls, num_images=5, embedding=embedding, device=device)

            result_data = {
                "classify": {
                    "top_category": classification_config.classification_names[top_idx],
                    "confidence": round(float(probs[top_idx]), 4),
                },
                "denoise": {
                    "noisy_img": pil_to_base64(Image.fromarray(noisy_img.astype('uint8'))),
                    "denoised_image": pil_to_base64(Image.fromarray(clean_img.astype('uint8'))),
                },
                "similar": {"indices_list": indices[0]},
            }

    except Exception as e:
        return ChatResponse(
            reply=f"处理时出了点问题 😅\n技术细节: {str(e)}",
            action=action
        )

    reply = generate_agent_reply(action, result_data, message)

    return ChatResponse(
        reply=reply,
        action=action,
        result_data=result_data
    )


# ============================================================
# 全局异常处理
# ============================================================

@app.exception_handler(413)
async def too_large_handler(request, exc):
    return JSONResponse(status_code=413, content={"detail": "文件太大，请上传 10MB 以内的图片"})

@app.exception_handler(503)
async def service_unavailable_handler(request, exc):
    return JSONResponse(status_code=503, content={"detail": "服务尚未就绪，请等待模型加载完毕"})


# ============================================================
# 主程序入口
# ============================================================

if __name__ == "__main__":
    uvicorn.run(
        "web_app:app",
        host="0.0.0.0",
        port=9000,
        reload=False,
        log_level="info",
    )
