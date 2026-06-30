import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os

st.set_page_config(
    page_title="Web端图像标注工具",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ Web端图像标注工具")
st.markdown("上传一张图片，自动进行边缘检测和人脸检测标注")

st.sidebar.header("⚙️ 参数调节")

st.sidebar.subheader("边缘检测参数")
canny_low = st.sidebar.slider("Canny低阈值", 0, 255, 50)
canny_high = st.sidebar.slider("Canny高阈值", 0, 255, 150)

st.sidebar.subheader("人脸检测参数")
scale_factor = st.sidebar.slider("检测精度 (1.0-2.0)", 1.0, 2.0, 1.1, 0.05)
min_neighbors = st.sidebar.slider("最小相邻矩形", 1, 10, 4)

st.sidebar.subheader("选择处理功能")
show_edges = st.sidebar.checkbox("边缘检测", value=True)
show_faces = st.sidebar.checkbox("人脸检测标注", value=True)

uploaded_file = st.file_uploader(
    "📤 请上传一张图片 (jpg, png, jpeg)",
    type=["jpg", "png", "jpeg"]
)

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    result_img = img_rgb.copy()

    if show_edges:
        edges = cv2.Canny(img_gray, canny_low, canny_high)
        edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)
    else:
        edges_colored = None

    if show_faces:
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        faces = face_cascade.detectMultiScale(
            img_gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors
        )

        for (x, y, w, h) in faces:
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.putText(
                result_img,
                f"Face",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )
        face_count = len(faces)
    else:
        face_count = 0

    st.subheader("📊 处理结果")

    col_info1, col_info2, col_info3 = st.columns(3)
    with col_info1:
        st.metric("👤 检测到人脸数", face_count)
    with col_info2:
        st.metric("📐 图片宽度", img.shape[1])
    with col_info3:
        st.metric("📐 图片高度", img.shape[0])

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 原始图片")
        st.image(img_rgb, use_container_width=True)

    with col2:
        st.subheader("🎯 处理后图片")
        st.image(result_img, use_container_width=True)

    if show_edges and edges_colored is not None:
        st.subheader("🔲 边缘检测结果")
        st.image(edges_colored, use_container_width=True)

    if show_faces and face_count > 0:
        st.subheader("📋 人脸检测详情")
        st.success(f"✅ 成功检测到 {face_count} 张人脸")
        with st.expander("点击展开人脸位置信息"):
            for i, (x, y, w, h) in enumerate(faces):
                st.write(f"人脸 {i + 1}: 位置({x}, {y}) 宽度={w} 高度={h}")

    st.subheader("💾 下载结果")
    result_pil = Image.fromarray(result_img)
    result_path = "temp_result.jpg"
    result_pil.save(result_path)

    with open(result_path, "rb") as f:
        st.download_button(
            label="📥 下载标注后的图片",
            data=f,
            file_name="labeled_image.jpg",
            mime="image/jpeg"
        )

    if os.path.exists(result_path):
        os.remove(result_path)

else:
    st.info("👆 请点击左侧的上传按钮，上传一张图片开始体验")

    st.subheader("📖 使用说明")
    st.markdown("""
    1. 点击 **"Browse files"** 上传一张图片
    2. 在左侧 **"参数调节"** 面板调整参数
    3. 勾选/取消勾选 **"边缘检测"** 和 **"人脸检测标注"** 开关
    4. 右侧实时显示处理后的结果
    5. 点击 **"下载标注后的图片"** 保存结果
    """)

    with st.expander("🔧 技术栈"):
        st.markdown("""
        - **框架**：Streamlit
        - **图像处理**：OpenCV
        - **数值计算**：NumPy
        - **部署**：Streamlit Community Cloud
        """)