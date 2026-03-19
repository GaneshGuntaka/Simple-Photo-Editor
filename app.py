import streamlit as st
import cv2
import numpy as np
from PIL import Image
import io

st.set_page_config(page_title="Photo Editor", layout="wide")

st.title("📸 Photo Editor using OpenCV & Streamlit")

# ---------------- FUNCTIONS ---------------- #

def portrait_blur_ai(img):

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    blurred = cv2.GaussianBlur(img, (51,51), 0)

    mask = np.zeros(img.shape[:2], dtype="uint8")

    for (x,y,w,h) in faces:
        cv2.rectangle(mask,(x,y),(x+w,y+h),255,-1)

    foreground = cv2.bitwise_and(img,img,mask=mask)
    background = cv2.bitwise_and(blurred,blurred,mask=cv2.bitwise_not(mask))

    result = cv2.add(foreground,background)

    return result


def instagram_filter(img, filter_name):

    img = img.copy()

    # convert grayscale to BGR if needed
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if filter_name == "Cool":
        img[:,:,0] = cv2.add(img[:,:,0],30)

    elif filter_name == "Warm":
        img[:,:,2] = cv2.add(img[:,:,2],30)

    elif filter_name == "Vintage":

        kernel = np.array([
            [0.272,0.534,0.131],
            [0.349,0.686,0.168],
            [0.393,0.769,0.189]
        ])

        img = cv2.transform(img,kernel)
        img = np.clip(img,0,255).astype(np.uint8)

    return img


def cartoon_effect(img):

    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray,5)

    edges = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        9,
        9
    )

    color = cv2.bilateralFilter(img,9,250,250)

    cartoon = cv2.bitwise_and(color,color,mask=edges)

    return cartoon


# ---------------- IMAGE UPLOAD ---------------- #

uploaded_file = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])

if uploaded_file is not None:

    image = Image.open(uploaded_file)
    original = np.array(image)
    img = original.copy()

    # ---------------- SIDEBAR ---------------- #

    st.sidebar.header("Resize")

    width = st.sidebar.slider("Width",100,1200,img.shape[1])
    height = st.sidebar.slider("Height",100,1200,img.shape[0])

    img = cv2.resize(img,(width,height))

    st.sidebar.header("Adjustments")

    brightness = st.sidebar.slider("Brightness",-100,100,0)
    contrast = st.sidebar.slider("Contrast",0.5,3.0,1.0)

    img = cv2.convertScaleAbs(img, alpha=contrast, beta=brightness)

    # ---------------- FILTERS ---------------- #

    st.sidebar.header("Filters")

    filter_option = st.sidebar.selectbox(
        "Select Filter",
        [
            "None",
            "Grayscale",
            "Blur",
            "Warm Filter",
            "Sharpen",
            "Portrait Blur",
            "AI Portrait Blur"
        ]
    )

    if filter_option == "Grayscale":

        if len(img.shape) == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    elif filter_option == "Blur":

        img = cv2.GaussianBlur(img,(15,15),0)

    elif filter_option == "Warm Filter":

        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        warm = np.array([0,10,30],dtype=np.uint8)
        img = cv2.add(img,warm)

    elif filter_option == "Sharpen":

        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        kernel = np.array([[0,-1,0],
                           [-1,5,-1],
                           [0,-1,0]])

        img = cv2.filter2D(img,-1,kernel)

    elif filter_option == "Portrait Blur":

        blurred = cv2.GaussianBlur(img,(51,51),0)

        mask = np.zeros(img.shape[:2],dtype="uint8")

        h,w = mask.shape

        cv2.circle(mask,(w//2,h//2),min(h,w)//3,255,-1)

        foreground = cv2.bitwise_and(img,img,mask=mask)
        background = cv2.bitwise_and(blurred,blurred,mask=cv2.bitwise_not(mask))

        img = cv2.add(foreground,background)

    elif filter_option == "AI Portrait Blur":

        img = portrait_blur_ai(img)

    # ---------------- INSTAGRAM FILTERS ---------------- #

    st.sidebar.header("Instagram Filters")

    insta = st.sidebar.selectbox(
        "Choose Style",
        ["None","Cool","Warm","Vintage"]
    )

    if insta != "None":
        img = instagram_filter(img, insta)

    # ---------------- EXTRA FEATURES ---------------- #

    st.sidebar.header("Extra Effects")

    extra = st.sidebar.selectbox(
        "Extra Effects",
        [
            "None",
            "Edge Detection",
            "Sketch Effect",
            "Cartoon Effect",
            "Rotate 90°"
        ]
    )

    if extra == "Edge Detection":

        img = cv2.Canny(img,100,200)

    elif extra == "Sketch Effect":

        if len(img.shape) == 3:
            gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        invert = cv2.bitwise_not(gray)
        blur = cv2.GaussianBlur(invert,(21,21),0)
        invert_blur = cv2.bitwise_not(blur)

        img = cv2.divide(gray,invert_blur,scale=256.0)

    elif extra == "Cartoon Effect":

        img = cartoon_effect(img)

    elif extra == "Rotate 90°":

        img = cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE)

    # ---------------- DISPLAY ---------------- #

    st.subheader("Before vs After")

    col1, col2 = st.columns(2)

    with col1:
        st.image(original, caption="Original", use_column_width=True)

    with col2:
        st.image(img, caption="Edited", use_column_width=True)

    # ---------------- DOWNLOAD ---------------- #

    st.subheader("Download Image")

    result = Image.fromarray(img)

    buf = io.BytesIO()
    result.save(buf, format="PNG")

    st.download_button(
        label="⬇ Download Edited Image",
        data=buf.getvalue(),
        file_name="edited_image.png",
        mime="image/png"
    )