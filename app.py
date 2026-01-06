import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import cv2

st.set_page_config(page_title="NeuroScan: AI Diagnostic Support", page_icon="🧠")

st.title("🧠 NeuroScan: AI Brain Tumor Triage")
st.markdown("""
**Prototype for Deloitte Interview:** This tool uses a CNN (PyTorch) to analyze MRI scans. 
It demonstrates how AI can assist radiologists by flagging high-risk scans for immediate review.
""")

@st.cache_resource
def load_model():
    my_model = models.efficientnet_b0(weights=None) # No need to download weights, we have our own
    num_input_features = my_model.classifier[1].in_features 
    my_model.classifier = nn.Sequential(
        nn.Dropout(p=0.3), # EfficientNet standard dropout
        nn.Linear(num_input_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.5), # Extra safety against overfitting
        nn.Linear(256, 4)
        )

    my_model.load_state_dict(torch.load('best_brain_tumor_EfficientNet.pth', map_location=torch.device('cpu')))
    my_model = my_model.to('cpu')
    my_model.eval()
    return my_model
try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")

class ImagePreprocessor:
    @staticmethod
    def crop_brain_contour(image_array):
        # Convert to grayscale and blur slightly to remove noise
        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Threshold the image, then perform a series of erosions + dilations
        # to remove any small regions of noise
        thresh = cv2.threshold(gray, 45, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.erode(thresh, None, iterations=2)
        thresh = cv2.dilate(thresh, None, iterations=2)

        # Find contours in thresholded image, then grab the largest one
        cnts, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not cnts:
            return image_array # Return original if no contour found

        c = max(cnts, key=cv2.contourArea)

        # Find the extreme points (top, bottom, left, right)
        extLeft = tuple(c[c[:, :, 0].argmin()][0])
        extRight = tuple(c[c[:, :, 0].argmax()][0])
        extTop = tuple(c[c[:, :, 1].argmin()][0])
        extBot = tuple(c[c[:, :, 1].argmax()][0])

        # Crop the image
        new_image = image_array[extTop[1]:extBot[1], extLeft[0]:extRight[0]]
        return new_image

    @staticmethod
    def apply_clahe(image_array):
        lab = cv2.cvtColor(image_array, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        final = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        return final

def process_image(image):
    image_np = ImagePreprocessor.crop_brain_contour(image)
    image_np = ImagePreprocessor.apply_clahe(image)
    image_pil = Image.fromarray(image_np)
    data_transforms_val = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
    ])
    image_tensor = data_transforms_val(image_pil).unsqueeze(0)
    return image_tensor

uploaded_file = st.file_uploader("Upload an MRI Scan (JPG/PNG)", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the image
    image_pil = Image.open(uploaded_file).convert('RGB')
    image_np = np.array(image_pil)
    image = ImagePreprocessor.crop_brain_contour(image_np)
    
    st.image(image_pil, caption='Uploaded MRI Scan', use_column_width=True)
    
    # Prediction Button
    if st.button('Analyze Scan'):
        with st.spinner('Analyzing patterns...'):
            # Make Prediction
            img_tensor = process_image(image_np)
            with torch.no_grad():
                outputs = model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted_class = torch.max(probabilities, 1)
            
            # 5. DISPLAY RESULTS (Business Context)
            labels = ['Glioma Tumor', 'Meningioma Tumor', 'No Tumor', 'Pituitary Tumor']
            result = labels[predicted_class.item()]
            score = confidence.item() * 100
            
            st.divider()
            if result == 'No Tumor':
                st.error(f"**Result:** {result}")
                st.write(f"**Confidence:** {score:.2f}%")
                st.warning("⚠️ **Recommendation:** Flag for immediate radiologist review.")
            else:
                st.success(f"**Result:** {result}")
                st.write(f"**Confidence:** {score:.2f}%")
                st.info("✅ **Recommendation:** Standard review queue.")