import streamlit as st
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torchvision.transforms as transforms

# --- 1. ARCHITECTURE ORIGINALE ---
class AlzheimerCNN(nn.Module):
    def __init__(self):
        super(AlzheimerCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 4)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

# --- 2. CHARGEMENT DU MODÈLE ---
@st.cache_resource
def load_pytorch_model():
    model = AlzheimerCNN()
    try:
        model.load_state_dict(torch.load('alzheimer_model.pth', map_location=torch.device('cpu')))
        model.eval()
        return model
    except:
        return None

model = load_pytorch_model()
classes = ['Mild Demented', 'Moderate Demented', 'Non Demented', 'Very Mild Demented']

# --- 3. INTERFACE FULL DARK ---
st.set_page_config(page_title="Neurologie IA", page_icon="🧠", layout="wide")

st.markdown("""
<style>
    /* Fond principal Noir */
    .stApp {
        background-color: #0E1117;
        color: #FFFFFF;
    }
    /* Sidebar Noire */
    [data-testid="stSidebar"] {
        background-color: #000000;
        border-right: 1px solid #2a5298;
    }
    /* Titres en Bleu */
    h1, h2, h3 {
        color: #4A90E2 !important;
    }
    /* Cartes de prédiction */
    .prediction-card {
        background-color: #161B22;
        padding: 25px;
        border-radius: 15px;
        border: 1px solid #2a5298;
    }
    /* Bouton personnalisé */
    .stButton>button {
        background-color: #2a5298;
        color: white;
        border-radius: 8px;
        border: none;
        width: 100%;
    }
    .stButton>button:hover {
        background-color: #4A90E2;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# --- SIDEBAR : DEVELOPER PANEL ---
with st.sidebar:
    st.markdown("## 💻 Developer Panel")
    st.write("**Nom :** Mboupda Joyce")
    st.write("**Contact :** mboupdajoyce@gmail.com")
    st.markdown("---")
    st.markdown("### Informations")
    st.write("Ce système utilise l'IA pour identifier les signes d'atrophie cérébrale sur les images IRM.")
    st.warning("À titre indicatif uniquement.")

# --- CORPS PRINCIPAL ---
st.title("🧠 Analyseur Neurologique Alzheimer")
st.write("Plateforme de détection assistée par Intelligence Artificielle.")

tab1, tab2 = st.tabs(["🔍 Diagnostic", "📖 Ressources Médicales"])

with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        uploaded_file = st.file_uploader("Charger un cliché IRM", type=["jpg", "png", "jpeg"])
        if uploaded_file:
            img = Image.open(uploaded_file).convert('RGB')
            st.image(img, caption="IRM Patient", use_container_width=True)

    with col2:
        if uploaded_file:
            st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
            if st.button("Lancer l'Analyse"):
                # Prétraitement
                transform = transforms.Compose([
                    transforms.Resize((128, 128)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5,), (0.5,))
                ])
                input_tensor = transform(img).unsqueeze(0)
                
                with torch.no_grad():
                    outputs = model(input_tensor)
                    probs = torch.nn.functional.softmax(outputs, dim=1)
                    confidence, predicted = torch.max(probs, 1)
                
                res = classes[predicted.item()]
                score = confidence.item() * 100
                
                # Couleur du texte selon le résultat
                text_color = "#00FF00" if res == "Non Demented" else "#FFCC00"
                
                st.markdown(f"### Résultat : <span style='color:{text_color}'>{res}</span>", unsafe_allow_html=True)
                st.write(f"Confiance de l'IA : **{score:.2f}%**")
                st.progress(score / 100)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("En attente d'un fichier IRM pour l'analyse.")

with tab2:
    st.subheader("Comprendre la Maladie")
    st.write("""
    L'Alzheimer est caractérisé par une réduction du volume du cerveau (atrophie). 
    L'IA examine les textures et les formes pour classer l'image en 4 catégories.
    """)
    
    
    
    st.markdown("---")
    st.write("### Conseils de Prévention")
    st.success("✔ Maintenir une activité sociale régulière.")
    st.success("✔ Favoriser une alimentation riche en antioxydants.")
    st.success("✔ Pratiquer des exercices de mémoire quotidiens.")

st.markdown("<br><p style='text-align: center; color: #555;'>© 2026 Developer: Mboupda Joyce</p>", unsafe_allow_html=True)