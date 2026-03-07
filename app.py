import streamlit as st
import joblib
import nltk
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

from nltk.tokenize import RegexpTokenizer
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer

# ── Configuración de la página ────────────────────────────────────────────────
st.set_page_config(
    page_title="Clasificador ODS",
    page_icon="🌍",
    layout="centered"
)

# ── Información de los 17 ODS ─────────────────────────────────────────────────
ODS_INFO = {
    1:  {"nombre": "Fin de la pobreza",                          "emoji": "🏚️",  "color": "#E5243B"},
    2:  {"nombre": "Hambre cero",                                "emoji": "🌾",  "color": "#DDA63A"},
    3:  {"nombre": "Salud y bienestar",                          "emoji": "❤️",  "color": "#4C9F38"},
    4:  {"nombre": "Educación de calidad",                       "emoji": "📚",  "color": "#C5192D"},
    5:  {"nombre": "Igualdad de género",                         "emoji": "⚧️",  "color": "#FF3A21"},
    6:  {"nombre": "Agua limpia y saneamiento",                  "emoji": "💧",  "color": "#26BDE2"},
    7:  {"nombre": "Energía asequible y no contaminante",        "emoji": "⚡",  "color": "#FCC30B"},
    8:  {"nombre": "Trabajo decente y crecimiento económico",    "emoji": "💼",  "color": "#A21942"},
    9:  {"nombre": "Industria, innovación e infraestructura",    "emoji": "🏭",  "color": "#FD6925"},
    10: {"nombre": "Reducción de las desigualdades",             "emoji": "⚖️",  "color": "#DD1367"},
    11: {"nombre": "Ciudades y comunidades sostenibles",         "emoji": "🏙️",  "color": "#FD9D24"},
    12: {"nombre": "Producción y consumo responsables",          "emoji": "♻️",  "color": "#BF8B2E"},
    13: {"nombre": "Acción por el clima",                        "emoji": "🌡️",  "color": "#3F7E44"},
    14: {"nombre": "Vida submarina",                             "emoji": "🐋",  "color": "#0A97D9"},
    15: {"nombre": "Vida de ecosistemas terrestres",             "emoji": "🌿",  "color": "#56C02B"},
    16: {"nombre": "Paz, justicia e instituciones sólidas",      "emoji": "🕊️",  "color": "#00689D"},
}

# ── Preprocesamiento ──────────────────────────────────────────────────────────
# IMPORTANTE: esta función debe existir en el scope global para que joblib
# pueda deserializar el pipeline correctamente (el TfidfVectorizer la referencia
# internamente). Sin embargo, NO es necesario llamarla manualmente: el pipeline
# la ejecuta de forma automática dentro de model.predict_proba().
_tokenizer  = RegexpTokenizer(r'\w+')
_stemmer    = SnowballStemmer('spanish')
_stop_words = set(stopwords.words('spanish'))

def text_preprocess(text: str) -> str:
    tokens = _tokenizer.tokenize(text.lower())
    tokens = [w for w in tokens if w not in _stop_words and not w.isdigit()]
    tokens = [_stemmer.stem(w) for w in tokens]
    return ' '.join(tokens)

# ── Carga del modelo ──────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model = joblib.load('modelo_ods.pkl')
        return model
    except FileNotFoundError:
        return None

model = load_model()

# ── Interfaz ──────────────────────────────────────────────────────────────────
st.title("🌍 Clasificador de Textos por ODS")
st.markdown(
    "Ingresa un texto y el modelo identificará cuál de los **16 Objetivos de "
    "Desarrollo Sostenible** de la ONU está más relacionado con él."
)

if model is None:
    st.error(
        "⚠️ No se encontró el archivo `modelo_ods.pkl`. "
        "Asegúrate de haber ejecutado la celda de guardado en el notebook y de que "
        "el archivo esté en la misma carpeta que `app.py`."
    )
    st.stop()

st.divider()

# ── Área de texto ─────────────────────────────────────────────────────────────
texto_usuario = st.text_area(
    "✍️ Escribe o pega tu texto aquí:",
    height=180,
    placeholder="Ejemplo: El acceso universal a la educación de calidad es fundamental "
                "para reducir la desigualdad y promover el desarrollo sostenible..."
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    clasificar = st.button("🔍 Clasificar texto", use_container_width=True, type="primary")

# ── Predicción ────────────────────────────────────────────────────────────────
if clasificar:
    if not texto_usuario.strip():
        st.warning("Por favor ingresa un texto antes de clasificar.")
    else:
        with st.spinner("Analizando el texto..."):
            probas   = model.predict_proba([texto_usuario])[0]
            clases   = model.classes_
            pred_ods = int(clases[probas.argmax()])
            confianza = probas.max() * 100

            # Top 3 ODS
            top3_idx  = probas.argsort()[::-1][:3]
            top3_ods  = [(int(clases[i]), probas[i]*100) for i in top3_idx]

        st.divider()

        # ── Resultado principal ────────────────────────────────────────────────
        info = ODS_INFO[pred_ods]
        st.markdown(
            f"""
            <div style="
                background-color: {info['color']}22;
                border-left: 6px solid {info['color']};
                border-radius: 8px;
                padding: 20px 24px;
                margin-bottom: 16px;
            ">
                <h2 style="margin:0; color: {info['color']};">
                    {info['emoji']} ODS {pred_ods}: {info['nombre']}
                </h2>
                <p style="margin: 8px 0 0 0; font-size: 1.1em;">
                    Confianza del modelo: <strong>{confianza:.1f}%</strong>
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        # ── Top 3 ─────────────────────────────────────────────────────────────
        st.markdown("#### 📊 Top 3 ODS más probables")
        for rank, (ods_num, prob) in enumerate(top3_ods, 1):
            ods_data = ODS_INFO[ods_num]
            label    = f"{ods_data['emoji']} ODS {ods_num}: {ods_data['nombre']}"
            st.markdown(f"**{rank}.** {label}")
            st.progress(prob / 100, text=f"{prob:.1f}%")

        # ── Gráfico de barras de todas las probabilidades ─────────────────────
        with st.expander("📈 Ver probabilidades para todos los ODS"):
            fig, ax = plt.subplots(figsize=(10, 5))
            ods_nums = [int(c) for c in clases]
            colores  = [ODS_INFO[n]["color"] for n in ods_nums]
            bars     = ax.bar(
                [f"ODS {n}" for n in ods_nums],
                probas * 100,
                color=colores,
                edgecolor='white'
            )
            ax.set_ylabel("Probabilidad (%)")
            ax.set_title("Distribución de probabilidad por ODS")
            ax.set_ylim(0, max(probas * 100) * 1.2)
            plt.xticks(rotation=45, ha='right', fontsize=8)
            # Resaltar la predicción
            bars[probas.argmax()].set_edgecolor('black')
            bars[probas.argmax()].set_linewidth(2.5)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        st.divider()
        st.caption(
            "Modelo: TF-IDF + TruncatedSVD (LSA) + Regresión Logística Multinomial | "
            "Dataset: OSDG Community Dataset 2023"
        )

# ── Footer ───────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    """
    <div style="text-align: center; color: gray; font-size: 0.85em; padding: 10px 0;">
        © Todos los derechos reservados · Universidad de los Andes<br>
        Maestría en Inteligencia Artificial<br>
        <strong>Elaborado por:</strong> Santiago Medellín Restrepo y Carlos Andres López Ayala
    </div>
    """,
    unsafe_allow_html=True
)

# ── Sidebar informativo ───────────────────────────────────────────────────────
with st.sidebar:
    st.header("ℹ️ Sobre esta app")
    st.markdown(
        "Esta aplicación clasifica textos según los **16 ODS** de la Agenda 2030 "
        "de la ONU, usando un modelo de machine learning entrenado sobre el dataset "
        "OSDG Community Dataset (versión 2023).\n\n"
        "**Pipeline del modelo:**\n"
        "- Preprocesamiento NLP (tokenización, stopwords, stemming)\n"
        "- TF-IDF\n"
        "- Reducción de dimensionalidad (TruncatedSVD)\n"
        "- Regresión Logística\n\n"
        "**Precisión general:** ~88%"
    )
    st.divider()
    st.markdown("**Los 16 ODS:**")
    for num, info in ODS_INFO.items():
        st.markdown(f"{info['emoji']} **ODS {num}:** {info['nombre']}")