import streamlit as st
import joblib
import re
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from scipy.sparse import hstack

def clear_text():
    st.session_state.example_text = ""
# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Emotion Classification",
    page_icon="😊",
    layout="centered"
)


# ============================================================
# NLTK RESOURCES
# ============================================================

@st.cache_resource
def load_nltk_resources():

    nltk.download("stopwords", quiet=True)
    nltk.download("wordnet", quiet=True)

    stop_words = set(
        stopwords.words("english")
    )

    lemmatizer = WordNetLemmatizer()

    return stop_words, lemmatizer


stop_words, lemmatizer = load_nltk_resources()


# ============================================================
# LOAD HYBRID MODEL
# ============================================================

@st.cache_resource
def load_model():

    model_package = joblib.load(
        "emotion_hybrid_model.pkl"
    )

    return model_package


model_package = load_model()

word_tfidf = model_package["word_tfidf"]
char_tfidf = model_package["char_tfidf"]
model = model_package["model"]


# ============================================================
# EMOTION LABEL MAPPING
# ============================================================

LABEL_MAPPING = {
    0: "Sadness",
    1: "Joy",
    2: "Love",
    3: "Anger",
    4: "Fear",
    5: "Surprise"
}


# ============================================================
# EMOTION INFORMATION
# ============================================================

EMOTION_INFO = {

    "Anger": {
        "emoji": "😡",
        "description":
            "The text expresses anger, frustration, or irritation."
    },

    "Fear": {
        "emoji": "😨",
        "description":
            "The text expresses fear, worry, or anxiety."
    },

    "Joy": {
        "emoji": "😊",
        "description":
            "The text expresses happiness, excitement, or pleasure."
    },

    "Love": {
        "emoji": "❤️",
        "description":
            "The text expresses affection, care, or love."
    },

    "Sadness": {
        "emoji": "😢",
        "description":
            "The text expresses sadness, disappointment, or grief."
    },

    "Surprise": {
        "emoji": "😲",
        "description":
            "The text expresses surprise or an unexpected reaction."
    }
}


# ============================================================
# TEXT PREPROCESSING
# ============================================================

def clean_text(text):

    text = text.lower()

    text = re.sub(
        r"[^a-zA-Z\s]",
        "",
        text
    )

    words = text.split()

    words = [
        word
        for word in words
        if word not in stop_words
    ]

    words = [
        lemmatizer.lemmatize(word)
        for word in words
    ]

    return " ".join(words)


# ============================================================
# PREDICTION
# ============================================================

def predict_emotion(text):

    processed_text = clean_text(text)

    word_features = word_tfidf.transform(
        [processed_text]
    )

    char_features = char_tfidf.transform(
        [processed_text]
    )

    combined_features = hstack([
        word_features,
        char_features
    ])

    prediction = model.predict(
        combined_features
    )[0]

    # Get SVM decision scores
    decision_scores = model.decision_function(
        combined_features
    )[0]

    emotion = LABEL_MAPPING[
        int(prediction)
    ]

    # Convert scores to relative 0-100 values
    min_score = decision_scores.min()
    max_score = decision_scores.max()

    if max_score != min_score:
        normalized_scores = (
            (decision_scores - min_score)
            / (max_score - min_score)
            * 100
        )
    else:
        normalized_scores = [100] * len(
            decision_scores
        )

    score_dict = {
        LABEL_MAPPING[i]: round(
            float(normalized_scores[i]),
            1
        )
        for i in range(len(normalized_scores))
    }

    return emotion, score_dict

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
<style>

.main-title {
    text-align: center;
    font-size: 42px;
    font-weight: 700;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    font-size: 18px;
    color: #777777;
    margin-bottom: 30px;
}

.result-box {
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    margin-top: 20px;
    background-color: #f5f7ff;
    border: 1px solid #dfe4ff;
    color: #1f2937;
}

.emotion {
    font-size: 32px;
    font-weight: 700;
    margin-top: 10px;
    color: #1f2937;
}

.result-box p {
    color: #4b5563;
    font-size: 16px;
}

.info-card {
    padding: 15px;
    border-radius: 10px;
    background-color: #f8f9fa;
    margin-top: 10px;
}

</style>
""",
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">😊 Emotion Classification</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Analyze the emotion expressed in your text using Machine Learning'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ============================================================
# TEXT INPUT
# ============================================================

st.subheader("Enter your text")
if "example_text" not in st.session_state:
    st.session_state.example_text = ""

# ============================================================
# EXAMPLE SENTENCES
# ============================================================

EXAMPLES = {
    "😊 Joy": "i have been with petronas for years i feel that petronas has performed well and made a huge profit",
    "❤️ Love": "i feel romantic too",
    "😡 Anger": "i am feeling grouchy",
    "😢 Sadness": "i didnt feel humiliated",
    "😨 Fear": "i feel as confused about life as a teenager or as jaded as a year old man",
    "😲 Surprise": "i keep feeling pleasantly surprised at his supportiveness and also his ease in new situations"
}

st.subheader("💡 Try an example")

cols = st.columns(3)

for index, (label, example) in enumerate(EXAMPLES.items()):

    if cols[index % 3].button(
        label,
        use_container_width=True
    ):
        st.session_state.example_text = example

text = st.text_area(
    "Text",
    key="example_text",
    placeholder="Example: I am extremely happy about my new job!",
    height=160,
    label_visibility="collapsed"
)

# ============================================================
# PREDICT BUTTON
# ============================================================

if st.button(
    "🔍 Predict Emotion",
    use_container_width=True
):

    if not text.strip():

        st.warning(
            "Please enter some text first."
        )

    else:

        emotion, score_dict = predict_emotion(text)

        info = EMOTION_INFO.get(
            emotion,
            {
                "emoji": "🙂",
                "description":
                    "Emotion detected from the text."
            }
        )

        st.markdown(
            f"""<div class="result-box">
<div style="font-size:60px;">{info["emoji"]}</div>
<div class="emotion">{emotion}</div>
<p>{info["description"]}</p>
</div>""",
            unsafe_allow_html=True
        )

        st.subheader("📊 Emotion Scores")

        st.caption(
            "Relative SVM decision scores — "
            "these are not probability/confidence percentages."
        )

        for emotion_name, score in sorted(
            score_dict.items(),
            key=lambda x: x[1],
            reverse=True
        ):

            st.write(
                f"**{emotion_name}** — {score:.1f}"
            )

            st.progress(
                int(score)
            )

st.button(
    "🗑️ Clear",
    use_container_width=True,
    on_click=clear_text
)

# ============================================================
# MODEL INFORMATION
# ============================================================

st.divider()

with st.expander("ℹ️ About this model"):

    st.write(
        """
        This application uses a hybrid TF-IDF feature extraction
        approach with word-level and character-level features,
        followed by a Linear SVM classifier.
        """
    )

    st.write(
        "**Emotion categories:** "
        "Sadness, Joy, Love, Anger, Fear, Surprise"
    )

    st.write(
        "**Validation Accuracy:** 90.2%"
    )

    st.write(
        "**Macro F1-score:** 0.87"
    )

    st.write(
        "**Weighted F1-score:** 0.90"
    )

# ============================================================
# MODEL PERFORMANCE
# ============================================================

with st.expander("📊 Model Performance"):

    st.subheader("Validation Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Accuracy",
            "90.2%"
        )

    with col2:
        st.metric(
            "Macro F1",
            "0.87"
        )

    with col3:
        st.metric(
            "Weighted F1",
            "0.90"
        )

    st.write("### Classification Performance")

    performance_data = {
        "Emotion": [
            "Sadness",
            "Joy",
            "Love",
            "Anger",
            "Fear",
            "Surprise"
        ],
        "Precision": [
            0.93,
            0.93,
            0.81,
            0.91,
            0.86,
            0.78
        ],
        "Recall": [
            0.94,
            0.91,
            0.86,
            0.89,
            0.84,
            0.84
        ],
        "F1-Score": [
            0.93,
            0.92,
            0.83,
            0.90,
            0.85,
            0.81
        ]
    }

    st.dataframe(
        performance_data,
        use_container_width=True,
        hide_index=True
    )
    
# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Emotion Classification & Text Analytics System"
)