# 🛡️ Fake News Detector (NLP Dashboard)

A real-time Natural Language Processing (NLP) web application designed to detect and classify digital disinformation. This project evaluates linguistic patterns in news text using advanced machine learning models, trained on both global updates and specific regional context (such as Tamil Nadu politics, cinema updates like *Jana Nayagan*, and global sports events like the FIFA World Cup).

## 🚀 Features
- **Interactive Web UI:** Built with Streamlit for clean text input and intuitive visualization.
- **Advanced Text Analytics:** Implements TF-IDF vectorization to map textual features into numerical space.
- **High-Performance Classifier:** Utilizes a Passive-Aggressive Classifier tailored for massive, high-velocity text streams.
- **Visual Confidence Gauge:** Displays a real-time statistical risk metric tracking how strongly the model aligns the text with known credible reporting or digital hoaxes.

---

## 🛠️ Tech Stack
- **Language:** Python
- **Frontend Framework:** Streamlit
- **Machine Learning & NLP:** Scikit-learn (`TfidfVectorizer`, `PassiveAggressiveClassifier`)
- **Data Manipulation:** Pandas, NumPy

---
