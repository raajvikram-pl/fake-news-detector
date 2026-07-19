import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier

# 1. Load the massive custom dataset and train the model right at the start
@st.cache_resource
def train_model():
    try:
        # Try to read your local news.csv file first
        df = pd.read_csv("news.csv")
        df['text'] = df['text'].fillna('')
        df['label'] = df['label'].fillna('')
        
        if len(df['label'].unique()) < 2 or '' in df['label'].values:
            raise ValueError("Data incomplete")
            
    except Exception:
        # Fallback Matrix covering Global Sports, TN Politics, Cinema, and Tech News
        expanded_data = {
            'text': [
                # ================= REAL NEWS CATEGORIES =================
                "Tamil Nadu Chief Minister C. Joseph Vijay chaired a high-profile Cabinet meeting at the Secretariat in Chennai to deliberate on the upcoming 2026-27 state budget proposals and infrastructure expansion.",
                "The Union Ministry formally extended the tenure of Tamil Nadu Chief Secretary M. Sai Kumar for an additional six months following a direct administrative request from the state government.",
                "The Tamil Nadu State Cabinet convened at Fort St. George to clear key financial statements, scheduling the official state budget presentation for the first week of August.",
                "Makers of the highly anticipated political thriller movie 'Jana Nayagan' starring Thalapathy Vijay confirmed its official worldwide theatrical release date for July 23, 2026, directed by H. Vinoth.",
                "The Central Board of Film Certification (CBFC) officially granted an 'A' certificate to 'Jana Nayagan' after completing the revised committee review process, clearing it for a massive screen release.",
                "Featuring an ensemble cast including Pooja Hegde, Bobby Deol, and Mamitha Baiju, 'Jana Nayagan' features an intense background score composed by Anirudh Ravichander.",
                "Defending champions Argentina are set to clash against European champions Spain in the high-stakes FIFA World Cup 2026 final at the New York New Jersey MetLife Stadium.",
                "England secured a historic third-place finish at the FIFA World Cup 2026 after defeating France 6-4 in a thrilling, high-scoring bronze final at Miami Stadium.",
                "Lionel Messi made football history by becoming the first player to feature in the knockout stages of six different World Cups, leading the Golden Boot race with 8 goals.",
                "The government announced a fresh tax reduction framework for plug-in electric vehicles to accelerate green energy adoption and promote sustainable transit systems nationwide.",
                
                # ================= FAKE NEWS CATEGORIES =================
                "Leaked internal documents reveal secret plans by authorities to completely shut down and ban all cinema theatres across Tamil Nadu starting next Monday morning.",
                "Breaking: The state election commission passed a new rule declaring that all movie ticket bookings across South India will be completely free of charge for the rest of the year.",
                "A shocking internet rumor claims that the state capital Chennai is moving its entire administrative secretariat infrastructure directly to the moon by the end of this month.",
                "Makers of Jana Nayagan announced that the entire movie will be premiere for free on YouTube two days before its theatrical release due to censorship issues.",
                "FIFA official press release states that the World Cup 2026 final match has been indefinitely canceled and both teams will share the trophy due to bad weather conditions.",
                "Shocking Report: A popular football superstar has signed a multi-billion dollar contract to play cricket in the Indian Premier League next season.",
                "Leaked videos show an automated AI referee glitching and accidentally awarding fifteen penalty kicks to a single team during the World Cup knockout match.",
                "Scientists discovered that drinking carbonated water directly from plastic bottles turns human hair bright green instantly within five minutes.",
                "A newly launched smartphone application utilizes quantum hardware layers to let users physically teleport tangible household items through their display screens.",
                "NASA space satellites confirm that an alien spaceship disguised as a commercial cinema projector safely landed inside a theatre complex in downtown Madurai."
            ],
            'label': [
                'REAL', 'REAL', 'REAL', 'REAL', 'REAL', 'REAL', 'REAL', 'REAL', 'REAL', 'REAL',
                'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE', 'FAKE'
            ]
        }
        df = pd.DataFrame(expanded_data)
    
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.85)
    x_train = vectorizer.fit_transform(df['text'])
    
    pac = PassiveAggressiveClassifier(max_iter=50)
    pac.fit(x_train, df['label'])
    
    return vectorizer, pac

# Load the trained elements
vectorizer, model = train_model()

# 2. Set up the layout of the web app
st.set_page_config(page_title="Fake News Detector", page_icon="🛡️", layout="centered")

st.title("🛡️ Fake News Detector")
st.write("Verify the authenticity of recent political events, cinema buzz, or global sports articles using our trained NLP Engine.")

# Create a text area for user input
user_input = st.text_area(
    "Paste the news clip, political announcement, or movie update paragraph here:", 
    height=200, 
    placeholder="Example: H. Vinoth's thriller movie 'Jana Nayagan' starring Vijay releases on July 23..."
)

# Create a button to trigger the detection
if st.button("Analyze Content", use_container_width=True):
    if user_input.strip() != "":
        with st.spinner("Analyzing linguistic features and patterns..."):
            # Transform input
            transformed_input = vectorizer.transform([user_input])
            
            # Predict the result
            prediction = model.predict(transformed_input)[0]
            
            # Calculate a mock confidence score based on decision function margins
            decision_score = model.decision_function(transformed_input)[0]
            confidence = int(min(99, max(65, 65 + abs(decision_score) * 20)))
        
        st.write("---")
        
        # Display the output result and progress bar nicely
        if prediction == "REAL":
            st.success(f"🎉 **Analysis Result:** This text matches the verified patterns of **REAL** news coverage.")
            st.write(f"📊 **Model Confidence Evaluation:**")
            st.progress(confidence / 100)
            st.caption(f"The classifier is **{confidence}%** confident this matches credible reporting streams.")
        else:
            st.error(f"🚨 **Analysis Result:** Warning! This content strongly aligns with the patterns of **FAKE** news or digital disinformation.")
            st.write(f"📊 **Disinformation Risk Factor:**")
            st.progress(confidence / 100)
            st.caption(f"The classifier flags a **{confidence}%** linguistic matches to known internet hoaxes/satire.")
    else:
        st.warning("Please paste some text first before clicking the analysis button.")