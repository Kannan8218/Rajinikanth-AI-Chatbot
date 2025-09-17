import streamlit as st
import json
import pickle
import random
import io
import time
from datetime import datetime
import base64
import os
import warnings
import numpy as np
import nltk
from nltk.stem import WordNetLemmatizer
from nltk.tokenize.toktok import ToktokTokenizer
from keras.models import load_model
import google.generativeai as genai
from scipy.sparse import hstack
import tensorflow as tf
import textwrap
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.units import mm
from mail import Mail   

class RajiniChatApp(Mail): 
    def __init__(self): # __INIT__
        super().__init__()
        self.base_path = ""  
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
        warnings.filterwarnings("ignore")
        tf.get_logger().setLevel('ERROR')
        self.for_ai_prompt = ("Act as Superstar Rajinikanth. Reply only in Thanglish (Tamil+English mix). \n"
            "Consider the previous chat history and the latest user input. \n"
            "Give only one very short and simple human-like reply in Rajinikanth’s unique tone in respest, humble and lovely manner. \n"
            "Avoid long sentences, emojis, jokes, or stories — reply like a straight and direct conversation in Rajini style.")
        self.for_rewrite_prompt = ("Rewrite the given user's prompt for the Rajinikanth AI Chatbot in a very simple and direct question form.\n"
            "Avoid long sentences, emojis, jokes, or stories. Make it sound like a clear human conversation.")
        self.for_user_prompt = ("Based on the user input and the model’s predicted responses, \n"
            "select only the single best-matching response from model response. \n"
            "just do a very slight change based on user input and previous chat history.\n"
            "must Do not add, modify, or generate any extra text and avoid emojis.")
        self.ensure_defaults()
    
    def ensure_defaults(self): # Session defaults 
        ss = st.session_state
        ss.setdefault("initialized", False)
        ss.setdefault("about", "ℹ️ About information file is not available.")
        ss.setdefault("bg_color", "#000000")
        ss.setdefault("font_color", "#FFFFFF")
        ss.setdefault("font_family", "Arial")
        ss.setdefault("font_size", 16)
        ss.setdefault("show_timestamps", False)
        ss.setdefault("chat_history", [])
        ss.setdefault("initial_reply_given", False)
        ss.setdefault("show_dialog", True)
        ss.setdefault("bub_user_start", "#FF416C")
        ss.setdefault("bub_user_end", "#FF4B2B")
        ss.setdefault("bub_assist_start", "#43cea2")
        ss.setdefault("bub_assist_end", "#185a9d")
    
    def initialize(self): # One-time initialization (files, image, Gif, models, API)
        ss = st.session_state
        placeholder = st.empty()  
        if ss.initialized: # Set One-time initialization 
            return

        def image_to_base64(path): # image to code
            try:
                with open(path, "rb") as f:
                    ext = 'gif' if path.lower().endswith('.gif') else 'png' if path.lower().endswith('.png') else 'jpg'
                    return f"data:image/{ext};base64," + base64.b64encode(f.read()).decode()
            except Exception as e:
                st.error(f"Error path: initialize() -> image_to_base64()\nERROR: {e}")
        
        with st.spinner("Wait for it... Initializing Rajini Bot..."):
            try: # Avatars & GIFs
                placeholder.write("Loding Image, GIF.........") 
                ss.default_avatar = image_to_base64(self.base_path + "image/Rajini_avatar.jpg")
                ss.rajini_avatar = image_to_base64(self.base_path + "image/rajini.png")
                ss.common_avatar = image_to_base64(self.base_path + "image/common_gen.png")
                ss.male_avatar1 = image_to_base64(self.base_path + "image/male1.png")
                ss.male_avatar2 = image_to_base64(self.base_path + "image/male2.jpg")
                ss.male_avatar3 = image_to_base64(self.base_path + "image/male3.jpg")
                ss.female_avatar1 = image_to_base64(self.base_path + "image/female1.png")
                ss.female_avatar2 = image_to_base64(self.base_path + "image/female2.jpg")
                ss.female_avatar3 = image_to_base64(self.base_path + "image/female3.jpg")

                ss.Billa_dialog1 = image_to_base64(self.base_path + "image/Billa_dialog1.jpg") # Image
                ss.Dharma_Durai_dialog1 = image_to_base64(self.base_path + "image/Dharma_Durai_dialog1.jpg")
                ss.Kochadaiyan_dialog1 = image_to_base64(self.base_path + "image/Kochadaiyan_dialog1.jpg")
                ss.Ranga_dialog1 = image_to_base64(self.base_path + "image/Ranga_dialog1.jpg")

                ss.a16_Vayadhinile_dialog1 = image_to_base64(self.base_path + "gif/16 _Vayadhinile_dialog1.gif") # GIFs
                ss.Annamali_dialog1 = image_to_base64(self.base_path + "gif/Annamali_dialog1.gif")
                ss.Annamali_dialog2 = image_to_base64(self.base_path + "gif/Annamali_dialog2.gif")
                ss.Annamali_dialog3 = image_to_base64(self.base_path + "gif/Annamali_dialog3.gif")
                ss.Arunachalam_dialog1 = image_to_base64(self.base_path + "gif/Arunachalam_dialog1.gif")
                ss.Baasha_dialog1 = image_to_base64(self.base_path + "gif/baasha_dialog1.gif")
                ss.Baasha_dialog2 = image_to_base64(self.base_path + "gif/baasha_dialog2.gif")
                ss.Baasha_dialog3 = image_to_base64(self.base_path + "gif/baasha_dialog3.gif")
                ss.Baba_dialog1 = image_to_base64(self.base_path + "gif/baba_dialog1.gif")
                ss.Enthiran_dialog1 = image_to_base64(self.base_path + "gif/Enthiran_dialog1.gif")
                ss.jailer_dialog1 = image_to_base64(self.base_path + "gif/jailor_dialog1.gif")
                ss.jailer_dialog2 = image_to_base64(self.base_path + "gif/jailor_dialog2.gif")
                ss.Kabali_dialog1 = image_to_base64(self.base_path + "gif/kabali_dialog1.gif")
                ss.Kabali_dialog2 = image_to_base64(self.base_path + "gif/kabali_dialog2.gif")
                ss.Moondru_Mugam_dialog1 = image_to_base64(self.base_path + "gif/Moondru_Mugam_dialog1.gif")
                ss.Mullum_Malarum_dialog1 = image_to_base64(self.base_path + "gif/Mullum_Malarum_dialog1.gif")
                ss.Mullum_Malarum_dialog2 = image_to_base64(self.base_path + "gif/Mullum_Malarum_dialog2.gif")
                ss.Murattu_Kaalai_dialog1 = image_to_base64(self.base_path + "gif/Murattu_Kaalai_dialog1.gif")
                ss.Muthu_dialog1 = image_to_base64(self.base_path + "gif/muthu_dialog1.gif")
                ss.Muthu_dialog2 = image_to_base64(self.base_path + "gif/muthu_dialog2.gif")
                ss.Muthu_dialog3 = image_to_base64(self.base_path + "gif/muthu_dialog3.gif")
                ss.Padayappa_dialog1 = image_to_base64(self.base_path + "gif/padayapa_dialog1.gif")
                ss.Padayappa_dialog2 = image_to_base64(self.base_path + "gif/padayapa_dialog2.gif")
                ss.Petta_dialog1 = image_to_base64(self.base_path + "gif/petta_dialog1.gif")
                ss.Sivaji_dialog1 = image_to_base64(self.base_path + "gif/Sivaji_dialog1.gif")
                ss.Sivaji_dialog2 = image_to_base64(self.base_path + "gif/Sivaji_dialog2.gif")
                ss.Thalapathi_dialog1 = image_to_base64(self.base_path + "gif/Thalapathi_dialog1.gif")
                time.sleep(1)
                placeholder.empty()
            except Exception as e:
                st.error(f"Error path: initialize() -> st.spinner -> load GIF and Image\nERROR: {e}")
            
            try: # Gemini API
                placeholder.write("API setup.........")
                api_key = api_key = st.secrets.get("GEMINI_API_KEY") or os.getenv("GEMINI_API_KEY") 
                genai.configure(api_key=api_key)
                gemini_model = genai.GenerativeModel("gemini-2.0-flash")
                ss.gemini_model = genai.GenerativeModel("gemini-2.0-flash")
                time.sleep(1)
                placeholder.empty()
            except Exception as e:
                st.error(f"Error path: initialize() -> st.spinner -> load Gemini API\nERROR: {e}")
            
            try: # NLTK
                placeholder.write("Download & Setup NLTK.........")
                nltk.download('punkt', quiet=True)
                nltk.download('wordnet', quiet=True)
                ss.lemmatizer = WordNetLemmatizer()
                ss.tokenizer = ToktokTokenizer()
                time.sleep(1)
                placeholder.empty()
            except Exception as e:
                st.error(f"Error path: initialize() -> st.spinner -> NLTK Setup\nERROR: {e}")
            
            try:# Local NLP model + assets
                placeholder.write("Loading Dataset, MODEL files.........")
                try: # load rajini_data_merged_with_punch.json
                    with open(self.base_path + "rajini_data.json", encoding="utf-8") as f:
                        ss.intents = json.load(f)
                except Exception as e:
                    st.error(f"Error path: initialize() -> st.spinner -> load NLP model -> dataset JSON file\nERROR: {e}")
                try: # About file
                    with open("about.txt", "r", encoding="utf-8") as f:
                        ss.about = f.read()
                except FileNotFoundError:
                    ss.about = "About.txt file is not available."
                    st.error("Error path: initialize() -> st.spinner -> about txt file\nERROR: {e}")
                try: # pickle file
                    ss.nlp_model = load_model(self.base_path + "rajini_chatbot_model.h5", compile=False)
                    ss.word_vectorizer = pickle.load(open(self.base_path + "vectorizer_word.pkl", "rb"))
                    ss.char_vectorizer = pickle.load(open(self.base_path + "vectorizer_char.pkl", "rb"))
                    ss.label_encoder = pickle.load(open(self.base_path + "label_encoder.pkl", "rb"))
                except Exception as e:
                    st.error(f"Error path: initialize() -> st.spinner -> load NLP model -> pickle file\nERROR: {e}")
                time.sleep(1)
                placeholder.empty()
            except Exception as e:
                st.error(f"Error path: initialize() -> st.spinner -> load NLP model + assets\nERROR: {e}")
            
            ss.initialized = True

    def style(self): # CSS Style
        ss = st.session_state
        try: # CSS file
            with open("style.css") as f: # Load CSS file
                css = f"<style>{f.read()}</style>"
                st.markdown(css, unsafe_allow_html=True)
        except Exception as e:
                st.error(f"Error path: style() read 'style.css' file\nERROR: {e}")
        # Dynamic overrides using CSS variables
        st.markdown(f"""<style>:root {{ --bg-color: {ss.bg_color};--font-color: {ss.font_color};--font-family: {ss.font_family}, Arial;
        --font-size: {ss.font_size};--bub-user-start: {ss.bub_user_start};--bub-user-end: {ss.bub_user_end};--bub-assist-start: {ss.bub_assist_start};
        --bub-assist-end: {ss.bub_assist_end};--font-title-size: {int(ss.font_size * 2.2)};--font-subtitle-size: {int(ss.font_size * 1.25)};
        --font-caption-size: {int(ss.font_size * 0.70)};--font-label-size: {int(ss.font_size * 0.80)};--font-btn-hover-size: {int(ss.font_size * 0.85)};
        --timestamp: {max(10, int(ss.font_size * 0.7))};--chatinput: {ss.font_size - 2};}}</style>""", unsafe_allow_html=True)
        st.markdown("<div class='title-style'>Welcome to Chat with Rajinikanth</div>", unsafe_allow_html=True)

    def chat_to_pdf_bytes(self, messages, title="Chat Export"): # Download Chat History 
        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=A4)
        width, height = A4

        left = 18 * mm
        top = height - 20 * mm
        bottom = 18 * mm
        line_height = 6.0 * mm
        y = top

        c.setFont("Helvetica-Bold", 14)
        c.drawString(left, y, title)
        y -= line_height * 1.2

        c.setFont("Helvetica", 9)
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        c.drawString(left, y, f"Exported at: {ts}")
        y -= line_height * 1.5

        c.setFont("Helvetica", 11)
        wrap_width_chars = 100
        for msg in messages:
            role = msg.get("role", "message").capitalize()
            content = str(msg.get("content") or msg.get("message", ""))
            header = f"{role}:"

            if y < bottom + (line_height * 5):
                c.showPage()
                c.setFont("Helvetica", 11)
                y = top

            c.setFont("Helvetica-Bold", 11)
            c.drawString(left, y, header)
            y -= line_height * 0.9

            c.setFont("Helvetica", 11)
            for line in textwrap.wrap(content, width=wrap_width_chars):
                if y < bottom + (line_height * 2):
                    c.showPage()
                    c.setFont("Helvetica", 11)
                    y = top
                c.drawString(left, y, line)
                y -= line_height
            y -= line_height * 0.6

        c.save()
        buffer.seek(0)
        return buffer.getvalue()

    def animated_reply(self, text, avatar, role, delay=0.01, ts=None): # Animation Reply
        try:
            ss = st.session_state
            result = ""
            placeholder = st.empty()
            role_class = "user" if role == "user" else "assistant"
            container_class = "chat-container user" if role == "user" else "chat-container"
            ts_html = f"<div class='timestamp'>{ts}</div>" if (ts and ss.get('show_timestamps')) else ""
            for char in text:
                result += char
                placeholder.markdown(f"""<div class='{container_class}'><img src='{avatar}' class='avatar' />
                    <div class='chat-bubble {role_class}'>{result}{ts_html}</div></div>""", unsafe_allow_html=True)
                time.sleep(delay)
            return result
        except Exception as e:
                st.error(f"Error path: animated_reply()\nERROR: {e}")

    def predict_class(self, sentence, threshold=0.3): # predict Tag
        try:
            ss = st.session_state
            tokens = ss.tokenizer.tokenize(sentence.lower())
            tokens = [ss.lemmatizer.lemmatize(w) for w in tokens if w.isalpha()]
            processed = " ".join(tokens)
            vec_word = ss.word_vectorizer.transform([processed])
            vec_char = ss.char_vectorizer.transform([processed])
            vec_combined = hstack([vec_word, vec_char]).toarray()
            prediction = ss.nlp_model.predict(vec_combined)[0]
            if np.max(prediction) < threshold:
                return None
            return ss.label_encoder.inverse_transform([np.argmax(prediction)])[0]
        except Exception as e:
                st.error(f"Error path: predict_class()\nERROR: {e}")
        
    def get_local_response(self, predicted_tag): # Predict Local Response
        try:
            ss = st.session_state
            if predicted_tag:
                for intent in ss.intents['intents']:
                    if intent['tag'] == predicted_tag:
                        return intent['responses']
            return None
        except Exception as e:
                st.error(f"Error path: get_local_response()\nERROR: {e}")

    def avatar_for_tag(self, tag: str): # Choose Avatar by Tag
        ss = st.session_state
        if not tag:
            return ss.default_avatar
        try:
            mapping = [("punch_16_vayathinile_1",  "a16_Vayadhinile_dialog1"),("punch_annamalai_2", "Annamali_dialog1"),("punch_annamalai_3", "Annamali_dialog2"),
                ("punch_annamalai_4", "Annamali_dialog3"),("punch_arunachalam_5", "Arunachalam_dialog1"),("punch_baasha_6", "Baasha_dialog1"),
                ("punch_baasha_7", "Baasha_dialog2"),("punch_baasha_8", "Baasha_dialog3"),("punch_baba_9", "Baba_dialog1"),
                ("punch_enthiran_10", "Enthiran_dialog1"),("punch_jailer_11", "jailer_dialog1"),("punch_jailer_12", "jailer_dialog1"),
                ("punch_kabali_13", "Kabali_dialog1"),("punch_kabali_14", "Kabali_dialog1"),("punch_moondru_mugam_15", "Moondru_Mugam_dialog1"),
                ("punch_mullum_malarum_16", "Mullum_Malarum_dialog1"),("punch_mullum_malarum_17", "Mullum_Malarum_dialog2"),("punch_muthu_18", "Muthu_dialog1"),
                ("punch_muthu_19", "Muthu_dialog2"),("punch_muthu_20", "Muthu_dialog3"),("punch_murattu_kaalai_21", "Murattu_Kaalai_dialog1"),
                ("punch_padayappa_22", "Padayappa_dialog1"),("punch_padayappa_23", "Padayappa_dialog2"),("punch_petta_24", "Petta_dialog1"),
                ("punch_sivaji_25", "Sivaji_dialog1"),("punch_sivaji_26", "Sivaji_dialog2"),("punch_thalapathi_27", "Thalapathi_dialog1"),
                ("punch_billa_28", "Billa_dialog1"),("punch_dharma_durai_29", "Dharma_Durai_dialog1"),("punch_kochadaiiyaan_30", "Kochadaiyan_dialog1"),
                ("punch_ranga_coolie_31", "Ranga_dialog1"),]
            for prefix, key in mapping:
                if tag.startswith(prefix) and key in ss:
                    return ss.get(key, ss.rajini_avatar)
            return ss.rajini_avatar
        except Exception as e:
                st.error(f"Error path: avatar_for_tag()\nERROR: {e}")

    def sidebar(self): # Sidebar, Dialog box
        ss = st.session_state
        with st.sidebar:
            st.markdown("<div class='btn-container'>", unsafe_allow_html=True)
            st.markdown("<div class='subtitle-style'>Rajini chatbot</div>", unsafe_allow_html=True)
            try: # New Chat
                if st.button("New Chat", icon=":material/add:", key="new_chat_btn"):
                    ss.chat_history = []
                    ss.initial_reply_given = False
                    ss.show_dialog = True
                    st.rerun()
            except Exception as e:
                st.error(f"Error path: sidebar() -> New Chat Button\nERROR: {e}")

            try: # Clear Chat
                if st.button("Clear Chat", icon=":material/delete_forever:", key="clear_chat_btn"):
                    ss.chat_history = []
                    st.rerun()
            except Exception as e:
                st.error(f"Error path: sidebar() -> Clear Chat Button\nERROR: {e}")

            try: # Chat History Download
                pdf_bytes = self.chat_to_pdf_bytes(ss.chat_history, title="Chat History")
                st.download_button(label="Download Chat PDF",icon=":material/download:",data=pdf_bytes,file_name=f"chat_export_{int(time.time())}.pdf",
                    mime="application/pdf",key="download_btn",)
            except Exception as e:
                st.error(f"Error path: sidebar() -> Download Chat Button\nERROR: {e}")

            st.divider()
            st.markdown("<div class='subtitle-style'>About Chatbot</div>", unsafe_allow_html=True)
            
            try: # About 
                if st.button("About", icon=":material/help:", key="about_btn"):
                    ss.show_about = True
            except Exception as e:
                st.error(f"Error path: sidebar() -> About Button\nERROR: {e}")

            st.divider()
            st.markdown("<div class='subtitle-style'>Chatbot Feedback</div>", unsafe_allow_html=True)
            st.markdown("<div class='caption-style'>Give me your valuable feedback</div>", unsafe_allow_html=True)

            try: # Feedback 
                if st.button("Give Feedback", icon=":material/feedback:", key="feedback_btn"):
                    ss.show_feedback = True
            except Exception as e:
                st.error(f"Error path: sidebar() -> Feedback Button\nERROR: {e}")
            @st.dialog("💬 Feedback Form") 
            def feedback_popup():# Feedback dialog box
                feedback_text = st.text_area("Your Feedback")
                col1, col2 = st.columns(2) # Submit & Close
                with col1: # Submit 
                    try:
                        if st.button("Submit", icon=":material/done:", key="feedback_sub_btn"):
                            if feedback_text.strip():
                                st.toast("🙏 Thanks for your feedback!")
                                ss.show_feedback = False
                                self.send_gmail(ss.name,ss.gender,feedback_text)
                                st.toast("✅ Email sent successfully!")
                                st.rerun()
                    except Exception as e:
                        st.error(f"Error path: sidebar() -> Feedback popup Dialog -> Submit Button\nERROR: {e}")
                with col2: # Close
                    try:
                        if st.button("Close", icon=":material/close:", key="feedback_close_btn"):
                            ss.show_feedback = False
                            st.rerun()
                    except Exception as e:
                        st.error(f"Error path: sidebar() -> Feedback popup Dialog -> Clear Button\nERROR: {e}")
            if ss.get("show_feedback", False): # Feedback Popup
                feedback_popup()

            st.markdown("<div class='caption-style'>Click 'Thumbs Up' button would you like or click 'Thumbs Down'</div>", unsafe_allow_html=True)
            
            col3, col4 = st.columns(2) # Thumbs Up & Down
            with col3: # Thumbs Up
                try:
                    if st.button("", icon=":material/thumb_up:", key="thumbs_up_btn"):
                        st.balloons()
                        st.toast("🙏 Thanks for your feedback!")
                except Exception as e:
                    st.error(f"Error path: sidebar() -> Thumbs Up Button\nERROR: {e}")
            with col4: # Thumbs Down
                try: 
                    if st.button("", icon=":material/thumb_down:", key="thumbs_down_btn"):
                        st.toast("😔 Sorry! We’ll improve.")
                except Exception as e:
                    st.error(f"Error path: sidebar() -> Thumbs Down Button\nERROR: {e}")
            
            st.divider()
            st.markdown("<div class='subtitle-style'>Customize Page Style</div>", unsafe_allow_html=True)

            try: # Time stamp
                new_ts = st.toggle("Show timestamps", value=ss.show_timestamps, key="toggle_ts")
                if new_ts != ss.show_timestamps:
                    ss.show_timestamps = new_ts
                    if new_ts and ss.chat_history:
                        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                        for msg in ss.chat_history:
                            if "ts" not in msg or not msg["ts"]:
                                msg["ts"] = now
                    st.rerun()
            except Exception as e:
                    st.error(f"Error path: sidebar() -> toggle Button\nERROR: {e}")
            
            col5, col6 = st.columns(2) # Background & Font Color
            with col5: # Background
                try:
                    picked_color = st.color_picker("bg color", ss.bg_color, key="font_color_pick_btn",help="User can change the BACKGROUND color")
                    if picked_color != ss.bg_color:
                        ss.bg_color = picked_color
                        st.rerun()
                except Exception as e:
                    st.error(f"Error path: sidebar() -> Background Color Picker\nERROR: {e}")
            with col6: # Font Color
                try:
                    picked_font_color = st.color_picker("font color", ss.font_color, key="font_color_picker",help="User can change the Font color")
                    if picked_font_color != ss.font_color:
                        ss.font_color = picked_font_color
                        st.rerun()
                except Exception as e:
                    st.error(f"Error path: sidebar() -> Background Color Picker Select Button\nERROR: {e}")

            try: # Font Style
                font_choice = st.selectbox("Select Font Style",["Arial", "Verdana", "Courier New", "Georgia", "Times New Roman", "sans-serif", "Roboto"],
                    index=0,key="font_selector",help="User can change the Font Style")
                if font_choice != ss.font_family:
                    ss.font_family = font_choice
                    st.rerun()
            except Exception as e:
                    st.error(f"Error path: sidebar() -> Font Style Choice Selectbox Button\nERROR: {e}")

            try: # Font Size
                select_font_size = st.slider("Set Font Size (px)",min_value=1,max_value=80,value=ss.font_size,step=1,key="font_style_slider_btn",
                    help="User can change the Font color")
                if select_font_size != ss.font_size:
                    ss.font_size = select_font_size
                    st.rerun()
            except Exception as e:
                    st.error(f"Error path: sidebar() -> Font Size Choice Slider Button\nERROR: {e}")

            st.markdown("<div class='caption-style'>User Chat Area Color</div>", unsafe_allow_html=True)
            
            col11, col12 = st.columns(2) # User Bubble color
            with col11: # User Start Color
                try:
                    user_start_color = st.color_picker("Start color", ss.bub_user_start, key="user_bubble_start_color",
                        help="User can change the user text area, starting point color")
                except Exception as e:
                    st.error(f"Error path: sidebar() -> User Bubble Start Color Select Button\nERROR: {e}")
            with col12: # User End Color
                try:
                    user_end_color = st.color_picker("End color", ss.bub_user_end, key="user_bubble_end_colo",
                        help="User can change the user text area, ending point color")
                except Exception as e:
                    st.error(f"Error path: sidebar() -> User Bubble End Color Select Button\nERROR: {e}")
            if (user_start_color != ss.bub_user_start) or (user_end_color != ss.bub_user_end):
                ss.bub_user_start = user_start_color
                ss.bub_user_end = user_end_color
                st.rerun()

            st.markdown("<div class='caption-style'>Assistant Chat Area Color</div>", unsafe_allow_html=True)

            col14, col15 = st.columns(2) # Assistant Bubble color
            with col14: # Assistant Start Color
                try:
                    assist_start_color = st.color_picker("Start color", ss.bub_assist_start, key="assist_bubble_start_color",
                        help="User can change the Assistant text area, starting point color")
                except Exception as e:
                    st.error(f"Error path: sidebar() -> Assistant Bubble Start Color Select Button\nERROR: {e}")
            with col15: # Assistant End Color
                try:
                    assist_end_color = st.color_picker("End color", ss.bub_assist_end, key="assist_bubble_end_color",
                        help="User can change the Assistant text area, ending point color")
                except Exception as e:
                    st.error(f"Error path: sidebar() -> Assistant Bubble End Color Select Button\nERROR: {e}")
            if (assist_start_color != ss.bub_assist_start) or (assist_end_color != ss.bub_assist_end):
                ss.bub_assist_start = assist_start_color
                ss.bub_assist_end = assist_end_color
                st.rerun()

            st.markdown("</div>", unsafe_allow_html=True)

    def user_info_dialog(self): # User Info Dialog
        ss = st.session_state
        st.markdown("<div class='btn-container'>", unsafe_allow_html=True)
        @st.dialog("📝 Tell us about you before starting...")
        def ask_user_details():
            try:
                name = st.text_input("Your Name", key="name_input")
                gender = st.selectbox("Your Gender", [None, "Male", "Female"], key="gender_input")
                if st.button("Submit", icon=":material/done:", key="user_dialog_sub_btn"):
                    ss.name = name or "Friend"
                    ss.gender = gender or "Unknown"
                    ss.user_avatar = random.choice([ss.male_avatar1, ss.male_avatar2, ss.male_avatar3]) if gender == "Male" else random.choice([ss.female_avatar1, ss.female_avatar2, ss.female_avatar3]) if gender == "Female" else ss.common_avatar
                    ss.show_dialog = False
                    st.rerun()
            except Exception as e:
                    st.error(f"Error path: user_info_dialog() -> ask_user_details()\nERROR: {e}")
        st.markdown("</div>", unsafe_allow_html=True)
        if ss.show_dialog:
            ask_user_details()

    def about_dialog(self): # About Dialog
        ss = st.session_state
        st.markdown("<div class='btn-container'>", unsafe_allow_html=True)
        try:
            if ss.get("show_about", False):
                @st.dialog("ℹ️ About – Rajinikanth AI Chatbot")
                def show_about_dialog():
                    st.markdown(ss.get("about", "ℹ️ About information not available."), unsafe_allow_html=True)
                    if st.button("Close", icon=":material/done:", key="user_about_close_btn"):
                        ss.show_about = False
                        st.rerun()
                show_about_dialog()
        except Exception as e:
                    st.error(f"Error path: about_dialog()\nERROR: {e}")
        st.markdown("</div>", unsafe_allow_html=True)

    def render_history(self): # Chat History's
        ss = st.session_state
        for chat in ss.chat_history:
            try:
                role, message, avatar = chat["role"], chat["message"], chat["avatar"]
                align_class = "user" if role == "user" else ""
                role_class = "user" if role == "user" else "assistant"
                avatar_src = ss.user_avatar if role == "user" else avatar
                ts_raw = chat.get('ts')
                ts = ts_raw if ss.get('show_timestamps') else None
                ts_html = f"<div class='timestamp'>{ts}</div>" if ts else ""
                st.markdown(f"<div class='chat-container {align_class}'><img src='{avatar_src}' class='avatar' />"
                    f"<div class='chat-bubble {role_class}'>{message}{ts_html}</div></div>",unsafe_allow_html=True)
            except Exception as e:
                    st.error(f"Error path: render_history()\nERROR: {e}")

    def get_gemini_response(self, prompt, history = None, local_response=None): # Gemini Response
        ss = st.session_state
        history_text = ""
        try:
            if history:
                for chat in history:
                    role = "User" if chat["role"] == "user" else "Rajinikanth"
                    history_text += f"{role}: {chat['message']}\n"
                if local_response is None:
                    history_text += f"{self.for_ai_prompt} user detail name: {ss.name}, gender: {ss.gender}, User: {prompt}\nRajinikanth:"
                else:
                    history_text += f"{self.for_user_prompt} User input: {prompt} Predicted responses: {local_response} User details: name = {ss.name}, gender = {ss.gender}"
                response = ss.gemini_model.generate_content(history_text)
                return (response.text or "").strip()
            else:
                history_text += f"prompt: {prompt}.\n{self.for_rewrite_prompt}"
                response = ss.gemini_model.generate_content(history_text)
                return (response.text or "").strip()
        except Exception as e:
            st.error(f"Error path: get_gemini_response()\nERROR: {e}")

    def maybe_send_initial_message(self): # First welcome Message
        ss = st.session_state
        if not ss.initial_reply_given and not ss.get("show_dialog", True):
            try:
                name = ss.name
                gender = ss.gender
                avatar = ss.default_avatar
                if gender == "Male":
                    welcome_msg = f"Vanakkam {name}, naan Rajinikanth pesuren HA HAA HA\nEpadi pa iruka?"
                elif gender == "Female":
                    welcome_msg = f"Vanakkam {name}, naan Rajinikanth pesuren HA HAA HA\nEpadi ma iruka?"
                else:
                    welcome_msg = f"Vanakkam {name}, naan Rajinikanth pesuren HA HAA HA\nEpadi irukinga?"
                ss.chat_history.append({"role": "assistant", "message": welcome_msg, "avatar": avatar})
                ss.initial_reply_given = True
            except Exception as e:
                st.error("Error path: maybe_send_initial_message()\nERROR: {e}")

    def handle_input(self): # Handle User Input
        ss = st.session_state
        try:
            prompt = st.chat_input("Speak to Rajini...",accept_file=False)
        except Exception as e:
                st.error(f"Error path: handle_input() -> Chat Input Button\nERROR: {e}")
        if not prompt:
            return
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        try:
            ss.chat_history.append({"role": "user", "message": prompt, "avatar": ss.user_avatar, "ts": timestamp})
            self.animated_reply(prompt, ss.user_avatar, "user", ts=timestamp)
        except Exception as e:
                st.error(f"Error path: handle_input() -> User Bubble Chat Display\nERROR: {e}")
        avatar = ss.default_avatar
        prompt = prompt.lower()
        assistant_shell = st.empty()
        assistant_shell.markdown(f"""<div class='chat-container'><div class='avatar-wrap'><img src='{avatar}' class='avatar' /><div class='avatar-ring'>
            </div></div><div class='chat-bubble assistant'><div class='typing-wave'><span></span><span></span><span></span></div></div></div>""", unsafe_allow_html=True)
        try:
            predicted_tag = self.predict_class(prompt)
            local_response = self.get_local_response(predicted_tag)
            if predicted_tag and predicted_tag.startswith("punch_"):
                avatar = self.avatar_for_tag(predicted_tag)
            if local_response:
                response = self.get_gemini_response(prompt, ss.chat_history, local_response)
                print("first stage predict answer")
            else:
                prompt_rewrite = self.get_gemini_response(prompt)
                predicted_tag = self.predict_class(prompt_rewrite)
                local_response = self.get_local_response(predicted_tag)
                if predicted_tag and predicted_tag.startswith("punch_"):
                    avatar = self.avatar_for_tag(predicted_tag)
                if local_response:
                    response = self.get_gemini_response(prompt, ss.chat_history, local_response)
                    print("second state (question rewritten) predict answer")
                else:
                    response = self.get_gemini_response(prompt, ss.chat_history)
                    print("ai predict answer")
            #time.sleep(5)
            #response = prompt    
        finally:
            assistant_shell.empty()
        ts2 = datetime.now().strftime('%Y-%m-%d %H:%M')
        try:
            ss.chat_history.append({"role": "assistant", "message": response, "avatar": avatar, "ts": ts2})
            self.animated_reply(response, avatar, "assistant", ts=ts2)
        except Exception as e:
                st.error(f"Error path: handle_input() -> Assistant Bubble Chat Display\nERROR: {e}")
        st.rerun()
    
    def main(self): # Main Function
        st.set_page_config(page_title="Chat with Rajinikanth", layout="centered")
        self.initialize()
        self.style()
        self.sidebar()
        self.user_info_dialog()
        self.about_dialog()
        self.maybe_send_initial_message()
        self.render_history()
        self.handle_input()

if __name__ == "__main__":
    RajiniChatApp().main()
