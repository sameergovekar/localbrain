import streamlit as st
import ollama
import os
import tempfile
import subprocess
import torch
import json
import hashlib
import re

# --- LangChain Imports ---
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader, CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

# --- Vision, Audio, and Image Generation ---
import whisper
from diffusers import DiffusionPipeline

# --- 1. System Setup ---
st.set_page_config(page_title="Agentic AI Platform", page_icon="⚡", layout="wide")

embeddings = OllamaEmbeddings(model="nomic-embed-text")
system_instruction = """
You are a highly capable, private agentic AI assistant. 
You perfectly understand Indian cultural context, Hinglish, and local financial/lifestyle formats.
Always ground your answers in the provided Vault Context. Be analytical, proactive, and exceptionally sharp.
"""

# --- 2. User Database, Authentication & Registration ---
USER_DB_FILE = "users_db.json"

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def load_users():
    if not os.path.exists(USER_DB_FILE):
        with open(USER_DB_FILE, "w") as f:
            json.dump({}, f)
    with open(USER_DB_FILE, "r") as f:
        return json.load(f)

def save_user(username, password):
    users = load_users()
    if username in users:
        return False 
    users[username] = hash_password(password)
    with open(USER_DB_FILE, "w") as f:
        json.dump(users, f)
    return True

def check_password(username, password):
    users = load_users()
    if username in users and users[username] == hash_password(password):
        return True
    return False

def login_screen():
    st.title("🔐 Secure AI Platform")
    
    tab1, tab2 = st.tabs(["Login", "Sign Up"])
    
    with tab1:
        st.markdown("Welcome back. Please log in to access your vault.")
        with st.form("login_form"):
            username = st.text_input("Username").lower()
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Login")
            
            if submitted:
                if check_password(username, password):
                    st.session_state['logged_in'] = True
                    st.session_state['username'] = username
                    st.rerun() 
                else:
                    st.error("Invalid username or password.")
                    
    with tab2:
        st.markdown("Create a new, isolated AI vault.")
        with st.form("register_form"):
            new_username = st.text_input("Choose a Username").lower()
            new_password = st.text_input("Choose a Password", type="password")
            registered = st.form_submit_button("Register Account")
            
            if registered:
                if new_username and new_password:
                    if save_user(new_username, new_password):
                        st.success("Account created successfully! You can now log in.")
                    else:
                        st.error("That username is already taken. Please choose another.")
                else:
                    st.warning("Please fill out both fields.")

# Halt the app if the user is not logged in
if 'logged_in' not in st.session_state or not st.session_state['logged_in']:
    login_screen()
    st.stop()

# --- 3. Dynamic Database Routing (The Vault Isolation) ---
current_user = st.session_state['username']
USER_DIR = f"./users/{current_user}"
DB_DIR = f"{USER_DIR}/chroma_db"
RAW_DIR = f"{USER_DIR}/raw_docs" 

if not os.path.exists(USER_DIR): os.makedirs(USER_DIR, exist_ok=True)
if not os.path.exists(RAW_DIR): os.makedirs(RAW_DIR, exist_ok=True)

# --- 4. Multi-Modal Ingestion Functions ---
def process_image(file_path, original_filename):
    with open(file_path, 'rb') as img_file:
        img_bytes = img_file.read()
    vision_prompt = "You are a precise data extraction AI. Read and extract all text, numbers, medicine names, or transaction details from this image exactly as they appear. Do not summarize, just extract the raw data accurately."
    response = ollama.generate(model='llama3.2-vision', prompt=vision_prompt, images=[img_bytes])
    enhanced_text = f"--- Source File: {original_filename} ---\n{response['response']}"
    return [Document(page_content=enhanced_text, metadata={"source": original_filename, "type": "image"})]

def process_media(file_path, ext, original_filename):
    target_audio = file_path
    if ext in ['.mp4', '.mov', '.mkv']:
        target_audio = file_path + ".mp3"
        subprocess.run(["ffmpeg", "-i", file_path, "-q:a", "0", "-map", "a", target_audio, "-y"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    model = whisper.load_model("base") 
    result = model.transcribe(target_audio)
    enhanced_text = f"--- Source File: {original_filename} ---\n{result['text']}"
    return [Document(page_content=enhanced_text, metadata={"source": original_filename, "type": "media"})]

def load_and_route_file(file_path, ext, original_filename):
    if ext == '.pdf': return PyPDFLoader(file_path).load()
    elif ext == '.txt': return TextLoader(file_path).load()
    elif ext == '.docx': return Docx2txtLoader(file_path).load()
    elif ext == '.csv': return CSVLoader(file_path).load()
    elif ext in ['.png', '.jpg', '.jpeg']: return process_image(file_path, original_filename) 
    elif ext in ['.mp3', '.wav', '.mp4', '.mov']: return process_media(file_path, ext, original_filename) 
    else: raise ValueError(f"Unsupported file type: {ext}")

# --- 5. The Sidebar Control Center ---
with st.sidebar:
    st.title(f"Welcome, {current_user.capitalize()} 👤")
    
    if st.button("🚪 Logout"):
        st.session_state.clear() 
        st.rerun()
        
    st.divider()
    app_mode = st.radio("Navigation", ["💬 Interactive Vault", "📈 Agentic Insights", "🎨 AI Canvas (SDXL)"])
    st.divider()
    
    st.header("⚡ Agentic Data Feed")
    uploaded_file = st.file_uploader("Feed the AI", type=["pdf", "txt", "docx", "csv", "png", "jpg", "jpeg", "mp3", "wav", "mp4", "mov"])
    
    if st.button("Ingest Data") and uploaded_file is not None:
        with st.spinner("Processing..."):
            ext = os.path.splitext(uploaded_file.name)[1].lower()
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
                temp_file.write(uploaded_file.read())
                temp_file_path = temp_file.name
            try:
                docs = load_and_route_file(temp_file_path, ext, uploaded_file.name)
                
                if not docs or all(not doc.page_content.strip() for doc in docs):
                    st.error("⚠️ The AI couldn't find any readable text in this file.")
                    st.info("If this is a scanned document, please take a screenshot or convert it to a JPG/PNG.")
                else:
                    raw_text = "\n\n".join([doc.page_content for doc in docs])
                    with open(f"{RAW_DIR}/{uploaded_file.name}.txt", "w", encoding="utf-8") as f:
                        f.write(raw_text)

                    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                    chunks = text_splitter.split_documents(docs)
                    
                    if chunks:
                        Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=DB_DIR)
                        st.success(f"Ingested: {uploaded_file.name}")
                    else:
                        st.error("File processed, but no chunks were created.")
                        
            except Exception as e: 
                st.error(f"Error: {e}")
            finally:
                if os.path.exists(temp_file_path): os.remove(temp_file_path)
                
    st.divider()
    
    st.header("🗄️ Vault Inventory")
    if os.path.exists(DB_DIR):
        try:
            db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
            vault_data = db.get()
            stored_files = set([meta['source'] for meta in vault_data['metadatas'] if 'source' in meta])
            st.metric(label="Memories Stored", value=len(stored_files))
            for file in stored_files: st.caption(f"📄 {file}")
        except: st.caption("Vault ready.")

# --- 6. Main Dashboard (Routed by Navigation) ---
st.title("My Agentic AI ⚡")

if app_mode == "💬 Interactive Vault":
    st.markdown("Your private, autonomous life operating system.")
    
    selected_doc = "Search Entire Vault"
    if os.path.exists(DB_DIR):
        try:
            temp_db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
            vault_data = temp_db.get()
            unique_docs = list(set([meta['source'] for meta in vault_data['metadatas'] if 'source' in meta]))
            
            if unique_docs:
                st.markdown("### 🎯 Focus AI on Specific Data")
                selected_doc = st.selectbox("Target a specific document for deep analysis:", ["Search Entire Vault"] + unique_docs)
                st.divider()
        except:
            pass

    if "messages" not in st.session_state: 
        st.session_state.messages = []
        
    for message in st.session_state.messages:
        with st.chat_message(message["role"]): st.markdown(message["content"])
        
    if prompt := st.chat_input("Ask about your finances, health, or notes..."):
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("assistant"):
            with st.spinner("Accessing Vault..."):
                context = ""
                
                if selected_doc == "Search Entire Vault":
                    if os.path.exists(DB_DIR):
                        db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
                        docs = db.similarity_search(prompt, k=4)
                        context = "\n\n".join([doc.page_content for doc in docs])
                        
                    final_prompt = f"Context from Vault:\n{context}\n\nUser Question: {prompt}"
                else:
                    raw_file_path = f"{RAW_DIR}/{selected_doc}.txt"
                    if os.path.exists(raw_file_path):
                        with open(raw_file_path, "r", encoding="utf-8") as f:
                            context = f.read()
                            
                        # --- The Python Interceptor ---
                        projects = re.findall(r'(?i)Project\s*#\s*\d+', context)
                        if projects:
                            unique_projects = list(set(projects))
                            unique_projects.sort(key=lambda x: int(re.search(r'\d+', x).group()))
                            
                            python_report = f"""
                            --- [SYSTEM INTERCEPT: HARD FACTS] ---
                            A backend Python script scanned this document and found EXACTLY {len(unique_projects)} unique projects.
                            The exact projects found are: {', '.join(unique_projects)}.
                            --------------------------------------
                            """
                            context = python_report + "\n\n" + context
                    else:
                        context = "Raw file not found. Please re-upload this document to enable deep analysis."
                
                    # --- Smart Intent Parsing ---
                    final_prompt = f"""
                    --- RAW DOCUMENT CONTEXT ---
                    {context}
                    ----------------------------
                    
                    User Question: {prompt}
                    
                    CRITICAL INSTRUCTION - ADAPT YOUR RESPONSE TO THE USER'S INTENT:
                    
                    SCENARIO A (If the user asks for a Summary, Profile, or Overview):
                    1. Do NOT list individual projects.
                    2. Calculate or extract the Total Years of Experience based on the dates provided.
                    3. Create a bulleted list of Core Skills, Tools, and Technologies.
                    4. Write a powerful, 3-4 sentence Professional Executive Summary.
                    
                    SCENARIO B (If the user asks to Count, Tally, or Find specific items):
                    1. Rely completely on the [SYSTEM INTERCEPT: HARD FACTS] provided at the top of the context (if available).
                    2. Do not manually recount. Just report the hard numbers and facts provided by the intercept.
                    
                    Read the User Question carefully and execute the correct scenario.
                    """
                
                api_messages = [{"role": "system", "content": system_instruction}]
                for m in st.session_state.messages[:-1]: api_messages.append(m)
                api_messages.append({"role": "user", "content": final_prompt})
                
                response = ollama.chat(
                    model='qwen2.5', 
                    messages=api_messages,
                    options={"num_ctx": 16384} 
                )
                
                bot_reply = response['message']['content']
                st.markdown(bot_reply)
                
        st.session_state.messages.append({"role": "assistant", "content": bot_reply})

# VIEW 2: Agentic Briefing
elif app_mode == "📈 Agentic Insights":
    st.subheader("Automated Daily Briefing")
    st.markdown("Run your agent to analyze your recent documents and generate a proactive life and financial report.")
    
    if st.button("🚀 Generate Agentic Briefing", type="primary"):
        if not os.path.exists(DB_DIR): 
            st.warning("Your vault is empty. Feed the AI some data first!")
        else:
            with st.spinner("Waking up Agent & gathering vault data..."):
                db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
                docs = db._collection.peek(limit=10) 
                context = "\n".join(docs['documents']) if docs and docs['documents'] else ""
                
                agent_prompt = f"Autonomously analyze the following data vault samples and give a concise, punchy 3-part morning briefing:\n📝 Key Events\n💰 Financial Insight\n🚀 Recommended Action.\n\nVault Sample:\n{context}"
                
                api_messages = [
                    {"role": "system", "content": system_instruction}, 
                    {"role": "user", "content": agent_prompt}
                ]
            
            # --- THE UPGRADE: Real-Time Streaming ---
            st.markdown("### ⚡ Live Briefing:")
            message_placeholder = st.empty()
            full_response = ""
            
            for chunk in ollama.chat(model='qwen2.5', messages=api_messages, stream=True):
                full_response += chunk['message']['content']
                message_placeholder.markdown(full_response + "▌") 
                
            message_placeholder.markdown(full_response)
            # ----------------------------------------

# VIEW 3: SDXL Image Canvas
elif app_mode == "🎨 AI Canvas (SDXL)":
    st.subheader("Premium Local Image Generation (SDXL Base 1.0)")
    st.markdown("Powered by Stable Diffusion XL. Running 100% offline via Apple Silicon.")
    image_prompt = st.text_area("What do you want to imagine?", placeholder="E.g., A premium watch face with celestial constellations...")
    auto_enhance = st.checkbox("✨ Auto-Enhance Prompt (Like ChatGPT)", value=True)
    if st.button("🎨 Generate Premium Image") and image_prompt:
        with st.spinner("Preparing generation..."):
            final_prompt = image_prompt
            if auto_enhance:
                st.info("✨ Agent is enhancing your prompt for maximum quality...")
                enhancer_instruction = "You are an expert AI image prompt engineer. Take the user's simple idea and rewrite it into a highly detailed, professional prompt for Stable Diffusion XL. Include camera angles, lighting (e.g., cinematic, volumetric), resolution (8k, highly detailed), and style descriptors (photorealistic, macro photography, octane render). Reply ONLY with the new prompt. Do not add any conversational text."
                try:
                    response = ollama.chat(model='qwen2.5', messages=[{"role": "system", "content": enhancer_instruction}, {"role": "user", "content": image_prompt}])
                    final_prompt = response['message']['content'].strip()
                    st.success(f"**Enhanced Prompt:** {final_prompt}")
                except: st.warning("Enhancer failed, using original prompt.")
            
            st.info("Running heavy Neural Network calculations (2-5 minutes)...")
            try:
                pipe = DiffusionPipeline.from_pretrained("stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float32, use_safetensors=True).to("mps")
                pipe.enable_attention_slicing() 
                generator = torch.Generator("mps").manual_seed(1024) 
                image = pipe(prompt=final_prompt, num_inference_steps=30, target_size=(1024, 1024), original_size=(1024, 1024), generator=generator, guidance_scale=8.5).images[0]
                del pipe
                torch.mps.empty_cache() 
                st.image(image, caption="AI Creation", use_container_width=True)
                st.balloons()
            except Exception as e: st.error(f"Image Engine failed: {e}")
