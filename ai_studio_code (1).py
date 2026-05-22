import streamlit as st
import os
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenAIEmbeddings, ChatGoogleGenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# ১. পেজ সেটিংস ও টাইটেল কনফিগারেশন 
st.set_page_config(
    page_title="AI কিতাবখানা (AI PDF Library)", 
    page_icon="📚", 
    layout="wide"
)

# সিএসএস দিয়ে ইন্টারফেস কাস্টমাইজেশন
st.markdown("""
<style>
    .main {
        background-color: #fafaf9;
    }
    .stHeadingContainer h1 {
        color: #4f46e5;
    }
</style>
""", unsafe_allow_html=True)

# ২. মূল টাইটেল ও সাবটাইটেল
st.markdown("<h1 style='text-align: center;'>📚 AI কিতাবখানা (AI Library)</h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align: center; font-size: 1.15rem; color: #4b5563;'>LangChain, Streamlit এবং Google Gemini ব্যবহার করে যেকোনো PDF কিতাব থেকে প্রশ্ন করুন এবং সেকেন্ডে উত্তর পান!</p>", unsafe_allow_html=True)
st.write("---")

# ৩. সাইডবার কনফিগারেশন
with st.sidebar:
    st.markdown("<h3 style='color: #4f46e5;'>⚙️ কন্ট্রোল প্যানেল</h3>", unsafe_allow_html=True)
    
    # ইউজার থেকে সেফলি Gemini API Key ইনপুট নেওয়া
    api_key = st.text_input(
        "আপনার Gemini API Key লিখুন:", 
        type="password", 
        placeholder="AI Studio API Key...",
        help="উইজেট ব্যবহার করতে আপনার গুগল এআই স্টুডিওর সুরক্ষিত API Key প্রয়োজন।"
    )
    
    st.markdown("---")
    st.markdown("""
    ### 🛠️ লাইব্রেরি পরিচিতি:
    - **Streamlit**: ক্লিকেই চমৎকার ডিজাইন UI তৈরি করার জন্য।
    - **LangChain**: PDF টেক্সটের বুদ্ধিমান বিভাজন ও সঠিক উত্তর খোঁজার মাধ্যম।
    - **Google GenAI**: অসাধারণ বুদ্ধিমত্তা সম্পন্ন LLM মডেল।
    - **FAISS**: টেক্সটের গাণিতিক সাজ বা Vector Embeddings সংরক্ষণশালা।
    """)
    st.markdown("<div style='text-align: center; color: #9ca3af; margin-top: 30px;'>তৈরি করেছে: Google AI Studio Build</div>", unsafe_allow_html=True)

# ৪. লেআউট কলাম বিন্যাস
col_upload, col_chat = st.columns([1, 2])

with col_upload:
    st.subheader("📂 কিতাব আপলোড করুন")
    uploaded_file = st.file_uploader(
        "যেকোনো PDF ফাইল নির্বাচন করুন:", 
        type=["pdf"],
        help="যে বই বা ডকুমেন্টের উপর প্রশ্ন জিজ্ঞাসা করতে চান সেটি আপলোড করুন"
    )
    
    if uploaded_file is not None:
        st.success(f"✅ কিতাব লোড হয়েছে: **{uploaded_file.name}**")
        
with col_chat:
    st.subheader("💬 কিতাবের সাথে কথপোকথন")
    
    if uploaded_file is not None:
        if not api_key:
            st.info("ℹ️ প্রশ্নোত্তর শুরু করতে অনুগ্রহ করে সাইডবারে আপনার **Gemini API Key** প্রবেশ করান।")
        else:
            # এনভায়রনমেন্ট ভেরিয়েবলে API Key সেট করা
            os.environ["GOOGLE_API_KEY"] = api_key
            
            try:
                # কিতাবের তথ্য নিষ্কাশন ও ভেক্টর স্টোর প্রস্তুতি (একবারই করার জন্য ক্যাশ করুন)
                @st.cache_resource(show_spinner=False)
                def prepare_pdf_retriever(_pdf_file):
                    # ক. PDF থেকে টেক্সট পড়া
                    pdf_reader = PdfReader(_pdf_file)
                    full_text = ""
                    for page in pdf_reader.pages:
                        page_text = page.extract_text()
                        if page_text:
                            full_text += page_text + "\n"
                    
                    if not full_text.strip():
                        raise ValueError("PDF ফাইলে কোনো রিডেবল টেক্সট পাওয়া যায়নি।")
                        
                    # খ. টেক্সটকে ক্ষুদ্র ক্ষুদ্র ভাগে বিভক্ত করা (Chunking)
                    text_splitter = RecursiveCharacterTextSplitter(
                        chunk_size=1000,
                        chunk_overlap=200
                    )
                    chunks = text_splitter.split_text(full_text)
                    
                    # গ. Google embedding মডেল ব্যবহার করে Text Embeddings প্রস্তুত
                    embeddings = GoogleGenAIEmbeddings(model="models/embedding-001")
                    
                    # ঘ. FAISS Vector Database এ রূপান্তর
                    vector_db = FAISS.from_texts(chunks, embedding=embeddings)
                    return vector_db.as_retriever(search_kwargs={"k": 4})
                
                with st.spinner("📚 কিতাবের প্রতিটি পাতা পাঠ করা হচ্ছে ও ইনডেক্স করা হচ্ছে। একটু অপেক্ষা করুন..."):
                    retriever = prepare_pdf_retriever(uploaded_file)
                
                st.success("🎉 কিতাবখানা প্রস্তুত! আপনি এখন মনের মতো প্রশ্ন করতে পারেন।")
                
                # প্রশ্ন করার ইনপুট বক্স
                user_question = st.text_input(
                    "বইটি থেকে যেকোনো প্রশ্ন জিজ্ঞাসা করুন:",
                    placeholder="হেমু ও হিমুর ফতুয়া সম্পর্কে কিছু বলো বা এই PDF এর মূল ভাব কি?"
                )
                
                if user_question:
                    with st.spinner("🔍 কিতাবের পাতায় পাতায় উত্তর খোঁজা হচ্ছে..."):
                        # Gemini 1.5/2.5 Pro বা Flash ব্যবহার করতে পারেন
                        llm = ChatGoogleGenAI(model="gemini-1.5-flash", temperature=0.3)
                        
                        system_prompt = (
                            "You are the librarian of AI Kitabkhana. Use the following pieces of retrieved context to answer "
                            "the question. If you don't know the answer, say that you don't know. Answer carefully in "
                            "Bengali if possible.\n\n"
                            "Context:\n{context}"
                        )
                        prompt = ChatPromptTemplate.from_messages([
                            ("system", system_prompt),
                            ("human", "{input}"),
                        ])
                        
                        question_answer_chain = create_stuff_documents_chain(llm, prompt)
                        rag_chain = create_retrieval_chain(retriever, question_answer_chain)
                        
                        # উত্তর জেনারেট করা
                        response = rag_chain.invoke({"input": user_question})
                        
                        st.markdown("### 🤖 বট-এর উত্তর:")
                        st.markdown(f"<div style='background-color: #f3f4f6; padding: 20px; border-radius: 8px; border-left: 4px solid #4f46e5; font-size: 1.1rem;'>{response['answer']}</div>", unsafe_allow_html=True)
                        
            except Exception as e:
                st.error(f"❌ ত্রুটি ঘটেছে: {str(e)}")
                st.info("আপনার API Key অথবা ইন্টারনেট সংযোগটি পরীক্ষা করে পুনরায় ট্রাই করুন।")
    else:
        st.info("👈 শুরু করতে বাম পাশের সাইডবারে PDF ফাইলের কিতাব এবং আপনার এআই স্টুডিও API Key প্রদান করুন।")