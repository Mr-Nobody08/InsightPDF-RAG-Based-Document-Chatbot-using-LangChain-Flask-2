import os
import torch
import warnings
from typing import Optional, List
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA
from langchain.llms.base import LLM
from transformers import AutoTokenizer, AutoModelForCausalLM

warnings.filterwarnings("ignore")

##############################################################
# IMPROVED LOCAL LLM
##############################################################
class ImprovedLocalLLM(LLM):
    def __init__(self, model_name: str = "microsoft/DialoGPT-medium"):
        super().__init__()
        print(f"Loading model: {model_name}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            print(f"✅ Model {model_name} loaded successfully")
        except Exception as e:
            print(f"❌ Error loading {model_name}: {e}")
            print("⚠️ Falling back to distilgpt2...")
            self.tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained("distilgpt2")
    
    @property
    def _llm_type(self) -> str:
        return "improved_local_llm"
    
    def _call(self, prompt: str, stop: Optional[List[str]] = None) -> str:
        try:
            formatted_prompt = f"Based on the following context, please answer the question:\n\n{prompt}\n\nAnswer:"
            inputs = self.tokenizer.encode(formatted_prompt, return_tensors="pt", truncate=True, max_length=512)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs,
                    max_new_tokens=300,  # longer answers
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id
                )
            
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            if "Answer:" in generated_text:
                answer = generated_text.split("Answer:")[-1].strip()
            else:
                answer = generated_text[len(formatted_prompt):].strip()
            return answer if answer else "I couldn't generate a proper response."
        except Exception as e:
            print(f"❌ Generation error: {e}")
            return "Sorry, I encountered an error while generating the response."

##############################################################
# RETRIEVAL-ONLY FALLBACK
##############################################################
class RetrievalOnlyQA:
    def __init__(self, retriever):
        self.retriever = retriever
    
    def invoke(self, query_dict):
        query = query_dict["query"]
        relevant_docs = self.retriever.get_relevant_documents(query)
        combined_context = "\n\n".join([doc.page_content for doc in relevant_docs[:3]])
        return {
            "result": f"Based on the retrieved documents:\n\n{combined_context[:1500]}...",
            "source_documents": relevant_docs
        }

##############################################################
# GLOBALS
##############################################################
qa_chain = None
retriever = None
current_pdf = None

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

##############################################################
# HTML TEMPLATE
##############################################################
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>PDF Chatbot</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: auto; background: #f5f5f5; padding: 20px; }
        .container { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        h1 { text-align: center; color: #333; }
        .chat { border: 1px solid #ddd; padding: 15px; height: 400px; overflow-y: auto; margin-bottom: 20px; background: #fafafa; white-space: pre-wrap; }
        .message { margin: 10px 0; padding: 10px; border-radius: 5px; }
        .user { background: #007bff; color: white; text-align: right; }
        .bot { background: #e9ecef; color: #333; max-height: 300px; overflow-y: auto; }
        .input-box { display: flex; gap: 10px; }
        input { flex: 1; padding: 10px; border: 1px solid #ddd; border-radius: 5px; }
        button { padding: 10px 20px; border: none; background: #007bff; color: white; border-radius: 5px; cursor: pointer; }
        button:hover { background: #0056b3; }
        .upload-form { margin-bottom: 20px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🤖 PDF Chatbot</h1>
        
        <form class="upload-form" action="/upload" method="post" enctype="multipart/form-data">
            <input type="file" name="file" accept="application/pdf" required>
            <button type="submit">Upload PDF</button>
        </form>
        
        <div class="chat" id="chat">
            <div class="message bot">👋 Hello! Upload a PDF and then ask me questions.</div>
        </div>
        
        <div class="input-box">
            <input type="text" id="question" placeholder="Type your question..." onkeypress="if(event.key==='Enter'){ask();}">
            <button onclick="ask()">Ask</button>
        </div>
    </div>
    <script>
        async function ask() {
            const q = document.getElementById('question').value;
            if(!q) return;
            const chat = document.getElementById('chat');
            chat.innerHTML += `<div class="message user">${q}</div>`;
            document.getElementById('question').value = '';
            const res = await fetch('/ask', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question:q})});
            const data = await res.json();
            chat.innerHTML += `<div class="message bot">${data.answer}</div>`;
            chat.scrollTop = chat.scrollHeight;
        }
    </script>
</body>
</html>
"""

##############################################################
# SETUP CHATBOT
##############################################################
def setup_chatbot(pdf_path):
    global qa_chain, retriever
    try:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()
        splitter = CharacterTextSplitter(chunk_size=600, chunk_overlap=50)
        chunks = splitter.split_documents(docs)
        embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
        db = Chroma.from_documents(chunks, embeddings)
        retriever = db.as_retriever(search_kwargs={"k": 3})

        try:
            llm = ImprovedLocalLLM()
            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True
            )
        except:
            qa_chain = RetrievalOnlyQA(retriever)
        return len(chunks)
    except Exception as e:
        print(f"Error in setup: {e}")
        return 0

##############################################################
# ROUTES
##############################################################
@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/upload', methods=['POST'])
def upload_pdf():
    global current_pdf
    if "file" not in request.files:
        return "No file uploaded", 400
    file = request.files["file"]
    if file.filename == "":
        return "Empty filename", 400
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)
    current_pdf = filepath
    chunks = setup_chatbot(filepath)
    return f"✅ PDF '{filename}' uploaded and processed into {chunks} chunks.<br><a href='/'>Go back</a>"

@app.route('/ask', methods=['POST'])
def ask():
    global qa_chain
    data = request.json
    q = data.get("question", "")
    if not q or qa_chain is None:
        return jsonify({"answer": "❌ No PDF loaded or invalid question."})
    try:
        result = qa_chain.invoke({"query": q})
        return jsonify({"answer": result["result"]})
    except Exception as e:
        return jsonify({"answer": f"❌ Error: {e}"})

##############################################################
# ENTRY POINT
##############################################################
if __name__ == "__main__":
    # threaded=True → handle multiple requests
    app.run(host="0.0.0.0", port=5000, threaded=True)
