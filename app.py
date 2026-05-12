
import os
import uuid
import traceback
from datetime import datetime

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, jsonify, session
)
from flask_bcrypt import Bcrypt
from flask_login import (
    LoginManager, UserMixin, login_user,
    logout_user, login_required, current_user
)
from flask_mysqldb import MySQL
from werkzeug.utils import secure_filename
from dotenv import load_dotenv


from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.document_loaders import PyPDFLoader, TextLoader

from pinecone import Pinecone, ServerlessSpec

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-secret-key-change-me")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  

app.config["MYSQL_HOST"] = os.getenv("MYSQL_HOST", "localhost")
app.config["MYSQL_USER"] = os.getenv("MYSQL_USER", "root")
app.config["MYSQL_PASSWORD"] = os.getenv("MYSQL_PASSWORD")
app.config["MYSQL_DB"] = os.getenv("MYSQL_DB", "rag_app")
app.config["MYSQL_CURSORCLASS"] = "DictCursor"

mysql = MySQL(app)
bcrypt = Bcrypt(app)


login_manager = LoginManager(app)
login_manager.login_view = "login"
login_manager.login_message_category = "info"

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
ALLOWED_EXTENSIONS = {"pdf", "txt"}
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "rag-documents")


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
)


pc = Pinecone(api_key=PINECONE_API_KEY)


existing_indexes = [idx.name for idx in pc.list_indexes()]
if PINECONE_INDEX_NAME not in existing_indexes:
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=384,  
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )

pinecone_index = pc.Index(PINECONE_INDEX_NAME)


llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name="llama-3.3-70b-versatile",
    temperature=0.4,
    max_tokens=2048,
)


text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""],
)


# ============================================
# User Model
# ============================================
class User(UserMixin):
    """Flask-Login compatible user loaded from MySQL."""

    def __init__(self, id, username, email):
        self.id = id
        self.username = username
        self.email = email


@login_manager.user_loader
def load_user(user_id):
    """Callback used by Flask-Login to reload the user object."""
    cur = mysql.connection.cursor()
    cur.execute("SELECT id, username, email FROM users WHERE id = %s", (user_id,))
    row = cur.fetchone()
    cur.close()
    if row:
        return User(row["id"], row["username"], row["email"])
    return None

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def get_user_namespace(user_id):
    """Generate a Pinecone namespace scoped to the user."""
    return f"user_{user_id}"


def load_and_split_document(filepath):
    """Load a PDF or TXT file and split it into chunks."""
    ext = filepath.rsplit(".", 1)[1].lower()
    if ext == "pdf":
        loader = PyPDFLoader(filepath)
    else:
        loader = TextLoader(filepath, encoding="utf-8")

    documents = loader.load()
    chunks = text_splitter.split_documents(documents)
    return chunks


@app.route("/")
def home():
    """Redirect to chat if logged in, else to login."""
    if current_user.is_authenticated:
        return redirect(url_for("chat_page"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    """User registration page."""
    if current_user.is_authenticated:
        return redirect(url_for("chat_page"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        # --- Validation ---
        if not username or not email or not password:
            flash("All fields are required.", "danger")
            return redirect(url_for("register"))

        if password != confirm:
            flash("Passwords do not match.", "danger")
            return redirect(url_for("register"))

        if len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
            return redirect(url_for("register"))

        cur = mysql.connection.cursor()

        # Check existing user
        cur.execute(
            "SELECT id FROM users WHERE username = %s OR email = %s",
            (username, email),
        )
        if cur.fetchone():
            flash("Username or email already exists.", "danger")
            cur.close()
            return redirect(url_for("register"))

        # Create user with hashed password
        hashed_pw = bcrypt.generate_password_hash(password).decode("utf-8")
        cur.execute(
            "INSERT INTO users (username, email, password_hash) VALUES (%s, %s, %s)",
            (username, email, hashed_pw),
        )
        mysql.connection.commit()
        cur.close()

        flash("Registration successful! Please log in.", "success")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    """User login page."""
    if current_user.is_authenticated:
        return redirect(url_for("chat_page"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        if not username or not password:
            flash("Please fill in all fields.", "danger")
            return redirect(url_for("login"))

        cur = mysql.connection.cursor()
        cur.execute(
            "SELECT id, username, email, password_hash FROM users WHERE username = %s",
            (username,),
        )
        row = cur.fetchone()
        cur.close()

        if row and bcrypt.check_password_hash(row["password_hash"], password):
            user = User(row["id"], row["username"], row["email"])
            login_user(user)
            flash(f"Welcome back, {user.username}!", "success")
            return redirect(url_for("chat_page"))
        else:
            flash("Invalid username or password.", "danger")
            return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    """Log the user out."""
    logout_user()
    flash("You have been logged out.", "info")
    return redirect(url_for("login"))


# ============================================
# Chat / Main Application
# ============================================
@app.route("/chat")
@login_required
def chat_page():
    """Render the main chat interface with document sidebar."""
    # Fetch user's uploaded documents
    cur = mysql.connection.cursor()
    cur.execute(
        "SELECT id, filename, file_type, chunk_count, uploaded_at "
        "FROM documents WHERE user_id = %s ORDER BY uploaded_at DESC",
        (current_user.id,),
    )
    documents = cur.fetchall()

    # Fetch chat history
    cur.execute(
        "SELECT question, answer, created_at "
        "FROM chat_history WHERE user_id = %s ORDER BY created_at ASC",
        (current_user.id,),
    )
    history = cur.fetchall()
    cur.close()

    return render_template(
        "index.html",
        documents=documents,
        history=history,
        username=current_user.username,
    )


# ============================================
# Upload Route
# ============================================
@app.route("/upload", methods=["POST"])
@login_required
def upload():
    """Handle file upload → chunk → embed → upsert to Pinecone."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Only PDF and TXT files are allowed."}), 400

    try:
        # Save the file temporarily
        filename = secure_filename(file.filename)
        unique_name = f"{uuid.uuid4().hex}_{filename}"
        filepath = os.path.join(UPLOAD_FOLDER, unique_name)
        file.save(filepath)

        # Load and split the document into chunks
        chunks = load_and_split_document(filepath)

        if not chunks:
            os.remove(filepath)
            return jsonify({"error": "No content could be extracted from the file."}), 400

        # Upsert to Pinecone via LangChain
        namespace = get_user_namespace(current_user.id)
        vectorstore = PineconeVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            index_name=PINECONE_INDEX_NAME,
            namespace=namespace,
        )

        # Record in MySQL
        file_ext = filename.rsplit(".", 1)[1].lower()
        cur = mysql.connection.cursor()
        cur.execute(
            "INSERT INTO documents (user_id, filename, file_type, chunk_count, pinecone_namespace) "
            "VALUES (%s, %s, %s, %s, %s)",
            (current_user.id, filename, file_ext, len(chunks), namespace),
        )
        mysql.connection.commit()
        cur.close()

        # Clean up the temp file
        os.remove(filepath)

        return jsonify({
            "success": True,
            "message": f"'{filename}' uploaded successfully!",
            "filename": filename,
            "chunks": len(chunks),
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Upload failed: {str(e)}"}), 500


# ============================================
# Chat API Route
# ============================================
@app.route("/chat", methods=["POST"])
@login_required
def chat_api():
    """Handle a chat query: retrieve context from Pinecone → Groq generates answer."""
    data = request.get_json()
    question = data.get("question", "").strip()

    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        namespace = get_user_namespace(current_user.id)

        # Build a retriever from the user's Pinecone namespace
        vectorstore = PineconeVectorStore(
            index=pinecone_index,
            embedding=embeddings,
            namespace=namespace,
        )
        retriever = vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4},
        )

        # Retrieve relevant context
        relevant_docs = retriever.invoke(question)

        if not relevant_docs:
            context = "No relevant documents found. Answer based on your general knowledge and state that no uploaded documents matched the query."
        else:
            context = "\n\n---\n\n".join([doc.page_content for doc in relevant_docs])

        # Build the prompt
        system_prompt = (
            "You are a helpful AI assistant for a RAG application. "
            "Use the following retrieved context to answer the user's question accurately. "
            "If the context doesn't contain enough information, say so honestly. "
            "Always be concise and well-structured in your answers.\n\n"
            f"### Retrieved Context:\n{context}"
        )

        # Call Groq via LangChain
        from langchain_core.messages import SystemMessage, HumanMessage

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=question),
        ]
        response = llm.invoke(messages)
        answer = response.content

        # Save to chat history
        cur = mysql.connection.cursor()
        cur.execute(
            "INSERT INTO chat_history (user_id, question, answer) VALUES (%s, %s, %s)",
            (current_user.id, question, answer),
        )
        mysql.connection.commit()
        cur.close()

        # Gather source info
        sources = []
        for doc in relevant_docs:
            source = doc.metadata.get("source", "Unknown")
            sources.append(os.path.basename(source))

        return jsonify({
            "answer": answer,
            "sources": list(set(sources)),
            "chunks_used": len(relevant_docs),
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Chat failed: {str(e)}"}), 500


# ============================================
# Delete Document Route
# ============================================
@app.route("/delete_document/<int:doc_id>", methods=["POST"])
@login_required
def delete_document(doc_id):
    """Delete a document record and its vectors from Pinecone."""
    try:
        cur = mysql.connection.cursor()
        cur.execute(
            "SELECT id, filename, pinecone_namespace FROM documents "
            "WHERE id = %s AND user_id = %s",
            (doc_id, current_user.id),
        )
        doc = cur.fetchone()

        if not doc:
            return jsonify({"error": "Document not found."}), 404

        # Delete from MySQL
        cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
        mysql.connection.commit()
        cur.close()

        return jsonify({
            "success": True,
            "message": f"'{doc['filename']}' deleted successfully.",
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": f"Delete failed: {str(e)}"}), 500


# ============================================
# Clear Chat History
# ============================================
@app.route("/clear_history", methods=["POST"])
@login_required
def clear_history():
    """Clear the user's chat history."""
    try:
        cur = mysql.connection.cursor()
        cur.execute("DELETE FROM chat_history WHERE user_id = %s", (current_user.id,))
        mysql.connection.commit()
        cur.close()
        return jsonify({"success": True, "message": "Chat history cleared."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ============================================
# Run
# ============================================
if __name__ == "__main__":
    app.run(debug=True, port=5000)
