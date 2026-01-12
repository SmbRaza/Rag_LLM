import os
import zipfile
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, Docx2txtLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from uuid import uuid4
from langchain_community.llms import HuggingFaceEndpoint
from langchain.chains import RetrievalQA

BASE_DIR = Path("C:/Users/syedm/Rag_LLM")
DATA_DIR = BASE_DIR / "data"
ZIP_FILE = DATA_DIR / "LGSI DP Course Responses.zip"
EXTRACT_DIR = DATA_DIR / "LGSI DP Course Responses"
VECTORSTORE_DIR = DATA_DIR / "vector_store_nomic"
ENV_PATH = BASE_DIR / "env" / ".env"

os.chdir(DATA_DIR)
print("Working directory:", os.getcwd())

load_dotenv(ENV_PATH)
HUGGING_FACE_API_KEY = os.getenv("HUGGING_FACE_API_KEY")

if not EXTRACT_DIR.exists():
    if not ZIP_FILE.exists():
        raise FileNotFoundError(f"ZIP not found: {ZIP_FILE}")

    print("Extracting ZIP...")
    with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)
    print("Extraction complete.")
else:
    print("ZIP already extracted.")

def load_documents(folder: Path):
    documents = []

    pdfs = DirectoryLoader(
        folder.as_posix(),
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )
    documents.extend(pdfs.load())

    docs = DirectoryLoader(
        folder.as_posix(),
        glob="**/*.docx",
        loader_cls=Docx2txtLoader
    )
    documents.extend(docs.load())

    print(f"Loaded {len(documents)} documents")
    return documents



embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


def clean_documents(documents):
    cleaned = []
    for d in documents:
        if d.page_content and d.page_content.strip():
            cleaned.append(d)
    print(f"Cleaned documents: {len(cleaned)} / {len(documents)}")
    return cleaned

# documents = clean_documents(load_documents(EXTRACT_DIR))


vector_store = Chroma(
    persist_directory=VECTORSTORE_DIR.as_posix(),
    embedding_function=embeddings
)

# texts = [doc.page_content for doc in documents]
# metadatas = [doc.metadata for doc in documents]
# ids = [str(uuid4()) for _ in texts]

BATCH_SIZE = 64

# for i in range(0, len(texts), BATCH_SIZE):
#     batch_texts = texts[i:i + BATCH_SIZE]
#     batch_meta = metadatas[i:i + BATCH_SIZE]
#     batch_ids = ids[i:i + BATCH_SIZE]

#     vector_store.add_texts(
#         texts=batch_texts,
#         metadatas=batch_meta,
#         ids=batch_ids
#     )

#     print(f"Embedded {i} → {i + len(batch_texts)}")

# print("Vector store ready.")

vector_store = Chroma(
    persist_directory=VECTORSTORE_DIR.as_posix(),
    embedding_function=embeddings
)

print("Chunks in DB:", vector_store._collection.count())

llm = HuggingFaceEndpoint(
    repo_id="HuggingFaceH4/zephyr-7b-beta",
    huggingfacehub_api_token=HUGGING_FACE_API_KEY,
    temperature=0.3
)

qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vector_store.as_retriever(k=4),
    return_source_documents=True
)

while True:
    q = input("\nAsk a question (type exit): ")
    if q.lower() == "exit":
        break

    res = qa(q)
    print("\nANSWER:\n", res["result"])