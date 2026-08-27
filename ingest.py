from app.rag import index_documents

if __name__ == "__main__":
    count = index_documents("data")
    print(f"Indexed {count} chunks into the local Chroma collection.")
