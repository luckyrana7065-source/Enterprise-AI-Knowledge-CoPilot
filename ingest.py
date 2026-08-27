import argparse
from app.rag import index_documents

parser = argparse.ArgumentParser(description="Index knowledge-base documents into Chroma.")
parser.add_argument("--reset", action="store_true", help="Reset the local collection before indexing.")
parser.add_argument("--data-dir", default="data", help="Directory containing PDF/Markdown/TXT files.")
args = parser.parse_args()

count = index_documents(args.data_dir, reset=args.reset)
print(f"Indexed {count} chunks from {args.data_dir}/")
