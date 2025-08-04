import os
import sys
import yaml
import requests
import argparse

from llama_index.core import Settings, VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from prompt_templates import *
from llama_index.core.node_parser import HierarchicalNodeParser
from llama_index.core.postprocessor import SimilarityPostprocessor


from pymilvus import Collection, connections
from pathlib import Path

# ------------- CONFIG LOADER -------------
def load_config(config_file):
    if not os.path.exists(config_file):
        print(f"⚠️ Config file '{config_file}' not found, using defaults.")
        return {}

    with open(config_file, "r") as f:
        config = yaml.safe_load(f)
    print(f"✅ Loaded config from '{config_file}'")
    return config


# ------------- OLLAMA QUERY -------------
def query_ollama(prompt, llama_url, llama_model):
    res = requests.post(
        llama_url,
        json={
            "model": llama_model,
            "prompt": prompt,
            "stream": False
        }
    )
    res.raise_for_status()
    return res.json()["response"].strip()

# ------------- INIT MILUVS -------------
def init_or_load_index(
    documents,
    milvus_collection: str,
    vector_dim: int,
    milvus_host: str = "localhost",
    milvus_port: str = "19530",
    overwrite: bool = False,
    node_parser=None,
    persist_dir: str = "./storage"
):
    # --- Connect to Milvus ---
    connections.connect(host=milvus_host, port=milvus_port)

    # --- Setup vector store ---
    vector_store = MilvusVectorStore(
        collection_name=milvus_collection,
        dim=vector_dim,
        overwrite=overwrite
    )

    if overwrite:
        # --- Index from documents ---
        if node_parser is None:
            raise ValueError("You must provide a `node_parser` to index documents.")

        nodes = node_parser.get_nodes_from_documents(documents)
        print(f"📌 Indexing and storing {len(nodes)} chunks to Milvus...")
        
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        index = VectorStoreIndex(
            nodes,
            vector_store=vector_store,
            storage_context=storage_context,
            show_progress=True
        )

        # Persist index metadata for future use
        index.storage_context.persist(persist_dir)
    else:
        # --- Load from existing persisted metadata ---
        print(f"Loading index from Vector store...")
        storage_context = StorageContext.from_defaults(vector_store=vector_store, persist_dir=persist_dir)
        index = load_index_from_storage(storage_context, vector_store=vector_store)

    # --- Optional: Report number of vectors ---
    try:
        collection = Collection(milvus_collection)
        collection.load()
        print(f"Milvus collection loaded: {milvus_collection}")
        print(f"Number of stored chunks (vectors): {collection.num_entities}")
    except Exception as e:
        print("⚠️ Could not read collection from Milvus:\n", e)

    return index



# ------------- MAIN -------------
def main():
    # --- CLI: optional config override ---
    parser = argparse.ArgumentParser(description="Minimal RAG pipeline with Llama + Milvus")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML config file (default: config.yaml)"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    
    debug = config.get("debug", False)

    llama_url = config.get("llama_url", "http://localhost:11434/api/generate")
    llama_model = config.get("llama_model", "llama3.2")

    milvus_conf = config.get("milvus", {})
    milvus_host = milvus_conf.get("host", "localhost")
    milvus_port = milvus_conf.get("port", 19530)
    milvus_collection = milvus_conf.get("collection_name", "rag_docs")
    milvus_overwrite = milvus_conf.get("overwrite", True)
    vector_dim = milvus_conf.get("dim", 384)

    embedding_model = config.get("embedding_model", "BAAI/bge-small-en-v1.5")
    chunk_size = config.get("chunk_size", 512)
    chunk_overlap = config.get("chunk_overlap", 64)
    cutoff_score = config.get("cutoff_score", 0.1)
    top_k = config.get("top_k", 5)

    docs_dir = config.get("docs_dir", "cleaned_md")
    if not os.path.exists(docs_dir):
        print(f"❌ Documents directory '{docs_dir}' does not exist.")
        sys.exit(1)

    # --- Setup embedding ---
    #Settings.embed_model = LangchainEmbedding(
    #    HuggingFaceEmbeddings(model_name=embedding_model)
    #)
    Settings.embed_model =  HuggingFaceEmbedding(model_name=embedding_model, trust_remote_code=True)
    #Settings.node_parser = HierarchicalNodeParser.from_defaults(
    #chunk_sizes=[2048, 1024, 512]
    #)
    Settings.node_parser = SimpleNodeParser.from_defaults(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    
    Settings.llm = Ollama(model= llama_model, request_timeout=120.0)
    


    print(f" Llama URL: {llama_url}")
    print(f" Llama Model: {llama_model}")
    print(f"  Docs Dir: {docs_dir}")
    print(f" Embedding: {embedding_model} | Dim: {vector_dim}")
    print(f" Milvus: {milvus_host}:{milvus_port} | Collection: {milvus_collection}")

    # --- Load documents ---
    documents = SimpleDirectoryReader(
        docs_dir, recursive=True, required_exts=[".md"]
    ).load_data()
    print(f" Loaded {len(documents)} documents")

    # --- Create index ---
    index = init_or_load_index(documents, 
                               milvus_collection, 
                               vector_dim, 
                               milvus_host, 
                               milvus_port, 
                               milvus_overwrite, 
                               Settings.node_parser)

    # --- Query loop ---
    query_engine = index.as_query_engine(similarity_top_k=top_k, 
                                         llm= Settings.llm, 
                                         text_qa_template=qa_template,
                                         refine_template=refine_template,
                                         node_postprocessors=[
                                            SimilarityPostprocessor(similarity_cutoff=cutoff_score)
                                            ],
                                         summarize_template=summarize_template,
                                         response_mode="tree_summarize")

    while True:
        question = input("\nAsk a question (or 'exit'): ").strip()
        if question is None or question == "":
            print("Received empty string, enter a question please!")
            continue
        if question.lower() == "exit":
            break
        resp = query_engine.query(question)
        print("\n🦙 Ollama says:\n", resp)
        
        if debug:
            print("\nContext:\n")
            for i, node in enumerate(resp.source_nodes):
                print(f"\n=== Retrieved Node {i} ===\n")
                print(f"Score: {node.score}")
                print(node.get_text())


if __name__ == "__main__":
    main()
