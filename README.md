# CLI-Rag
A simple CLI RAG Application. Load your own Knowledgbase and have a chat about it with an LLM!

## Setup
Make sure you have `python3` installed and on your path.

1. You should probably set up a `venv` in this directory, e.g.

```bash
python -m venv venv
```

2. Don't forget to activate the venv!

```bash
source venv/bin/activate
```
or the equivalent command for your OS on whatever path you chose to put your venv into

3. installs requirements

```bash
pip install -r requirements.txt
```
this might take a while…

4. You need a running Milvus instance
A local instance can be set up with the instructions found [here](https://milvus.io/docs/install_standalone-docker.md)

It should also come with a script to spin up a container

5. You also need a running LLM
You can locally [install](https://ollama.com/download) Ollama and run it with:
```bash
ollama run <model>
```

## Configuration
Ideally create your own `config.yaml` from the given template.
Here are the keys with example values:

```yaml
#url of the running Llama instance
llama_url: "http://localhost:11434/api/generate"
#exact model type
llama_model: "llama3.2"

#milvus config
milvus:
  host: "localhost"
  port: 19530
  collection_name: "rag_docs"
  overwrite: true
  #has to match the dims of the embedding model!
  dim: 384

#model that generates the text embeddings
#some examples
#small model to get started with test data (dim: 384)
embedding_model: "BAAI/bge-small-en-v1.5"
#larger model fine-tunde for German specifically (dim: 768)
#embedding_model: danielheinz/e5-base-sts-en-de
#larger multi-lang model (dim: 1024 - supports flexible embeddings)
#embedding_model: jinaai/jina-embeddings-v3

#Chunking
chunk_size: 1024
chunk_overlap: 64

#path to the content in Markdown! format
docs_dir: "/path/to/content/md"
#how many results to retrieve
top_k: 5
#filter results with score lower than
cutoff_score: 0.2
```

## Prepare your data!
This script works with Markdown, if your data is in another format you have to convert it yourself.
If you have html pages you may use `html_to_md` to convert them to markdown format.

## Run it…
```bash
python rag_llama3_minimal.py
```

and ask away!
Type `exit` to quite or `CTRL+C/D`

## Tipps
Play around with your embedding models, chunk sizes, retrieved documets etc. to improve result accuracy.
Also try different LLMs. 