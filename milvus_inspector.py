from pymilvus import connections, utility, Collection

# --- CONFIG ---
MILVUS_HOST = "localhost"
MILVUS_PORT = "19530"

# --- Connect ---
connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
print(f"✅ Connected to Milvus at {MILVUS_HOST}:{MILVUS_PORT}")

# --- List collections ---
collections = utility.list_collections()

if not collections:
    print("⚠️  No collections found!")
    exit(0)

print(f"\n📂 Collections in Milvus: {collections}")

# --- Inspect each collection ---
for coll_name in collections:
    print(f"\n--- Inspecting collection: {coll_name} ---")

    # Load collection
    collection = Collection(coll_name)
    collection.load()

    # Check number of vectors
    num_entities = collection.num_entities
    print(f"   📌 Number of vectors: {num_entities}")

    # Check schema
    print("   📄 Schema:")
    for field in collection.schema.fields:
        print(f"     - {field.name}: {field.dtype}")

    # Show index info
    if collection.indexes:
        print("   🗂️  Indexes:")
        for index in collection.indexes:
            print(f"     - {index.params}")
    else:
        print("   ⚠️  No indexes found.")

collection.release()
print("\n✅ Done.")
