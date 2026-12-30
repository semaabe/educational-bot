# crudChroma.py
import chromadb, uuid, os, urllib.parse, asyncio, logging, time


from chromadb.errors import InvalidCollectionException
from utlis.config import DB_PATH
from databases.chroma.modelsChroma import generate_embedding
from services.getPdfs import read_hyperlinks, match_filenames_to_urls, HYPERLINKS_FILE
from utlis.pdf_helpers import extract_pdf_text
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging

logger = logging.getLogger("crudChroma")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
if not logger.hasHandlers():
    logger.addHandler(handler)

# Shared by save_pdfs (course materials) and save_pdfs_from_discord (!upload)
# so both paths produce chunks of the same size.
PDF_CHUNK_SIZE = 1000
PDF_CHUNK_OVERLAP = 200


def create_pdf_text_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size = PDF_CHUNK_SIZE,
        chunk_overlap = PDF_CHUNK_OVERLAP
    )


class CRUD():
    def __init__(self):
        self.client = chromadb.PersistentClient(path = DB_PATH)
        
    async def _find_collection(self, name):
        """The collection, or None if there is none. Unlike get_or_create, reading never adds one."""
        try:
            return await asyncio.to_thread(self.client.get_collection, str(name))
        except InvalidCollectionException:
            return None

    async def save_to_db(self, data):
        for item in data:
            collection_name, document, embedding, metadata = (
                item['collection_name'], item['document'], item['embedding'], item.get('metadata', {})
            )

            # Change collection_name to type str since it was an int, but has to
            # be a str in order to be used as a collection name
            collection_name = str(collection_name)

            # Note that collection_name is equivalent to channel_id
            collection = await asyncio.to_thread(self.client.get_or_create_collection, collection_name)

            # Handle both document types: (1) LangChain Document object, (2) plain string
            if hasattr(document, 'metadata') and hasattr(document, 'page_content'):
                # LangChain Document
                doc_id = str(document.metadata.get('id', 'unknown'))
                doc_content = document.page_content
                doc_metadata = document.metadata
            else:
                # Plain string (from Discord upload)
                doc_id = str(metadata.get('id', str(uuid.uuid4())))
                doc_content = document
                doc_metadata = metadata

            await asyncio.to_thread(
                collection.upsert,
                ids=[doc_id],
                documents=[doc_content],
                embeddings=[embedding],
                metadatas=[doc_metadata]
            )

            print(f"'{doc_content[:50]}' is added to the collection {collection_name}")

    async def get_data_by_similarity(self, collection_name, query_embedding, top_k=10):
        start = time.perf_counter()
        try:
            # Generate the embedding for the query
            print(f"Retrieving documents for the collection: {collection_name}")

            collection = await self._find_collection(collection_name)
            if collection is None:
                return {"ids": [[]], "documents": [[]], "metadatas": [[]], "distances": [[]]}
            print(f"Collection retrieved: {collection}")

            # Query the collection
            results = await asyncio.to_thread(
                collection.query,
                query_embeddings=[query_embedding],
                n_results=top_k
            )

            logging.info(f"get_data_by_similarity {collection_name} took {(time.perf_counter() - start) * 1000:.2f}ms")
            return results

        except Exception as e:
            # An empty result would look like "no material on this" to the caller.
            logging.error(f"Error with similarity search in {collection_name}: {e}")
            raise

    async def get_data_by_id(self, collection_name, ids):
        # convert ids to str
        ids = [str(id) for id in ids]
        start = time.perf_counter()
        try:
            collection = await self._find_collection(collection_name)
            if collection is None:
                return {"ids": [], "documents": [], "metadatas": []}
            results = await asyncio.to_thread(
                collection.get,
                ids=ids,
            )

            logging.info(f"get_data_by_id {collection_name} took {(time.perf_counter() - start) * 1000:.2f}ms")
            return results

        except Exception as e:
            logging.error(f"Error with retrieving data by id in {collection_name}: {e}")
            raise

    async def get_all_documents(self, collection_name):
        start = time.perf_counter()
        try:
            collection = await asyncio.to_thread(self.client.get_or_create_collection, collection_name)
            results = await asyncio.to_thread(collection.get)
            logging.info(f"get_all_documents {collection_name} took {(time.perf_counter() - start) * 1000:.2f}ms")
            return results
        except Exception as e:
            print(f"Error with retrieving all documents: {e}")
            return []
    
    async def save_pdfs(self, file_path, collection_name):
        """Chunk, embed and save every PDF in a folder.

        Returns {filename: chunk count}. Files without extractable text are
        skipped; a missing folder raises FileNotFoundError.
        """
        filenames = sorted(name for name in os.listdir(file_path) if name.lower().endswith(".pdf"))
        logging.info(f"save_pdfs: Found {len(filenames)} PDFs at {file_path}")

        stems = [os.path.splitext(name)[0] for name in filenames]
        matched_urls = match_filenames_to_urls(stems, read_hyperlinks(HYPERLINKS_FILE))

        saved = {}
        for filename, stem in zip(filenames, stems):
            text = await asyncio.to_thread(extract_pdf_text, os.path.join(file_path, filename))
            chunks = [chunk for chunk in create_pdf_text_splitter().split_text(text) if chunk.strip()]
            if not chunks:
                logging.warning(f"save_pdfs: No extractable text in {filename}, skipped")
                continue

            url, link_text = matched_urls[stem]
            title = urllib.parse.unquote(stem.replace('_', ' '))

            items = []
            for chunk_index, chunk in enumerate(chunks):
                items.append({
                    "collection_name": collection_name,
                    "document": chunk,
                    # The link text describes the file, so it helps matching
                    "embedding": await generate_embedding(f"{link_text} {chunk}" if url else chunk),
                    "metadata": {
                        "id": str(uuid.uuid4()),
                        "source": f"[{title}]({url})" if url else title,
                        "filename": filename,
                        "chunk_index": chunk_index,
                        "total_chunks": len(chunks),
                    }
                })
            await self.replace_file(collection_name, filename, items)
            saved[filename] = len(chunks)

        return saved
    
    async def save_pdfs_from_discord(self, user, collection_name, filename, text):
        """Split one uploaded PDF's text into chunks and embed each chunk.

        Returns the items to pass to save_to_db, one per chunk. Returns an
        empty list when the text has nothing to index (e.g. a scanned PDF).
        """
        print(f"Saving {filename} from {user} to collection {collection_name}")

        chunks = [
            chunk for chunk in create_pdf_text_splitter().split_text(text or "")
            if chunk.strip()
        ]

        data_to_save = []
        for chunk_index, chunk in enumerate(chunks):
            embedding = await generate_embedding(chunk)

            # Chroma metadata values must be str, int, float or bool
            metadata = {
                "id": str(uuid.uuid4()),
                "source": filename,
                "filename": filename,
                "chunk_index": chunk_index,
                "total_chunks": len(chunks),
                "uploader": str(user),
            }

            data_to_save.append({
                "collection_name": collection_name,
                "document": chunk,
                "embedding": embedding,
                "metadata": metadata
            })

        return data_to_save

    async def search_collections(self, collection_names, query_embedding, top_k=5):
        """Best (document, metadata) pairs across collections, closest first."""
        matches = []
        for name in collection_names:
            result = await self.get_data_by_similarity(name, query_embedding, top_k=top_k)
            matches.extend(zip(result["distances"][0], result["documents"][0], result["metadatas"][0]))
        matches.sort(key=lambda match: match[0])
        return [(document, metadata) for _, document, metadata in matches[:top_k]]

    async def get_file_ids(self, collection_name, filename):
        """Ids of the chunks already stored for one file."""
        collection = await asyncio.to_thread(self.client.get_or_create_collection, str(collection_name))
        stored = await asyncio.to_thread(collection.get, where={"filename": filename}, include=[])
        return stored["ids"]

    async def replace_file(self, collection_name, filename, items):
        """Save a file's chunks and drop those of its previous version.

        The previous version is removed only once every new chunk is saved. If
        saving fails, the new chunks are removed and the old ones are kept.
        """
        old_ids = await self.get_file_ids(collection_name, filename)
        try:
            await self.save_to_db(items)
        except Exception:
            try:
                await self.delete_documents(collection_name, [item["metadata"]["id"] for item in items])
            except Exception as cleanup_error:
                logging.error(f"Failed to roll back chunks of {filename}: {cleanup_error}")
            raise
        await self.delete_documents(collection_name, old_ids)

    async def delete_documents(self, collection_name, ids):
        """Remove documents by id."""
        if not ids:
            return
        collection = await asyncio.to_thread(self.client.get_or_create_collection, str(collection_name))
        await asyncio.to_thread(collection.delete, ids=[str(id) for id in ids])

    async def get_collection_info(self, name: str):
        # Get information aboput a part icualr collection 
        try:
            collection = self.client.get_collection(name)
            count = collection.count()
            metadata = collection.metadata or {}

            # Get a sample of document IDs (or other identifying info)
            docs = collection.get(limit=3)  # Adjust as needed; may need to use your DB's API
            sample_docs = docs.get("ids", []) if docs else []

            return {
                "name": collection.name,
                "description": metadata.get("description"),
                "metadata": metadata,
                "document_count": count,
                "created_at": metadata.get("created_at"),
                "sample_documents": sample_docs  # Add this line
            }

        except InvalidCollectionException:
            return {"error": f"Collection '{name}' not found"}
        except Exception as e:
            logging.error(f"Error getting collection info for '{name}': {e}")
            raise

    # Collection Management Methods
    async def create_collection(self, name: str, description: str = None, metadata = None):
        """Create a new collection explicitly"""
        try:
            # Check if collection already exists
            try:
                existing_collection = self.client.get_collection(name)
                if existing_collection:
                    return {"error": f"Collection '{name}' already exists"}
            except:
                # Collection doesn't exist yet, that's expected - proceed to create
                pass

            # Create the collection
            collection = self.client.create_collection(
                name=name,
                metadata={"description": description, **(metadata or {})}
            )
            
            print(f"Collection '{name}' created successfully")
            return {"message": f"Collection '{name}' created successfully", "collection": collection}
            
        except Exception as e:
            print(f"Error creating collection '{name}': {e}")
            return {"error": str(e)}
    
    async def delete_collection(self, name: str):
        """Deletes a collection"""
        try:
            await asyncio.to_thread(self.client.get_collection, name)
            await asyncio.to_thread(self.client.delete_collection, name)
        except InvalidCollectionException:
            return {"error": f"Collection '{name}' not found"}
        except Exception as e:
            logging.error(f"Error deleting collection '{name}': {e}")
            raise
        logging.info(f"Collection '{name}' deleted successfully")
        return {"message": f"Collection '{name}' deleted successfully"}

    async def describe_collection(self, name: str, description: str):
        """Give a collection a description if it has none.

        Questions are only matched to collections that have one.
        """
        collection = await asyncio.to_thread(self.client.get_collection, name)
        metadata = collection.metadata or {}
        if not metadata.get("description"):
            await asyncio.to_thread(collection.modify, metadata={**metadata, "description": description})

    async def list_collections(self) -> list[dict]:
        """Return all collections with normalized metadata."""
        try:
            collections = await asyncio.to_thread(
                self.client.list_collections
            )

            collection_list = []

            for collection in collections:
                metadata = collection.metadata or {}

                document_count = await asyncio.to_thread(
                    collection.count
                )

                collection_list.append({
                    "name": collection.name,
                    "description": metadata.get("description"),
                    "metadata": metadata,
                    "document_count": document_count,
                    "created_at": metadata.get("created_at"),
                })

            return collection_list

        except Exception as e:
            # An empty list would look like "no courses yet" to the caller.
            logging.exception("Error listing collections: %s", e)
            raise
