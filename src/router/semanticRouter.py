from semantic_router import Route
from semantic_router.routers import SemanticRouter as AurelioSemanticRouter
from semantic_router.encoders import LocalEncoder
from semantic_router.schema import RouteChoice
import os, sys, logging, inspect, threading, asyncio

# Adding path to ensure utils and backend are detected
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utlis.config import OPENAI_API_KEY
from utlis.prompts import PROMPTS
from backend.modelsPydantic import QueryRequest
from databases.chroma.modelsChroma import generate_embedding
from services.queryLangchain import fetchGptResponse
from router.utterances import UTTERANCES
from fastapi import HTTPException

from router.RouteMap import ThreadSafeMap

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
ROLE_ROUTES = {
    "student":["course_materials", "mental_support"],
    "professor":["course_materials","teaching_support"]
}

PROFILE_ROUTES_MAP={
    "course_materials":["material_info_rt"],
    "teaching_support":["progress_report","problem_solve_rt"],
    "mental_support":["mental_support_rt"]
}

class SemanticRouter:
    def __init__(self, crud):
        os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
        
        # Set up variables
        self.crud = crud
        self.encoder = LocalEncoder()
        self.route_layer_cache = {} # Cache for route layers per role
        self.response_map_cache = {} # Cache for response maps per role
        self.routes = []
        self.route_layer = None
        # Routes are set from a startup thread and from requests
        self._routes_lock = threading.Lock()

        # Define all possible route responses
        self.route_responses = {
            "material_info_rt": self.material_info_guidance,
            "progress_report": self.progress_report_guidance,
            "problem_solve_rt": self.problem_solve_guidance,
            "mental_support_rt": self.mental_support_guidance,
        }
 
    # Response functions
    async def progress_report_guidance(self, request=None):
        return "Tracking your submitted labs and reviewing feedback will help ensure steady progress."
 
    async def problem_solve_guidance(self, request=None):
        return "Let me help you work through this problem step by step."
 
    async def material_info_guidance(self, request=None):
        return "Here's the course material you requested."
 
    async def mental_support_guidance(self, request=None):
        return "I'm here to support your wellbeing. Let's talk about what's on your mind."

    def _apply_routes(self, routes):
        """Index `routes` and switch to them. Call with _routes_lock held.

        Assigning route_layer.routes does not update the index the layer
        matches against, so a new layer is built whenever the routes change.
        """
        layer = None
        if routes:
            layer = AurelioSemanticRouter(encoder=self.encoder, routes=list(routes), auto_sync="local")
        self.routes = routes
        self.route_layer = layer

    def _setup_routes(self, routes: dict):
        """Replace all routes with the given {name: utterances}."""
        # A route without utterances has nothing to match against
        router_routes = [Route(name=name, utterances=u) for name, u in routes.items() if u]
        with self._routes_lock:
            self._apply_routes(router_routes)
        names = [r.name for r in router_routes]
        logging.info(f"Successfully setup routes: {names}")
        return {"status": "routes setup", "routes": names}
    
    def add_route(self, name, utterances):
        """Add a route, replacing any existing one with the same name."""
        with self._routes_lock:
            others = [r for r in self.routes if r.name != name]
            self._apply_routes(others + [Route(name=name, utterances=utterances)])
        logging.info(f"Successfully added route: {name}")

    def remove_route(self, name):
        with self._routes_lock:
            if any(r.name == name for r in self.routes):
                self._apply_routes([r for r in self.routes if r.name != name])

    async def fallback_response(self, request=None):
        return "I'm not sure I understood that. Could you rephrase or ask something more specific?"
        
    async def generate_expert_response(self, request, collection_name, prompt_name):
        """Generates response using LLM and relevant documents"""
        query_embedding = await generate_embedding(request.query)
        collection_name = collection_name
        relevant_docs = await self.crud.get_data_by_similarity(collection_name, query_embedding, top_k=5)

        # Extract the list of documents (Chroma returns list-of-lists)
        docs = relevant_docs.get('documents', [])
        content = docs[0] if isinstance(docs, list) and len(docs) > 0 else []
        logging.info(f"Relevant messages: {content}")

        # Pass only a compact dict to the LLM to avoid sending excessive data
        answer = await fetchGptResponse(request.query, PROMPTS[prompt_name], {"relevant_documents": content})

        logging.info(f"Answer: {answer}")
        return {'answer': answer}

    async def process_query(self, request: QueryRequest, role: str = None):
        """Main entry point to process a query through the semantic router"""
        try:
            logging.info("Attempting to use route layer")
            if self.route_layer is None:
                # No course has been set up, so nothing can match
                return RouteChoice()
            route = await asyncio.to_thread(self.route_layer, request.query)
            logging.info(f"Raw route result type: {type(route)}; repr: {repr(route)}")

            # Normalize route to an object with a `name` attribute expected by the caller
            if hasattr(route, "name"):
                normalized = route
            elif isinstance(route, str):
                # router returned the matched route name as a string
                class _R: pass
                r = _R()
                r.name = route
                normalized = r
            elif isinstance(route, dict) and "name" in route:
                class _R: pass
                r = _R()
                r.name = route.get("name")
                normalized = r
            else:
                # fallback: coerce to string as the route name
                class _R: pass
                r = _R()
                r.name = str(route)
                normalized = r
            logging.info(f"Response from the route layer: {route}, original query: {request.query}")

            logging.info(f"Processed route: {normalized}")

            return normalized

        except Exception as e:
            logging.error(f"Error processing query: {request.query} | Error: {e}")
            return {"error": str(e)} 

# Factory function to create router instance
def create_router(crud):
    return SemanticRouter(crud)