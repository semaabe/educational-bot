from semantic_router import Route
from semantic_router.routers import SemanticRouter as AurelioSemanticRouter
from semantic_router.encoders import LocalEncoder
from semantic_router.schema import RouteChoice
import os, sys, logging, threading, asyncio

# Adding path to ensure utils and backend are detected
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from utlis.config import OPENAI_API_KEY
from backend.modelsPydantic import QueryRequest

# Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

class SemanticRouter:
    def __init__(self, crud):
        os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
        
        # Set up variables
        self.crud = crud
        self.encoder = LocalEncoder()
        self.routes = []
        self.route_layer = None
        # Routes are set from a startup thread and from requests
        self._routes_lock = threading.Lock()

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
