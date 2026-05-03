import json
from pathlib import Path

from classifier import classify_request_type, decide_status
from indexer import build_index, load_index
from ingestion import list_known_companies
from models import AgentResponse, Query
from rewriter import rewrite_justification, rewrite_response
from retriever import retrieve
from synthesizer import build_response


class SupportAgent:
    def __init__(self, data_dir: str | Path, index_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self.index_dir = Path(index_dir)
        self.indexes: dict[str, tuple[object, object, list[object]]] = {}
        self.known_companies = list_known_companies(self.data_dir)
        self.load_all_indexes()

    def load_all_indexes(self) -> None:
        for company in self.known_companies:
            loaded = load_index(self.index_dir, company)
            if loaded is None:
                build_index(self.data_dir, self.index_dir, company)
                loaded = load_index(self.index_dir, company)

            if loaded is not None:
                self.indexes[company] = loaded
            else:
                print(f"Warning: index unavailable for company '{company}'.")

    def process(self, query: Query) -> AgentResponse:
        searchable_query = f"{query.subject} {query.issue}".strip()
        company_known = query.company in self.indexes
        top_results: list[tuple[object, float]] = []

        if company_known:
            faiss_index, bm25, chunks = self.indexes[query.company]
            top_results = retrieve(searchable_query, faiss_index, bm25, chunks)

        request_type = classify_request_type(query.issue, query.subject)
        status, status_reason = decide_status(request_type, top_results, company_known)
        response_text, product_area = build_response(
            query.issue, top_results, status, request_type
        )
        response_text = rewrite_response(response_text, status, request_type)
        n_results = len(top_results)
        best_score = float(top_results[0][1]) if top_results else None
        score_str = f"{best_score:.3f}" if best_score is not None else "n/a"
        if n_results == 0:
            retrieval_summary = "No relevant documentation was found."
        else:
            retrieval_summary = (
                f"Found {n_results} relevant documentation matches (best score {score_str})."
            )

        justification_template = (
            f"We classified this as a {request_type} and routed it to {product_area}. "
            f"{retrieval_summary} "
            f"{status_reason} "
            "The response is grounded in the retrieved documentation."
        )
        justification = rewrite_justification(
            justification_template,
            status=status,
            request_type=request_type,
            product_area=product_area,
            n_results=n_results,
            best_score=best_score,
        )

        return AgentResponse(
            status=status,
            product_area=product_area,
            response=response_text,
            justification=justification,
            request_type=request_type,
        )

    def process_json(self, raw_json: str) -> str:
        try:
            payload = json.loads(raw_json)
            query = Query.model_validate(payload)
        except Exception as exc:
            error_response = AgentResponse(
                status="Escalated",
                product_area="general",
                response="Could not parse the input query. Please verify the JSON format.",
                justification=f"Parsing/validation error: {exc}",
                request_type="invalid",
            )
            return error_response.model_dump_json(indent=2)

        result = self.process(query)
        return result.model_dump_json(indent=2)
