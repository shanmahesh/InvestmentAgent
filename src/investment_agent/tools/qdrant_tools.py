"""Investment RAG tool aligned with notebook implementation."""

import os
import json
import math
import numpy as np
from typing import List, Dict, Any, Optional
from collections import Counter
from langchain_core.tools import tool
from qdrant_client import QdrantClient, models
from openai import OpenAI


class InvestmentRAG:
    """Investment RAG system matching the notebook implementation."""
    
    def __init__(self):
        """Initialize RAG system with notebook configuration."""
        # Configuration from notebook
        self.collection_name = "Investment_AI_Collection"
        self.qdrant_url = os.getenv("QDRANT_URL")
        self.qdrant_api_key = os.getenv("QDRANT_API_KEY")
        self.openai_api_key = os.getenv("OPENAI_API_KEY_C") or os.getenv("OPENAI_API_KEY")
        
        # Initialize clients
        self.qdrant_client = QdrantClient(url=self.qdrant_url, api_key=self.qdrant_api_key)
        self.openai_client = OpenAI(api_key=self.openai_api_key)
        
        # Load TF-IDF vocabulary (if available)
        self.tfidf_meta = self._load_tfidf_vocab()
        
        # Stopwords and tokenization (from notebook)
        self.stopword_set = {'the','and','of','to','in','for','on','at','by','or','an','be','is','are','with','as','that','this','from','it','will','its','we','our','a'}
    
    def _load_tfidf_vocab(self, path=None):
        """Load persisted TF-IDF vocabulary."""
        if path is None:
            # Try multiple possible locations matching notebook structure
            possible_paths = [
                'data/indexes/tfidf_v1.json',
                '/Users/mahesh.shanmugasundaram/Library/CloudStorage/OneDrive-CDKGlobalLLC/Documents/repos/InvestmentAgent/data/indexes/tfidf_v1.json',
                'data/tfidf_v1.json'
            ]
        else:
            possible_paths = [path]
        
        for vocab_path in possible_paths:
            try:
                with open(vocab_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                print(f"Loaded TF-IDF vocab from {vocab_path}: {len(meta['vocab_index'])} terms")
                return meta
            except FileNotFoundError:
                continue
            except Exception as e:
                print(f"Error loading TF-IDF vocab from {vocab_path}: {e}")
                continue
        
        print("Warning: Could not load TF-IDF vocab from any location. Sparse search will be disabled.")
        return None
    
    def _tokenize_basic(self, text: str):
        """Basic tokenization matching notebook implementation."""
        import re
        return [t for t in re.findall(r"[A-Za-z][A-Za-z0-9$%]*", text.lower()) if t not in self.stopword_set]
    
    def _openai_embed(self, text: str, model: str):
        """Generate embedding using OpenAI API."""
        result = self.openai_client.embeddings.create(model=model, input=text)
        return result.data[0].embedding
    
    def _cosine_similarity(self, vec1, vec2):
        """Calculate cosine similarity between vectors."""
        if not vec1 or not vec2:
            return 0.0
        v1, v2 = np.array(vec1), np.array(vec2)
        return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    
    def _build_query_sparse(self, text: str, max_terms=128):
        """Convert query to sparse TF-IDF vector."""
        if not self.tfidf_meta:
            return {'indices': [], 'values': []}
        
        vocab = self.tfidf_meta['vocab_index']
        df = self.tfidf_meta['df']
        doc_count = self.tfidf_meta['doc_count']
        
        tokens = self._tokenize_basic(text)
        counts = Counter(tokens)
        total = sum(counts.values()) or 1
        
        scored = []
        for token, count in counts.items():
            if token not in vocab:
                continue
            tf = count / total
            idf = math.log((1 + doc_count) / (1 + df.get(token, 0))) + 1
            scored.append((vocab[token], tf * idf))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        scored = scored[:max_terms]
        
        return {
            'indices': [i for i, _ in scored],
            'values': [v for _, v in scored]
        }
    
    def hybrid_search(
        self, 
        query: str, 
        top_k: int = 6,
        company_filter: Optional[str] = None,
        candidate_multiplier: int = 4,
        alpha_sparse: float = 0.35,
        alpha_dense: float = 0.65,
        rerank_weight: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        HYBRID SEARCH WITH DENSE + SPARSE + RERANKING
        
        Advanced multi-stage search pipeline matching notebook implementation:
        1. Dense semantic search (text-embedding-3-small)
        2. Sparse TF-IDF search for keyword matching
        3. Score fusion (weighted combination)
        4. Precision reranking (text-embedding-3-large)
        
        Args:
            query: User search query
            top_k: Final number of results to return
            company_filter: Optional company ticker to filter results
            candidate_multiplier: Expand search to (top_k * multiplier) for reranking
            alpha_sparse: Weight for sparse search scores
            alpha_dense: Weight for dense search scores  
            rerank_weight: How much to weight reranking vs initial scores
        
        Returns:
            List of ranked results with snippets and context paths
        """
        print(f"[?] Searching for: '{query}' (hybrid dense + sparse + rerank)")
        
        # Generate embeddings for dense search
        dense_small = self._openai_embed(query, "text-embedding-3-small")
        dense_large = self._openai_embed(query, "text-embedding-3-large")
        
        # Generate sparse vector for TF-IDF search  
        sparse_query = self._build_query_sparse(query)
        
        # Search with expanded candidate set for reranking
        limit = top_k * candidate_multiplier
        
        # Use query_points for hybrid search (correct sparse vector approach)
        hits = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(
                indices=sparse_query['indices'],
                values=sparse_query['values']
            ),
            using="tfidf",
            limit=limit,
            with_payload=True,
            with_vectors=["embedding_retrieve","embedding_rerank"],
        ).points
        
        if not hits: 
            print("[!] No results found")
            return []
        
        # Reranking with dense + sparse + rerank scoring
        rescored = []
        for h in hits:
            payload = h.payload
            
            # Apply company filter if specified
            if company_filter and payload.get('ticker', '').lower() != company_filter.lower():
                continue
            
            retrieve_vec = h.vector.get("embedding_retrieve") if isinstance(h.vector, dict) else None
            rerank_vec = h.vector.get("embedding_rerank") if isinstance(h.vector, dict) else None
            
            # Calculate dense score
            dense_score = self._cosine_similarity(dense_small, retrieve_vec) if retrieve_vec else 0.0
            
            # Use sparse score from initial query
            sparse_score = h.score if hasattr(h, 'score') else 0.0
            
            # Fuse dense + sparse scores
            fused_score = alpha_dense * dense_score + alpha_sparse * sparse_score
            
            # Apply precision reranking if available
            if rerank_vec is not None:
                rerank_score = self._cosine_similarity(dense_large, rerank_vec)
                final_score = (1 - rerank_weight) * fused_score + rerank_weight * rerank_score
            else:
                final_score = fused_score
            
            rescored.append((final_score, h))
        
        # Sort by final score and format results
        rescored.sort(key=lambda x:x[0], reverse=True)
        final = [h for _,h in rescored[:top_k]]
        
        # Format results with context
        results = []
        for h in final:
            payload = h.payload
            txt = payload.get('text','')
            path = payload.get('metadata',{}).get('path')
            path_str = ' > '.join(path[-3:]) if path else ''
            
            results.append({
                'id': h.id,
                'score': rescored[final.index(h)][0] if final.index(h) < len(rescored) else 0.0,
                'content': txt,
                'company': payload.get('company', ''),
                'ticker': payload.get('ticker', ''),
                'document_type': payload.get('document_type', ''),
                'chunk_type': payload.get('chunk_type', ''),
                'path': path_str,
                'metadata': payload.get('metadata', {}),
                'snippet': txt[:260] + ('...' if len(txt) > 260 else ''),
                'path_tail': path_str,
                'score_raw': round(h.score if hasattr(h, 'score') else 0.0, 5)
            })
        
        print(f"v Found {len(results)} relevant results")
        return results
    
    def generate_answer(self, question: str, top_k: int = 6, company_filter: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate comprehensive investment answer with citations.
        
        This matches the hierarchical_answer function from the notebook.
        """
        # Get search results
        search_results = self.hybrid_search(question, top_k=top_k, company_filter=company_filter)
        
        if not search_results:
            return {
                'question': question,
                'answer': 'No relevant information found in the document corpus.',
                'sources': [],
                'context': ''
            }
        
        # Build context with source markers
        context_parts = []
        sources = []
        
        for idx, result in enumerate(search_results, 1):
            sources.append({
                'source_id': idx,
                'chunk_type': result['chunk_type'],
                'company': result['company'],
                'ticker': result['ticker'],
                'document_type': result['document_type'],
                'path': result['path']
            })
            print(result)
            
            snippet = result['content'][:500] + ('...' if len(result['content']) > 500 else '')
            context_parts.append(
                f"[Source {idx} | {result['chunk_type']} | {result['company']} ({result['ticker']}) | {result['path']}]\n{snippet}"
            )
        
        context_text = "\n\n".join(context_parts)
        
        # Investment-focused prompt
        prompt = f"""You are an expert investment research assistant analyzing financial documents.
Use ONLY the provided sources to answer the question.
If information is insufficient, state this explicitly.
Always cite sources using brackets like [Source 2].

Question: {question}

Sources:
{context_text}

Provide a comprehensive analysis including:
1. Direct answer to the question
2. Key quantitative metrics (if available)
3. Risk factors or uncertainties (if mentioned)
4. Investment implications (if relevant)
5. Sources used

Be precise, factual, and investment-focused in your response."""
        
        # Generate answer
        try:
            completion = self.openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are an expert investment research assistant. Answer strictly from provided sources; do not fabricate information."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.15,
                max_tokens=1200,
            )
            answer = completion.choices[0].message.content
        except Exception as e:
            answer = f"Error generating answer: {str(e)}"
        
        return {
            'question': question,
            'answer': answer,
            'sources': sources,
            'context': context_text
        }


# Global RAG instance
_rag_instance = None

def get_rag_instance() -> InvestmentRAG:
    """Get or create global RAG instance."""
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = InvestmentRAG()
    return _rag_instance


@tool
def investment_research_qa(
    question: str,
    ticker: str = 'TSLA',
    max_sources: int = 6
) -> str:
    """
    Investment research Q&A using advanced RAG pipeline.
    
    This tool provides comprehensive investment research answers by searching
    through financial documents using hybrid search (dense + sparse + reranking)
    and generating detailed, cited responses.
    
    Args:
        question: Investment research question 
        ticker: Optional company ticker to focus search (e.g., "TSLA", "AAPL")
        max_sources: Maximum number of source documents to use (default: 6)
    
    Returns:
        Comprehensive answer with source citations and investment analysis
        
    Example:
        investment_research_qa(
            question="What are Tesla's key financial strengths and growth opportunities?",
            ticker="TSLA"
        )
    """
    rag = get_rag_instance()
    
    try:
        result = rag.generate_answer(
            question=question,
            top_k=max_sources,
            company_filter=ticker
        )
        
        # Format response
        response_parts = [
            f"**Question:** {result['question']}",
            "",
            f"**Answer:**",
            result['answer'],
            "",
            f"**Sources Used ({len(result['sources'])}):**"
        ]
        
        for source in result['sources']:
            response_parts.append(
                f"• Source {source['source_id']}: {source['chunk_type']} from "
                f"{source['company']} ({source['ticker']}) - {source['document_type']}"
            )
        
        return "\n".join(response_parts)
        
    except Exception as e:
        return f"Error in investment research: {str(e)}"
