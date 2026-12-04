from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, DefaultDict, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
try:  # optional: only needed for vendor (OpenAI-compatible) endpoints
    from openai import OpenAI
except ImportError:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment,misc]

from .config import DEFAULT_EMBED_MODEL_PATH, DEFAULT_INDEX_DIR, DEFAULT_KG_PATH, DEFAULT_MODEL, LLM_ONLY_SYSTEM_PROMPT, LLM_SYSTEM_PROMPT
from .schema import CandidatePath, FileRecord, ParameterRecord, PredictionResult, RetrievalResult, TuplePath
from .text import ASCII_TOKEN_RE, expand_query_text, loose_param_key, normalize_file_name, normalize_param_code, parse_llm_json, safe_text, tokenize_text

LOGGER = logging.getLogger(__name__)


def estimate_token_count(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 2.0))


class SparseKeywordIndex:
    def __init__(self, doc_terms: Mapping[str, Counter[str]]) -> None:
        self._doc_norms: Dict[str, float] = {}
        self._idf: Dict[str, float] = {}
        self._postings: DefaultDict[str, List[Tuple[str, float]]] = defaultdict(list)

        num_docs = max(len(doc_terms), 1)
        document_frequency: Counter[str] = Counter()
        for terms in doc_terms.values():
            for term in terms.keys():
                document_frequency[term] += 1

        for term, df in document_frequency.items():
            self._idf[term] = math.log((1.0 + num_docs) / (1.0 + df)) + 1.0

        for doc_id, terms in doc_terms.items():
            weights: Dict[str, float] = {}
            norm_sq = 0.0
            for term, tf in terms.items():
                idf = self._idf.get(term)
                if idf is None:
                    continue
                weight = (1.0 + math.log(tf)) * idf
                weights[term] = weight
                norm_sq += weight * weight
            norm = math.sqrt(norm_sq) or 1.0
            self._doc_norms[doc_id] = norm
            for term, weight in weights.items():
                self._postings[term].append((doc_id, weight))

    def score_terms(self, query_terms: Counter[str]) -> Dict[str, float]:
        if not query_terms:
            return {}

        query_weights: Dict[str, float] = {}
        query_norm_sq = 0.0
        for term, tf in query_terms.items():
            idf = self._idf.get(term)
            if idf is None:
                continue
            weight = (1.0 + math.log(tf)) * idf
            query_weights[term] = weight
            query_norm_sq += weight * weight

        query_norm = math.sqrt(query_norm_sq) or 1.0
        scores: DefaultDict[str, float] = defaultdict(float)
        for term, q_weight in query_weights.items():
            for doc_id, doc_weight in self._postings.get(term, []):
                scores[doc_id] += q_weight * doc_weight

        normalized: Dict[str, float] = {}
        for doc_id, score in scores.items():
            normalized[doc_id] = score / (query_norm * self._doc_norms[doc_id])
        return normalized


class KGEntityViews:
    def __init__(
        self,
        files: Mapping[str, FileRecord],
        parameters: Mapping[Tuple[str, str], ParameterRecord],
        file_to_params: Mapping[str, List[ParameterRecord]],
    ) -> None:
        self.files = dict(files)
        self.parameters = dict(parameters)
        self.file_to_params = {file_name: list(params) for file_name, params in file_to_params.items()}
        self.file_alias_map: Dict[str, str] = {}
        self._parameter_code_map: Dict[Tuple[str, str], str] = {}

        for file_name, record in self.files.items():
            self.file_alias_map[file_name] = file_name
            self.file_alias_map[normalize_file_name(record.entity_id.split("file:", 1)[-1])] = file_name
            for alias in record.aliases:
                norm_alias = normalize_file_name(alias)
                if norm_alias and norm_alias not in self.file_alias_map:
                    self.file_alias_map[norm_alias] = file_name

        loose_seen: Dict[Tuple[str, str], Optional[str]] = {}
        for (file_name, code), record in self.parameters.items():
            norm_code = normalize_param_code(record.code)
            self._parameter_code_map[(file_name, norm_code)] = record.code
            loose = (file_name, loose_param_key(record.code))
            loose_seen[loose] = record.code if loose not in loose_seen else None
        # bracket-insensitive fallback, only where it is unambiguous inside one file
        self._parameter_loose_map = {key: value for key, value in loose_seen.items() if value is not None}

    @classmethod
    def from_kg(cls, kg: Mapping[str, Any]) -> "KGEntityViews":
        entities: Sequence[Mapping[str, Any]] = kg.get("graph", {}).get("entities", [])
        relationships: Sequence[Mapping[str, Any]] = kg.get("graph", {}).get("relationships", [])

        files: Dict[str, FileRecord] = {}
        parameters: Dict[Tuple[str, str], ParameterRecord] = {}

        for entity in entities:
            entity_type = entity.get("type")
            entity_id = safe_text(entity.get("id"))
            attrs = dict(entity.get("attributes", {}))
            if entity_type == "File":
                file_name = normalize_file_name(attrs.get("name", entity_id.split("file:", 1)[-1]))
                aliases = [file_name]
                aliases.extend(safe_text(alias) for alias in attrs.get("alias", []) if safe_text(alias))
                search_text = " ".join(
                    [
                        file_name,
                        safe_text(attrs.get("alias")),
                        safe_text(attrs.get("category")),
                        safe_text(attrs.get("description")),
                        safe_text(attrs.get("applicable_spatial_scale")),
                        safe_text(attrs.get("applicable_temporal_scale")),
                        safe_text(attrs.get("scenarios_mentioned")),
                        safe_text(attrs.get("source_reference")),
                    ]
                )
                files[file_name] = FileRecord(
                    entity_id=entity_id,
                    name=file_name,
                    aliases=aliases,
                    attributes=attrs,
                    search_text=search_text,
                )
            elif entity_type == "Parameter":
                file_name = normalize_file_name(attrs.get("parent_file"))
                code = safe_text(attrs.get("code"))
                if not file_name or not code:
                    continue
                key = (file_name, normalize_param_code(code))
                search_text = " ".join(
                    [
                        file_name,
                        code,
                        safe_text(attrs.get("full_name")),
                        safe_text(attrs.get("description")),
                        safe_text(attrs.get("units")),
                        safe_text(attrs.get("related_processes")),
                        safe_text(attrs.get("source_reference")),
                    ]
                )
                parameters[key] = ParameterRecord(
                    entity_id=entity_id,
                    file_name=file_name,
                    code=code,
                    attributes=attrs,
                    search_text=search_text,
                )

        file_to_params: Dict[str, List[ParameterRecord]] = defaultdict(list)
        linked_pairs: Set[Tuple[str, str]] = set()
        for relation in relationships:
            if relation.get("type") != "FILE_HAS_PARAMETER":
                continue
            source = safe_text(relation.get("source"))
            target = safe_text(relation.get("target"))
            if not source.startswith("file:") or not target.startswith("param:"):
                continue
            file_name = normalize_file_name(source.split("file:", 1)[-1])
            parameter: Optional[ParameterRecord] = None
            for record in parameters.values():
                if record.entity_id == target:
                    parameter = record
                    break
            if parameter is None:
                continue
            linked_pairs.add((file_name, normalize_param_code(parameter.code)))

        for key, record in parameters.items():
            if key in linked_pairs or key[0] in files:
                file_to_params[key[0]].append(record)

        for param_list in file_to_params.values():
            param_list.sort(key=lambda item: item.code)

        return cls(files=files, parameters=parameters, file_to_params=file_to_params)

    def canonicalize_file(self, file_name: str) -> str:
        """Map a file string to its canonical graph name.

        Besides exact names and aliases, common notations of extension-type files are
        accepted: ``bsn`` / ``*.bsn`` / ``basins.bsn`` -> ``.BSN``. ``OUTPUT.*`` names are
        never rewritten, so a non-existent output file stays non-existent.
        """
        norm = normalize_file_name(file_name)
        if norm in self.file_alias_map:
            return self.file_alias_map[norm]
        if norm and "." not in norm:
            dotted = normalize_file_name("." + norm)
            if dotted in self.files:
                return dotted
        if norm.startswith(".") and norm[1:] in self.files:
            return norm[1:]
        if "." in norm and not norm.startswith("."):
            stem, _, ext = norm.rpartition(".")
            if stem != "OUTPUT" and "." not in stem and ("." + ext) in self.files and ext != "DAT":
                return "." + ext
        return norm

    def canonicalize_tuple(self, file_name: str, parameter: str) -> TuplePath:
        canonical_file = self.canonicalize_file(file_name)
        norm_param = normalize_param_code(parameter)
        canonical_param = self._parameter_code_map.get((canonical_file, norm_param))
        if canonical_param is None:
            canonical_param = self._parameter_loose_map.get((canonical_file, loose_param_key(parameter)), parameter)
        return TuplePath(file=canonical_file, parameter=canonical_param)

    def tuple_exists(self, path: TuplePath) -> bool:
        key = (self.canonicalize_file(path.file), normalize_param_code(path.parameter))
        return key in self.parameters


class SWATQAPredictor:
    def __init__(
        self,
        kg_path: Path = DEFAULT_KG_PATH,
        index_dir: Path = DEFAULT_INDEX_DIR,
        embed_model_path: Path = DEFAULT_EMBED_MODEL_PATH,
        retrieval_backend: str = "sparse",
        retrieval_strategy: str = "hierarchical",
    ) -> None:
        if retrieval_strategy not in {"hierarchical", "flat"}:
            raise ValueError("retrieval_strategy must be 'hierarchical' or 'flat'.")
        self.kg_path = kg_path
        self.index_dir = index_dir
        self.embed_model_path = embed_model_path
        self.retrieval_backend = retrieval_backend
        self.retrieval_strategy = retrieval_strategy
        with kg_path.open("r", encoding="utf-8") as handle:
            self.kg = json.load(handle)
        self.views = KGEntityViews.from_kg(self.kg)

        self._file_index = SparseKeywordIndex(
            {file_name: tokenize_text(record.search_text) for file_name, record in self.views.files.items()}
        )
        self._parameter_index = SparseKeywordIndex(
            {
                f"{file_name}::{norm_code}": tokenize_text(record.search_text)
                for (file_name, norm_code), record in self.views.parameters.items()
            }
        )
        self._file_entity_id_to_name = {
            record.entity_id: file_name for file_name, record in self.views.files.items()
        }
        self._param_entity_id_to_key = {
            record.entity_id: key for key, record in self.views.parameters.items()
        }
        self._dense_probe_completed = False
        self._dense_importable = False
        self._dense_indices_loaded = False
        self._dense_encoder_attempted = False
        self._dense_encoder = None
        self._file_dense_index = None
        self._param_dense_index = None
        self._dense_encoder_lock = threading.Lock()
        self._load_dense_indices()
        LOGGER.info(
            "Loaded KG from %s with %d files and %d parameters",
            kg_path,
            len(self.views.files),
            len(self.views.parameters),
        )

    def _load_dense_indices(self) -> None:
        if self.retrieval_backend not in {"auto", "dense"}:
            return
        file_index_path = self.index_dir / "file_embeddings.npz"
        param_index_path = self.index_dir / "parameter_embeddings.npz"
        if not file_index_path.exists() or not param_index_path.exists():
            LOGGER.info("Dense index files not found under %s; sparse retrieval will be used.", self.index_dir)
            return
        try:
            from kg_embeddings import EntityEmbeddingIndex

            self._file_dense_index = EntityEmbeddingIndex.load(file_index_path)
            self._param_dense_index = EntityEmbeddingIndex.load(param_index_path)
            self._dense_indices_loaded = True
            LOGGER.info(
                "Loaded dense indexes from %s (%d file vectors, %d parameter vectors)",
                self.index_dir,
                len(self._file_dense_index.ids),
                len(self._param_dense_index.ids),
            )
        except Exception as exc:
            LOGGER.warning("Failed to load dense indexes from %s: %r", self.index_dir, exc)

    def _probe_sentence_transformers(self) -> bool:
        if self._dense_probe_completed:
            return self._dense_importable
        self._dense_probe_completed = True
        if not self._dense_indices_loaded:
            self._dense_importable = False
            return False

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        try:
            completed = subprocess.run(
                [sys.executable, "-c", "from sentence_transformers import SentenceTransformer; print('ok')"],
                capture_output=True,
                text=True,
                env=env,
                timeout=20,
                check=False,
            )
            self._dense_importable = completed.returncode == 0 and "ok" in completed.stdout
        except Exception as exc:
            LOGGER.warning("Dense retrieval probe failed: %r", exc)
            self._dense_importable = False

        if not self._dense_importable:
            LOGGER.warning("sentence_transformers probe failed; sparse retrieval will be used.")
        return self._dense_importable

    def _ensure_dense_encoder(self) -> bool:
        if self.retrieval_backend != "dense":
            return False
        if self._dense_encoder is not None:
            return True
        if self._dense_encoder_attempted:
            return False
        self._dense_encoder_attempted = True
        if not self._probe_sentence_transformers():
            return False
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._dense_encoder = SentenceTransformer(str(self.embed_model_path), device="cpu")
            LOGGER.info("Loaded dense query encoder from %s", self.embed_model_path)
            return True
        except Exception as exc:
            LOGGER.warning("Failed to initialize dense encoder from %s: %r", self.embed_model_path, exc)
            self._dense_encoder = None
            return False

    def _encode_query_dense(self, query: str) -> Optional[np.ndarray]:
        if not self._ensure_dense_encoder():
            return None
        with self._dense_encoder_lock:
            vector = self._dense_encoder.encode(
                [expand_query_text(query)],
                batch_size=1,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )[0]
        return np.asarray(vector, dtype=np.float32)

    @staticmethod
    def _topk_dense_scores(
        query_vec: np.ndarray,
        embedding_matrix: np.ndarray,
        ids: Sequence[str],
        top_k: int,
    ) -> List[Tuple[str, float]]:
        if top_k <= 0 or embedding_matrix.size == 0:
            return []
        top_k = min(top_k, len(ids))
        similarities = embedding_matrix @ query_vec
        idxs = np.argpartition(-similarities, top_k - 1)[:top_k]
        idxs = idxs[np.argsort(-similarities[idxs])]
        return [(str(ids[idx]), float(similarities[idx])) for idx in idxs]

    def _dense_scores_for_query(
        self,
        query: str,
        top_k_files: int,
        global_param_pool: int,
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        query_vec = self._encode_query_dense(query)
        if query_vec is None or self._file_dense_index is None or self._param_dense_index is None:
            return {}, {}

        file_scores: Dict[str, float] = {}
        for entity_id, score in self._topk_dense_scores(
            query_vec,
            self._file_dense_index.embeddings,
            self._file_dense_index.ids,
            top_k=max(top_k_files * 3, top_k_files),
        ):
            file_name = self._file_entity_id_to_name.get(entity_id)
            if file_name is not None:
                file_scores[file_name] = max(score, file_scores.get(file_name, -1.0))

        parameter_scores: Dict[str, float] = {}
        for entity_id, score in self._topk_dense_scores(
            query_vec,
            self._param_dense_index.embeddings,
            self._param_dense_index.ids,
            top_k=max(global_param_pool * 2, global_param_pool),
        ):
            key = self._param_entity_id_to_key.get(entity_id)
            if key is not None:
                doc_id = f"{key[0]}::{key[1]}"
                parameter_scores[doc_id] = max(score, parameter_scores.get(doc_id, -1.0))

        return file_scores, parameter_scores

    def _build_query_terms(self, query: str) -> Counter[str]:
        return tokenize_text(expand_query_text(query))

    def _file_match_bonus(self, query: str, record: FileRecord) -> float:
        raw_upper = query.upper()
        bonus = 0.0
        if record.name in raw_upper:
            bonus += 2.5
        for alias in record.aliases:
            alias_text = safe_text(alias).strip()
            if alias_text and alias_text in query:
                bonus += 1.0
                break
        return bonus

    def _parameter_match_bonus(self, query: str, record: ParameterRecord) -> float:
        raw_upper = query.upper()
        ascii_tokens = {token.upper() for token in ASCII_TOKEN_RE.findall(query)}
        code_norm = normalize_param_code(record.code)
        bonus = 0.0

        if code_norm in ascii_tokens:
            bonus += 5.0
        else:
            for token in ascii_tokens:
                if len(token) >= 3 and (code_norm.startswith(token) or token.startswith(code_norm[: min(4, len(code_norm))])):
                    bonus += 1.5
                    break

        full_name = safe_text(record.attributes.get("full_name"))
        description = safe_text(record.attributes.get("description"))
        if full_name and full_name in query:
            bonus += 2.5
        elif description and len(description) <= 40 and description in query:
            bonus += 1.0

        if record.file_name in raw_upper:
            bonus += 0.5
        return bonus

    def retrieve(
        self,
        query: str,
        top_k_files: int = 5,
        top_k_params_per_file: int = 8,
        global_param_pool: int = 80,
        retrieval_strategy: Optional[str] = None,
    ) -> RetrievalResult:
        strategy = retrieval_strategy or self.retrieval_strategy
        if strategy == "flat":
            return self.retrieve_flat(
                query=query,
                top_k_files=top_k_files,
                top_k_params_per_file=top_k_params_per_file,
                global_param_pool=global_param_pool,
            )
        if strategy != "hierarchical":
            raise ValueError(f"Unsupported retrieval_strategy: {strategy}")

        query_terms = self._build_query_terms(query)
        file_base_scores = self._file_index.score_terms(query_terms)
        parameter_base_scores = self._parameter_index.score_terms(query_terms)
        dense_file_scores: Dict[str, float] = {}
        dense_parameter_scores: Dict[str, float] = {}
        if self.retrieval_backend == "dense":
            dense_file_scores, dense_parameter_scores = self._dense_scores_for_query(
                query=query,
                top_k_files=top_k_files,
                global_param_pool=global_param_pool,
            )

        file_scores: DefaultDict[str, float] = defaultdict(float)
        for file_name, record in self.views.files.items():
            file_scores[file_name] += file_base_scores.get(file_name, 0.0)
            file_scores[file_name] += dense_file_scores.get(file_name, 0.0) * 1.25
            file_scores[file_name] += self._file_match_bonus(query, record)

        sorted_global_parameters: List[Tuple[Tuple[str, str], float]] = []
        for key, record in self.views.parameters.items():
            doc_id = f"{key[0]}::{key[1]}"
            score = parameter_base_scores.get(doc_id, 0.0)
            score += dense_parameter_scores.get(doc_id, 0.0) * 1.25
            score += self._parameter_match_bonus(query, record)
            if score > 0:
                sorted_global_parameters.append((key, score))

        sorted_global_parameters.sort(key=lambda item: item[1], reverse=True)
        for (file_name, _), score in sorted_global_parameters[:global_param_pool]:
            file_scores[file_name] += score * 0.4

        ranked_files = sorted(file_scores.items(), key=lambda item: item[1], reverse=True)[:top_k_files]
        selected_files = [file_name for file_name, _ in ranked_files]

        candidates: List[CandidatePath] = []
        ranked_file_map = dict(ranked_files)
        for file_name in selected_files:
            local_candidates: List[CandidatePath] = []
            file_score = ranked_file_map.get(file_name, 0.0)
            for record in self.views.file_to_params.get(file_name, []):
                param_key = (file_name, normalize_param_code(record.code))
                doc_id = f"{param_key[0]}::{param_key[1]}"
                score = parameter_base_scores.get(doc_id, 0.0)
                score += dense_parameter_scores.get(doc_id, 0.0) * 1.25
                score += self._parameter_match_bonus(query, record)
                score += file_score * 0.1
                if score <= 0:
                    continue
                local_candidates.append(
                    CandidatePath(
                        file=file_name,
                        parameter=record.code,
                        score=score,
                        full_name=safe_text(record.attributes.get("full_name")),
                        description=safe_text(record.attributes.get("description")),
                    )
                )
            local_candidates.sort(key=lambda item: item.score, reverse=True)
            candidates.extend(local_candidates[:top_k_params_per_file])

        candidates.sort(key=lambda item: item.score, reverse=True)
        return RetrievalResult(file_scores=ranked_files, candidates=candidates)

    def retrieve_flat(
        self,
        query: str,
        top_k_files: int = 5,
        top_k_params_per_file: int = 8,
        global_param_pool: int = 80,
    ) -> RetrievalResult:
        query_terms = self._build_query_terms(query)
        file_base_scores = self._file_index.score_terms(query_terms)
        parameter_base_scores = self._parameter_index.score_terms(query_terms)
        dense_file_scores: Dict[str, float] = {}
        dense_parameter_scores: Dict[str, float] = {}
        budget = max(1, top_k_files * top_k_params_per_file)
        dense_pool = max(global_param_pool, budget)
        if self.retrieval_backend == "dense":
            dense_file_scores, dense_parameter_scores = self._dense_scores_for_query(
                query=query,
                top_k_files=top_k_files,
                global_param_pool=dense_pool,
            )

        ranked_parameters: List[Tuple[Tuple[str, str], float]] = []
        for key, record in self.views.parameters.items():
            doc_id = f"{key[0]}::{key[1]}"
            score = parameter_base_scores.get(doc_id, 0.0)
            score += dense_parameter_scores.get(doc_id, 0.0) * 1.25
            score += self._parameter_match_bonus(query, record)
            if score > 0:
                ranked_parameters.append((key, score))

        ranked_parameters.sort(key=lambda item: item[1], reverse=True)
        candidates: List[CandidatePath] = []
        file_score_map: DefaultDict[str, float] = defaultdict(float)
        for (file_name, norm_code), score in ranked_parameters[:budget]:
            record = self.views.parameters.get((file_name, norm_code))
            if record is None:
                continue
            file_score_map[file_name] = max(
                file_score_map[file_name],
                score + file_base_scores.get(file_name, 0.0) + dense_file_scores.get(file_name, 0.0) * 1.25,
            )
            candidates.append(
                CandidatePath(
                    file=file_name,
                    parameter=record.code,
                    score=score,
                    full_name=safe_text(record.attributes.get("full_name")),
                    description=safe_text(record.attributes.get("description")),
                )
            )

        ranked_files = sorted(file_score_map.items(), key=lambda item: item[1], reverse=True)
        return RetrievalResult(file_scores=ranked_files, candidates=candidates)

    def _build_llm_context(self, retrieval: RetrievalResult) -> str:
        entities: List[Dict[str, Any]] = []
        selected_files = {file_name for file_name, _ in retrieval.file_scores}
        selected_pairs = {
            (candidate.file, normalize_param_code(candidate.parameter))
            for candidate in retrieval.candidates
        }

        for file_name in selected_files:
            file_record = self.views.files.get(file_name)
            if file_record is not None:
                entities.append(
                    {
                        "type": "File",
                        "id": file_record.entity_id,
                        "name": file_record.name,
                        "alias": file_record.attributes.get("alias", []),
                        "description": file_record.attributes.get("description"),
                    }
                )

        for pair in selected_pairs:
            record = self.views.parameters.get(pair)
            if record is not None:
                entities.append(
                    {
                        "type": "Parameter",
                        "id": record.entity_id,
                        "file": record.file_name,
                        "parameter": record.code,
                        "full_name": record.attributes.get("full_name"),
                        "description": record.attributes.get("description"),
                        "related_processes": record.attributes.get("related_processes", []),
                    }
                )
        return json.dumps(entities, ensure_ascii=False, indent=2)

    def _build_retrieval_context_summary(
        self,
        retrieval: RetrievalResult,
        context_text: str,
        retrieval_strategy: str,
    ) -> Dict[str, Any]:
        return {
            "retrieval_strategy": retrieval_strategy,
            "context_char_count": len(context_text),
            "estimated_token_count": estimate_token_count(context_text),
            "candidate_count": len(retrieval.candidates),
            "file_scores": [
                {"file": file_name, "score": round(score, 6)}
                for file_name, score in retrieval.file_scores
            ],
            "candidates": [candidate.as_dict() for candidate in retrieval.candidates],
        }

    def _call_llm(
        self,
        client: OpenAI,
        model: str,
        query: str,
        retrieval: RetrievalResult,
        temperature: float,
        context_text: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, List[TuplePath]]:
        last_error: Exception | None = None
        raw_content: Any = ""
        payload: Dict[str, Any] | None = None
        context = context_text if context_text is not None else self._build_llm_context(retrieval)
        messages = [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"用户问题：{query}\n\n"
                    "候选 SWAT 实体如下（JSON）：\n"
                    f"{context}\n\n"
                    "请按照系统提示，只输出一个合法的JSON 对象。"
                ),
            },
        ]

        for attempt in range(1, 4):
            kwargs: Dict[str, Any] = {
                "model": model,
                "temperature": temperature,
                "messages": messages,
            }
            if extra_body is not None:
                kwargs["extra_body"] = extra_body
            response = client.chat.completions.create(**kwargs)
            raw_content = response.choices[0].message.content
            try:
                payload = parse_llm_json(raw_content)
                break
            except Exception as exc:
                last_error = exc
                LOGGER.warning(
                    "Failed to parse LLM JSON on attempt %d/3 for query %r: %s",
                    attempt,
                    query[:80],
                    exc,
                )

        if payload is None:
            snippet = safe_text(raw_content).strip()[:500]
            raise RuntimeError(
                f"LLM output could not be parsed as JSON for query {query!r}. Raw output snippet: {snippet}"
            ) from last_error

        predicted_paths: List[TuplePath] = []
        for item in payload.get("predicted_paths", []):
            file_name = safe_text(item.get("file"))
            parameter = safe_text(item.get("parameter"))
            if file_name and parameter:
                predicted_paths.append(self.views.canonicalize_tuple(file_name, parameter))

        deduped: List[TuplePath] = []
        seen: Set[Tuple[str, str]] = set()
        for path in predicted_paths:
            key = (path.file, normalize_param_code(path.parameter))
            if key not in seen:
                seen.add(key)
                deduped.append(path)
        return safe_text(payload.get("query_intent")), deduped

    def _call_llm_without_retrieval(
        self,
        client: OpenAI,
        model: str,
        query: str,
        temperature: float,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, List[TuplePath]]:
        last_error: Exception | None = None
        raw_content: Any = ""
        payload: Dict[str, Any] | None = None
        messages = [
            {"role": "system", "content": LLM_ONLY_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"用户问题：{query}\n\n"
                    "请不要使用任何外部候选实体或知识库，只基于你对 SWAT 的知识输出一个合法 JSON 对象。"
                ),
            },
        ]

        for attempt in range(1, 4):
            kwargs: Dict[str, Any] = {
                "model": model,
                "temperature": temperature,
                "messages": messages,
            }
            if extra_body is not None:
                kwargs["extra_body"] = extra_body
            response = client.chat.completions.create(**kwargs)
            raw_content = response.choices[0].message.content
            try:
                payload = parse_llm_json(raw_content)
                break
            except Exception as exc:
                last_error = exc
                LOGGER.warning(
                    "Failed to parse pure-LLM JSON on attempt %d/3 for query %r: %s",
                    attempt,
                    query[:80],
                    exc,
                )

        if payload is None:
            snippet = safe_text(raw_content).strip()[:500]
            raise RuntimeError(
                f"Pure-LLM output could not be parsed as JSON for query {query!r}. Raw output snippet: {snippet}"
            ) from last_error

        predicted_paths: List[TuplePath] = []
        for item in payload.get("predicted_paths", []):
            file_name = safe_text(item.get("file"))
            parameter = safe_text(item.get("parameter"))
            if file_name and parameter:
                predicted_paths.append(self.views.canonicalize_tuple(file_name, parameter))

        deduped: List[TuplePath] = []
        seen: Set[Tuple[str, str]] = set()
        for path in predicted_paths:
            key = (path.file, normalize_param_code(path.parameter))
            if key not in seen:
                seen.add(key)
                deduped.append(path)
        return safe_text(payload.get("query_intent")), deduped

    def predict(
        self,
        query: str,
        mode: str = "llm",
        client: Optional[OpenAI] = None,
        model: str = DEFAULT_MODEL,
        temperature: float = 0.0,
        top_k_files: int = 5,
        top_k_params_per_file: int = 8,
        max_tuples: int = 10,
        knowledge_mode: str = "rag",
        retrieval_strategy: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> PredictionResult:
        if mode != "llm":
            raise ValueError(f"Unsupported prediction mode: {mode}. Only 'llm' is supported.")
        if client is None:
            raise RuntimeError("LLM prediction requires an OpenAI-compatible client.")
        if knowledge_mode not in {"rag", "llm_only"}:
            raise ValueError(f"Unsupported knowledge_mode: {knowledge_mode}")

        if knowledge_mode == "rag":
            strategy = retrieval_strategy or self.retrieval_strategy
            retrieval = self.retrieve(
                query=query,
                top_k_files=top_k_files,
                top_k_params_per_file=top_k_params_per_file,
                retrieval_strategy=strategy,
            )
            context_text = self._build_llm_context(retrieval)
            query_intent, predicted_paths = self._call_llm(
                client=client,
                model=model,
                query=query,
                retrieval=retrieval,
                temperature=temperature,
                context_text=context_text,
                extra_body=extra_body,
            )
            retrieval_context = self._build_retrieval_context_summary(
                retrieval=retrieval,
                context_text=context_text,
                retrieval_strategy=strategy,
            )
        else:
            retrieval = RetrievalResult(file_scores=[], candidates=[])
            query_intent, predicted_paths = self._call_llm_without_retrieval(
                client=client,
                model=model,
                query=query,
                temperature=temperature,
                extra_body=extra_body,
            )
            retrieval_context = {
                "retrieval_strategy": "none",
                "context_char_count": 0,
                "estimated_token_count": 0,
                "candidate_count": 0,
                "file_scores": [],
                "candidates": [],
            }
        if not predicted_paths:
            LOGGER.warning("LLM returned no predicted_paths for query %r under knowledge_mode=%s.", query[:80], knowledge_mode)
        return PredictionResult(
            query=query,
            mode=f"llm_{knowledge_mode}",
            predicted_paths=predicted_paths[:max_tuples],
            retrieval=retrieval,
            query_intent=query_intent,
            retrieval_context=retrieval_context,
        )
