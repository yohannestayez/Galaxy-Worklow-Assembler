from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any

import pandas as pd

from config import Neo4jConfig


FIELDS_BY_LABEL: dict[str, list[str]] = {
    "Workflow": ["category", "workflow_id", "file_name", "number_of_steps", "workflow_repository", "readme_content"],
    "Step": ["name", "annotation", "step_uid", "type"],
    "Tool": ["name", "tool_id", "owner", "tool_category", "tool_shed_url", "version", "help", "description"],
    "ToolInput": ["tool_input_uid", "input_name", "input_type"],
    "ToolOutput": ["tool_output_uid", "output_name", "output_format"],
    "Input": ["name", "file_name", "workflow_repository", "step_id", "description", "input_uid"],
    "Output": ["name", "file_name", "workflow_repository", "step_id", "description", "output_uid"],
    "Category": ["category_id", "name", "category"],
}

ID_FIELD_BY_LABEL = {
    "Workflow": "workflow_id",
    "Step": "step_uid",
    "Tool": "tool_id",
    "ToolInput": "tool_input_uid",
    "ToolOutput": "tool_output_uid",
    "Input": "input_uid",
    "Output": "output_uid",
    "Category": "category_id",
}


class Neo4jRepository:
    """Small, testable boundary around Graph Data Science and Cypher."""

    def __init__(self, config: Neo4jConfig):
        uri = os.getenv("NEO4J_URI")
        username = os.getenv("NEO4J_USERNAME")
        password = os.getenv("NEO4J_PASSWORD")
        missing = [name for name, value in {
            "NEO4J_URI": uri,
            "NEO4J_USERNAME": username,
            "NEO4J_PASSWORD": password,
        }.items() if not value]
        if missing:
            raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")
        try:
            from graphdatascience import GraphDataScience
        except ImportError as exc:
            raise RuntimeError("graphdatascience is required for Neo4j operations") from exc
        self.config = config
        self.gds = GraphDataScience(uri, auth=(username, password), database=config.database)

    def close(self) -> None:
        close = getattr(self.gds, "close", None)
        if close:
            close()

    def run(self, query: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
        return self.gds.run_cypher(query, params=params or {})

    def inspect(self) -> dict[str, Any]:
        graph = self.gds.graph.get(self.config.graph_name)
        schema = self.run("""
        CALL db.schema.nodeTypeProperties()
        YIELD nodeLabels, propertyName, propertyTypes
        RETURN nodeLabels, collect(propertyName) AS attributes
        """)
        relationships = self.run("""
        MATCH (a)-[r]->(b)
        RETURN labels(a)[0] AS src, type(r) AS rel, labels(b)[0] AS dst,
               count(*) AS count
        ORDER BY count DESC, src, rel, dst
        """)
        return {
            "node_count": int(graph.node_count()),
            "relationship_count": int(graph.relationship_count()),
            "schema": schema.to_dict(orient="records"),
            "relationships": relationships.to_dict(orient="records"),
        }

    def node_labels(self) -> pd.DataFrame:
        return self.run("""
        MATCH (n)
        WITH labels(n)[0] AS label, count(*) AS count
        WHERE label IN $labels
        RETURN label, count
        ORDER BY label
        """, {"labels": sorted(FIELDS_BY_LABEL)})

    def fetch_nodes(self, label: str) -> pd.DataFrame:
        self._validate_label(label)
        id_field = ID_FIELD_BY_LABEL[label]
        fields = FIELDS_BY_LABEL[label]
        concat = " + ".join(
            f"CASE WHEN n.{field} IS NOT NULL THEN '{field}: ' + toString(n.{field}) + ' ' ELSE '' END"
            for field in fields
        ) or "''"
        return self.run(f"""
        MATCH (n:{label})
        RETURN n.{id_field} AS id, trim({concat}) AS text,
               n.embedding AS embedding,
               n.embedding_model AS embedding_model,
               n.embedding_version AS embedding_version,
               n.embedding_dimension AS embedding_dimension
        ORDER BY id
        """)

    def write_embeddings(self, label: str, records: list[dict[str, Any]], model: str,
                         version: str, dimension: int) -> None:
        self._validate_label(label)
        id_field = ID_FIELD_BY_LABEL[label]
        for batch in _batched(records, self.config.write_batch_size):
            self.run(f"""
            UNWIND $records AS row
            MATCH (n:{label}) WHERE n.{id_field} = row.node_id
            SET n.embedding = row.embedding,
                n.embedding_model = $model,
                n.embedding_version = $version,
                n.embedding_dimension = $dimension
            """, {"records": batch, "model": model, "version": version, "dimension": dimension})

    def edge_types(self) -> pd.DataFrame:
        return self.run("""
        MATCH (a)-[r]->(b)
        WITH labels(a)[0] AS src, type(r) AS rel, labels(b)[0] AS dst, count(*) AS count
        WHERE src IN $labels AND dst IN $labels
        RETURN src, rel, dst, count
        ORDER BY src, rel, dst
        """, {"labels": sorted(FIELDS_BY_LABEL)})

    def fetch_edges(self, src: str, relation: str, dst: str) -> pd.DataFrame:
        self._validate_label(src)
        self._validate_label(dst)
        if not relation.replace("_", "").isalnum():
            raise ValueError(f"Unsafe relationship type: {relation}")
        src_id, dst_id = ID_FIELD_BY_LABEL[src], ID_FIELD_BY_LABEL[dst]
        return self.run(f"""
        MATCH (a:{src})-[:{relation}]->(b:{dst})
        RETURN a.{src_id} AS src, b.{dst_id} AS dst
        ORDER BY src, dst
        """)

    def fetch_step_tool_pairs(self) -> pd.DataFrame:
        return self.run("""
        MATCH (s:Step)-[:STEP_USES_TOOL]->(t:Tool)
        RETURN s.step_uid AS step_id, t.tool_id AS tool_id
        ORDER BY step_id, tool_id
        """)

    def workflow_ids(self) -> list[Any]:
        frame = self.run("MATCH (w:Workflow) RETURN w.workflow_id AS id ORDER BY id")
        return frame["id"].tolist()

    def workflow_step_pairs(self) -> pd.DataFrame:
        return self.run("""
        MATCH (w:Workflow)-[:HAS_STEP]->(s:Step)
        RETURN w.workflow_id AS workflow_id, s.step_uid AS step_id
        ORDER BY workflow_id, step_id
        """)

    def tool_signatures(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        inputs = self.run("""
        MATCH (t:Tool)-[:TOOL_HAS_INPUT]-(i:ToolInput)
        RETURN t.tool_id AS tool_id,
               collect([coalesce(i.input_name, ''), coalesce(i.input_type, '')]) AS signature
        ORDER BY tool_id
        """)
        outputs = self.run("""
        MATCH (t:Tool)-[:TOOL_HAS_OUTPUT]-(o:ToolOutput)
        RETURN t.tool_id AS tool_id,
               collect([coalesce(o.output_name, ''), coalesce(o.output_format, '')]) AS signature
        ORDER BY tool_id
        """)
        return inputs, outputs

    def fetch_similarity_edges(self, build_id: str) -> pd.DataFrame:
        return self.run("""
        MATCH (a:Tool)-[r:SIMILAR_TO]->(b:Tool)
        WHERE r.galaxy_lp_build = $build_id
        RETURN a.tool_id AS src, b.tool_id AS dst
        ORDER BY src, dst
        """, {"build_id": build_id})

    def write_similarity_edges(self, records: list[dict[str, Any]], build_id: str) -> None:
        for batch in _batched(records, self.config.write_batch_size):
            self.run("""
            UNWIND $records AS row
            MATCH (a:Tool {tool_id: row.src_id})
            MATCH (b:Tool {tool_id: row.dst_id})
            MERGE (a)-[r:SIMILAR_TO]->(b)
            SET r.galaxy_lp_build = $build_id, r.cosine_similarity = row.score
            """, {"records": batch, "build_id": build_id})

    def retire_similarity_build(self, build_id: str) -> None:
        """Remove this build tag without deleting relationships owned by Neo4j users."""
        self.run("""
        MATCH ()-[r:SIMILAR_TO]->()
        WHERE r.galaxy_lp_build = $build_id
        REMOVE r.galaxy_lp_build
        """, {"build_id": build_id})

    @staticmethod
    def _validate_label(label: str) -> None:
        if label not in ID_FIELD_BY_LABEL:
            raise ValueError(f"Unsupported node label: {label}")


def _batched(records: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(records), size):
        yield records[start:start + size]
