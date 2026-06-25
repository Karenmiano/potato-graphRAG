import asyncio
import glob
import os
from pathlib import Path

from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.experimental.components.data_loader import PdfLoader
from neo4j_graphrag.experimental.components.embedder import TextChunkEmbedder
from neo4j_graphrag.experimental.components.entity_relation_extractor import (
    LLMEntityRelationExtractor,
    OnError,
)
from neo4j_graphrag.experimental.components.kg_writer import Neo4jWriter
from neo4j_graphrag.experimental.components.resolver import FuzzyMatchResolver
from neo4j_graphrag.experimental.components.schema import (
    NodeType,
    PropertyType,
    RelationshipType,
    SchemaBuilder,
)
from neo4j_graphrag.experimental.components.text_splitters.fixed_size_splitter import (
    FixedSizeSplitter,
)
from neo4j_graphrag.experimental.pipeline import Pipeline
from neo4j_graphrag.indexes import create_vector_index
from neo4j_graphrag.llm import OpenAILLM

load_dotenv()

NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
FEATHERLESS_API_KEY = os.getenv("FEATHERLESS_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

llm = OpenAILLM(
    model_name="deepseek-ai/DeepSeek-V4-Pro",
    api_key=FEATHERLESS_API_KEY,
    base_url="https://api.featherless.ai/v1",
    model_params={
        "max_tokens": 4096,
        "response_format": {"type": "json_object"},
        "temperature": 0,
    },
)

embedder = OpenAIEmbeddings(
    model="gemini-embedding-2",
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

# --- Schema ---
NODE_TYPES = [
    NodeType(
        label="Variety",
        properties=[
            PropertyType(name="name", type="STRING"),
            PropertyType(name="maturity_period", type="STRING"),
            PropertyType(name="dormancy_period", type="STRING"),
            PropertyType(name="dry_matter_percentage", type="FLOAT"),
        ],
    ),
    NodeType(
        label="GrowthStage",
        properties=[
            PropertyType(name="stage_number", type="INTEGER"),
            PropertyType(name="name", type="STRING"),
        ],
    ),
    NodeType(
        label="WeatherCondition",
        properties=[
            PropertyType(name="name", type="STRING"),
            PropertyType(name="threshold_criteria", type="STRING"),
        ],
    ),
    NodeType(
        label="SoilCondition",
        properties=[
            PropertyType(name="name", type="STRING"),
            PropertyType(name="threshold_criteria", type="STRING"),
        ],
    ),
    NodeType(
        label="Disease",
        properties=[
            PropertyType(name="name", type="STRING"),
            PropertyType(name="scientific_name", type="STRING"),
            PropertyType(name="pathogen_type", type="STRING"),
            PropertyType(name="overwinters_in_soil", type="BOOLEAN"),
        ],
    ),
    NodeType(
        label="Pest",
        properties=[
            PropertyType(name="name", type="STRING"),
            PropertyType(name="scientific_name", type="STRING"),
            PropertyType(name="pest_type", type="STRING"),
        ],
    ),
    NodeType(
        label="Nutrient",
        properties=[
            PropertyType(name="name", type="STRING"),
            PropertyType(name="type", type="STRING"),
            PropertyType(name="optimal_ph_range", type="STRING"),
        ],
    ),
    NodeType(
        label="ObservableSymptom",
        properties=[
            PropertyType(name="name", type="STRING"),
            PropertyType(name="description", type="STRING"),
            PropertyType(name="plant_part_affected", type="STRING"),
        ],
    ),
    NodeType(
        label="Intervention",
        properties=[
            PropertyType(name="name", type="STRING"),
            PropertyType(name="description", type="STRING"),
        ],
    ),
    NodeType(
        label="Agrochemical",
        properties=[
            PropertyType(name="name", type="STRING"),
            PropertyType(name="type", type="STRING"),
        ],
    ),
]

RELATIONSHIP_TYPES = [
    RelationshipType(label="FAVORS"),
    RelationshipType(label="REDUCES"),
    RelationshipType(
        label="VECTORS",
        properties=[
            PropertyType(name="transmission_mode", type="STRING"),
        ],
    ),
    RelationshipType(
        label="CAUSES",
        properties=[
            PropertyType(name="severity_stage", type="STRING"),
        ],
    ),
    RelationshipType(label="DEFICIENCY_CAUSES"),
    RelationshipType(label="ANTAGONIZES"),
    RelationshipType(label="STIMULATES_DEMAND_FOR"),
    RelationshipType(
        label="RESISTANT_TO",
        properties=[
            PropertyType(name="resistance_level", type="STRING"),
        ],
    ),
    RelationshipType(label="PEAK_DEMAND_FOR"),
    RelationshipType(label="TIMED_FOR"),
    RelationshipType(
        label="MITIGATES",
        properties=[
            PropertyType(name="application_type", type="STRING"),
            PropertyType(name="application_rate", type="STRING"),
        ],
    ),
    RelationshipType(label="CONTROLS"),
    RelationshipType(
        label="SUPPLIES",
        properties=[
            PropertyType(name="application_type", type="STRING"),
            PropertyType(name="composition_percentage", type="FLOAT"),
            PropertyType(name="standard_application_rate", type="STRING"),
        ],
    ),
]

PATTERNS = [
    ("WeatherCondition", "FAVORS", "Pest"),
    ("WeatherCondition", "FAVORS", "Disease"),
    ("SoilCondition", "REDUCES", "Disease"),
    ("Pest", "VECTORS", "Disease"),
    ("Disease", "CAUSES", "ObservableSymptom"),
    ("Pest", "CAUSES", "ObservableSymptom"),
    ("Nutrient", "DEFICIENCY_CAUSES", "ObservableSymptom"),
    ("Nutrient", "ANTAGONIZES", "Nutrient"),
    ("Nutrient", "STIMULATES_DEMAND_FOR", "Nutrient"),
    ("Variety", "RESISTANT_TO", "Disease"),
    ("Variety", "RESISTANT_TO", "Pest"),
    ("GrowthStage", "PEAK_DEMAND_FOR", "Nutrient"),
    ("Intervention", "TIMED_FOR", "GrowthStage"),
    ("Intervention", "CONTROLS", "Disease"),
    ("Intervention", "CONTROLS", "Pest"),
    ("Agrochemical", "MITIGATES", "Disease"),
    ("Agrochemical", "MITIGATES", "Pest"),
    ("Agrochemical", "SUPPLIES", "Nutrient"),
]

# --- Pipeline components ---
pdf_loader = PdfLoader()
text_splitter = FixedSizeSplitter(chunk_size=1000, chunk_overlap=100)
chunk_embedder = TextChunkEmbedder(embedder=embedder)
schema_builder = SchemaBuilder()
extractor = LLMEntityRelationExtractor(
    llm=llm,
    on_error=OnError.IGNORE,
    max_concurrency=1,  # ✅ one chunk at a time — solves your concurrency issue
)
writer = Neo4jWriter(driver)


async def process_file(file_path: str):
    # 1. Load PDF
    loaded = await pdf_loader.run(filepath=Path(file_path))

    # 2. Split into chunks
    chunks = await text_splitter.run(text=loaded.text)

    # 3. Embed chunks
    embedded_chunks = await chunk_embedder.run(text_chunks=chunks)

    # 4. Build schema
    schema = await schema_builder.run(
        node_types=NODE_TYPES,
        relationship_types=RELATIONSHIP_TYPES,
        patterns=PATTERNS,
    )

    examples = """
        {"nodes": [
        {"id": "0", "label": "Variety", "properties": {"name": "Russet Burbank"}},
        {"id": "1", "label": "Disease", "properties": {"name": "Late blight", "pathogen_type": "oomycete"}}
        ],
        "relationships": [
        {"type": "RESISTANT_TO", "start_node_id": "0", "end_node_id": "1", "properties": {"resistance_level": "moderate"}}
        ]}
    """

    # 5. Extract entities and relations — max_concurrency=1 means sequential
    graph = await extractor.run(
        chunks=embedded_chunks,
        document_info=loaded.document_info,
        schema=schema,
        examples=examples,
    )

    # 6. Write to Neo4j
    await writer.run(graph=graph)
    print(f"Done: {file_path}")


async def main():
    SOURCES_DIR = os.path.join(os.path.dirname(__file__), "sources")
    pdf_files = glob.glob(os.path.join(SOURCES_DIR, "*.pdf"))

    # Process files sequentially
    for pdf_file in pdf_files:
        await process_file(pdf_file)

    # Resolve duplicates after all files
    resolver = FuzzyMatchResolver(driver, similarity_threshold=0.85)
    await resolver.run()

    # Create vector index
    create_vector_index(
        driver,
        name="chunkEmbeddings",
        label="Chunk",
        embedding_property="embedding",
        dimensions=3072,
        similarity_fn="cosine",
    )

    driver.close()


asyncio.run(main())
