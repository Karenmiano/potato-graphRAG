from neo4j import GraphDatabase
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.indexes import create_vector_index
from dotenv import load_dotenv
import os, asyncio, glob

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
        "response_format": {
            "type": "json_object",
        },
        "temperature": 0,
    },
)
embedder = OpenAIEmbeddings(
    model="gemini-embedding-2",
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

entities = [
    {
        "label": "Variety",
        "properties": [
            {"name": "name", "type": "STRING"},
            {"name": "maturity_period", "type": "STRING"},
            {"name": "dormancy_period", "type": "STRING"},
            {"name": "dry_matter_percentage", "type": "FLOAT"},
        ],
    },
    {
        "label": "GrowthStage",
        "properties": [
            {"name": "stage_number", "type": "INTEGER"},
            {"name": "name", "type": "STRING"},
        ],
    },
    {
        "label": "WeatherCondition",
        "properties": [
            {"name": "name", "type": "STRING"},
            {"name": "threshold_criteria", "type": "STRING"},
        ],
    },
    {
        "label": "SoilCondition",
        "properties": [
            {"name": "name", "type": "STRING"},
            {"name": "threshold_criteria", "type": "STRING"},
        ],
    },
    {
        "label": "Disease",
        "properties": [
            {"name": "name", "type": "STRING"},
            {"name": "scientific_name", "type": "STRING"},
            {"name": "pathogen_type", "type": "STRING"},
            {"name": "overwinters_in_soil", "type": "BOOLEAN"},
        ],
    },
    {
        "label": "Pest",
        "properties": [
            {"name": "name", "type": "STRING"},
            {"name": "scientific_name", "type": "STRING"},
            {"name": "pest_type", "type": "STRING"},
        ],
    },
    {
        "label": "Nutrient",
        "properties": [
            {"name": "name", "type": "STRING"},
            {"name": "type", "type": "STRING"},
            {"name": "optimal_ph_range", "type": "STRING"},
        ],
    },
    {
        "label": "ObservableSymptom",
        "properties": [
            {"name": "name", "type": "STRING"},
            {"name": "description", "type": "STRING"},
            {"name": "plant_part_affected", "type": "STRING"},
        ],
    },
    {
        "label": "Intervention",
        "properties": [
            {"name": "name", "type": "STRING"},
            {"name": "description", "type": "STRING"},
        ],
    },
    {
        "label": "Agrochemical",
        "properties": [
            {"name": "name", "type": "STRING"},
            {"name": "type", "type": "STRING"},
        ],
    },
]

relations = [
    # Environmental Triggers
    {"label": "FAVORS_DISEASE", "source": "WeatherCondition", "target": "Pest"},
    {"label": "FAVORS_PEST", "source": "WeatherCondition", "target": "Disease"},
    {"label": "REDUCES", "source": "SoilCondition", "target": "Disease"},
    # Biological Interactions
    {
        "label": "VECTORS",
        "source": "Pest",
        "target": "Disease",
        "properties": [{"name": "transmission_mode", "type": "STRING"}],
    },
    {
        "label": "CAUSES",
        "source": "Disease",
        "target": "ObservableSymptom",
        "properties": [{"name": "severity_stage", "type": "STRING"}],
    },
    {"label": "CAUSES", "source": "Pest", "target": "ObservableSymptom"},
    {"label": "DEFICIENCY_CAUSES", "source": "Nutrient", "target": "ObservableSymptom"},
    {"label": "ANTAGONIZES", "source": "Nutrient", "target": "Nutrient"},
    {"label": "STIMULATES_DEMAND_FOR", "source": "Nutrient", "target": "Nutrient"},
    # Crop Mechanics & Timing
    {
        "label": "RESISTANT_TO",
        "source": "Variety",
        "target": "Disease",
        "properties": [{"name": "resistance_level", "type": "STRING"}],
    },
    {
        "label": "RESISTANT_TO",
        "source": "Variety",
        "target": "Pest",
        "properties": [{"name": "resistance_level", "type": "STRING"}],
    },
    {"label": "PEAK_DEMAND_FOR", "source": "GrowthStage", "target": "Nutrient"},
    {"label": "TIMED_FOR", "source": "Intervention", "target": "GrowthStage"},
    # Mitigation
    {"label": "MITIGATES_DISEASE", "source": "Intervention", "target": "Disease"},
    {"label": "MITIGATES_PEST", "source": "Intervention", "target": "Pest"},
    {
        "label": "MITIGATES",
        "source": "Agrochemical",
        "target": "Disease",
        "properties": [
            {"name": "application_type", "type": "STRING"},
            {"name": "application_rate", "type": "STRING"},
        ],
    },
    {
        "label": "MITIGATES",
        "source": "Agrochemical",
        "target": "Pest",
        "properties": [
            {"name": "application_type", "type": "STRING"},
            {"name": "application_rate", "type": "STRING"},
        ],
    },
    {
        "label": "SUPPLIES",
        "source": "Agrochemical",
        "target": "Nutrient",
        "properties": [
            {"name": "application_type", "type": "STRING"},
            {"name": "composition_percentage", "type": "FLOAT"},
            {"name": "standard_application_rate", "type": "STRING"},
        ],
    },
]

pipeline = SimpleKGPipeline(
    driver=driver,
    llm=llm,
    embedder=embedder,
    entities=entities,
    relations=relations,
    on_error="IGNORE",
)

SOURCES_DIR = os.path.join(os.path.dirname(__file__), "sources")
pdf_files = glob.glob(os.path.join(SOURCES_DIR, "*.pdf"))


async def run_pipeline_on_file(file_path, pipeline):
    await pipeline.run_async(file_path=file_path)


for pdf_file in pdf_files:
    asyncio.run(run_pipeline_on_file(pdf_file, pipeline))

create_vector_index(
    driver,
    name="chunkEmbeddings",
    label="Chunk",
    embedding_property="embedding",
    dimensions=3072,
    similarity_fn="cosine",
)
