# Multimodal RAG & Agentic Food Recommendation System

**Generative AI · Multimodal RAG · Multi-Agent Orchestration · Model Context Protocol (MCP)**

An implemented AI engineering project combining structured data extraction, multimodal retrieval, collaborative agent workflows and dynamic MCP-based tool integration for personalized restaurant and recipe recommendations.

## Project Evolution

| Milestone | Engineering focus |
| --- | --- |
| 1 | Structured data ingestion and validation |
| 2 | Modality-specific embeddings and vector indexing |
| 3 | Intelligent retrieval, multimodal score fusion and evaluation |
| 4 | Six-agent food recommendation system |
| 5 | DineSense AI — MCP-enabled conversational restaurant discovery |

All five milestones have been implemented as part of the project's engineering progression.

## 1. Multimodal RAG — Milestones 1–3

The retrieval foundation brings together restaurant descriptions, synthetic user reviews, recipes and recipe images.

### Data foundation and embeddings

- LLM-assisted structured extraction and schema validation.
- Restaurant and recipe data preparation, including image association and metadata.
- Text embeddings using Sentence Transformers (384 dimensions).
- Visual embeddings using CLIP ViT-B/32 (512 dimensions).
- Vector indexing and similarity search using ChromaDB.

### End-to-end architecture

![Multimodal RAG architecture](docs/images/end-to-end-architecture.svg)

### Intelligent retrieval

- Keyword-based and semantic text search.
- Hybrid text ranking using Reciprocal Rank Fusion (RRF).
- Image-to-image and text-to-image similarity retrieval.
- LLM-based retrieval experiments.
- Metadata-aware filtering and configurable Top-K retrieval.
- Weighted multimodal score fusion across text and image candidates.

### Multimodal score fusion

A natural-language query retrieves restaurant articles and recipe images through modality-specific encoders. Configurable weights combine retrieval scores into a unified ranking.

![Multimodal score fusion architecture](docs/images/fusion-architecture.svg)

| Fusion configuration | Text weight | Image weight |
| --- | ---: | ---: |
| Baseline | 60% | 40% |
| Text-heavy | 80% | 20% |
| Image-heavy | 30% | 70% |

These are configured retrieval weights, not accuracy measurements. Hybrid text ranking and multimodal score fusion are separate retrieval strategies. Experiments examine ranking behavior, visual similarity and metadata filtering.

### Interactive retrieval demonstration

The portfolio retrieval lab displays recorded fusion experiments and ranked candidates. The screenshot below shows the text-heavy configuration.

![Multimodal retrieval lab showing text-weighted ranked results](docs/images/multimodal-retrieval-demo.png)

### Configurable multimodal score fusion

![Text-heavy and image-heavy fusion weight configurations](docs/images/fusion-weights.svg)

The percentages represent configured modality weights, not retrieval accuracy.

## 2. Multi-Agent Food Recommendation — Milestone 4

A collaborative recommendation application orchestrating six specialized AI agents using LangGraph. The workflow combines sequential and parallel execution with shared state to generate personalized recommendations.

![Multi-agent workflow architecture](docs/images/multi-agent-architecture.png)

| Agent | Responsibility |
| --- | --- |
| User Profile Generator Agent | Understand user preferences and context |
| Retriever Agent | Retrieve relevant restaurant and recipe candidates |
| Food Trend Agent | Analyze food trends and cultural relevance |
| Food Style Agent | Assess culinary preferences and flavor profiles |
| Nutrition Agent | Evaluate dietary requirements |
| Recommendation Agent | Synthesize insights into personalized recommendations |

The profile and retrieval stages execute sequentially, followed by parallel specialist analysis and final recommendation synthesis. A Gradio interface supports conversational interaction.

### Working application

![Multi-agent Gradio recommendation chatbot](docs/images/multi-agent-demo.png)

**[Watch the Multi-Agent Food Recommendation demo on YouTube](https://youtu.be/JgOmf8Lwg1c)**

## 3. DineSense AI — Milestone 5

An MCP-enabled conversational restaurant discovery agent that dynamically discovers and selects tools based on user intent.

![DineSense AI architecture](docs/images/dinesense-architecture.png)

### Implemented capabilities

- Dynamic MCP tool discovery and selection.
- ReAct-based reasoning and tool execution.
- Restaurant information retrieval by name.
- Mood and ambience-based restaurant recommendations.
- Restaurant review retrieval.
- Multi-turn conversational context.
- Gradio-based conversational interface.

The architecture separates the AI host from the MCP tool server, enabling standardized access to restaurant discovery capabilities.

### Working application

![DineSense AI conversational restaurant discovery interface](docs/images/dinesense-demo.png)

**[Watch the DineSense AI demo on YouTube](https://youtu.be/fgyKin20lSs)**

## Technology Stack

| Area | Technologies |
| --- | --- |
| Language and validation | Python, Pydantic |
| LLM integration | IBM watsonx.ai, IBM Granite |
| Text and visual embeddings | Sentence Transformers, CLIP, PyTorch |
| Vector retrieval | ChromaDB |
| Keyword and hybrid ranking | TF-IDF, scikit-learn, RRF |
| Agent orchestration | LangGraph |
| Tool integration | MCP, FastMCP |
| Application interface | Gradio |

## Engineering Highlights

- Structured and unstructured data integration.
- Modality-specific retrieval and configurable ranking.
- Stateful multi-agent orchestration with sequential and parallel execution.
- Dynamic tool selection through a standardized protocol.
- Working application demonstrations and documented retrieval experiments.

## About This Repository

This repository is a public engineering showcase documenting the implemented system through architecture diagrams, technical summaries and application demonstrations. It is not a runnable source-code distribution. Source code, prompts, datasets, generated embeddings, credentials and private configuration are not included.
