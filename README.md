# Multimodal RAG & Agentic Food Recommendation System

**Meghana Gandhi | AI Architecture · AI Engineering**

Traditional keyword search struggles to capture dining preferences such as mood, ambience, occasion and visual expectations. This project explores context-aware restaurant and recipe discovery through LLM-driven data engineering, multimodal retrieval, specialist AI agents and Model Context Protocol (MCP) integration.

## Application Demos

| Multi-Agent Food Recommendation | DineSense AI |
| :---: | :---: |
| [![Multi-agent recommendation application](docs/images/multi-agent-demo.jpg)](https://youtu.be/JgOmf8Lwg1c) | [![DineSense AI restaurant discovery application](docs/images/dinesense-interface.webp)](https://youtu.be/0duzXyvqktA) |
| [Watch Multi-Agent Demo](https://youtu.be/JgOmf8Lwg1c) | [Watch DineSense AI Demo](https://youtu.be/0duzXyvqktA) |

## Engineering Journey

| Milestone | Engineering focus |
| --- | --- |
| [01 — LLM-Driven Multimodal Data Pipeline](#milestone-01--llm-driven-multimodal-data-pipeline) | Transform heterogeneous data into validated, enriched records. |
| [02 — Multimodal RAG & Retrieval Fusion](#milestone-02--multimodal-rag--retrieval-fusion) | Semantic and visual indexing, retrieval and ranking. |
| [03 — Multi-Agent Recommendation System](#milestone-03--multi-agent-recommendation-system) | Coordinate six specialist agents through shared state. |
| [04 — DineSense AI — MCP-Based Application](#milestone-04--dinesense-ai--mcp-based-application) | Connect a conversational AI host to external tools. |

The milestones document a progression of engineering investigations and application demonstrations, not a single verified production deployment.

## Milestone 01 — LLM-Driven Multimodal Data Pipeline

**Challenge:** Restaurant descriptions, recipes, images and reviews originate in heterogeneous formats.

**Engineering contribution:**

- Structured information extraction using IBM Granite, with Pydantic schema validation.
- Recipe-image association, metadata enrichment and Llama 4 Maverick-assisted contextual caption augmentation.
- Resilient image retrieval using bounded retries and backoff; data management separated from retrieval.

```mermaid
flowchart TD
    A["Restaurant descriptions"] --> D["IBM Granite extraction"]
    B["Recipes and images"] --> E["Llama 4 Maverick caption augmentation"]
    C["Reviews and image URLs"] --> F["Image retrieval and review enrichment"]
    D --> G["Structured and augmented records"]
    E --> G
    F --> G
```


### Python excerpt — Resilient image retrieval

Bounded retries, exponential backoff and request timeouts help recover from transient download failures.

```python
@retry(stop=stop_after_attempt(10), wait=wait_exponential(multiplier=1, min=1, max=10))
def get_data_with_retry(url):
    response = requests.get(url, timeout=5)
    response.raise_for_status()
    return response
```

**Outcome:** A searchable multimodal data foundation for downstream retrieval experiments.

## Milestone 02 — Multimodal RAG & Retrieval Fusion

**Challenge:** Textual relevance and visual similarity require different embedding representations and comparable ranking scores.

**Engineering contribution:**

- Semantic text retrieval using all-MiniLM-L6-v2.
- Visual and cross-modal retrieval using CLIP ViT-B/32.
- Independent ChromaDB vector collections and metadata-aware filtering.
- Per-modality score normalisation and configurable late score fusion; hybrid text ranking using Reciprocal Rank Fusion (RRF) explored separately.

```mermaid
flowchart TD
    Q["Natural-language query"] --> T["Sentence Transformer text encoder"]
    Q --> I["CLIP text encoder"]
    T --> R["Restaurant index: 384-D"]
    I --> V["Recipe image index: 512-D"]
    R --> N["Normalise and weight candidate scores"]
    V --> N
    N --> F["Merge and rank candidates"]
```

Image-to-image retrieval also uses the CLIP image encoder. Fusion combines ranking scores rather than concatenating vectors from incompatible embedding spaces.


### Python excerpt — Score normalisation

Normalise each modality independently; safely handle empty or constant candidate-score arrays.

```python
def _minmax(x):
    """Min-max normalize to [0, 1] with safe handling for constant arrays."""
    x = np.array(x, dtype=np.float32)
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    if abs(hi - lo) < 1e-8:
        return np.ones_like(x)  # all equal -> assign equal normalised scores
    return (x - lo) / (hi - lo)
```

### Selected experimental evidence

| Investigation | Recorded result |
| --- | --- |
| Text indexing | 209 restaurant vectors, 384 dimensions |
| Image indexing | 109 recipe-image vectors, 512 dimensions |
| Metadata-constrained search | All five returned restaurants matched the Pasadena location filter; semantic relevance was not independently validated. |
| Image-to-image search | An indexed query produced a rank-one self-match at zero distance. This is not unseen-image generalisation. |
| Weighted fusion | A text candidate ranked first with 60% text weight (score 0.6000); an image candidate ranked first with 70% image weight (score 0.7000) in a separate query configuration. |

Fusion weights control ranking composition; these scores are not accuracy, confidence or evidence of improved relevance. Some synthetic images do not visually match their indexed recipe labels.

### Retrieval & Fusion Experiments

#### Visual Retrieval Lab — recorded example

<table>
<tr><th>Query image</th><th>Rank 1</th><th>Rank 2</th><th>Rank 3</th></tr>
<tr>
<td align="center"><img src="docs/images/retrieval-pizza.webp" width="140" alt="Indexed pizza query image"></td>
<td align="center"><img src="docs/images/retrieval-pizza.webp" width="140" alt="Rank 1 indexed self-match"></td>
<td align="center"><img src="docs/images/retrieval-rank2.webp" width="140" alt="Rank 2 indexed image"></td>
<td align="center"><img src="docs/images/retrieval-rank3.webp" width="140" alt="Rank 3 indexed image"></td>
</tr>
<tr><td align="center">Indexed pizza query</td><td align="center"><b>0.0000</b><br>Classic Margherita Pizza</td><td align="center"><b>0.3964</b><br>Egg Fried Rice</td><td align="center"><b>0.4434</b><br>Salisbury Steak with Mushroom Gravy</td></tr>
</table>

Values are recorded retrieval distances (lower is nearer). Rank 1 is an indexed self-match, not evidence of unseen-image generalisation. Names are original index metadata; synthetic images may not visually match their labels.

#### Multimodal Fusion Lab — recorded weight comparison

Same query: **fresh sushi and minimalist presentation**

| Configuration | Text weight | Image weight | Rank-one candidate | Fusion score |
| --- | ---: | ---: | --- | ---: |
| Text-heavy | 80% | 20% | The Neon Koi (restaurant article) | 0.8000 |
| Image-heavy | 30% | 70% | <img src="docs/images/fusion-top-image.webp" width="90" alt="Indexed recipe image"> Lemon Ricotta Pancakes (recipe image) | 0.7000 |

Changing modality weights altered the composition of the ranked results in this recorded experiment. The weights and scores do not represent accuracy or confidence, and these results do not establish improved relevance.

The portfolio contains interactive experiment replays; the examples above are static views of their recorded outputs.

**Outcome:** Flexible semantic, visual and cross-modal retrieval, with configurable ranking and filtering.

## Milestone 03 — Multi-Agent Recommendation System

**Challenge:** Personalised food discovery involves several reasoning responsibilities that benefit from separation.

**Engineering contribution:** LangGraph-based orchestration of six specialised agents, combining sequential execution, concurrent specialist analysis and shared-state synthesis.

```mermaid
flowchart TD
    Q["User query"] --> P["User Profile Generator Agent"]
    P --> R["Retriever Agent"]
    R --> T["Food Trend Agent"]
    R --> S["Food Style Agent"]
    R --> N["Nutrition Agent"]
    T --> M["Merge shared state"]
    S --> M
    N --> M
    M --> A["Recommendation Agent"]
    A --> O["Personalised recommendations"]
```


### Python excerpt — Concurrent specialist analysis

Independent specialist tasks execute concurrently on copies of the shared state. Their results are subsequently consolidated before recommendation synthesis.

```python
with ThreadPoolExecutor(max_workers=3) as executor:
    future_trends = executor.submit(node_analyze_trends, dict(state))
    future_styles = executor.submit(node_analyze_styles, dict(state))
    future_nutrition = executor.submit(node_evaluate_nutrition, dict(state))
```

**Evaluation:** Contrasting user personas explored preference interpretation and recommendation synthesis through the Gradio application.

**Technical scope:** The saved exercise used a simulated LLM retriever. Direct live integration with the Milestone 02 vector collections has not been established.

## Milestone 04 — DineSense AI — MCP-Based Application

**Challenge:** Enable conversational AI to access external information and tools without tightly coupling these capabilities to the interface or model.

**Engineering contribution:**

- IBM Granite-based conversational host, MCP client and separate FastMCP server.
- Dynamic tool discovery, intent-based selection and iterative ReAct-style tool execution.
- Restaurant information, mood and ambience recommendations, review retrieval and multi-turn conversational context.

```mermaid
flowchart TD
    U["User / Gradio"] <--> H["AI host: IBM Granite"]
    H <--> C["MCP client"]
    C <--> S["FastMCP server"]
    S <--> A["Restaurant information"]
    S <--> B["Mood and vibe recommendations"]
    S <--> R["Restaurant reviews"]
```

**Outcome:** A demonstrated conversational restaurant discovery application with standardised access to external capabilities.

**Technical scope:** Vibe matching uses text matching. MCP roots and sampling were explored in the design; their runtime execution has not been independently verified.

## Technology Stack

| Area | Technologies |
| --- | --- |
| Programming and validation | Python, Pydantic |
| LLM and visual augmentation | IBM watsonx.ai, IBM Granite, Llama 4 Maverick |
| Embeddings and retrieval | Sentence Transformers, CLIP, PyTorch, ChromaDB, TF-IDF, scikit-learn, RRF |
| Agent coordination | LangGraph |
| External tool integration | MCP, FastMCP |
| Application interface | Gradio |

## Business Applicability

The architectural principles can be adapted to e-commerce product discovery, travel and hospitality recommendations, enterprise knowledge retrieval and AI-enabled application integration. These are potential applications, not claimed commercial deployments.

## About This Repository

This is a public engineering showcase presenting selected architectural decisions, experimental observations and application demonstrations. Only selected Python excerpts and visual evidence are shared. Full application source code, prompts, datasets, generated embeddings, credentials and private configurations are not distributed here.

**[LinkedIn](https://linkedin.com/in/meghana-gandhi24) · [GitHub](https://github.com/meghnagandhi24)**
