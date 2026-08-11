# study-neo4j-graphrag

그래프 데이터베이스 Neo4j와 LangChain으로 **지식그래프 기반 RAG(GraphRAG)** 를 공부하며 정리한 학습 노트북 저장소.

- 강의: [GraphRAG - 지식그래프 RAG 시스템 (인프런)](https://www.inflearn.com/course/graphrag-%EC%A7%80%EC%8B%9D%EA%B7%B8%EB%9E%98%ED%94%84-rag%EC%8B%9C%EC%8A%A4%ED%85%9C)
- 강의 코드를 그대로 따라 치기보다, 셀별 주석과 스키마 설명을 덧붙이고 일부 모델을 로컬(Ollama)로 바꿔 재구성했다.

---

## 학습 노트북

| 노트북 | 주제 | 핵심 내용 |
| --- | --- | --- |
| [KG_P1_01_neo4j_Introduction.ipynb](notebooks/KG_P1_01_neo4j_Introduction.ipynb) | Neo4j 입문 | `Neo4jGraph` 연결, Cypher 기본 구문(`MATCH`/`CREATE`/`MERGE`/`RETURN` 등) |
| [KG_P1_02_neo4j_cypher_advanced.ipynb](notebooks/KG_P1_02_neo4j_cypher_advanced.ipynb) | Cypher 고급 | 가변 길이 경로, 최단 경로, 집계 함수, `WITH` 절, 복합 패턴 매칭 |
| [KG_P1_03_neo4j_movie_01_csv.ipynb](notebooks/KG_P1_03_neo4j_movie_01_csv.ipynb) | 그래프 구축 | 온톨로지 설계 → 제약조건/인덱스 생성 → CSV를 `GraphDocument`로 변환해 적재 |
| [KG_P1_03_neo4j_movie_02_basic_search.ipynb](notebooks/KG_P1_03_neo4j_movie_02_basic_search.ipynb) | 기본 검색 | 집계 분석 쿼리, 관계 기반 분석, 그래프 기반 추천(공통 배우/장르 경유) |
| [KG_P1_03_neo4j_movie_03_full-text_search.ipynb](notebooks/KG_P1_03_neo4j_movie_03_full-text_search.ipynb) | 전문 검색 | `CREATE FULLTEXT INDEX`, `db.index.fulltext.queryNodes`, 전문 검색 + 그래프 탐색 결합 |
| [KG_P1_03_neo4j_movie_04_vector_search.ipynb](notebooks/KG_P1_03_neo4j_movie_04_vector_search.ipynb) | 벡터 검색 | 임베딩 필드 추가, `CREATE VECTOR INDEX`, `db.index.vector.queryNodes`, 하이브리드 검색 |
| [KG_P1_03_neo4j_movie_05_text2cypher.ipynb](notebooks/KG_P1_03_neo4j_movie_05_text2cypher.ipynb) | Text-to-Cypher | `GraphCypherQAChain`(top-k, 중간 과정 확인, Cypher 결과 직접 반환), cypher/qa LLM 분리, 커스텀 프롬프트 |
| [KG_P1_03_neo4j_movie_06_graphRAG.ipynb](notebooks/KG_P1_03_neo4j_movie_06_graphRAG.ipynb) | GraphRAG | `Neo4jVector.from_existing_index`, 유사도/MMR 검색, 그래프 경로로 컨텍스트 확장, LCEL RAG 체인 |
| [KG_P2_03_10K_report.ipynb](notebooks/KG_P2_03_10K_report.ipynb) | 문서 GraphRAG | 테슬라 10-K 보고서를 `Document`–`Section`–`Chunk` 그래프로 모델링하고 벡터 검색 RAG 구성 |

강의 슬라이드 일부는 [materials/](materials/)에 있다.

### 그래프 모델

**영화 데이터셋** (`KG_P1_03_*`)

```
(:Person)-[:DIRECTED]->(:Movie)
(:Person)-[:ACTED_IN]->(:Movie)
(:Movie)-[:IN_GENRE]->(:Genre)
```

- 제약조건: `Movie.id`, `Person.name`, `Genre.name` 유일성
- 인덱스: `Movie.title`, `Movie.released` / 전문 검색·벡터 인덱스는 각 노트북에서 추가 생성

**10-K 보고서** (`KG_P2_03`)

```
(:Document)-[:HAS_SECTION]->(:Section)-[:CONTAINS]->(:Chunk)-[:NEXT]->(:Chunk)
```

- `Chunk.embedding`(1536차원, cosine)에 벡터 인덱스 `chunk_content_index` 생성
- `Section`은 `(name, document_id)` 복합 NODE KEY

### 데이터

| 파일 | 설명 |
| --- | --- |
| [data/movies_tmdb_small.csv](data/movies_tmdb_small.csv) | 영화 4,803편. TMDB Open API + GroupLens 데이터를 결합한 [Kaggle 데이터셋](https://www.kaggle.com/code/ibtesama/getting-started-with-a-movie-recommendation-system) 기반 |
| [data/10k_data/tsla-20241231-gen.pdf](data/10k_data/tsla-20241231-gen.pdf) | 테슬라 2024 회계연도 10-K 원본 PDF |
| `data/10k_data/tesla_10k_sections_split.pkl` | 위 PDF를 섹션 단위로 파싱·분할한 결과. 10-K 노트북은 이 pkl을 바로 로드한다 |

---

## 환경 구성

### 1. 의존성 설치

[uv](https://docs.astral.sh/uv/) 사용. Python 3.12 고정.

```bash
uv sync
```

### 2. Neo4j 준비

노트북은 세 가지 방식 중 아무거나 쓸 수 있다. `KG_P1_*`는 AuraDB, `KG_P2_03`은 Neo4j Desktop 기준으로 작성했다.

**(a) Docker Compose** — [deploy/docker-compose.yml](deploy/docker-compose.yml)

```bash
docker network create infra-network   # 최초 1회 (external network)
cd deploy && docker compose up -d
```

- Browser `http://localhost:7474`, Bolt `bolt://localhost:7687`
- 기본 데이터베이스 이름은 `tesla-10k`로 설정되어 있다
- 계정은 `deploy/.env`의 `NEO4J_USERNAME` / `NEO4J_PASSWORD`를 사용

**(b) Neo4j AuraDB** — 무료 인스턴스 생성 후 `neo4j+s://` URI 사용

**(c) Neo4j Desktop** — 5.24.0 설치 후 APOC 플러그인 추가. `neo4j.conf`에 아래 설정이 필요하다.

```
dbms.security.procedures.unrestricted=apoc.meta.*,apoc.*
```

### 3. 환경 변수

[.env.sample](.env.sample)을 `.env`로 복사해 채운다.

```bash
cp .env.sample .env
```

```dotenv
OPENAI_API_KEY=sk-****
GOOGLE_API_KEY=****

NEO4J_URI=bolt://localhost:7687      # AuraDB면 neo4j+s://xxxx.databases.neo4j.io
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=****
NEO4J_DATABASE=neo4j
```

연결 확인:

```bash
uv run python scripts/check_neo4j_connection.py
```

### 4. LLM / 임베딩 모델

노트북별로 쓰는 모델이 다르다.

| 용도 | 모델 | 비고 |
| --- | --- | --- |
| 임베딩 (영화) | `bge-m3` (Ollama) | 1024차원, 다국어. `ollama pull bge-m3` |
| LLM (영화) | `qwen3:8b` (Ollama) | `ollama pull qwen3:8b` |
| LLM (Text-to-Cypher 답변 예시) | `gemini-2.0-flash` | `GOOGLE_API_KEY` 필요. Ollama로 대체 가능 |
| 임베딩 (10-K) | `text-embedding-3-small` | 1536차원, `OPENAI_API_KEY` 필요 |
| LLM (10-K) | `gpt-4.1` | `OPENAI_API_KEY` 필요 |

영화 노트북은 API 키 없이 로컬 Ollama(`localhost:11434`)만으로 돌아간다. 10-K 노트북은 OpenAI 키가 필요하다.

---

## 참고 사항

- 각 노트북 앞부분의 `reset_database(graph)` 셀은 **모든 노드·관계·제약조건·인덱스를 삭제**한다. 데이터를 유지해야 하면 실행하지 말 것.
- 노트북은 상대 경로(`../data/...`)로 데이터를 읽으므로 `notebooks/` 디렉터리를 작업 디렉터리로 실행해야 한다.
- 영화 노트북은 순서 의존성이 있다. `01_csv`(그래프 적재) → `03`(전문 검색 인덱스) → `04`(벡터 인덱스·임베딩) 순으로 실행한 뒤 `05`, `06`을 봐야 한다.
- 10-K 노트북의 `from langchain_community.vectorstores import Neo4jVector` 셀은 현재 의존성에 `langchain-community`가 없어 그대로는 실행되지 않는다. `langchain_neo4j.Neo4jVector`로 바꾸거나 패키지를 추가해야 한다.
