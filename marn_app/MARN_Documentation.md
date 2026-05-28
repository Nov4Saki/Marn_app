# MARN – Modern Accommodation Rent Network Finder

> **Full Technical Documentation**
> Version 2.0.0 · Graduation Project 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Tech Stack](#2-tech-stack)
3. [Project Structure](#3-project-structure)
4. [High-Level Architecture](#4-high-level-architecture)
5. [Configuration & Environment](#5-configuration--environment)
6. [Database Layer](#6-database-layer)
7. [Authentication & Authorization](#7-authentication--authorization)
8. **[Part 1 – The Chatbot + Tools](#part-1--the-chatbot--tools)**
   - 8.1 [AI Agent System (LangGraph)](#81-ai-agent-system-langgraph)
   - 8.2 [Tools Registry (Role-Based)](#82-tools-registry-role-based)
   - 8.3 [FAQ Knowledge Base](#83-faq-knowledge-base)
   - 8.4 [Chat Service & Persistence](#84-chat-service--persistence)
   - 8.5 [Streamlit Chat UI](#85-streamlit-chat-ui)
   - 8.6 [Chat API Endpoints](#86-chat-api-endpoints)
9. **[Part 2 – The Recommendation System](#part-2--the-recommendation-system)**
   - 9.1 [Data Loading & Preprocessing Pipeline](#91-data-loading--preprocessing-pipeline)
   - 9.2 [Recommendation Engine (FAISS + ML)](#92-recommendation-engine-faiss--ml)
   - 9.3 [Recommendation Strategies](#93-recommendation-strategies)
   - 9.4 [Incremental Index Management](#94-incremental-index-management)
   - 9.5 [Recommendation API Endpoints](#95-recommendation-api-endpoints)
10. [How the Two Parts Connect](#10-how-the-two-parts-connect)
11. [Remaining API Endpoints (Health, Exploration)](#11-remaining-api-endpoints-health-exploration)
12. [Deployment & Running](#12-deployment--running)
13. [Dependencies](#13-dependencies)

---

## 1. Project Overview

**MARN (Modern Accommodation Rent Network Finder)** is an AI-powered Egyptian rental apartment finder. It is built as **two interconnected subsystems**:

| Part | Name | Core Purpose |
|------|------|--------------|
| **Part 1** | **Chatbot + Tools** | A conversational AI agent (LangGraph ReAct) that understands natural language, maintains chat sessions, and executes role-based actions via tools |
| **Part 2** | **Recommendation System** | A hybrid ML recommendation engine (FAISS + KNN + DBSCAN) that powers apartment search, similarity matching, and behavior-based personalization |

The chatbot (Part 1) **calls into** the recommendation system (Part 2) via LangChain tool wrappers — when a user asks the chatbot to find apartments, the agent invokes tools that delegate to the recommendation engine under the hood.

The application exposes two user-facing interfaces:

| Interface | Technology | Purpose |
|-----------|-----------|---------|
| **Chat UI** | Streamlit | Interactive chatbot for end-users (standalone mode) |
| **REST API** | FastAPI | Programmatic access for mobile/web frontends with role-based access control |

### Key Capabilities

- **Natural Language Search** – Users describe what they want in plain Arabic or English; the AI agent parses intent and calls recommendation tools.
- **Criteria-Based Recommendations** – FAISS vector search filtered by city, type, price, furnished status, etc.
- **Behavior-Based Personalization** – DBSCAN clustering + interaction-weighted user profiles for "For You" recommendations.
- **Role-Based Access Control** – Three user roles (Buyer, Seller, Admin) each with dedicated tools and permissions.
- **Chat Persistence** – Conversations stored in SQL Server with session management.
- **FAQ Knowledge Base** – File-based FAQ system the AI agent can query on demand.

---

## 2. Tech Stack

### Part 1 – Chatbot + Tools

| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| **LLM Orchestration** | LangChain | ≥ 1.0.0 | Tool-calling agent framework |
| **Agent Runtime** | LangGraph | ≥ 0.2.0 | ReAct agent with tool execution loop |
| **LLM Adapter** | LangChain-OpenAI | ≥ 0.3.0 | OpenAI-compatible LLM connector |
| **Local LLM** | LM Studio | — | Local inference server (Qwen3-4B default) |
| **Chat UI** | Streamlit | ≥ 1.35.0 | Rapid web UI for the chatbot |
| **HTTP Client** | httpx | ≥ 0.27.0 | LM Studio health checks |
| **Table Formatting** | tabulate | ≥ 0.9.0 | `df.to_markdown()` in tool responses |

### Part 2 – Recommendation System

| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| **Vector Search** | FAISS (faiss-cpu) | ≥ 1.7.0 | Approximate Nearest Neighbor (ANN) search |
| **KNN** | scikit-learn (NearestNeighbors) | ≥ 1.3.0 | K-Nearest Neighbors (legacy/fallback) |
| **Clustering** | scikit-learn (DBSCAN) | ≥ 1.3.0 | Geographic clustering of user interactions |
| **Feature Scaling** | scikit-learn (MinMaxScaler) | ≥ 1.3.0 | Normalization of numeric features |
| **Text Features** | scikit-learn (TfidfVectorizer) | — | TF-IDF on listing titles |
| **Data Processing** | pandas | ≥ 2.0.0 | DataFrame operations |
| **Numerical** | numpy | ≥ 1.26.0 | Array/matrix operations |

### Shared Infrastructure

| Component | Technology | Version | Purpose |
|-----------|-----------|---------|---------|
| **API Framework** | FastAPI | ≥ 0.100.0 | REST API server with async support |
| **ASGI Server** | Uvicorn | ≥ 0.23.0 | Production-ready ASGI server |
| **Validation** | Pydantic | ≥ 2.0.0 | Request/response model validation |
| **ORM** | SQLAlchemy | ≥ 2.0.0 | Database abstraction & models |
| **Database** | Microsoft SQL Server | — | Persistent storage (hosted on databaseasp.net) |
| **DB Driver** | pyodbc | ≥ 5.0.0 | ODBC driver for SQL Server connectivity |
| **JWT** | python-jose | ≥ 3.3.0 | JWT token encoding/decoding |
| **JWT (alt)** | PyJWT | ≥ 2.8.0 | Alternative JWT library |

---

## 3. Project Structure

```
marn_app/
│
│  ── Entry Points ──────────────────────────────────────────────
├── app.py                          # Streamlit chat UI entry point         [Part 1]
├── api.py                          # FastAPI REST API entry point          [Both]
├── agent.py                        # LangGraph agent builder               [Part 1]
├── data_loader.py                  # CSV loading, cleaning, KNN fitting    [Part 2]
├── requirements.txt                # Python dependencies
│
│  ── Configuration ─────────────────────────────────────────────
├── config/
│   ├── __init__.py
│   └── settings.py                 # DATABASE_URL, JWT, LLM configuration
│
│  ── Database ──────────────────────────────────────────────────
├── db/
│   ├── __init__.py
│   ├── engine.py                   # SQLAlchemy engine & session factory
│   ├── init_db.py                  # Schema creation script
│   └── models.py                   # ORM models (User, Listing, Booking…)
│
│  ── Authentication ────────────────────────────────────────────
├── auth/
│   ├── __init__.py
│   └── jwt_handler.py              # JWT decode, verify, get_current_user
│
│  ── API Routers ───────────────────────────────────────────────
├── routers/
│   ├── __init__.py
│   ├── chat.py                     # POST /chat, /sessions…               [Part 1]
│   ├── health.py                   # GET /health                           [Shared]
│   ├── recommendation.py           # Recommendation & FAISS index mgmt     [Part 2]
│   └── listings.py                 # CRUD listing/user exploration         [Shared]
│
│  ── Business Logic ────────────────────────────────────────────
├── services/
│   ├── __init__.py
│   ├── chat_service.py             # Session management, history, saving   [Part 1]
│   ├── recommendation_service.py   # FAISS recommendation engine           [Part 2]
│   └── user_service.py             # User profile retrieval                [Shared]
│
│  ── Agent Tools (LangChain) ──────────────────────────────────
├── tools/                                                                  [Part 1]
│   ├── __init__.py                 # Tool registry & get_tools_for_role()
│   ├── recommend_tool.py           # @tool recommend_apartments            [Bridge → Part 2]
│   ├── personalized_tool.py        # @tool get_personalized_recommendations[Bridge → Part 2]
│   ├── faq_tools.py                # @tool list_faq_topics, read_faq_files
│   ├── user_tools.py               # @tool update_my_preferences
│   ├── buyer_tools.py              # @tool favorites, bookings
│   ├── seller_tools.py             # @tool listings, analytics, pricing
│   └── admin_tools.py              # @tool metrics, user search, flagging
│
│  ── Knowledge Base ────────────────────────────────────────────
├── FAQs/                                                                   [Part 1]
│   ├── Apartment types explained.txt
│   ├── Furnished vs unfurnished.txt
│   ├── How pricing works.txt
│   ├── How to search for apartments.txt
│   └── What cities are available.txt
│
│  ── Dataset ───────────────────────────────────────────────────
└── data/                                                                   [Part 2]
    └── unified_rent_apartments.csv  # 12,000+ Egyptian rental listings (~3.5 MB)
```

---

## 4. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                          CLIENT LAYER                                   │
│   ┌─────────────────┐       ┌──────────────────────────────────┐       │
│   │  Streamlit Chat  │       │  Mobile / Web App (REST Client)  │       │
│   │  (app.py)        │       │  → FastAPI (api.py)              │       │
│   └────────┬─────────┘       └──────────────┬───────────────────┘       │
└────────────┼────────────────────────────────┼───────────────────────────┘
             │                                │
═════════════╪════════════════════════════════╪════════════════════════════
             │         PART 1: CHATBOT + TOOLS                  │
             ▼                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  ┌────────────────────────────────────────────────────────────────┐     │
│  │  LangGraph ReAct Agent  (agent.py)                             │     │
│  │  • Dynamic system prompt (per user role + profile)             │     │
│  │  • Role-based tool selection                                   │     │
│  │  • LLM: Qwen3-4B via LM Studio (localhost:1234)               │     │
│  └────────────────────────┬───────────────────────────────────────┘     │
│                           │ invokes                                     │
│  ┌────────────────────────▼───────────────────────────────────────┐     │
│  │  TOOLS  (tools/)                                               │     │
│  │                                                                │     │
│  │  Pure chatbot tools:           Bridge tools (→ Part 2):        │     │
│  │  • list_faq_topics             • recommend_apartments ─────────┼──┐  │
│  │  • read_faq_files              • get_personalized_recs ────────┼──┤  │
│  │  • update_my_preferences                                      │  │  │
│  │  • get_my_favorites                                           │  │  │
│  │  • add_to_favorites                                           │  │  │
│  │  • remove_from_favorites                                      │  │  │
│  │  • book_viewing / get_my_bookings                             │  │  │
│  │  • get_my_listings / get_listing_analytics                    │  │  │
│  │  • update_listing_price                                       │  │  │
│  │  • get_platform_metrics / search_users / flag_listing         │  │  │
│  └───────────────────────────────────────────────────────────────┘  │  │
│                                                                     │  │
│  ┌─────────────────────┐   ┌──────────────────┐                    │  │
│  │  Chat Service       │   │  FAQ Files        │                    │  │
│  │  (chat_service.py)  │   │  (FAQs/*.txt)     │                    │  │
│  │  Sessions, history  │   │  5 topics          │                    │  │
│  └─────────────────────┘   └──────────────────┘                    │  │
└─────────────────────────────────────────────────────────────────────┘  │
                                                                        │
════════════════════════════════════════════════════════════════════════ │
             PART 2: RECOMMENDATION SYSTEM                              │
                                                                        │
┌───────────────────────────────────────────────────────────────────────┐│
│                                                                       ││
│  ┌─────────────────────────────────────────────────────────────┐      ││
│  │  RecommendationService  (recommendation_service.py)         │ ◄───┘│
│  │                                                             │      │
│  │  • FAISS IndexFlatIP (56-dim, 12K+ vectors)                 │      │
│  │  • Criteria-based search (search_by_criteria)               │      │
│  │  • Behavior-based personalization (recommend_for_user)      │      │
│  │  • Similar listings (get_similar_listings)                  │      │
│  │  • Incremental index updates (add / remove / update)        │      │
│  └──────────────────────────┬──────────────────────────────────┘      │
│                             │                                         │
│  ┌──────────────────────────▼──────────────────────────────────┐      │
│  │  DataBundle  (data_loader.py)                               │      │
│  │                                                             │      │
│  │  • CSV → Clean DataFrame (12K+ rows)                        │      │
│  │  • MinMaxScaler on [price, area, beds, baths, lat, lng]     │      │
│  │  • KNN (Ball-Tree, k=20)                                   │      │
│  │  • Unique cities & property types                           │      │
│  └──────────────────────────┬──────────────────────────────────┘      │
│                             │                                         │
│  ┌──────────────────────────▼──────────────────────────────────┐      │
│  │  unified_rent_apartments.csv   (data/)                      │      │
│  │  ~3.5 MB · 12,000+ listings · Egyptian rental market        │      │
│  └─────────────────────────────────────────────────────────────┘      │
│                                                                       │
└───────────────────────────────────────────────────────────────────────┘

════════════════════════════════════════════════════════════════════════
             SHARED INFRASTRUCTURE

┌───────────────────────────────────────────────────────────────────────┐
│  ┌─────────────────────┐   ┌─────────────────────┐                   │
│  │  SQL Server (remote) │   │  JWT Auth            │                   │
│  │  Users, Listings,    │   │  (jwt_handler.py)    │                   │
│  │  Chats, Bookings,    │   │  Bearer token auth   │                   │
│  │  Interactions        │   │  Role extraction      │                   │
│  └─────────────────────┘   └─────────────────────┘                   │
└───────────────────────────────────────────────────────────────────────┘
```

---

## 5. Configuration & Environment

All configuration is managed in `config/settings.py` via environment variables with sensible defaults:

| Variable | Default | Used By | Description |
|----------|---------|---------|-------------|
| `DATABASE_URL` | `mssql+pyodbc://db52455:...@db52455.public.databaseasp.net/db52455?driver=ODBC+Driver+17+for+SQL+Server&Encrypt=no&TrustServerCertificate=yes` | Both | SQLAlchemy connection string for MS SQL Server |
| `JWT_SECRET` | `super-secret-marn-jwt-key` | Part 1 | Secret key for JWT token signing |
| `JWT_ALGORITHM` | `HS256` | Part 1 | JWT signing algorithm |
| `LLM_BASE_URL` | `http://localhost:1234/v1` | Part 1 | LM Studio OpenAI-compatible API endpoint |
| `LLM_MODEL` | `qwen3-4b` | Part 1 | Model identifier loaded in LM Studio |
| `LLM_TIMEOUT` | `600` (seconds) | Part 1 | Request timeout for LLM calls |

### LLM Configuration Details (Part 1)

| Parameter | Value | Description |
|-----------|-------|-------------|
| Provider | LM Studio | Local inference server, OpenAI-compatible REST API |
| Model | `qwen3-4b` | Default (configurable via env) |
| Temperature | 0.4 | Balanced creativity/accuracy |
| Max Tokens | 2,048 | Per-response token limit |
| API Key | `"lm-studio"` | Placeholder, ignored by LM Studio |
| Timeout | 600s | 10-minute timeout for complex tool chains |

---

## 6. Database Layer

### Engine (`db/engine.py`)

- **Engine**: SQLAlchemy `create_engine` with connection pooling
  - `pool_pre_ping=True` – Validates connections before use
  - `pool_size=10` – Maintains 10 persistent connections
  - `max_overflow=20` – Allows up to 20 additional connections under load
- **Session Factory**: `SessionLocal` (autocommit=False, autoflush=False)
- **FastAPI Dependency**: `get_db()` generator provides scoped sessions

### Database Models (`db/models.py`)

All models use SQLAlchemy 2.0 declarative style with `Mapped` types and UUID primary keys (`UNIQUEIDENTIFIER` for MSSQL).

#### `users` Table

| Column | Type | Constraints | Used By | Description |
|--------|------|-------------|---------|-------------|
| `id` | UNIQUEIDENTIFIER | PK, default uuid4 | Both | Unique identifier |
| `name` | String(100) | NOT NULL | Both | Full name |
| `email` | String(255) | UNIQUE, NOT NULL | Both | Email address |
| `phone` | String(20) | Nullable | — | Phone number |
| `role` | String(20) | NOT NULL | Part 1 | `'buyer'`, `'seller'`, or `'admin'` |
| `preferred_city` | String(50) | Nullable | Part 2 | Preferred city for recommendations |
| `preferred_budget` | Integer | Nullable | Part 2 | Monthly budget in EGP |
| `language` | String(5) | Nullable | Part 1 | `'ar'` or `'en'` |
| `created_at` | DateTime | default utcnow | — | Account creation timestamp |

**Relationships**: `listings`, `favorites`, `bookings`, `chat_sessions`, `interactions`

#### `listings` Table

| Column | Type | Constraints | Used By | Description |
|--------|------|-------------|---------|-------------|
| `id` | UNIQUEIDENTIFIER | PK, default uuid4 | Both | Listing's unique identifier |
| `owner_id` | UNIQUEIDENTIFIER | FK → users.id | Part 1 | Seller who owns this listing |
| `title` | String(200) | NOT NULL | Part 2 | Listing title (used for TF-IDF) |
| `price` | Integer | NOT NULL | Part 2 | Monthly rent in EGP |
| `area` | Float | NOT NULL | Part 2 | Size in m² |
| `bedrooms` | Integer | NOT NULL | Part 2 | Number of bedrooms |
| `bathrooms` | Integer | NOT NULL | Part 2 | Number of bathrooms |
| `city` | String(50) | NOT NULL | Part 2 | City name |
| `region` | String(100) | NOT NULL | Part 2 | Region/neighborhood |
| `property_type` | String(20) | NOT NULL | Part 2 | apartment, studio, duplex, penthouse |
| `furnished` | Boolean | NOT NULL | Part 2 | Whether furnished |
| `status` | String(20) | default `'active'` | Part 1 | `'active'`, `'suspended'` |
| `views_count` | Integer | default 0 | Part 1 | View counter for analytics |
| `created_at` | DateTime | default utcnow | — | Listing creation timestamp |

#### `favorites` Table — *Part 1 (Buyer Tools)*

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UNIQUEIDENTIFIER | PK | Favorite record ID |
| `user_id` | UNIQUEIDENTIFIER | FK → users.id | User who favorited |
| `listing_id` | UNIQUEIDENTIFIER | FK → listings.id | Favorited listing |
| `created_at` | DateTime | default utcnow | Timestamp |

#### `bookings` Table — *Part 1 (Buyer Tools)*

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UNIQUEIDENTIFIER | PK | Booking record ID |
| `buyer_id` | UNIQUEIDENTIFIER | FK → users.id | Buyer requesting the viewing |
| `listing_id` | UNIQUEIDENTIFIER | FK → listings.id | Listing to view |
| `preferred_date` | Date | NOT NULL | Desired viewing date |
| `status` | String(20) | default `'pending'` | `'pending'`, `'confirmed'`, `'cancelled'` |
| `created_at` | DateTime | default utcnow | Timestamp |

#### `chat_sessions` Table — *Part 1 (Chat Persistence)*

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UNIQUEIDENTIFIER | PK | Session ID |
| `user_id` | UNIQUEIDENTIFIER | FK → users.id | Session owner |
| `created_at` | DateTime | default utcnow | Session start |
| `last_message_at` | DateTime | default utcnow | Last activity |

**Relationships**: `user`, `messages` (cascade delete)

#### `chat_messages` Table — *Part 1 (Chat Persistence)*

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UNIQUEIDENTIFIER | PK | Message ID |
| `session_id` | UNIQUEIDENTIFIER | FK → chat_sessions.id | Parent session |
| `role` | String(10) | NOT NULL | `'human'` or `'ai'` |
| `content` | Text | NOT NULL | Message body |
| `created_at` | DateTime | default utcnow | Timestamp |

#### `user_interactions` Table — *Part 2 (Recommendation Training)*

| Column | Type | Constraints | Description |
|--------|------|-------------|-------------|
| `id` | UNIQUEIDENTIFIER | PK | Interaction record ID |
| `user_id` | UNIQUEIDENTIFIER | FK → users.id | User who performed the action |
| `unified_id` | String(100) | NOT NULL | CSV `unified_id` (links to recommendation dataset) |
| `listing_id` | UNIQUEIDENTIFIER | FK → listings.id, Nullable | DB listing UUID (if applicable) |
| `interaction_type` | String(20) | NOT NULL | `'view'`, `'save'`, `'contact'`, `'share'`, `'search'`, `'rent'` |
| `interaction_metadata` | Text | Nullable | JSON-encoded extra data |
| `created_at` | DateTime | default utcnow | Timestamp |

### Entity Relationship Diagram

```
                         Part 1 Tables                    Part 2 Tables
                    ┌─────────────────────┐          ┌──────────────────────┐
                    │                     │          │                      │
┌──────────┐  1:N  │  ┌──────────────┐   │    1:N   │  ┌────────────────┐  │
│  users   │───────┼─►│ chat_sessions │   │   ┌──────┼─►│user_interactions│  │
│          │       │  └──────┬───────┘   │   │      │  └────────────────┘  │
│          │       │    1:N  │           │   │      │                      │
│          │       │  ┌──────▼───────┐   │   │      └──────────────────────┘
│          │       │  │chat_messages  │   │   │
│          │       │  └──────────────┘   │   │
│          │       │                     │   │
│          │──1:N──┤  ┌──────────────┐   │   │
│          │       │  │  favorites   │   │   │
│          │       │  └──────────────┘   │   │
│          │       │                     │   │
│          │──1:N──┤  ┌──────────────┐   │   │
│          │       │  │  bookings    │   │   │
│          │       │  └──────────────┘   │   │
│          │       └─────────────────────┘   │
│          │──1:N───────────────────────────┘
│          │
│          │──1:N──┌──────────────┐
│          │       │   listings   │   ← Used by BOTH parts
└──────────┘       └──────────────┘
```

### Schema Initialization

```bash
python -m db.init_db
```

Calls `Base.metadata.create_all(bind=engine)` to generate DDL from the ORM models.

---

## 7. Authentication & Authorization

### JWT Authentication (`auth/jwt_handler.py`)

The API uses **Bearer Token (JWT)** authentication:

1. **Token Format**: JWT with HS256 signing
2. **Payload**: Must contain `sub` claim with the user's UUID
3. **Security Scheme**: `HTTPBearer` (FastAPI dependency)

#### Flow

```
Client → Authorization: Bearer <jwt_token>
  │
  ├── HTTPBearer extracts token
  ├── decode_token(token) → jwt.decode(token, JWT_SECRET, HS256)
  │     └── Raises 401 on JWTError
  ├── Extract user_id from payload["sub"]
  ├── db.query(User).filter(User.id == user_id)
  │     └── Raises 401 if user not found
  └── Returns User ORM object
```

#### Key Functions

| Function | Input | Output | Description |
|----------|-------|--------|-------------|
| `decode_token(token)` | JWT string | Dict payload | Verifies and decodes JWT, raises 401 on failure |
| `get_current_user(credentials, db)` | HTTPBearer + DB session | `User` object | FastAPI dependency — extracts current user from JWT |

### Role-Based Access Control (RBAC) — *Part 1*

Three roles are supported, each with distinct tool access:

| Role | Description | Exclusive Tools |
|------|-------------|-----------------|
| **buyer** | Apartment seeker | Favorites management, booking viewings |
| **seller** | Property owner | Listing management, analytics, price updates |
| **admin** | Platform administrator | Platform metrics, user search, listing flagging |

All roles share: `recommend_apartments`, `get_personalized_recommendations`, `list_faq_topics`, `read_faq_files`, `update_my_preferences`

---

# Part 1 – The Chatbot + Tools

> This part covers the **conversational AI agent**, its **tool ecosystem**, the **FAQ knowledge base**, **chat persistence**, and the **Streamlit UI**. The chatbot is the user-facing interface; it reasons about user intent and delegates to tools — some of which bridge into Part 2 (the recommendation system).

---

## 8.1 AI Agent System (LangGraph)

### Agent Architecture (`agent.py`)

The application uses **LangGraph's `create_react_agent`** which implements a ReAct (Reasoning + Acting) loop:

```
                    ┌──────────────────┐
                    │   System Prompt   │
                    │  (role-specific)  │
                    └────────┬─────────┘
                             │
User Message ──► ┌───────────▼───────────┐
                 │    LLM (Qwen3-4B)     │ ◄──── Chat History
                 │                       │
                 │  "Should I call a     │
                 │   tool or respond     │
                 │   directly?"          │
                 └───────┬───────┬───────┘
                         │       │
              ┌──────────┘       └──────────┐
              ▼                              ▼
        Tool Call                      Direct Response
    ┌─────────────┐                  ┌─────────────────┐
    │ Execute tool │                  │ Return to user   │
    │ (e.g. FAISS) │                  └─────────────────┘
    └──────┬──────┘
           │
           ▼
    Tool Result ──► LLM processes result ──► Response to user
                    (may call more tools)
```

### Dynamic Agent Building (`build_agent`)

For each API chat request, the agent is **dynamically constructed**:

1. **Ensure data is loaded** — `get_data_bundle()` initializes the recommendation engine (Part 2) if not already done
2. **LLM Connection** — `ChatOpenAI` → LM Studio (localhost:1234)
3. **Tool Selection** — `get_tools_for_role(role)` returns role-appropriate tools
4. **System Prompt** — `build_system_prompt(user_profile, role)` generates personalized context
5. **Create Agent** — `create_react_agent(model, tools, prompt)`

### System Prompt Structure

The system prompt is composed dynamically:

```
[Base prompt — all roles]
  • Identity: MARN, a helpful Egyptian real-estate chatbot
  • Behavior: greet warmly, use markdown tables/lists, respond concisely
  • Language: match the user's language (Arabic/English)

[Role-specific addendum]
  • Buyer:  name, preferred city, budget, available tools
  • Seller: name, listing count, available tools
  • Admin:  name, available tools, confirmation for destructive actions
```

### Request Flow – FastAPI `/api/v1/chat`

```
Client (POST /api/v1/chat with {userId, message, session_id?})
  │
  ├─1─► _get_user_or_404(db, userId)           → Lookup user in SQL Server
  ├─2─► get_or_create_session(db, user, sid?)   → Retrieve/create ChatSession
  ├─3─► load_history(db, session_id, limit=40)  → Load last 40 messages as LangChain objects
  ├─4─► get_user_profile(db, user_id)           → Fetch preferences, role, listing count
  ├─5─► build_agent(role, profile)              → Build dynamic LangGraph ReAct agent
  ├─6─► agent.invoke({messages: history + user_msg}, config)
  │       │
  │       ├── LLM decides: respond directly OR call tool(s)
  │       ├── Tool execution (e.g., recommend_apartments → Part 2)
  │       ├── LLM incorporates tool results into response
  │       └── Returns final AI reply
  ├─7─► save_exchange(db, session_id, human_msg, ai_reply)
  └─8─► Return ChatResponse{session_id, reply, metadata}
```

### Request Flow – Streamlit Chat UI

```
User types message in Streamlit chat input
  │
  ├─1─► Append to st.session_state.messages (display history)
  ├─2─► Build input_messages = lc_messages[-40:] + [HumanMessage(user_input)]
  ├─3─► agent_executor.invoke({"messages": input_messages})
  │       └── Same ReAct loop as above (LLM ↔ tools)
  ├─4─► Display AI reply with st.markdown()
  └─5─► Append both turns to st.session_state.lc_messages
```

---

## 8.2 Tools Registry (Role-Based)

### `tools/__init__.py` — `get_tools_for_role(role)`

The tool registry determines which tools each role can access. The agent is only given tools appropriate for the authenticated user's role.

### Tool Assignment Matrix

| Tool | Buyer | Seller | Admin | Category |
|------|:-----:|:------:|:-----:|----------|
| `recommend_apartments` | ✅ | ✅ | ✅ | **Bridge → Part 2** |
| `get_personalized_recommendations` | ✅ | ✅ | ✅ | **Bridge → Part 2** |
| `list_faq_topics` | ✅ | ✅ | ✅ | FAQ |
| `read_faq_files` | ✅ | ✅ | ✅ | FAQ |
| `update_my_preferences` | ✅ | ✅ | ✅ | User |
| `get_my_favorites` | ✅ | ❌ | ❌ | Buyer |
| `add_to_favorites` | ✅ | ❌ | ❌ | Buyer |
| `remove_from_favorites` | ✅ | ❌ | ❌ | Buyer |
| `book_viewing` | ✅ | ❌ | ❌ | Buyer |
| `get_my_bookings` | ✅ | ❌ | ❌ | Buyer |
| `get_my_listings` | ❌ | ✅ | ❌ | Seller |
| `get_listing_analytics` | ❌ | ✅ | ❌ | Seller |
| `update_listing_price` | ❌ | ✅ | ❌ | Seller |
| `get_platform_metrics` | ❌ | ❌ | ✅ | Admin |
| `search_users` | ❌ | ❌ | ✅ | Admin |
| `flag_listing` | ❌ | ❌ | ✅ | Admin |

### Tool Details

#### Bridge Tools (Part 1 → Part 2)

##### `recommend_apartments` (`tools/recommend_tool.py`)

Wraps `RecommendationService.search_by_criteria()`. This is the **primary bridge** from the chatbot to the recommendation engine.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `price` | float | No | Desired monthly rent (EGP) |
| `area` | float | No | Desired area (m²) |
| `bedrooms` | int | No | Number of bedrooms |
| `bathrooms` | int | No | Number of bathrooms |
| `city` | str | No | City (lowercase): cairo, giza, alexandria… |
| `property_type` | str | No | apartment, studio, duplex, penthouse |
| `furnished` | str | No | "yes" or "no" |
| `top_k` | int | No | Results count (1–10, default 5) |

**Returns**: Markdown table of matching apartments.

##### `get_personalized_recommendations` (`tools/personalized_tool.py`)

Wraps `RecommendationService.recommend_for_user()`. Uses the user's **interaction history** from the database.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `top_k` | int | No | Results count (default 8, max 15) |
| `history_depth` | int | No | Interactions to consider (default 50) |

**Returns**: Markdown table of personalized recommendations. Requires ≥ 3 interactions; falls back to a message otherwise.

#### Buyer Tools (`tools/buyer_tools.py`)

| Tool | Parameters | Side Effects | Description |
|------|-----------|--------------|-------------|
| `get_my_favorites` | — | — | List all favorited listings |
| `add_to_favorites` | `listing_id` (UUID) | Creates `Favorite` + records `save` interaction | Save a listing |
| `remove_from_favorites` | `listing_id` (UUID) | Deletes `Favorite` | Remove from favorites |
| `book_viewing` | `listing_id` (UUID), `preferred_date` (YYYY-MM-DD) | Creates `Booking` + records `contact` interaction | Schedule a viewing |
| `get_my_bookings` | — | — | List booked viewings with status |

#### Seller Tools (`tools/seller_tools.py`)

| Tool | Parameters | Side Effects | Description |
|------|-----------|--------------|-------------|
| `get_my_listings` | — | — | List owned listings with price & status |
| `get_listing_analytics` | `listing_id` (UUID) | — | View count & status for a listing |
| `update_listing_price` | `listing_id` (UUID), `new_price` (int) | Updates `Listing.price` | Change listing rent price |

#### Admin Tools (`tools/admin_tools.py`)

| Tool | Parameters | Side Effects | Description |
|------|-----------|--------------|-------------|
| `get_platform_metrics` | `date_range` (str) | — | Total users, listings, bookings |
| `search_users` | `query` (str) | — | Search users by name/email (max 10) |
| `flag_listing` | `listing_id` (UUID), `reason` (str) | Sets `Listing.status = "suspended"` | Suspend a listing for violation |

#### User Tools (`tools/user_tools.py`)

| Tool | Parameters | Side Effects | Description |
|------|-----------|--------------|-------------|
| `update_my_preferences` | `city` (str), `budget` (int) | Updates `User.preferred_city` & `User.preferred_budget` | Update user preferences |

---

## 8.3 FAQ Knowledge Base

### Structure

The FAQ system is a file-based knowledge base in `FAQs/`. The agent reads these files on demand:

| File | Topic |
|------|-------|
| `Apartment types explained.txt` | Apartment, studio, duplex, penthouse descriptions |
| `Furnished vs unfurnished.txt` | Differences and pricing implications |
| `How pricing works.txt` | Rental pricing factors in Egypt |
| `How to search for apartments.txt` | How to use the chatbot effectively |
| `What cities are available.txt` | Full list of 25+ Egyptian cities covered |

### Tools

| Tool | Description |
|------|-------------|
| `list_faq_topics()` | Scans `FAQs/` directory, returns topic names (filename without `.txt`) |
| `read_faq_files(file_names)` | Reads content of one or more FAQ files, returns combined markdown |

### Agent Workflow

```
User: "What cities do you cover?"
  │
  ├─► Agent calls list_faq_topics() → Gets all topic names
  ├─► Agent calls read_faq_files(["What cities are available"])
  │     → Reads file content with path-traversal protection
  └─► Agent formats and presents FAQ content to user
```

### Security

- File names are sanitized: `/`, `\`, `..` sequences are stripped
- Only `.txt` files in the FAQs directory are accessible
- Graceful error handling for missing files

---

## 8.4 Chat Service & Persistence

### `services/chat_service.py`

Manages chat session lifecycle and message persistence in SQL Server.

| Function | Description |
|----------|-------------|
| `get_or_create_session(db, user_id, session_id?)` | Retrieves an existing session by UUID or creates a new one |
| `load_history(db, session_id, limit=40)` | Loads last 40 messages as LangChain `HumanMessage`/`AIMessage` objects (chronological order) |
| `save_exchange(db, session_id, human_msg, ai_msg)` | Saves both human and AI messages, updates `last_message_at` on the session |

### `services/user_service.py`

| Function | Description |
|----------|-------------|
| `get_user_profile(db, user_id)` | Returns dict with id, name, email, role, preferences. For sellers, also includes `listing_count`. Used to personalize the system prompt. |

---

## 8.5 Streamlit Chat UI

### Entry Point

```bash
streamlit run app.py
```

Opens on `http://localhost:8501`

### UI Components

| Component | Description |
|-----------|-------------|
| **Sidebar** | App branding ("MARN"), usage instructions, quick topics, clear conversation button, LM Studio status indicator |
| **Header** | Centered title "🏠 MARN Apartment Finder" with description |
| **Chat Area** | Full chat history with avatars (🏠 assistant, 👤 user) |
| **Welcome Message** | Bilingual greeting (Arabic + English) shown on first load |
| **Input** | Bottom-fixed chat input with placeholder text |

### Design Features

- **Custom CSS**: Inter font (Google Fonts), dark gradient sidebar, rounded chat bubbles, styled markdown tables
- **RTL/LTR Support**: `unicode-bidi: plaintext` for automatic Arabic/English direction
- **LM Studio Status**: Real-time green/red indicator showing if the LLM backend is online (checks `localhost:1234/v1/models`)
- **Markdown Rendering**: Native rendering of tables, lists, bold text in AI responses
- **Hidden Elements**: Streamlit main menu, footer, and header hidden via CSS

### Session State

| Key | Type | Description |
|-----|------|-------------|
| `messages` | `list[dict]` | Display messages `{role, content}` for rendering |
| `lc_messages` | `list[BaseMessage]` | LangChain message objects for agent context |

### History Management

- Maximum 40 messages retained in `lc_messages` to prevent context window overflow
- Both display messages and LangChain messages are cleared when "🗑️ Clear conversation" is clicked

---

## 8.6 Chat API Endpoints

**Base URL**: `http://localhost:8000/api/v1`

---

### `POST /api/v1/chat`

Send a message to the AI chatbot and receive a response.

**Request Body**:
```json
{
  "userId": "uuid-string",
  "session_id": "uuid-string (optional)",
  "message": "I need a 2-bedroom apartment in Cairo"
}
```

**Response** (`200 OK`):
```json
{
  "session_id": "uuid-string",
  "reply": "**Found 5 matching apartments**: ...",
  "metadata": {
    "user_role": "buyer",
    "tools_used": []
  }
}
```

**Errors**: `400` Invalid UUID · `404` User not found · `500` Agent error

---

### `POST /api/v1/sessions`

List all chat sessions for a user.

**Request Body**:
```json
{
  "userId": "uuid-string"
}
```

**Response** (`200 OK`):
```json
{
  "sessions": [
    {
      "session_id": "uuid-string",
      "created_at": "2026-05-25T10:30:00",
      "last_message_at": "2026-05-25T11:45:00"
    }
  ]
}
```

---

### `POST /api/v1/sessions/messages`

Retrieve all messages in a specific chat session.

**Request Body**:
```json
{
  "userId": "uuid-string",
  "session_id": "uuid-string"
}
```

**Response** (`200 OK`):
```json
{
  "messages": [
    {
      "role": "human",
      "content": "Show me apartments in Cairo",
      "created_at": "2026-05-25T10:30:00"
    },
    {
      "role": "ai",
      "content": "Here are some apartments...",
      "created_at": "2026-05-25T10:30:05"
    }
  ]
}
```

**Errors**: `400` Invalid UUID · `404` User or session not found

---

# Part 2 – The Recommendation System

> This part covers the **data pipeline**, the **FAISS-powered recommendation engine**, the three **recommendation strategies** (criteria, behavior, similar), **incremental index management**, and the **recommendation API endpoints**. The chatbot (Part 1) bridges into this system via `recommend_apartments` and `get_personalized_recommendations` tools.

---

## 9.1 Data Loading & Preprocessing Pipeline

### Source Data

- **File**: `data/unified_rent_apartments.csv` (~3.5 MB, 12,000+ rows)
- **Origin**: Scraped Egyptian rental listing platforms (see `data_collection/` directory)

### Pipeline Steps (`data_loader.py`)

```
CSV File (unified_rent_apartments.csv)
  │
  ├─1─► pd.read_csv(DATA_PATH)
  │
  ├─2─► Deduplication: drop_duplicates(subset=["unified_id"])
  │
  ├─3─► Drop rows missing critical columns: price, lat, lng, area
  │
  ├─4─► Coerce bedrooms/bathrooms to numeric; fill NaN with median
  │
  ├─5─► Normalize categoricals to lowercase: type, city, region, furnished
  │
  ├─6─► Reset index (consistent positional indexing)
  │
  ├─7─► MinMaxScaler on 6 numeric features → [0, 1]:
  │       [price, area, bedrooms, bathrooms, lat, lng]
  │
  ├─8─► Fit KNN (Ball-Tree, euclidean, k=20) on normalized matrix
  │
  └─9─► Return DataBundle dataclass
```

### `DataBundle` Dataclass

| Field | Type | Description |
|-------|------|-------------|
| `df_clean` | `pd.DataFrame` | Cleaned, deduplicated DataFrame |
| `scaler` | `MinMaxScaler` | Fitted scaler for numeric features |
| `X_all` | `np.ndarray` (n × 6) | Normalized numeric feature matrix |
| `knn_global` | `NearestNeighbors` | Fitted KNN model (Ball-Tree, k=20) |
| `numeric_features` | `list[str]` | `["price", "area", "bedrooms", "bathrooms", "lat", "lng"]` |
| `unique_cities` | `list[str]` | Sorted list of all cities in dataset |
| `unique_types` | `list[str]` | Sorted list of all property types |

### Caching Strategy

- **Singleton Pattern**: `_cached_bundle` global variable ensures data is loaded exactly once
- Works with both Streamlit (`app.py`) and FastAPI (`api.py`) — replaces `@st.cache_resource`

---

## 9.2 Recommendation Engine (FAISS + ML)

### `RecommendationService` (`services/recommendation_service.py`)

The recommendation engine is the core ML component. It uses a **hybrid approach** combining FAISS vector search with behavioral analysis.

### Feature Vector Construction (56 dimensions)

```
Feature Vector = [Numeric Features (6-dim)] + [TF-IDF on Title (50-dim)]
                  │                              │
                  ├── price     (scaled 0-1)      ├── Top 50 TF-IDF terms
                  ├── area      (scaled 0-1)      │   from listing titles
                  ├── bedrooms  (scaled 0-1)      │   (English stop words removed)
                  ├── bathrooms (scaled 0-1)      │
                  ├── lat       (scaled 0-1)      │
                  └── lng       (scaled 0-1)      │
                                                  │
                  All vectors L2-normalized for cosine similarity
                  via Inner Product (FAISS IndexFlatIP)
```

### FAISS Index

| Property | Value |
|----------|-------|
| **Index Type** | `IndexIDMap` wrapping `IndexFlatIP` |
| **Similarity** | Inner Product (= Cosine Similarity after L2 normalization) |
| **Dimension** | 56 (6 numeric + 50 TF-IDF) |
| **Size** | ~12,000 vectors at startup |
| **Thread Safety** | `threading.Lock` on all mutations |

### ID Mapping System

Three bidirectional dictionaries maintain mapping coherence:

| Dictionary | Key → Value | Purpose |
|-----------|-------------|---------|
| `id_to_row` | FAISS int ID → DataFrame row index | Retrieve listing data from FAISS result |
| `unified_id_to_faiss_id` | CSV unified_id → FAISS int ID | Lookup by external ID |
| `faiss_id_to_unified_id` | FAISS int ID → CSV unified_id | Reverse lookup |

---

## 9.3 Recommendation Strategies

### Strategy 1: Criteria-Based Search (`search_by_criteria`)

Used by the `recommend_apartments` tool (Part 1) and called when users specify filters.

```
User query: "2 bed apartment in Cairo, ~8000 EGP"
  │
  ├─1─► Categorical pre-filter on DataFrame:
  │       city == "cairo" AND type == "apartment"
  │
  ├─2─► Build query vector from provided numeric values
  │       (missing values filled with subset medians)
  │
  ├─3─► FAISS search on GLOBAL index (top_k × 5 candidates)
  │
  ├─4─► Filter results to only include listings in pre-filtered subset
  │
  └─5─► Return top_k results with similarity scores
```

**Key Design**: Searches the *global* index for speed but post-filters to the categorical subset, avoiding the overhead of building per-query sub-indices.

### Strategy 2: Behavior-Based Personalization (`recommend_for_user`)

Used by the `get_personalized_recommendations` tool (Part 1) and the `/recommendations/for-you` endpoint.

```
User's interaction history (last 50 interactions from DB)
  │
  ├─1─► Map interactions to feature vectors via unified_id → FAISS lookup
  │
  ├─2─► Compute interaction weights:
  │       ┌─────────────────────────────────────────┐
  │       │ Type     │ Weight │ Rationale            │
  │       ├──────────┼────────┼──────────────────────┤
  │       │ view     │  1.0   │ Passive browsing     │
  │       │ search   │  2.0   │ Active intent        │
  │       │ share    │  2.0   │ Social validation    │
  │       │ save     │  3.0   │ Explicit interest    │
  │       │ favorite │  3.0   │ Explicit interest    │
  │       │ contact  │  5.0   │ High-intent action   │
  │       │ booking  │  5.0   │ High-intent action   │
  │       │ rent     │ 10.0   │ Conversion signal    │
  │       └─────────────────────────────────────────┘
  │       + Recency decay: weight × 0.95^(age_in_days)
  │
  ├─3─► DBSCAN geographic clustering (eps=0.2, min_samples=1):
  │       Clusters interactions by [lat, lng] to identify interest zones
  │
  ├─4─► For each cluster:
  │       ├── Compute weighted centroid profile vector
  │       ├── L2 normalize
  │       └── FAISS search for 15 nearest neighbors
  │
  ├─5─► Merge candidates across clusters:
  │       score = cluster_weight × (1 / (distance + 0.01))
  │       Exclude already-interacted listings
  │
  └─6─► Sort by score, return top_k
```

### Strategy 3: Similar Listings (`get_similar_listings`)

Used by the `/recommendations/similar` endpoint.

```
Input: unified_id of a listing
  │
  ├─1─► Look up feature vector from FAISS index
  ├─2─► FAISS search for top_k+1 nearest neighbors
  ├─3─► Exclude the input listing itself
  └─4─► Return top_k similar listings with cosine similarity scores
```

---

## 9.4 Incremental Index Management

The engine supports live updates without rebuilding the entire index:

| Operation | Method | Description |
|-----------|--------|-------------|
| **Add** | `add_listing(data)` | Compute 56-dim vector, add to FAISS with new ID, update DataFrame + all mappings |
| **Remove** | `remove_listing(uid)` | Remove from FAISS index, clean all 3 mappings, drop row from DataFrame |
| **Update** | `update_listing(uid, data)` | Atomic remove → add with same unified_id (preserves references) |
| **Rebuild** | `initialize_from_bundle(bundle)` | Full re-initialization from DataBundle (via `/index/rebuild` endpoint) |

All mutations are **thread-safe** via `threading.Lock`.

### DB Listing → FAISS Vector Conversion

When adding DB listings to the FAISS index, `_listing_to_faiss_data()` converts a `Listing` ORM object:

```python
{
    "unified_id": str(listing.id),
    "title": listing.title,
    "price": float(listing.price),
    "area": float(listing.area),
    "bedrooms": int(listing.bedrooms),
    "bathrooms": int(listing.bathrooms),
    "lat": 0.0,     # DB Listing model doesn't store lat/lng
    "lng": 0.0,
    "city": listing.city,
    "region": listing.region,
    "type": listing.property_type,
    "furnished": "yes" / "no",
}
```

---

## 9.5 Recommendation API Endpoints

**Base URL**: `http://localhost:8000/api/v1`

---

### `POST /api/v1/recommendations/for-you`

Get behavior-based personalized recommendations.

**Request Body**:
```json
{
  "userId": "uuid-string"
}
```

**Query Parameters**:
- `top_k` (int, default 8) – Number of recommendations
- `history_depth` (int, default 50) – Interactions to consider

**Response** (`200 OK`): Array of unified_id strings
```json
["uid_001", "uid_042", "uid_103"]
```

Returns `[]` if no interactions found.

---

### `POST /api/v1/recommendations/similar`

Get listings similar to a specific listing.

**Request Body**:
```json
{
  "userId": "uuid-string",
  "unified_id": "listing-unified-id",
  "top_k": 5
}
```

**Response** (`200 OK`):
```json
{
  "recommendations": [
    {
      "unified_id": "...",
      "type": "apartment",
      "price": 8000.0,
      "area": 120.0,
      "bedrooms": 2,
      "bathrooms": 1,
      "city": "cairo",
      "region": "maadi",
      "furnished": "yes",
      "lat": 30.05,
      "lng": 31.23,
      "score": 0.95
    }
  ],
  "count": 5,
  "source": "similar"
}
```

**Side Effect**: Automatically records a `view` interaction for the queried listing.

---

### `POST /api/v1/interactions`

Record a user interaction with a listing (feeds the recommendation engine).

**Request Body**:
```json
{
  "userId": "uuid-string",
  "unified_id": "listing-unified-id",
  "listing_id": "db-listing-uuid (optional)",
  "interaction_type": "view",
  "interaction_metadata": {"source": "search_results"}
}
```

**Response** (`200 OK`):
```json
{
  "status": "ok",
  "interaction_id": "uuid-string"
}
```

**Valid interaction types**: `view`, `save`, `contact`, `share`, `search`, `rent`, `favorite`, `booking`

---

### `GET /api/v1/recommendations/filters`

Get available filter options derived from the dataset.

**Response** (`200 OK`):
```json
{
  "cities": ["alexandria", "cairo", "giza", "red sea", ...],
  "types": ["apartment", "duplex", "penthouse", "studio"]
}
```

---

### `POST /api/v1/index/add-listing`

Add a new database listing to the FAISS index.

**Request Body**: `{ "propertyId": "db-listing-uuid" }`

**Response**: `{ "status": "added", "propertyId": "...", "faiss_id": 12001, "index_size": 12001 }`

**Errors**: `400` Invalid UUID · `404` Listing not found in DB

---

### `POST /api/v1/index/remove-listing`

Remove a listing from the FAISS index.

**Request Body**: `{ "propertyId": "db-listing-uuid" }`

**Response**: `{ "status": "removed", "propertyId": "...", "index_size": 11999 }`

**Errors**: `404` Listing not found in FAISS index

---

### `POST /api/v1/index/update-listing`

Update a listing in the FAISS index (remove old vector, re-add with fresh DB data).

**Request Body**: `{ "propertyId": "db-listing-uuid" }`

**Response**: `{ "status": "updated", "propertyId": "...", "faiss_id": 12002, "index_size": 12000 }`

**Errors**: `400` Invalid UUID · `404` Listing not in DB or FAISS

---

### `GET /api/v1/index/status`

Diagnostic endpoint for the FAISS index.

**Response**:
```json
{
  "status": "ok",
  "total_vectors": 12000,
  "total_listings_in_df": 12000,
  "id_mappings_count": 12000
}
```

---

### `POST /api/v1/index/rebuild`

Completely rebuild the FAISS index from the CSV data.

**Response**: `{ "status": "rebuilt", "total_listings": 12000, "index_size": 12000 }`

---

## 10. How the Two Parts Connect

The two parts are connected at **two integration points**:

### Integration Point 1: Tool Wrappers (Chatbot → Recommendation)

```
Part 1 (Agent)                              Part 2 (Recommendation)
─────────────                               ────────────────────────
LLM decides to search        →    recommend_tool.py
  ↓                                    ↓
recommend_apartments()        →    _service.search_by_criteria(...)
  ↓                                    ↓
Markdown table returned       ←    FAISS search + format results
  ↓
LLM presents to user
```

```
Part 1 (Agent)                              Part 2 (Recommendation)
─────────────                               ────────────────────────
LLM decides to personalize   →    personalized_tool.py
  ↓                                    ↓
get_personalized_recs()       →    _service.recommend_for_user(...)
  ↓                                    ↓
Markdown table returned       ←    DBSCAN + FAISS + scoring
  ↓
LLM presents to user
```

The `_service` (RecommendationService) is injected into the tools at startup via `set_recommendation_service()`.

### Integration Point 2: Interaction Recording (Actions → Training Data)

When Part 1 tools create side effects (e.g., buyer favorites, bookings), they also record interactions in the `user_interactions` table — which Part 2 reads for behavior-based recommendations:

```
Part 1: add_to_favorites()  →  records "save" interaction   →  Part 2 reads for personalization
Part 1: book_viewing()      →  records "contact" interaction →  Part 2 reads for personalization
Part 2: /similar endpoint   →  records "view" interaction    →  Part 2 reads for personalization
```

### Startup Initialization

Both parts share a common initialization path:

```
api.py lifespan startup
  │
  ├── get_data_bundle()        ─── Part 2: Load CSV, clean, fit KNN
  │     ├── load_data()                    → Returns DataBundle
  │     ├── RecommendationService()        → Create engine
  │     ├── .initialize_from_bundle()      → Build FAISS index (56-dim, 12K+ vectors)
  │     ├── set_recommendation_service()   → Inject into recommend_tool.py   ← Bridge
  │     └── set_personalized_service()     → Inject into personalized_tool.py ← Bridge
  │
  └── Ready to serve both chat (Part 1) and recommendation (Part 2) requests
```

---

## 11. Remaining API Endpoints (Health, Exploration)

**Base URL**: `http://localhost:8000/api/v1`

---

### `GET /api/v1/health`

System health check — verifies database and LLM connectivity.

**Response** (`200 OK`):
```json
{
  "status": "ok",
  "database": "connected",
  "llm": "connected"
}
```

**Degraded Response**:
```json
{
  "status": "degraded",
  "database": "connected",
  "llm": "error: Connection refused"
}
```

---

### `GET /api/v1/listings/count`

Total number of listings in the database.

**Response**: `{ "count": 150 }`

---

### `GET /api/v1/listings`

Paginated listing retrieval.

**Query Parameters**: `skip` (default 0) · `limit` (default 10, max 100)

**Response**: Array of listing objects with all columns.

---

### `GET /api/v1/listings/{listing_id}`

Get a single listing by UUID.

**Response**: Single listing object or `404`.

---

### `GET /api/v1/users`

Paginated user retrieval.

**Query Parameters**: `skip` (default 0) · `limit` (default 10, max 100)

**Response**: Array of user objects.

---

### `GET /api/v1/users/{user_id}`

Get a single user by UUID.

**Response**: Single user object or `404`.

---

## 12. Deployment & Running

### Prerequisites

1. **Python** 3.10+
2. **LM Studio** running on `localhost:1234` with a tool-calling model loaded (default: Qwen3-4B)
3. **ODBC Driver 17 for SQL Server** installed
4. Network access to the remote SQL Server database

### Installation

```bash
# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Install dependencies
pip install -r marn_app/requirements.txt
```

### Initialize Database

```bash
cd marn_app
python -m db.init_db
```

### Run Part 1 Only — Streamlit Chat UI

```bash
cd marn_app
streamlit run app.py
```

Opens on `http://localhost:8501` — standalone chatbot with recommendation tools built in.

### Run Both Parts — FastAPI Server

```bash
cd marn_app
python api.py
# or
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

Opens on `http://localhost:8000`

- **API Docs (Swagger)**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

### CORS Configuration

Currently set to `allow_origins=["*"]` for development. In production, restrict to specific domains.

---

## 13. Dependencies

### Complete Dependency List (`requirements.txt`)

| Package | Version | Part | Purpose |
|---------|---------|------|---------|
| `streamlit` | ≥ 1.35.0 | Part 1 | Chat UI framework |
| `langchain` | ≥ 1.0.0 | Part 1 | LLM orchestration framework |
| `langchain-core` | ≥ 1.0.0 | Part 1 | Core abstractions (messages, tools) |
| `langchain-openai` | ≥ 0.3.0 | Part 1 | OpenAI-compatible LLM adapter |
| `langgraph` | ≥ 0.2.0 | Part 1 | ReAct agent runtime |
| `pandas` | ≥ 2.0.0 | Part 2 | DataFrame operations |
| `numpy` | ≥ 1.26.0 | Part 2 | Numerical arrays |
| `scikit-learn` | ≥ 1.3.0 | Part 2 | KNN, MinMaxScaler, DBSCAN, TF-IDF |
| `faiss-cpu` | ≥ 1.7.0 | Part 2 | FAISS vector similarity search |
| `tabulate` | ≥ 0.9.0 | Both | `df.to_markdown()` support |
| `httpx` | ≥ 0.27.0 | Part 1 | Async HTTP client |
| `fastapi` | ≥ 0.100.0 | Both | REST API framework |
| `uvicorn` | ≥ 0.23.0 | Both | ASGI server |
| `pydantic` | ≥ 2.0.0 | Both | Data validation |
| `sqlalchemy` | ≥ 2.0.0 | Both | ORM |
| `pyodbc` | ≥ 5.0.0 | Both | SQL Server ODBC driver |
| `PyJWT` | ≥ 2.8.0 | Part 1 | JWT handling |
| `python-jose[cryptography]` | ≥ 3.3.0 | Part 1 | JWT encode/decode with crypto |

---

> **MARN** — Modern Accommodation Rent Network Finder
> Built with ❤️ as a Graduation Project · 2026
