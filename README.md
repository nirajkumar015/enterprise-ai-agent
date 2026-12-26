# Enterprise AI Knowledge & Support Agent

An AI-powered enterprise support platform combining Retrieval-Augmented Generation (RAG), NLP, Machine Learning, SQL analytics, and a Streamlit interface.

## Project Overview

This project demonstrates an enterprise assistant that routes user requests to specialized components:

- **Knowledge Questions:** Retrieves relevant information from internal company documents using RAG.
- **Business Analytics:** Executes predefined, read-only SQL analytics on PostgreSQL.
- **Support Ticket Analysis:** Analyzes ticket sentiment and category, then predicts ticket priority using Machine Learning.

## Key Features

- RAG-based knowledge assistant using Sentence Transformers and FAISS.
- Source-aware answers with document references.
- Intent-based request routing.
- PostgreSQL integration using SQLAlchemy.
- Ticket sentiment and category analysis.
- ML-based ticket priority prediction.
- Streamlit dashboard with three modules:
  - AI Knowledge Chat
  - Business Analytics
  - Ticket Analyzer
- FastAPI backend with Swagger documentation.
- Docker and Docker Compose support.

## System Architecture

```text
                 User
                  |
           Streamlit Frontend
                  |
              FastAPI API
                  |
              Agent Router
          /         |          \
      KNOWLEDGE  ANALYTICS    TICKET
          |         |           |
         RAG      SQL Tool    NLP + ML
          |         |           |
     Company Docs PostgreSQL Priority Model
          |
      FAISS Index
          |
     Grounded Answer
```

## Technology Stack

| Component | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Frontend | Streamlit |
| Database | PostgreSQL, SQLAlchemy |
| RAG | Sentence Transformers, FAISS |
| LLM Integration | OpenAI-compatible API, OpenRouter |
| Machine Learning | Scikit-learn, TF-IDF |
| Data Processing | Pandas, NumPy |
| Deployment | Docker, Docker Compose |

## Project Structure

```text
enterprise-ai-agent/
├── app/                 # FastAPI backend and routing
├── data/                # Project datasets
├── docs/
│   └── company_docs/    # Knowledge base documents
├── frontend/            # Streamlit application
├── ml/                  # NLP and ML models
├── rag/                 # RAG components
├── rag_pipeline.py      # RAG question-answering pipeline
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/nirajkumar015/enterprise-ai-agent.git
cd enterprise-ai-agent
```

### 2. Create a Virtual Environment

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a local `.env` file and configure your database and LLM provider credentials.

```env
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/DATABASE
OPENROUTER_API_KEY=your_api_key
```

Never upload real API keys or database passwords to GitHub.

### 5. Start the Backend

Ensure PostgreSQL is running and the database schema and sample data are initialized.

```bash
uvicorn app.main:app --reload
```

Backend: http://localhost:8000

Swagger API Docs: http://localhost:8000/docs

### 6. Start the Frontend

Open another terminal and run:

```bash
streamlit run frontend/app.py
```

Frontend: http://localhost:8501

## Run Using Docker

Configure the required environment variables and ensure PostgreSQL is reachable from Docker.

```bash
docker compose up --build
```

- Frontend: http://localhost:8501
- Backend: http://localhost:8000
- API Documentation: http://localhost:8000/docs

Stop containers:

```bash
docker compose down
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service status |
| GET | `/health` | Health check |
| POST | `/chat` | AI request routing |
| GET | `/customers` | Customer records |
| GET | `/products` | Product records |
| GET | `/orders` | Order records |
| GET | `/tickets` | Support tickets |
| GET | `/tickets/analyze` | Ticket analysis |

### Example Chat Request

```json
{
  "question": "What is the company refund policy?"
}
```

## Model Limitations

- The ticket-priority model uses a synthetic training dataset and is intended for demonstration.
- Sentiment and category analysis currently use a lightweight rule-based approach.
- Analytics are limited to predefined read-only query patterns.
- RAG responses depend on the available knowledge-base documents and configured LLM provider.

## Security

- Store credentials in environment variables.
- Never commit `.env` or private customer information.
- Use least-privilege database credentials.
- Review authentication and access controls before public deployment.

## Project Status

- [x] FastAPI backend
- [x] PostgreSQL integration
- [x] RAG document retrieval
- [x] Ticket NLP and priority prediction
- [x] Streamlit dashboard
- [x] Docker deployment configuration
- [ ] Public cloud deployment
- [ ] Live demo link
- [ ] Automated tests and monitoring

## Future Improvements

- Authentication and role-based access control.
- Better ticket classification models.
- Automated testing and monitoring.
- Production-ready deployment.
- Improved analytics and reporting.

## Author

**Niraj Kumar**

GitHub: [https://github.com/nirajkumar015](https://github.com/nirajkumar015)