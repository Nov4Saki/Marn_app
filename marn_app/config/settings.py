import os

# Database connection URL for SQL Server
# Remote DB (default)
REMOTE_DATABASE_URL = (
    "mssql+pyodbc://db53785:M%25c39fZ%40K2-n@db53785.public.databaseasp.net/db53785"
    "?driver=ODBC+Driver+17+for+SQL+Server&Encrypt=yes&TrustServerCertificate=yes"
)

# Local DB
LOCAL_DATABASE_URL = (
    "mssql+pyodbc://@./MarnDB3"
    "?driver=ODBC+Driver+17+for+SQL+Server&Trusted_Connection=yes&TrustServerCertificate=yes"
)

DATABASE_MODE = os.getenv("DATABASE_MODE", "remote")  # "remote" or "local"
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    LOCAL_DATABASE_URL if DATABASE_MODE == "local" else REMOTE_DATABASE_URL
)

# LLM Configuration
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "http://localhost:1234/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3-4b")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "600"))
