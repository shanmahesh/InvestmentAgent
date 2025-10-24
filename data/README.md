# Data Directory

This directory contains all application data including EDGAR documents, vector database storage, and logs.

## Directory Structure

```
data/
├── edgar/                      # Raw EDGAR documents
│   ├── TSLA/                  # Tesla filings
│   │   ├── 10-K/             # Annual reports
│   │   ├── 8-K/              # Current reports (last 3)
│   │   └── transcripts/      # Earnings call transcripts
│   └── AAPL/                  # Apple filings
│       ├── 10-K/             # Annual reports
│       ├── 8-K/              # Current reports (last 3)
│       └── transcripts/      # Earnings call transcripts
├── chromadb/                   # ChromaDB persistent storage
│   ├── tesla_filings/         # Tesla vector collection
│   └── apple_filings/         # Apple vector collection
└── logs/                       # Application logs
    ├── ingestion.log          # Data ingestion logs
    ├── agent.log              # Agent execution logs
    └── app.log                # Application logs
```

## Usage

### Automatic Ingestion
Run the ingestion script to automatically download EDGAR filings:
```bash
python scripts/ingest_edgar.py --companies TSLA AAPL --filing-types 10-K 8-K TRANSCRIPT
```

### Manual Transcript Placement
You can manually place transcripts in the appropriate directories:

**For Tesla earnings transcript:**
```bash
cp your_tesla_transcript.txt data/edgar/TSLA/transcripts/
```

**For Apple earnings transcript:**
```bash
cp your_apple_transcript.txt data/edgar/AAPL/transcripts/
```

**File Naming Convention:**
- Format: `{ticker}_{type}_{date}.{ext}`
- Example: `TSLA_TRANSCRIPT_2024-01-31.txt`
- Example: `AAPL_10-K_2023-10-27.html`

### Vector Database
ChromaDB automatically creates and manages collections in `data/chromadb/`:
- `tesla_filings`: All Tesla document chunks with embeddings
- `apple_filings`: All Apple document chunks with embeddings

No manual intervention needed - the ingestion pipeline handles this.

## Backup and Restore

### Backup All Data
```bash
tar -czf investment-agent-data-backup.tar.gz data/
```

### Restore Data
```bash
tar -xzf investment-agent-data-backup.tar.gz
```

## Data Sizes

Approximate storage requirements:
- **EDGAR raw documents**: ~500MB for 10K documents
- **ChromaDB vectors**: ~50-100GB (depends on embedding dimensions)
- **Logs**: ~10MB per day (varies with usage)

**Total**: Plan for ~100GB storage

## Cleanup

To reset all data:
```bash
rm -rf data/edgar/*
rm -rf data/chromadb/*
rm -rf data/logs/*
```

Then re-run ingestion pipeline to repopulate.

## Notes

- This directory is excluded from git via `.gitignore`
- Never commit large files or the `data/` directory to version control
- For manual transcript ingestion, ensure files are text-readable
- Supported formats: `.txt`, `.html`, `.pdf` (for automatic parsing)
