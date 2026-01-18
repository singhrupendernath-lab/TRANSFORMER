# Oracle LLM Reporter

This project demonstrates an LLM-powered reporting system that queries an Oracle database using natural language and formats the output as requested by the user.

## Features

- **Natural Language to SQL**: Translates user requests (e.g., "Total sales by employee") into SQL queries.
- **Dynamic Formatting**: Supports multiple output formats including CSV, JSON, HTML, and Summaries.
- **Oracle Ready**: Designed to work with Oracle DB using `sqlalchemy` and `python-oracledb`.

## Project Structure

- `oracle_reporter/db.py`: Database management layer. Currently uses SQLite for demonstration but easily configurable for Oracle.
- `oracle_reporter/llm.py`: LLM integration layer. Includes a `MockLLM` for demonstration.
- `oracle_reporter/reporter.py`: Core logic for orchestrating LLM and DB.
- `oracle_reporter/main.py`: CLI interface.

## Setup and Usage

1. **Install Dependencies**:
   ```bash
   pip install pandas sqlalchemy python-oracledb
   ```

2. **Run the CLI**:
   ```bash
   python -m oracle_reporter.main
   ```

3. **Running Tests**:
   ```bash
   python test_oracle_reporter.py
   ```

## Switching to a Real Oracle Database

In `oracle_reporter/db.py`, update the `DatabaseManager` to use Oracle connection string:

```python
# For Oracle
# self.conn = sqlalchemy.create_engine("oracle+oracledb://user:pass@host:port/service_name")
```

Note: Ensure Oracle Instant Client is installed if using older versions of `cx_Oracle`, or use `python-oracledb` in Thin mode.
