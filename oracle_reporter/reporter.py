from .db import DatabaseManager
from .llm import MockLLM

class ReportGenerator:
    def __init__(self, db_manager: DatabaseManager, llm: MockLLM):
        self.db_manager = db_manager
        self.llm = llm

    def generate_report(self, user_request, format_request="table"):
        schema = self.db_manager.get_schema()

        # 1. Generate SQL from natural language
        sql = self.llm.generate_sql(user_request, schema)
        print(f"DEBUG: Generated SQL: {sql}")

        # 2. Execute SQL
        df = self.db_manager.execute_query(sql)

        if isinstance(df, str): # Error message
            return df

        # 3. Format output
        formatted_report = self.llm.format_output(df, format_request)
        return formatted_report
