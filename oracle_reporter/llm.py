import json

class LLMInterface:
    def generate_sql(self, user_query, schema):
        raise NotImplementedError

    def format_output(self, data, format_request):
        raise NotImplementedError

class LangChainLLM(LLMInterface):
    """
    Example implementation using LangChain.
    Requires OPENAI_API_KEY environment variable.
    """
    def __init__(self, api_key=None):
        try:
            from langchain_openai import ChatOpenAI
            from langchain.chains import create_sql_query_chain
            # This is a simplified example of how it would be structured
            # self.llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0, api_key=api_key)
        except ImportError:
            print("LangChain or OpenAI packages not installed.")

    def generate_sql(self, user_query, schema):
        # Implementation would use LangChain's SQLDatabaseChain or similar
        return "SELECT * FROM employees -- (Mocked LangChain output)"

    def format_output(self, data, format_request):
        # Implementation would use LLM to summarize or format
        return data.to_string()

class MockLLM(LLMInterface):
    def generate_sql(self, user_query, schema):
        user_query = user_query.lower()
        if "employees" in user_query and "salary" in user_query:
            return "SELECT name, salary FROM employees WHERE salary > 55000"
        elif "sales" in user_query and "total" in user_query:
            return "SELECT e.name, SUM(s.amount) as total_sales FROM employees e JOIN sales s ON e.emp_id = s.emp_id GROUP BY e.name"
        elif "all employees" in user_query:
            return "SELECT * FROM employees"
        else:
            # Simple heuristic for demo
            return "SELECT * FROM employees LIMIT 5"

    def format_output(self, data, format_request):
        format_request = format_request.lower()
        if "json" in format_request:
            return data.to_json(orient='records', indent=4)
        elif "csv" in format_request:
            return data.to_csv(index=False)
        elif "html" in format_request:
            return data.to_html()
        elif "summary" in format_request:
            return f"The report contains {len(data)} rows. The columns are: {', '.join(data.columns)}."
        else:
            return data.to_string()
