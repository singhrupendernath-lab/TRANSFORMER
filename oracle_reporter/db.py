import sqlite3
import pandas as pd

class DatabaseManager:
    def __init__(self, db_path=":memory:", use_oracle=False, connection_string=None):
        self.use_oracle = use_oracle
        if use_oracle:
            if not connection_string:
                raise ValueError("connection_string is required for Oracle connection.")
            try:
                import sqlalchemy
                # For Oracle, connection_string should be like 'oracle+oracledb://user:pass@host:port/service_name'
                self.engine = sqlalchemy.create_engine(connection_string)
                self.conn = self.engine.connect()
            except ImportError:
                raise ImportError("Oracle connection requires 'sqlalchemy' and 'python-oracledb' packages.")
        else:
            self.conn = sqlite3.connect(db_path)
            self._setup_mock_data()

    def execute_query(self, query):
        try:
            if self.use_oracle:
                return pd.read_sql_query(query, self.engine)
            else:
                return pd.read_sql_query(query, self.conn)
        except Exception as e:
            return f"Error executing query: {str(e)}"

    def _setup_mock_data(self):
        # Create sample tables
        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE employees (
                emp_id INTEGER PRIMARY KEY,
                name TEXT,
                department TEXT,
                salary INTEGER,
                hire_date DATE
            )
        """)
        cursor.execute("""
            CREATE TABLE sales (
                sale_id INTEGER PRIMARY KEY,
                emp_id INTEGER,
                amount REAL,
                sale_date DATE,
                FOREIGN KEY(emp_id) REFERENCES employees(emp_id)
            )
        """)

        # Insert some data
        employees = [
            (1, 'Alice Smith', 'Sales', 50000, '2022-01-15'),
            (2, 'Bob Jones', 'Engineering', 80000, '2021-06-10'),
            (3, 'Charlie Brown', 'Sales', 55000, '2023-03-20'),
            (4, 'Diana Prince', 'Marketing', 60000, '2020-11-05')
        ]
        cursor.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?)", employees)

        sales = [
            (101, 1, 1500.0, '2023-10-01'),
            (102, 1, 2000.0, '2023-10-05'),
            (103, 3, 3000.0, '2023-10-02'),
            (104, 3, 1200.0, '2023-10-07'),
            (105, 1, 800.0, '2023-11-01')
        ]
        cursor.executemany("INSERT INTO sales VALUES (?, ?, ?, ?)", sales)
        self.conn.commit()

    def get_schema(self):
        schema_info = ""
        if self.use_oracle:
            # Oracle schema query
            query = """
                SELECT table_name, column_name, data_type
                FROM all_tab_columns
                WHERE owner = (SELECT user FROM dual)
                ORDER BY table_name, column_id
            """
            df = pd.read_sql_query(query, self.engine)
            for table_name, group in df.groupby('table_name'):
                cols = [f"{row['column_name']} ({row['data_type']})" for _, row in group.iterrows()]
                schema_info += f"Table: {table_name}\nColumns: {', '.join(cols)}\n\n"
        else:
            cursor = self.conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = cursor.fetchall()
            for table in tables:
                table_name = table[0]
                schema_info += f"Table: {table_name}\nColumns: "
                cursor.execute(f"PRAGMA table_info({table_name})")
                columns = cursor.fetchall()
                cols = [f"{col[1]} ({col[2]})" for col in columns]
                schema_info += ", ".join(cols) + "\n\n"
        return schema_info


    def close(self):
        self.conn.close()
