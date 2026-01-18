from oracle_reporter.db import DatabaseManager
from oracle_reporter.llm import MockLLM
from oracle_reporter.reporter import ReportGenerator

def test_report_generation():
    db = DatabaseManager()
    llm = MockLLM()
    reporter = ReportGenerator(db, llm)

    # Test 1: All employees in CSV
    print("Test 1: All employees in CSV")
    report = reporter.generate_report("Show all employees", "csv")
    print(report)
    assert "Alice Smith" in report
    assert "emp_id,name,department,salary,hire_date" in report

    # Test 2: High salary employees in JSON
    print("\nTest 2: High salary employees in JSON")
    report = reporter.generate_report("Employees with high salary", "json")
    print(report)
    assert "Bob Jones" in report
    assert '"salary":80000' in report

    # Test 3: Total sales in summary format
    print("\nTest 3: Total sales in summary format")
    report = reporter.generate_report("Total sales by employee", "summary")
    print(report)
    assert "The report contains 2 rows" in report

    db.close()
    print("\nAll tests passed!")

if __name__ == "__main__":
    test_report_generation()
