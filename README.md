# Employee Salary Insights

A Streamlit dashboard for the salary records analyzed in Employee_Salary_Data_Analysis.ipynb.
It follows the notebook's sampling, duplicate removal, missing-value imputation and 1st/99th
percentile trimming of Base_Salary. Filters apply to dashboard metrics, charts and CSV download.

The source contains no date, location or employee ID fields, so the dashboard focuses on pay
components and organizational groups. The notebook's saved linear-regression metrics are shown
on the Key insights tab and remain tied to the original cleaned sample.

## Run

Install the dependencies, then start the app:

1. python -m pip install -r requirements.txt
2. streamlit run app.py

Keep Employee_Salaries.csv beside app.py.
