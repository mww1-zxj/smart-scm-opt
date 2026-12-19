.PHONY: run test dashboard
run:
	python3 run_pipeline.py
test:
	python3 -m pytest tests/ -q
dashboard:
	@echo "直接用浏览器打开 dashboard.html（免安装）；或 streamlit run app.py"
