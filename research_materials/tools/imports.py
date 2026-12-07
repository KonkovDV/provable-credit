import sys, os, re, subprocess, collections
LIBS = {
 'ML/DL': ['torch','torchvision','lightning','pytorch_lightning','timm','sklearn','xgboost','lightgbm','catboost','transformers','sentence_transformers','onnxruntime','onnx','tensorflow','keras','jax','optuna','mlflow','shap','peft','accelerate','ultralytics','segmentation_models_pytorch','open_clip','tokenizers','datasets','statsmodels','pymc','scipy.stats','vllm','openai','anthropic','mistralai','gigachat','yandex','ollama','llama_cpp'],
 'Search/RAG': ['rank_bm25','bm25s','faiss','qdrant_client','chromadb','pgvector','elasticsearch','opensearchpy','pymorphy2','pymorphy3','natasha','razdel','nltk','spacy','rapidfuzz','tantivy','whoosh','hnswlib','usearch'],
 'Data': ['numpy','pandas','polars','pyarrow','duckdb','scipy','numba','dask','xarray','rasterio','geopandas','shapely','pyproj','laspy','open3d','gdal','osgeo','earthengine','ee','opencv','cv2','PIL','skimage','networkx','matplotlib','plotly','seaborn','sqlalchemy','psycopg','psycopg2','asyncpg','sqlite3','redis','clickhouse_connect','pyspark','airflow'],
 'Optimization/OR': ['ortools','pyomo','highspy','pulp','cvxpy','gurobipy','pyscipopt','scipy.optimize','pyvrp','z3','pysat','networkx','mip','docplex','minizinc','cpmpy'],
 'Web/Backend': ['fastapi','starlette','pydantic','flask','django','uvicorn','httpx','aiohttp','requests','celery','dramatiq','sqlmodel','alembic','jinja2','grpc','strawberry','prometheus_client','opentelemetry','structlog','jwt','authlib','keycloak'],
 'Robotics/Geo': ['rclpy','sensor_msgs','geometry_msgs','tf2_ros','pinocchio','mujoco','isaacsim','omni','scipy.spatial','ifcopenshell','ezdxf','pymupdf','fitz','pdfplumber','reportlab','docx','openpyxl'],
 'Testing/Quality': ['pytest','hypothesis','unittest','mypy','ruff','pytest_benchmark','locust'],
}
flat = {l:c for c,ls in LIBS.items() for l in ls}
for path in sys.argv[1:]:
    name = os.path.basename(path.rstrip('/'))
    files = subprocess.run(['git','ls-files','*.py'], cwd=path, capture_output=True, text=True).stdout.split()
    cnt = collections.Counter()
    for f in files:
        if any(s in f for s in ('node_modules/','vendor/','.venv/','third_party/')): continue
        try: src = open(os.path.join(path,f), encoding='utf-8', errors='ignore').read()
        except Exception: continue
        for m in re.finditer(r'^\s*(?:from\s+([\w\.]+)\s+import|import\s+([\w\.]+))', src, re.M):
            mod = m.group(1) or m.group(2)
            parts = mod.split('.')
            for k in (mod, '.'.join(parts[:2]), parts[0]):
                if k in flat:
                    cnt[k] += 1; break
    bycat = collections.defaultdict(list)
    for k,v in cnt.most_common():
        bycat[flat[k]].append(f'{k}({v})')
    print(f'== {name}: ' + ' | '.join(f'{c}: ' + ', '.join(v[:12]) for c,v in bycat.items()))
