PYTHON ?= python3
HF_REPO ?= betmyex/avito-ml-cup-2026-ranking

.PHONY: check test download-artifacts verify-single reproduce-blend

check:
	$(PYTHON) -c "import glob, py_compile; [py_compile.compile(f, doraise=True) for f in sorted(glob.glob('**/*.py', recursive=True))]"
	$(PYTHON) -m unittest discover -s tests -v

test:
	$(PYTHON) -m unittest discover -s tests -v

download-artifacts:
	$(PYTHON) -c "from huggingface_hub import snapshot_download; snapshot_download('$(HF_REPO)', local_dir='.', ignore_patterns=['README.md'])"

verify-single:
	$(PYTHON) best_model/scripts/verify_predictions.py

reproduce-blend:
	bash blend/scripts/reproduce_blend.sh
