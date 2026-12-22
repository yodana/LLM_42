install:
	python -m pip install numpy pydantic uv torch --upgrade pip

run:
	python3 main.py

debug:
	python -m pdb main.py

clean:
	rm __pycache__

lint:
	flake8 . && mypy . --warn-return-any --warn-unused-ignores--ignore-missing-imports--disallow-untyped-defs --check-untyped-defs