#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = leveraged-etp-reset-cost
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = python

#################################################################################
# COMMANDS                                                                      #
#################################################################################


## Install Python dependencies
.PHONY: requirements
requirements:
	$(PYTHON_INTERPRETER) -m pip install -U pip
	$(PYTHON_INTERPRETER) -m pip install -r requirements-dev.txt
	



## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete


## Check formatting, lint and types
.PHONY: lint
lint:
	pyink --check etp_reset tests
	ruff check etp_reset tests
	mypy etp_reset tests

## Format source code with pyink
.PHONY: format
format:
	ruff check --fix etp_reset tests
	pyink etp_reset tests



## Run tests
.PHONY: test
test:
	$(PYTHON_INTERPRETER) -m unittest discover -s tests


## Set up Python interpreter environment
.PHONY: create_environment
create_environment:
	@bash -c "if [ ! -z `which virtualenvwrapper.sh` ]; then source `which virtualenvwrapper.sh`; mkvirtualenv $(PROJECT_NAME) --python=$(PYTHON_INTERPRETER); else mkvirtualenv.bat $(PROJECT_NAME) --python=$(PYTHON_INTERPRETER); fi"
	@echo ">>> New virtualenv created. Activate with:\nworkon $(PROJECT_NAME)"
	



#################################################################################
# PROJECT RULES                                                                 #
#################################################################################


## Execute all notebooks and rewrite reports/tables and reports/figures
.PHONY: notebooks
notebooks:
	jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb


## Build the paper with a local TeX distribution
.PHONY: paper
paper:
	sh reports/paper/build.sh



#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
