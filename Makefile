# Workshop 6 - automation of the Docker tasks (plus the earlier pipeline steps)
# Usage: make build | make run | make test-api | make push DOCKER_USER=<hub user>

IMAGE       ?= ahmed_younsi_4das1_mlops
TAG         ?= latest
DOCKER_USER ?= younsiahmed9
CONTAINER   ?= $(IMAGE)
PORT        ?= 8000
REMOTE      := $(DOCKER_USER)/$(IMAGE):$(TAG)

PYTHON ?= python

.PHONY: help install train evaluate api mlflow-ui prefect \
        build images run stop logs test-api mlflow-docker demo login tag push docker-all clean

help:
	@echo "Pipeline : install train evaluate api mlflow-ui prefect"
	@echo "Docker   : build images run stop logs test-api mlflow-docker demo login tag push docker-all"

# ---------- ML pipeline ----------
install:
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(PYTHON) main.py --train

evaluate:
	$(PYTHON) main.py --evaluate

api:
	uvicorn app:app --reload --port $(PORT)

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

prefect:
	$(PYTHON) pipeline_prefect.py --flow all

# ---------- Docker ----------
build:
	docker build -t $(IMAGE):$(TAG) .

images:
	docker images $(IMAGE)

run:
	-docker rm -f $(CONTAINER)
	docker run -d --name $(CONTAINER) -p $(PORT):8000 $(IMAGE):$(TAG)
	@echo "API on http://127.0.0.1:$(PORT)/docs"

stop:
	-docker rm -f $(CONTAINER) $(CONTAINER)_mlflow

logs:
	docker logs -f $(CONTAINER)

test-api:
	curl -s http://127.0.0.1:$(PORT)/health
	@echo
	curl -s -X POST http://127.0.0.1:$(PORT)/predict -H "Content-Type: application/json" \
	  -d '{"bedrooms":3,"bathrooms":2,"sqft_living":1800,"sqft_lot":5000,"floors":1.5,"waterfront":0,"view":0,"condition":3,"grade":7,"sqft_above":1200,"sqft_basement":600,"yr_built":1995,"yr_renovated":0,"zipcode":98052,"lat":47.68,"long":-122.12,"sqft_living15":1750,"sqft_lot15":4800,"date":1}'
	@echo

login:
	docker login

tag:
	docker tag $(IMAGE):$(TAG) $(REMOTE)

push: tag
	docker push $(REMOTE)

# MLflow UI served from the same image (runs, metrics, registered model)
mlflow-docker:
	-docker rm -f $(CONTAINER)_mlflow
	docker run -d --name $(CONTAINER)_mlflow -p 5000:5000 $(IMAGE):$(TAG) \
	  mlflow ui --backend-store-uri sqlite:////app/mlflow.db --host 0.0.0.0 --port 5000
	@echo "MLflow UI on http://127.0.0.1:5000"

# Full demo: build, API on :8000 and MLflow UI on :5000
demo: build run mlflow-docker

docker-all: build run

clean: stop
	-docker rmi $(IMAGE):$(TAG) $(REMOTE)
