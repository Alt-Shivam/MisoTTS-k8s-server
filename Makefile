IMAGE ?= ghcr.io/alt-shivam/misotts-k8s-server
TAG   ?= 0.1.0

.PHONY: build push run smoke deploy logs

build:
	docker build -t $(IMAGE):$(TAG) .

push:
	docker push $(IMAGE):$(TAG)

run:
	docker compose up --build

smoke:
	python scripts/smoke_test.py

deploy:
	kubectl apply -k k8s/

logs:
	kubectl -n misotts logs -f deploy/misotts
