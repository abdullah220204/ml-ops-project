preprocess:
	python src/preprocess.py

train:
	python src/train.py

all: preprocess train