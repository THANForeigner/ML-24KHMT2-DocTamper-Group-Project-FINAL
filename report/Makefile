.PHONY: all assets clean
all:
	latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex
assets:
	python generate_assets.py
clean:
	latexmk -c main.tex
